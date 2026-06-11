#!/usr/bin/env python3
"""Fine-tune ChessGNN policy heads from a Phase 3 checkpoint.

This runner mirrors ``run_value_finetune_vastai.py`` but trains only the policy
heads from parquet teacher ``best_move`` labels. It is intended as a supervised
policy repair step before returning to Phase 3 self-play.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import os
import time
from pathlib import Path
from typing import Dict, Iterable, List

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from chessgnn.data_pipeline import ChessGraph
from chessgnn.knowledge_distillation import (
    TeacherOnlyParquetDataset,
    distillation_collate_fn,
)
from chessgnn.model import ChessGNNModel


logger = logging.getLogger("policy_finetune")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune policy heads from Phase 3 using parquet best_move labels.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", default="checkpoints/v2_phase3_iter0075.pt")
    parser.add_argument("--parquet-dir", default="data/phase0")
    parser.add_argument("--output-dir", default="checkpoints")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--max-steps-per-epoch", type=int, default=0)
    parser.add_argument(
        "--no-shuffle",
        action="store_true",
        help="Read parquet sequentially. Much faster on Google Drive mounted parquet.",
    )
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--row-group-cache-size", type=int, default=8)
    parser.add_argument("--temporal-window", type=int, default=1)
    parser.add_argument("--cp-scale", type=float, default=0.004)
    parser.add_argument(
        "--cp-perspective",
        choices=("side_to_move", "white"),
        default="white",
        help="Only used because the parquet dataset also builds teacher_value.",
    )
    parser.add_argument("--policy-z-weight", type=float, default=1.0)
    parser.add_argument(
        "--anchor-kl-weight",
        type=float,
        default=0.02,
        help="KL weight to keep policy heads near the starting checkpoint.",
    )
    parser.add_argument(
        "--policy-check-samples",
        type=int,
        default=1024,
        help="Number of samples used for baseline policy accuracy before fine-tune.",
    )
    parser.add_argument("--use-amp", action="store_true", default=True)
    parser.add_argument("--no-amp", dest="use_amp", action="store_false")
    parser.add_argument("--verify-policy-only", action="store_true")
    parser.add_argument("--test-mode", action="store_true")
    return parser.parse_args()


def _checkpoint_state_dict(ckpt: object) -> Dict[str, torch.Tensor]:
    if not isinstance(ckpt, dict):
        raise TypeError(f"Expected checkpoint dict, got {type(ckpt).__name__}")
    state = ckpt.get("model_state_dict") or ckpt.get("state_dict") or ckpt
    if not isinstance(state, dict):
        raise TypeError(f"Expected state dict, got {type(state).__name__}")
    if any(str(k).startswith("module.") for k in state):
        return {str(k).removeprefix("module."): v for k, v in state.items()}
    return state


def _count_indexed_layers(state: Dict[str, torch.Tensor], prefix: str, suffix: str) -> int:
    n_layers = 0
    while f"{prefix}.{n_layers}.{suffix}" in state:
        n_layers += 1
    return n_layers


def _build_model_from_state(state: Dict[str, torch.Tensor]) -> ChessGNNModel:
    pos_to_z = state.get("pos_to_z.0.weight")
    node_proj = state.get("gnn_encoder.input_proj.node_proj.0.weight")
    edge_proj = state.get("gnn_encoder.input_proj.edge_proj.0.weight")
    if pos_to_z is None or node_proj is None or edge_proj is None:
        raise KeyError("Checkpoint is missing core ChessGNN tensors.")

    d_z = int(pos_to_z.shape[0])
    d_node = int(pos_to_z.shape[1])
    d_edge = int(edge_proj.shape[0])
    attn = state.get("gnn_encoder.layers.0.attn")
    n_heads = int(attn.shape[0]) if attn is not None else 8
    n_gnn = _count_indexed_layers(state, "gnn_encoder.layers", "W_Q.weight") or 6
    n_gt = _count_indexed_layers(state, "game_transformer.layers", "W_qkv.weight") or 6
    n_transition = (
        _count_indexed_layers(state, "transition.transformer.layers", "W_qkv.weight")
        or 4
    )
    n_diffusion = (
        _count_indexed_layers(state, "diffusion.denoiser.gnn_layers", "W_Q.weight")
        or 4
    )
    n_ebm = _count_indexed_layers(state, "ebm.layers", "W_Q.weight") or 3
    d_ff_tensor = state.get("game_transformer.layers.0.ffn.0.weight")
    d_ff = int(d_ff_tensor.shape[0]) if d_ff_tensor is not None else 1024
    diffusion_betas = state.get("diffusion.schedule.betas")
    diffusion_steps = int(diffusion_betas.numel()) if diffusion_betas is not None else 20
    d_s_tensor = state.get("hierarchical.downsample_L1.conv.weight")
    d_p_tensor = state.get("hierarchical.downsample_L2.conv.weight")
    d_s = int(d_s_tensor.shape[0]) if d_s_tensor is not None else d_z // 2
    d_p = int(d_p_tensor.shape[0]) if d_p_tensor is not None else d_z // 4
    include_phase3 = any(str(k).startswith(("adversarial.", "hierarchical.")) for k in state)

    logger.info(
        "Architecture: d_node=%d d_edge=%d d_z=%d heads=%d gnn=%d gt=%d "
        "transition=%d diffusion=%d ebm=%d phase3=%s",
        d_node,
        d_edge,
        d_z,
        n_heads,
        n_gnn,
        n_gt,
        n_transition,
        n_diffusion,
        n_ebm,
        include_phase3,
    )

    return ChessGNNModel(
        d_node=d_node,
        d_edge=d_edge,
        d_z=d_z,
        d_s=d_s,
        d_p=d_p,
        n_heads=n_heads,
        n_gnn_layers=n_gnn,
        n_game_transformer_layers=n_gt,
        n_transition_layers=n_transition,
        d_ff=d_ff,
        diffusion_steps=diffusion_steps,
        n_diffusion_layers=n_diffusion,
        n_ebm_layers=n_ebm,
        phase2_stage="full",
        include_phase3_modules=include_phase3,
    )


def _move_graph(graph: ChessGraph, device: torch.device) -> ChessGraph:
    return graph.to(device)


def _move_graph_sequence(graphs: Iterable[ChessGraph], device: torch.device) -> List[ChessGraph]:
    return [_move_graph(graph, device) for graph in graphs]


def _set_policy_only_trainable(model: ChessGNNModel) -> List[torch.nn.Parameter]:
    for param in model.parameters():
        param.requires_grad_(False)

    params: List[torch.nn.Parameter] = []
    for module_name in ("policy_head", "policy_head_z"):
        module = getattr(model, module_name, None)
        if module is None:
            raise RuntimeError(f"Model has no {module_name}; need a full Phase 2/3 checkpoint.")
        for param in module.parameters():
            param.requires_grad_(True)
            params.append(param)
    return params


def _log_trainable_parameters(model: ChessGNNModel) -> None:
    trainable = [
        (name, param.numel())
        for name, param in model.named_parameters()
        if param.requires_grad
    ]
    total = sum(count for _, count in trainable)
    logger.info("Trainable parameter tensors: %d total_params=%d", len(trainable), total)
    for name, count in trainable:
        logger.info("  trainable: %s (%d)", name, count)


def _frozen_param_checksums(model: ChessGNNModel) -> Dict[str, float]:
    checksums: Dict[str, float] = {}
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.requires_grad:
                continue
            data = param.detach().double().cpu()
            checksums[name] = float(data.sum().item())
    return checksums


def _assert_frozen_params_unchanged(
    model: ChessGNNModel,
    baseline: Dict[str, float],
    *,
    atol: float = 0.0,
) -> None:
    current = _frozen_param_checksums(model)
    changed = []
    for name, before in baseline.items():
        after = current.get(name)
        if after is None or abs(after - before) > atol:
            changed.append((name, before, after))
    if changed:
        preview = ", ".join(
            f"{name}: {before:.6g}->{after:.6g}"
            for name, before, after in changed[:8]
        )
        raise RuntimeError(
            "Frozen parameter guard failed; non-policy weights changed: "
            f"{preview}"
        )


def _make_anchor_heads(model: ChessGNNModel, device: torch.device):
    anchor_policy = copy.deepcopy(model.policy_head).to(device).eval()
    anchor_policy_z = copy.deepcopy(model.policy_head_z).to(device).eval()
    for module in (anchor_policy, anchor_policy_z):
        for param in module.parameters():
            param.requires_grad_(False)
    return anchor_policy, anchor_policy_z


def _target_from_teacher_policy(
    teacher_policy: torch.Tensor,
    has_policy: torch.Tensor,
) -> torch.Tensor:
    target = teacher_policy.argmax(dim=-1).long()
    valid = has_policy.bool() & (teacher_policy.sum(dim=-1) > 0)
    target = target.masked_fill(~valid, 0)
    return target


def _policy_metrics(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
) -> Dict[str, float]:
    with torch.no_grad():
        if not valid.any():
            return {
                "top1": 0.0,
                "top5": 0.0,
                "entropy": 0.0,
                "target_legal": 0.0,
            }
        sel_logits = logits[valid]
        sel_target = target[valid]
        top1 = sel_logits.argmax(dim=-1)
        top5 = sel_logits.topk(k=min(5, sel_logits.size(-1)), dim=-1).indices
        probs = F.softmax(sel_logits.float(), dim=-1)
        entropy = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1).mean()
        target_score = sel_logits.gather(1, sel_target.unsqueeze(1)).squeeze(1)
        return {
            "top1": float((top1 == sel_target).float().mean().item()),
            "top5": float((top5 == sel_target.unsqueeze(1)).any(dim=1).float().mean().item()),
            "entropy": float(entropy.item()),
            "target_legal": float(torch.isfinite(target_score).float().mean().item()),
        }


def _finite_target_mask(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    if not valid.any():
        return valid
    safe_target = target.clamp(min=0, max=logits.size(-1) - 1)
    target_score = logits.gather(1, safe_target.unsqueeze(1)).squeeze(1)
    return valid & torch.isfinite(target_score)


def _masked_ce(logits: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    if not valid.any():
        return logits.sum() * 0.0
    return F.cross_entropy(logits[valid], target[valid])


def _anchor_kl(logits: torch.Tensor, anchor_logits: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    if not valid.any():
        return logits.sum() * 0.0
    cur = logits[valid].float()
    ref = anchor_logits[valid].float()
    legal = torch.isfinite(cur) & torch.isfinite(ref)
    cur = cur.masked_fill(~legal, float("-inf"))
    ref = ref.masked_fill(~legal, float("-inf"))
    logp_cur = F.log_softmax(cur, dim=-1)
    logp_ref = F.log_softmax(ref, dim=-1)
    p_ref = torch.exp(logp_ref)
    logp_cur = torch.where(legal, logp_cur, torch.zeros_like(logp_cur))
    logp_ref = torch.where(legal, logp_ref, torch.zeros_like(logp_ref))
    p_ref = torch.where(legal, p_ref, torch.zeros_like(p_ref))
    return (p_ref * (logp_ref - logp_cur)).sum(dim=-1).mean()


@torch.no_grad()
def _check_policy_alignment(
    model: ChessGNNModel,
    loader: DataLoader,
    device: torch.device,
    max_samples: int,
) -> Dict[str, float]:
    if max_samples <= 0:
        return {}

    model.eval()
    seen = 0
    total = 0
    sum_top1 = 0.0
    sum_top5 = 0.0
    sum_top1_z = 0.0
    sum_top5_z = 0.0
    sum_entropy = 0.0
    sum_entropy_z = 0.0
    sum_target_legal = 0.0

    for batch in loader:
        graph_seq = _move_graph_sequence(batch["graph_seq"], device)
        legal_mask = batch["legal_mask"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True).bool()
        teacher_policy = batch["teacher_policy"].to(device, non_blocking=True).float()
        has_policy = batch["has_policy"].to(device, non_blocking=True).bool()
        target = _target_from_teacher_policy(teacher_policy, has_policy)
        valid = has_policy & (teacher_policy.sum(dim=-1) > 0)
        if not valid.any():
            continue

        out = model.forward_phase1(graph_seq, legal_mask=legal_mask, attention_mask=attention_mask)
        logits = out["policy_logits"].view(teacher_policy.size(0), -1)
        game_emb = out["graph_emb_z"]
        h_node = out["h_node"]
        mu, _ = model.vae_posterior(game_emb)
        logits_z = model.policy_head_z(mu, h_node, legal_mask).view(teacher_policy.size(0), -1)

        m = _policy_metrics(logits, target, valid)
        mz = _policy_metrics(logits_z, target, valid)
        n = int(valid.sum().item())
        total += n
        seen += n
        sum_top1 += m["top1"] * n
        sum_top5 += m["top5"] * n
        sum_top1_z += mz["top1"] * n
        sum_top5_z += mz["top5"] * n
        sum_entropy += m["entropy"] * n
        sum_entropy_z += mz["entropy"] * n
        sum_target_legal += m["target_legal"] * n
        if seen >= max_samples:
            break

    if total == 0:
        raise RuntimeError("Policy check found no valid best_move teacher samples.")

    stats = {
        "samples": float(total),
        "top1": sum_top1 / total,
        "top5": sum_top5 / total,
        "top1_z": sum_top1_z / total,
        "top5_z": sum_top5_z / total,
        "entropy": sum_entropy / total,
        "entropy_z": sum_entropy_z / total,
        "target_legal": sum_target_legal / total,
    }
    logger.info(
        "Policy check: n=%d top1=%.3f top5=%.3f top1_z=%.3f top5_z=%.3f "
        "entropy=%.2f entropy_z=%.2f target_legal=%.3f",
        total,
        stats["top1"],
        stats["top5"],
        stats["top1_z"],
        stats["top5_z"],
        stats["entropy"],
        stats["entropy_z"],
        stats["target_legal"],
    )
    if stats["target_legal"] < 0.99:
        logger.warning(
            "Policy target legality below 0.99; invalid targets will be filtered during training."
        )
    return stats


def _save_checkpoint(
    path: Path,
    model: ChessGNNModel,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: Dict[str, float],
    source_checkpoint: str,
    args: argparse.Namespace,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": int(epoch),
        "phase": "phase3_policy_finetune",
        "metrics": dict(metrics),
        "source_checkpoint": source_checkpoint,
        "config": {
            "lr": args.lr,
            "policy_z_weight": args.policy_z_weight,
            "anchor_kl_weight": args.anchor_kl_weight,
            "cp_scale": args.cp_scale,
            "cp_perspective": args.cp_perspective,
            "policy_check": getattr(args, "policy_check_stats", {}),
        },
    }
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}-{time.time_ns()}")
    torch.save(payload, str(tmp))
    os.replace(tmp, path)
    logger.info("Saved %s", path)


def main() -> None:
    args = _parse_args()
    if args.test_mode:
        args.epochs = 1
        args.batch_size = min(args.batch_size, 16)
        args.max_samples = args.max_samples or 256
        args.max_steps_per_epoch = args.max_steps_per_epoch or 2
        args.policy_check_samples = min(args.policy_check_samples, 64)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(args.use_amp and device.type == "cuda")

    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    parquet_dir = Path(args.parquet_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()

    logger.info("Checkpoint : %s", checkpoint_path)
    logger.info("Parquet dir: %s", parquet_dir)
    logger.info("Device     : %s AMP=%s", device, use_amp)

    ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    state = _checkpoint_state_dict(ckpt)
    model = _build_model_from_state(state)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        logger.warning("Loaded with missing=%d unexpected=%d", len(missing), len(unexpected))
    model.to(device)

    trainable = _set_policy_only_trainable(model)
    logger.info("Trainable params: %d", sum(p.numel() for p in trainable))
    _log_trainable_parameters(model)
    frozen_guard = _frozen_param_checksums(model)
    logger.info("Frozen guard tracks %d parameter tensors", len(frozen_guard))

    anchor_policy, anchor_policy_z = _make_anchor_heads(model, device)

    dataset = TeacherOnlyParquetDataset(
        str(parquet_dir),
        temporal_window=max(1, int(args.temporal_window)),
        cp_scale=float(args.cp_scale),
        cp_perspective=str(args.cp_perspective),
        row_group_cache_size=max(1, int(args.row_group_cache_size)),
    )
    if args.max_samples > 0:
        dataset = Subset(dataset, range(min(args.max_samples, len(dataset))))

    loader = DataLoader(
        dataset,
        batch_size=max(1, int(args.batch_size)),
        shuffle=not bool(args.no_shuffle),
        num_workers=max(0, int(args.num_workers)),
        pin_memory=device.type == "cuda",
        collate_fn=distillation_collate_fn,
        drop_last=False,
    )
    logger.info(
        "DataLoader: batch_size=%d shuffle=%s workers=%d max_samples=%d row_group_cache=%d",
        max(1, int(args.batch_size)),
        not bool(args.no_shuffle),
        max(0, int(args.num_workers)),
        int(args.max_samples),
        max(1, int(args.row_group_cache_size)),
    )

    policy_stats: Dict[str, float] = {}
    if int(args.policy_check_samples) > 0:
        logger.info("Starting policy check on %d samples...", int(args.policy_check_samples))
        policy_stats = _check_policy_alignment(
            model,
            loader,
            device,
            int(args.policy_check_samples),
        )
    args.policy_check_stats = policy_stats
    if args.verify_policy_only:
        logger.info("Policy verification complete; exiting before fine-tune.")
        return

    optimizer = torch.optim.AdamW(trainable, lr=float(args.lr), weight_decay=float(args.weight_decay))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_loss = math.inf
    history: List[Dict[str, float]] = []

    for epoch in range(1, int(args.epochs) + 1):
        model.eval()
        model.policy_head.train()
        model.policy_head_z.train()
        total_loss = 0.0
        total_policy = 0.0
        total_policy_z = 0.0
        total_anchor = 0.0
        total_n = 0
        metric_sums: Dict[str, float] = {
            "top1": 0.0,
            "top5": 0.0,
            "top1_z": 0.0,
            "top5_z": 0.0,
            "entropy": 0.0,
            "entropy_z": 0.0,
            "target_legal": 0.0,
        }
        t0 = time.time()

        for step, batch in enumerate(loader, start=1):
            graph_seq = _move_graph_sequence(batch["graph_seq"], device)
            legal_mask = batch["legal_mask"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True).bool()
            teacher_policy = batch["teacher_policy"].to(device, non_blocking=True).float()
            has_policy = batch["has_policy"].to(device, non_blocking=True).bool()
            target = _target_from_teacher_policy(teacher_policy, has_policy)
            valid = has_policy & (teacher_policy.sum(dim=-1) > 0)
            if not valid.any():
                continue

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model.forward_phase1(
                    graph_seq,
                    legal_mask=legal_mask,
                    attention_mask=attention_mask,
                )
                B = teacher_policy.size(0)
                logits = out["policy_logits"].view(B, -1)
                game_emb = out["graph_emb_z"]
                h_node = out["h_node"]
                mu, _ = model.vae_posterior(game_emb.detach())
                logits_z = model.policy_head_z(
                    mu.detach(),
                    h_node.detach(),
                    legal_mask,
                ).view(B, -1)

                finite_valid = _finite_target_mask(logits, target, valid)
                finite_valid = _finite_target_mask(logits_z, target, finite_valid)
                policy_loss = _masked_ce(logits, target, finite_valid)
                policy_z_loss = _masked_ce(logits_z, target, finite_valid)

                anchor_loss = logits.sum() * 0.0
                if float(args.anchor_kl_weight) > 0.0:
                    with torch.no_grad():
                        anchor_logits = anchor_policy(
                            game_emb.detach(),
                            h_node.detach(),
                            legal_mask,
                        ).view(B, -1)
                        anchor_logits_z = anchor_policy_z(
                            mu.detach(),
                            h_node.detach(),
                            legal_mask,
                        ).view(B, -1)
                    anchor_loss = _anchor_kl(logits, anchor_logits, finite_valid)
                    anchor_loss = anchor_loss + _anchor_kl(logits_z, anchor_logits_z, finite_valid)

                loss = (
                    policy_loss
                    + float(args.policy_z_weight) * policy_z_loss
                    + float(args.anchor_kl_weight) * anchor_loss
                )

            n = int(finite_valid.sum().item())
            if n == 0:
                continue
            if not torch.isfinite(loss):
                logger.warning("Skipping non-finite loss at epoch=%d step=%d", epoch, step)
                continue

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, float(args.grad_clip))
            scaler.step(optimizer)
            scaler.update()

            total_loss += float(loss.item()) * n
            total_policy += float(policy_loss.item()) * n
            total_policy_z += float(policy_z_loss.item()) * n
            total_anchor += float(anchor_loss.item()) * n
            total_n += n

            m = _policy_metrics(logits.detach(), target, finite_valid)
            mz = _policy_metrics(logits_z.detach(), target, finite_valid)
            metric_sums["top1"] += m["top1"] * n
            metric_sums["top5"] += m["top5"] * n
            metric_sums["top1_z"] += mz["top1"] * n
            metric_sums["top5_z"] += mz["top5"] * n
            metric_sums["entropy"] += m["entropy"] * n
            metric_sums["entropy_z"] += mz["entropy"] * n
            metric_sums["target_legal"] += m["target_legal"] * n

            if step % max(1, int(args.log_interval)) == 0:
                denom = max(total_n, 1)
                logger.info(
                    "E%02d S%05d loss=%.4f policy=%.4f policy_z=%.4f "
                    "anchor=%.4f top1=%.3f top5=%.3f top1_z=%.3f top5_z=%.3f "
                    "ent=%.2f ent_z=%.2f",
                    epoch,
                    step,
                    total_loss / denom,
                    total_policy / denom,
                    total_policy_z / denom,
                    total_anchor / denom,
                    metric_sums["top1"] / denom,
                    metric_sums["top5"] / denom,
                    metric_sums["top1_z"] / denom,
                    metric_sums["top5_z"] / denom,
                    metric_sums["entropy"] / denom,
                    metric_sums["entropy_z"] / denom,
                )

            if args.max_steps_per_epoch and step >= int(args.max_steps_per_epoch):
                break

        denom = max(total_n, 1)
        metrics = {
            "loss": total_loss / denom,
            "policy_loss": total_policy / denom,
            "policy_z_loss": total_policy_z / denom,
            "anchor_kl": total_anchor / denom,
            "samples": float(total_n),
            "seconds": time.time() - t0,
        }
        for key, value in metric_sums.items():
            metrics[key] = value / denom

        _assert_frozen_params_unchanged(model, frozen_guard)
        history.append(metrics)
        logger.info(
            "E%02d done loss=%.4f policy=%.4f policy_z=%.4f anchor=%.4f "
            "top1=%.3f top5=%.3f top1_z=%.3f top5_z=%.3f samples=%d time=%.0fs",
            epoch,
            metrics["loss"],
            metrics["policy_loss"],
            metrics["policy_z_loss"],
            metrics["anchor_kl"],
            metrics["top1"],
            metrics["top5"],
            metrics["top1_z"],
            metrics["top5_z"],
            total_n,
            metrics["seconds"],
        )

        if metrics["loss"] < best_loss:
            best_loss = metrics["loss"]
            _save_checkpoint(
                output_dir / "v2_phase3_policy_ft_best.pt",
                model,
                optimizer,
                epoch,
                metrics,
                str(checkpoint_path),
                args,
            )

    final_metrics = history[-1] if history else {"loss": math.inf}
    _save_checkpoint(
        output_dir / "v2_phase3_policy_ft_final.pt",
        model,
        optimizer,
        int(args.epochs),
        final_metrics,
        str(checkpoint_path),
        args,
    )
    with (output_dir / "policy_finetune_history.json").open("w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)


if __name__ == "__main__":
    main()
