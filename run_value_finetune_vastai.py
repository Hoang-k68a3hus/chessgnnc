#!/usr/bin/env python3
"""Fine-tune ChessGNN value heads from a Phase 2 checkpoint.

This runner intentionally does not resume Phase 0/1/2 training. It loads an
existing compatible checkpoint, freezes the full model, and trains only
``value_head`` and ``value_head_z`` on dense teacher values from parquet
position-evaluation data.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import chess
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from chessgnn.data_pipeline import ChessGraph
from chessgnn.knowledge_distillation import (
    TeacherOnlyParquetDataset,
    cp_to_value,
    distillation_collate_fn,
)
from chessgnn.model import ChessGNNModel


logger = logging.getLogger("value_finetune")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune value heads from Phase 2 using cp teacher labels.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", default="checkpoints/v2_phase2_final.pt")
    parser.add_argument("--parquet-dir", default="data/phase0")
    parser.add_argument("--output-dir", default="checkpoints")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--max-steps-per-epoch", type=int, default=0)
    parser.add_argument(
        "--sign-check-samples",
        type=int,
        default=512,
        help=(
            "Number of parquet samples used to compare original model value "
            "sign against teacher_value before fine-tuning. 0 disables."
        ),
    )
    parser.add_argument("--cp-scale", type=float, default=0.004)
    parser.add_argument(
        "--cp-perspective",
        choices=("side_to_move", "white"),
        default="white",
        help=(
            "Perspective of raw parquet cp values. Lichess evaluation parquet "
            "cp is White-perspective, so the safe default is 'white'."
        ),
    )
    parser.add_argument(
        "--verify-perspective-only",
        action="store_true",
        help="Verify cp perspective conversion and exit before loading the model.",
    )
    parser.add_argument(
        "--verify-sign-only",
        action="store_true",
        help="Verify model/teacher sign alignment and exit before fine-tune.",
    )
    parser.add_argument("--temporal-window", type=int, default=1)
    parser.add_argument("--value-z-weight", type=float, default=1.0)
    parser.add_argument("--use-amp", action="store_true", default=True)
    parser.add_argument("--no-amp", dest="use_amp", action="store_false")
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


def _set_value_only_trainable(model: ChessGNNModel) -> List[torch.nn.Parameter]:
    for param in model.parameters():
        param.requires_grad_(False)

    params: List[torch.nn.Parameter] = []
    for module_name in ("value_head", "value_head_z"):
        module = getattr(model, module_name, None)
        if module is None:
            raise RuntimeError(f"Model has no {module_name}; need a full Phase 2 checkpoint.")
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
    """Return lightweight checksums for all frozen parameters."""
    checksums: Dict[str, float] = {}
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.requires_grad:
                continue
            # Use float64 on CPU to make accidental frozen-weight changes visible
            # without keeping a full copy of every frozen tensor in memory.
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
            "Frozen parameter guard failed; non-value weights changed: "
            f"{preview}"
        )


def _prediction_stats(pred: torch.Tensor, target: torch.Tensor) -> Dict[str, float]:
    with torch.no_grad():
        pred_f = pred.detach().float().flatten()
        target_f = target.detach().float().flatten()
        return {
            "pred_mean": float(pred_f.mean().item()),
            "pred_abs_mean": float(pred_f.abs().mean().item()),
            "pred_min": float(pred_f.min().item()),
            "pred_max": float(pred_f.max().item()),
            "target_abs_mean": float(target_f.abs().mean().item()),
        }


def _pearson_corr(x: torch.Tensor, y: torch.Tensor) -> float:
    x = x.detach().float().flatten()
    y = y.detach().float().flatten()
    if x.numel() < 2:
        return 0.0
    x = x - x.mean()
    y = y - y.mean()
    denom = x.norm() * y.norm()
    if float(denom.item()) <= 1e-12:
        return 0.0
    return float((x * y).sum().div(denom).item())


def _sign_agreement(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.05) -> float:
    pred = pred.detach().float().flatten()
    target = target.detach().float().flatten()
    mask = target.abs() >= threshold
    if not mask.any():
        return 0.0
    return float((pred[mask].sign() == target[mask].sign()).float().mean().item())


@torch.no_grad()
def _check_model_teacher_sign_alignment(
    model: ChessGNNModel,
    loader: DataLoader,
    device: torch.device,
    max_samples: int,
) -> Dict[str, float]:
    """Compare original model value polarity against teacher labels."""
    if max_samples <= 0:
        return {}

    preds: List[torch.Tensor] = []
    targets: List[torch.Tensor] = []
    seen = 0
    model.eval()

    for batch in loader:
        graph_seq = _move_graph_sequence(batch["graph_seq"], device)
        legal_mask = batch["legal_mask"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True).bool()
        target = batch["teacher_value"].to(device, non_blocking=True).float()
        has_value = batch["has_value"].to(device, non_blocking=True).bool()
        if not has_value.any():
            continue

        out = model.forward_phase1(graph_seq, legal_mask=legal_mask, attention_mask=attention_mask)
        pred = out["value"].squeeze(-1)
        idx = has_value.nonzero(as_tuple=True)[0]
        preds.append(pred[idx].detach().cpu())
        targets.append(target[idx].detach().cpu())
        seen += int(idx.numel())
        if seen >= max_samples:
            break

    if not preds:
        raise RuntimeError("Sign check found no teacher value samples.")

    pred_all = torch.cat(preds)[:max_samples]
    target_all = torch.cat(targets)[:max_samples]
    mse = float(F.mse_loss(pred_all, target_all).item())
    mse_flipped = float(F.mse_loss(pred_all, -target_all).item())
    corr = _pearson_corr(pred_all, target_all)
    corr_flipped = _pearson_corr(pred_all, -target_all)
    sign = _sign_agreement(pred_all, target_all)
    sign_flipped = _sign_agreement(pred_all, -target_all)
    stats = _prediction_stats(pred_all, target_all)
    out = {
        "samples": float(pred_all.numel()),
        "mse": mse,
        "mse_flipped": mse_flipped,
        "corr": corr,
        "corr_flipped": corr_flipped,
        "sign_agreement": sign,
        "sign_agreement_flipped": sign_flipped,
    }
    out.update(stats)

    logger.info(
        "Sign check: n=%d mse=%.4f mse_flipped=%.4f corr=%.3f corr_flipped=%.3f "
        "sign=%.3f sign_flipped=%.3f pred_abs=%.3f target_abs=%.3f",
        pred_all.numel(),
        mse,
        mse_flipped,
        corr,
        corr_flipped,
        sign,
        sign_flipped,
        out["pred_abs_mean"],
        out["target_abs_mean"],
    )

    flipped_mse_better = mse_flipped + 0.02 < mse
    flipped_corr_better = corr_flipped > corr + 0.05
    flipped_sign_better = sign_flipped > sign + 0.05
    if flipped_mse_better and (flipped_corr_better or flipped_sign_better):
        raise RuntimeError(
            "Model/teacher sign alignment check failed: -teacher_value matches "
            "the original model better than teacher_value. Check cp_perspective."
        )

    return out


def _verify_cp_perspective(args: argparse.Namespace, max_scan_rows: int = 20_000) -> None:
    """Print a small raw-cp vs teacher-value perspective sanity check."""
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError("Perspective verification requires pyarrow.") from exc

    parquet_dir = Path(args.parquet_dir).expanduser().resolve()
    files = sorted(parquet_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No .parquet files found in {parquet_dir}")

    dataset = TeacherOnlyParquetDataset(
        str(parquet_dir),
        temporal_window=max(1, int(args.temporal_window)),
        cp_scale=float(args.cp_scale),
        cp_perspective=str(args.cp_perspective),
    )

    wanted = {
        ("white", "positive"): None,
        ("black", "positive"): None,
        ("white", "negative"): None,
        ("black", "negative"): None,
    }

    global_idx = 0
    scanned = 0
    for file_path in files:
        table = pq.read_table(str(file_path), columns=["fen", "cp"])
        rows = table.to_pylist()
        for row in rows:
            if scanned >= max_scan_rows:
                break
            scanned += 1
            fen = str(row["fen"])
            cp = float(row["cp"])
            board = chess.Board(fen)
            color = "white" if board.turn == chess.WHITE else "black"
            sign = "positive" if cp > 0 else "negative" if cp < 0 else "zero"
            key = (color, sign)
            if key in wanted and wanted[key] is None:
                item = dataset[global_idx]
                teacher_value = float(item["teacher_value"])
                expected = cp_to_value(
                    cp,
                    turn=board.turn,
                    cp_scale=float(args.cp_scale),
                    cp_perspective=str(args.cp_perspective),
                )
                wanted[key] = {
                    "idx": global_idx,
                    "fen": fen,
                    "cp": cp,
                    "teacher_value": teacher_value,
                    "expected": expected,
                }
            global_idx += 1
            if all(value is not None for value in wanted.values()):
                break
        if scanned >= max_scan_rows or all(value is not None for value in wanted.values()):
            break

    logger.info(
        "Perspective check: cp_perspective=%s cp_scale=%g scanned=%d rows",
        args.cp_perspective,
        args.cp_scale,
        scanned,
    )
    for key, value in wanted.items():
        if value is None:
            logger.warning("Perspective check missing case: turn=%s cp=%s", key[0], key[1])
            continue
        logger.info(
            "  turn=%s cp=%+.1f -> teacher=%+.4f expected=%+.4f | fen=%s",
            key[0],
            value["cp"],
            value["teacher_value"],
            value["expected"],
            value["fen"],
        )

    black_positive = wanted.get(("black", "positive"))
    if black_positive is not None:
        if args.cp_perspective == "white" and black_positive["teacher_value"] > 0:
            raise RuntimeError(
                "Perspective check failed: black-to-move with positive White cp "
                "should produce negative side-to-move teacher_value."
            )
        if args.cp_perspective == "side_to_move" and black_positive["teacher_value"] > 0:
            logger.warning(
                "Black-to-move positive cp stayed positive. This is only correct if "
                "your raw parquet cp is already side-to-move perspective."
            )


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
        "phase": "phase2_value_finetune",
        "metrics": dict(metrics),
        "source_checkpoint": source_checkpoint,
        "config": {
            "lr": args.lr,
            "value_z_weight": args.value_z_weight,
            "cp_scale": args.cp_scale,
            "cp_perspective": args.cp_perspective,
            "sign_check": getattr(args, "sign_check_stats", {}),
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

    _verify_cp_perspective(args)
    if args.verify_perspective_only:
        logger.info("Perspective verification complete; exiting before fine-tune.")
        return

    ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    state = _checkpoint_state_dict(ckpt)
    model = _build_model_from_state(state)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        logger.warning("Loaded with missing=%d unexpected=%d", len(missing), len(unexpected))
    model.to(device)

    trainable = _set_value_only_trainable(model)
    logger.info("Trainable params: %d", sum(p.numel() for p in trainable))
    _log_trainable_parameters(model)
    frozen_guard = _frozen_param_checksums(model)
    logger.info("Frozen guard tracks %d parameter tensors", len(frozen_guard))

    dataset = TeacherOnlyParquetDataset(
        str(parquet_dir),
        temporal_window=max(1, int(args.temporal_window)),
        cp_scale=float(args.cp_scale),
        cp_perspective=str(args.cp_perspective),
    )
    if args.max_samples > 0:
        dataset = Subset(dataset, range(min(args.max_samples, len(dataset))))

    loader = DataLoader(
        dataset,
        batch_size=max(1, int(args.batch_size)),
        shuffle=True,
        num_workers=max(0, int(args.num_workers)),
        pin_memory=device.type == "cuda",
        collate_fn=distillation_collate_fn,
        drop_last=False,
    )

    sign_stats: Dict[str, float] = {}
    if int(args.sign_check_samples) > 0:
        sign_stats = _check_model_teacher_sign_alignment(
            model,
            loader,
            device,
            int(args.sign_check_samples),
        )
    args.sign_check_stats = sign_stats
    if args.verify_sign_only:
        logger.info("Sign verification complete; exiting before fine-tune.")
        return

    optimizer = torch.optim.AdamW(trainable, lr=float(args.lr), weight_decay=float(args.weight_decay))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_loss = math.inf
    history: List[Dict[str, float]] = []

    for epoch in range(1, int(args.epochs) + 1):
        model.eval()
        model.value_head.train()
        model.value_head_z.train()
        total_loss = 0.0
        total_v = 0.0
        total_vz = 0.0
        total_n = 0
        last_stats: Dict[str, float] = {}
        t0 = time.time()

        for step, batch in enumerate(loader, start=1):
            graph_seq = _move_graph_sequence(batch["graph_seq"], device)
            legal_mask = batch["legal_mask"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True).bool()
            target = batch["teacher_value"].to(device, non_blocking=True).float()
            has_value = batch["has_value"].to(device, non_blocking=True).bool()
            if not has_value.any():
                continue

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model.forward_phase1(graph_seq, legal_mask=legal_mask, attention_mask=attention_mask)
                game_emb = out["graph_emb_z"]
                value_pred = model.value_head(game_emb).squeeze(-1)
                mu, _ = model.vae_posterior(game_emb.detach())
                value_z_pred = model.value_head_z(mu).squeeze(-1)

                idx = has_value.nonzero(as_tuple=True)[0]
                value_loss = F.mse_loss(value_pred[idx], target[idx])
                value_z_loss = F.mse_loss(value_z_pred[idx], target[idx])
                loss = value_loss + float(args.value_z_weight) * value_z_loss

            if not torch.isfinite(loss):
                logger.warning("Skipping non-finite loss at epoch=%d step=%d", epoch, step)
                continue

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, float(args.grad_clip))
            scaler.step(optimizer)
            scaler.update()

            n = int(has_value.sum().item())
            total_loss += float(loss.item()) * n
            total_v += float(value_loss.item()) * n
            total_vz += float(value_z_loss.item()) * n
            total_n += n
            last_stats = _prediction_stats(value_pred[idx], target[idx])

            if step % 50 == 0:
                logger.info(
                    "E%02d S%05d loss=%.4f value=%.4f value_z=%.4f "
                    "pred_abs=%.3f target_abs=%.3f",
                    epoch,
                    step,
                    total_loss / max(total_n, 1),
                    total_v / max(total_n, 1),
                    total_vz / max(total_n, 1),
                    last_stats.get("pred_abs_mean", 0.0),
                    last_stats.get("target_abs_mean", 0.0),
                )

            if args.max_steps_per_epoch and step >= int(args.max_steps_per_epoch):
                break

        metrics = {
            "loss": total_loss / max(total_n, 1),
            "value_loss": total_v / max(total_n, 1),
            "value_z_loss": total_vz / max(total_n, 1),
            "samples": float(total_n),
            "seconds": time.time() - t0,
        }
        metrics.update(last_stats)
        _assert_frozen_params_unchanged(model, frozen_guard)
        history.append(metrics)
        logger.info(
            "E%02d done loss=%.4f value=%.4f value_z=%.4f "
            "pred_abs=%.3f target_abs=%.3f samples=%d time=%.0fs",
            epoch,
            metrics["loss"],
            metrics["value_loss"],
            metrics["value_z_loss"],
            metrics.get("pred_abs_mean", 0.0),
            metrics.get("target_abs_mean", 0.0),
            total_n,
            metrics["seconds"],
        )

        if metrics["loss"] < best_loss:
            best_loss = metrics["loss"]
            _save_checkpoint(
                output_dir / "v2_phase2_value_ft_best.pt",
                model,
                optimizer,
                epoch,
                metrics,
                str(checkpoint_path),
                args,
            )

    final_metrics = history[-1] if history else {"loss": math.inf}
    _save_checkpoint(
        output_dir / "v2_phase2_value_ft_final.pt",
        model,
        optimizer,
        int(args.epochs),
        final_metrics,
        str(checkpoint_path),
        args,
    )
    with (output_dir / "value_finetune_history.json").open("w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)


if __name__ == "__main__":
    main()
