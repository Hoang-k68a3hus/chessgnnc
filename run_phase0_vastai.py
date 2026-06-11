r"""
Phase 0: Knowledge Distillation — Local Runner
================================================
Two data sources are supported:

1. Lichess chess-position-evaluation **parquet files** (default)
   Columns: ``fen``, ``cp``, ``best_move``, ``depth``.
   Teacher signals: teacher_value = tanh(cp * 0.004), teacher_policy = one-hot.

2. Pre-annotated **.pt cache** produced by the Stockfish pipeline
   (``kd_backup.py`` / ``parallel_annotate_pgn``).
   Provide the path via ``--cache-path``.

Usage:
  # Basic training from parquet directory:
  python run_phase0_vastai.py --parquet-dir data/phase0

  # Training from pre-annotated Stockfish cache:
    python run_phase0_vastai.py --cache-path annotations_output/annotations.pt

  # Mixed training: game-context cache + static parquet puzzles:
    python run_phase0_vastai.py --mixed \
        --cache-path checkpoints/annotations.pt \
        --parquet-dir data/phase0 \
        --puzzle-ratio 0.30

    # Warm-start from a Phase 1 checkpoint:
    python run_phase0_vastai.py --cache-path checkpoints/annotations.pt \
        --phase1-checkpoint checkpoints/v2_phase1_interrupted.pt

  # Custom settings:
  python run_phase0_vastai.py --parquet-dir data/phase0 --epochs 30 --lr 3e-4

  # Resume from checkpoint:
  python run_phase0_vastai.py --parquet-dir data/phase0 --resume checkpoints/distill_epoch_010.pt

  # Test mode (quick validation):
  python run_phase0_vastai.py --parquet-dir data/phase0 --test-mode
"""

from __future__ import annotations

import argparse
import gc
import logging
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader, Subset, WeightedRandomSampler

# ── Project root ────────────────────────────────────────────────────────
_HERE = Path(__file__).parent.resolve()
sys.path.insert(0, str(_HERE))

from chessgnn.knowledge_distillation import (
    DistillationLoss,
    DistillationConfig,
    DistillationTrainer,
    TeacherOnlyParquetDataset,
    CachedDistillationDataset,
    distillation_collate_fn,
    PrefetchDataLoader,
)
from chessgnn.model import ChessGNNModel

# ── Logging ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════════════════════
#  Auto-tune config by GPU VRAM
# ════════════════════════════════════════════════════════════════════════

def _detect_dims_from_checkpoint(ckpt_path: str) -> dict:
    """
    Auto-detect model dimensions from Phase 1/2 checkpoint.
    Returns dict with d_node, d_edge, d_z, etc.
    """
    logger.info(f"Auto-detecting dimensions from {ckpt_path}...")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = ckpt.get("model_state_dict", ckpt)

    def _shape(keys: list[str]) -> tuple[int, ...] | None:
        for key in keys:
            value = state_dict.get(key)
            if value is not None:
                return tuple(value.shape)
        return None

    # Detect from current Phase 1 key names first, then fall back to older ones.
    node_shape = _shape([
        "gnn_encoder.input_proj.node_proj.0.weight",
        "encoder.gnn_layers.0.node_mlp.0.weight",
    ])
    edge_shape = _shape([
        "gnn_encoder.input_proj.edge_proj.0.weight",
        "encoder.gnn_layers.0.edge_mlp.0.weight",
    ])
    z_shape = _shape([
        "game_transformer.layers.0.W_qkv.weight",
        "value_head.net.0.weight",
        "game_transformer.layers.0.self_attn.in_proj_weight",
        "value_head.0.weight",
    ])

    d_node = node_shape[0] if node_shape is not None else 128  # fallback
    d_edge = edge_shape[0] if edge_shape is not None else 64    # fallback

    if z_shape is not None:
        # Linear layers store [out_features, in_features]
        d_z = z_shape[1]
    else:
        d_z = 256  # fallback

    logger.info(f"  Detected: d_node={d_node}, d_edge={d_edge}, d_z={d_z}")
    del ckpt
    return {"d_node": d_node, "d_edge": d_edge, "d_z": d_z}


def _auto_config(gpu_mem_gb: float, dims_override: dict = None) -> dict:
    """Return model + training hyperparams tuned to available VRAM.

    temporal_window=1 because we train on single positions (no move history).
    """
    cpu_count = os.cpu_count() or 4
    n_dl_workers = min(max(cpu_count - 2, 1), 8)

    # Shared model config — temporal_window=1 for single-position training
    base = dict(
        n_gnn_layers=6,
        d_node=192,
        d_edge=96,
        d_z=384,
        n_heads=8,
        temporal_window=8,          # ★ Single position — no move history
        n_temporal_layers=6,        # Minimal temporal processing
        n_temporal_heads=8,        # Match Phase 1 so Phase 0 weights transfer cleanly
        diffusion_steps=20,
        n_diffusion_layers=4,
        n_ebm_layers=3,
        n_ebm_heads=4,
        d_hidden_policy=640,
        dropout=0.1,
        n_dl_workers=n_dl_workers,
    )

    if dims_override:
        base.update(dims_override)
        logger.info(
            f"Using dimensions from checkpoint: d_node={base['d_node']}, "
            f"d_edge={base['d_edge']}, d_z={base['d_z']}"
        )

    if gpu_mem_gb >= 35:        # A100 40/80GB, RTX 6000 Ada
        base.update(profile=f"High-end ({gpu_mem_gb:.0f}GB)", batch_size=128, accum_steps=1)
    elif gpu_mem_gb >= 20:      # RTX 3090/4090, A5000
        base.update(profile=f"High ({gpu_mem_gb:.0f}GB)", batch_size=256, accum_steps=1)
    elif gpu_mem_gb >= 10:      # RTX 3080/4070 Ti/5070 Ti
        base.update(profile=f"Mid ({gpu_mem_gb:.0f}GB)", batch_size=96, accum_steps=1)
    elif gpu_mem_gb >= 6:       # RTX 3060/4060
        base.update(profile=f"Low ({gpu_mem_gb:.0f}GB)", batch_size=48, accum_steps=2)
    else:                       # Very low VRAM
        base.update(
            profile=f"Very low ({gpu_mem_gb:.0f}GB)", batch_size=16, accum_steps=4,
            n_gnn_layers=3, d_node=64, d_edge=32, d_z=128, n_heads=8,
            n_temporal_heads=8,
            d_hidden_policy=256,
        )
    return base


def _load_state_dict_filtered(model: ChessGNNModel, state_dict: dict) -> tuple[list[str], list[str], list[str]]:
    """Load only matching tensors from a checkpoint state dict.

    Returns (missing_keys, unexpected_keys, skipped_shape_mismatch_keys).
    """
    current_state = model.state_dict()
    filtered_state = {}
    skipped_shape = []

    for key, value in state_dict.items():
        if key not in current_state:
            continue
        if current_state[key].shape != value.shape:
            skipped_shape.append(key)
            continue
        filtered_state[key] = value

    missing_keys, unexpected_keys = model.load_state_dict(filtered_state, strict=False)
    return missing_keys, unexpected_keys, skipped_shape


# ════════════════════════════════════════════════════════════════════════
#  Memory utilities
# ════════════════════════════════════════════════════════════════════════

def gpu_stats() -> str:
    if not torch.cuda.is_available():
        return "GPU: N/A"
    alloc = torch.cuda.memory_allocated() / 1e9
    total = torch.cuda.get_device_properties(0).total_memory / 1e9
    return f"GPU: {alloc:.2f}/{total:.1f}GB ({alloc/total*100:.0f}%)"


def ram_stats() -> str:
    try:
        import psutil
        vm = psutil.virtual_memory()
        return f"RAM: {vm.used/1e9:.1f}/{vm.total/1e9:.1f}GB ({vm.percent:.0f}%)"
    except ImportError:
        return "RAM: N/A"


def mem_report(label: str = "") -> None:
    prefix = f"[{label}] " if label else ""
    logger.info(f"  {prefix}{gpu_stats()} | {ram_stats()}")


def cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


# ════════════════════════════════════════════════════════════════════════
#  Main Training
# ════════════════════════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 0: Knowledge Distillation — Parquet or Cache",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ── I/O ──
    parser.add_argument(
        "--parquet-dir", default="data/phase0",
        help="Directory containing Lichess evaluation .parquet files",
    )
    parser.add_argument(
        "--cache-path", default=None,
        help="Path to a pre-annotated .pt cache file (from kd_backup parallel_annotate_pgn)",
    )
    parser.add_argument(
        "--mixed", action="store_true",
        help="Train on both --cache-path and --parquet-dir using weighted sampling",
    )
    parser.add_argument(
        "--puzzle-ratio", type=float, default=0.30,
        help="Target parquet/puzzle fraction per mixed epoch",
    )
    parser.add_argument(
        "--samples-per-epoch", type=int, default=0,
        help="Number of samples drawn per mixed epoch (0 = cache dataset length)",
    )
    parser.add_argument(
        "--cache-max-samples", type=int, default=0,
        help="Limit cache samples for debugging (0 = all)",
    )
    parser.add_argument(
        "--parquet-max-samples", type=int, default=0,
        help="Limit parquet samples for debugging (0 = all)",
    )
    parser.add_argument(
        "--cp-scale", type=float, default=0.004,
        help="Scale used by tanh(cp * scale) for parquet value labels",
    )
    parser.add_argument(
        "--cp-perspective", choices=("side_to_move", "white"), default="side_to_move",
        help="Perspective of parquet cp values before conversion to side-to-move value",
    )
    parser.add_argument(
        "--checkpoint-dir", default="checkpoints",
        help="Directory for saving checkpoints",
    )
    parser.add_argument(
        "--resume", default=None,
        help="Resume from a DistillationTrainer checkpoint (.pt)",
    )
    parser.add_argument(
        "--phase1-checkpoint", default=None,
        nargs="?",
        const="__AUTO__",
        help="Load Phase 1 model weights before Phase 0 training and auto-detect dimensions from the checkpoint. If used without a path, auto-picks the latest Phase 1 checkpoint from --checkpoint-dir.",
    )

    # ── Training ──
    parser.add_argument("--epochs", type=int, default=15,
                        help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=3e-4,
                        help="Learning rate")
    parser.add_argument("--temperature", type=float, default=2.0,
                        help="Policy distillation temperature")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Batch size (default: auto based on GPU VRAM)")
    parser.add_argument("--save-interval", type=int, default=5,
                        help="Save checkpoint every N epochs")
    parser.add_argument("--test-mode", action="store_true",
                        help="Quick test with reduced settings")

    args = parser.parse_args()

    # ════ Test mode ════════════════════════════════════════════════
    if args.test_mode:
        args.epochs = 3
        args.batch_size = args.batch_size or 32
        args.cache_max_samples = args.cache_max_samples or 256
        args.parquet_max_samples = args.parquet_max_samples or 256
        args.samples_per_epoch = args.samples_per_epoch or 256
        logger.info(
            "TEST MODE: epochs=3, batch_size=%d, cache_max=%d, parquet_max=%d, samples/epoch=%d",
            args.batch_size,
            args.cache_max_samples,
            args.parquet_max_samples,
            args.samples_per_epoch,
        )

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # ════ 1. Validate data source ══════════════════════════════════
    use_cache = args.cache_path is not None and Path(args.cache_path).exists()
    use_mixed = bool(args.mixed)
    parquet_dir = Path(args.parquet_dir)
    parquet_files = sorted(parquet_dir.glob("*.parquet")) if parquet_dir.is_dir() else []

    if use_mixed and not use_cache:
        logger.error("--mixed requires an existing --cache-path")
        sys.exit(1)
    if (use_mixed or not use_cache) and not parquet_files:
        logger.error("No .parquet files found in %s", parquet_dir)
        sys.exit(1)

    if use_mixed:
        logger.info(
            "Data source: mixed cache + parquet -> %s + %s (%d parquet files)",
            args.cache_path, parquet_dir, len(parquet_files),
        )
    elif use_cache:
        logger.info("Data source: cache file -> %s", args.cache_path)
    else:
        logger.info(
            "Data source: parquet -> %s (%d files)",
            parquet_dir, len(parquet_files),
        )

    # ════ 2. Device setup ══════════════════════════════════════════
    if not torch.cuda.is_available():
        logger.error("CUDA not available! This script requires GPU.")
        sys.exit(1)

    device = torch.device("cuda")
    prop = torch.cuda.get_device_properties(0)
    gpu_mem_gb = prop.total_memory / 1e9
    gpu_name = prop.name

    # Enable performance optimizations
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    logger.info(f"GPU: {gpu_name} ({gpu_mem_gb:.1f} GB)")
    logger.info(f"CUDA: {torch.version.cuda} | cuDNN: {torch.backends.cudnn.version()}")
    logger.info("TF32 + cuDNN benchmark enabled")

    compute_cap = torch.cuda.get_device_capability(0)
    use_amp = compute_cap[0] >= 7
    logger.info(f"Mixed Precision (AMP): {'enabled' if use_amp else 'disabled'} (SM {compute_cap[0]}.{compute_cap[1]})")

    mem_report("Start")

    # ════ 3. Auto-tune configuration ══════════════════════════════
    phase1_checkpoint = None
    phase1_dims_override = None
    if args.phase1_checkpoint:
        if args.resume is not None:
            logger.warning(
                "Ignoring --phase1-checkpoint because --resume was provided."
            )
        else:
            if args.phase1_checkpoint == "__AUTO__":
                phase1_candidates = sorted(ckpt_dir.glob("v2_phase1*.pt"))
                if not phase1_candidates:
                    logger.error(
                        "--phase1-checkpoint was used without a path, but no Phase 1 checkpoint was found in %s",
                        ckpt_dir,
                    )
                    sys.exit(1)
                phase1_checkpoint = phase1_candidates[-1]
                logger.info("Auto-selected Phase 1 checkpoint: %s", phase1_checkpoint)
            else:
                phase1_checkpoint = Path(args.phase1_checkpoint)
            if not phase1_checkpoint.exists():
                logger.error("Phase 1 checkpoint not found: %s", phase1_checkpoint)
                sys.exit(1)
            phase1_dims_override = _detect_dims_from_checkpoint(str(phase1_checkpoint))
            logger.info(
                "Phase 1 warm start enabled: %s", phase1_checkpoint
            )

    cfg = _auto_config(gpu_mem_gb, phase1_dims_override)
    batch_size = args.batch_size or cfg["batch_size"]

    logger.info("\nProfile: %s", cfg["profile"])
    logger.info("Batch: %d", batch_size)
    logger.info(
        "Model: d_node=%d d_edge=%d d_z=%d layers=%d temporal_window=%d",
        cfg["d_node"], cfg["d_edge"], cfg["d_z"],
        cfg["n_gnn_layers"], cfg["temporal_window"],
    )

    # ════ 4. Model ═════════════════════════════════════════════════
    model = ChessGNNModel(
        d_node=cfg["d_node"],
        d_edge=cfg["d_edge"],
        d_z=cfg["d_z"],
        d_s=cfg["d_z"] // 2,
        d_p=cfg["d_z"] // 4,
        n_heads=cfg["n_heads"],
        n_gnn_layers=cfg["n_gnn_layers"],
        temporal_window=cfg["temporal_window"],
        n_temporal_layers=cfg["n_temporal_layers"],
        n_temporal_heads=cfg["n_temporal_heads"],
        diffusion_steps=cfg["diffusion_steps"],
        n_diffusion_layers=cfg["n_diffusion_layers"],
        n_ebm_layers=cfg["n_ebm_layers"],
        n_ebm_heads=cfg["n_ebm_heads"],
        d_hidden_policy=cfg["d_hidden_policy"],
        dropout=cfg["dropout"],
        include_phase3_modules=False,
    ).to(device)

    counts = model.param_count()
    total_params = counts["total"]
    logger.info(f"Model: {total_params:,} parameters ({total_params * 4 / 1e6:.0f} MB FP32)")

    # ════ 5. Phase 1 warm start / Resume / Load checkpoint ═══════
    if phase1_checkpoint is not None:
        logger.info("Loading Phase 1 checkpoint into model: %s", phase1_checkpoint)
        phase1_ckpt = torch.load(phase1_checkpoint, map_location="cpu", weights_only=False)
        missing_keys, unexpected_keys, skipped_shape = _load_state_dict_filtered(
            model, phase1_ckpt.get("model_state_dict", phase1_ckpt)
        )
        if skipped_shape:
            logger.warning(
                "  Phase 1 init skipped %d mismatched tensors", len(skipped_shape)
            )
        if missing_keys:
            logger.warning(
                "  Phase 1 init missing %d keys (new modules — OK)", len(missing_keys)
            )
        if unexpected_keys:
            logger.warning(
                "  Phase 1 init unexpected %d keys", len(unexpected_keys)
            )
        del phase1_ckpt
        cleanup()

    start_epoch = 0
    best_acc = 0.0
    optimizer_state = None
    scheduler_state = None
    scaler_state = None

    resume_path = args.resume
    if resume_path is None and phase1_checkpoint is None:
        # Auto-detect latest checkpoint in checkpoint-dir
        existing = sorted(ckpt_dir.glob("distill_epoch_*.pt")) + sorted(ckpt_dir.glob("phase0_ep*.pt"))
        if existing:
            resume_path = str(existing[-1])
            logger.info("Auto-resume: %s", resume_path)

    if resume_path and Path(resume_path).exists():
        logger.info("Loading checkpoint: %s", resume_path)
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        missing_keys, unexpected_keys, skipped_shape = _load_state_dict_filtered(
            model, ckpt["model_state_dict"]
        )
        start_epoch = ckpt.get("epoch", 0)
        best_acc = ckpt.get("metrics", {}).get("policy_acc_top1",
                     ckpt.get("metrics", {}).get("acc@1", 0.0))
        optimizer_state = ckpt.get("optimizer_state_dict")
        scheduler_state = ckpt.get("scheduler_state_dict")
        scaler_state = ckpt.get("scaler_state_dict")
        logger.info(
            "Resumed: epoch=%d, best_acc=%.4f", start_epoch, best_acc,
        )
        if skipped_shape:
            logger.warning(
                "  WARN: skipped %d mismatched tensors", len(skipped_shape),
            )
        if missing_keys:
            logger.warning(
                "  missing %d keys (new modules — OK)", len(missing_keys),
            )
        if unexpected_keys:
            logger.warning(
                "  unexpected %d keys", len(unexpected_keys),
            )
        del ckpt
        cleanup()
    elif resume_path:
        logger.warning(
            "Checkpoint not found: %s — training from scratch", resume_path,
        )

    if start_epoch >= args.epochs:
        logger.info(
            "Training already complete (%d/%d). Done.", start_epoch, args.epochs,
        )
        return

    # ════ 6. Dataset & DataLoader ══════════════════════════════════
    logger.info("\n" + "=" * 60)
    logger.info("  Loading Dataset")
    logger.info("=" * 60)

    if use_mixed:
        cache_dataset = CachedDistillationDataset(
            args.cache_path,
            max_samples=args.cache_max_samples,
        )
        parquet_dataset = TeacherOnlyParquetDataset(
            str(parquet_dir),
            temporal_window=1,
            cp_scale=args.cp_scale,
            cp_perspective=args.cp_perspective,
        )
        if args.parquet_max_samples > 0:
            parquet_dataset = Subset(
                parquet_dataset,
                range(min(args.parquet_max_samples, len(parquet_dataset))),
            )

        n_cache = len(cache_dataset)
        n_parquet = len(parquet_dataset)
        dataset = ConcatDataset([cache_dataset, parquet_dataset])
        puzzle_ratio = min(max(float(args.puzzle_ratio), 0.0), 1.0)
        weights = torch.empty(n_cache + n_parquet, dtype=torch.double)
        weights[:n_cache] = (1.0 - puzzle_ratio) / max(n_cache, 1)
        weights[n_cache:] = puzzle_ratio / max(n_parquet, 1)
        samples_per_epoch = args.samples_per_epoch or n_cache
        sampler = WeightedRandomSampler(
            weights,
            num_samples=int(samples_per_epoch),
            replacement=True,
        )
        temporal_window = cache_dataset._T
        logger.info(
            "Mixed dataset: cache=%s parquet=%s puzzle_ratio=%.2f samples/epoch=%s",
            f"{n_cache:,}", f"{n_parquet:,}", puzzle_ratio, f"{samples_per_epoch:,}",
        )
    elif use_cache:
        dataset = CachedDistillationDataset(
            args.cache_path,
            max_samples=args.cache_max_samples,
        )
        sampler = None
        temporal_window = dataset._T  # auto-detected from cache
    else:
        dataset = TeacherOnlyParquetDataset(
            str(parquet_dir),
            cp_scale=args.cp_scale,
            cp_perspective=args.cp_perspective,
            temporal_window=1,  # ★ Single position — no history padding
        )
        if args.parquet_max_samples > 0:
            dataset = Subset(
                dataset,
                range(min(args.parquet_max_samples, len(dataset))),
            )
        sampler = None
        temporal_window = 1
    logger.info("Dataset: %s positions (temporal_window=%d)", f"{len(dataset):,}", temporal_window)

    n_workers = cfg["n_dl_workers"]
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        collate_fn=distillation_collate_fn,
        num_workers=n_workers,
        pin_memory=True,
        persistent_workers=(n_workers > 0),
        prefetch_factor=4 if n_workers > 0 else None,
        drop_last=True,
    )

    n_batches = len(loader)
    logger.info(
        "DataLoader: %d workers, %d batches/epoch, pin_memory=True",
        n_workers, n_batches,
    )
    mem_report("Dataset loaded")

    # ════ 7. Training Setup ════════════════════════════════════════
    # Parquet data has teacher labels only; cache data can also carry hard
    # policy/outcome labels. Per-sample masks decide which losses apply.
    use_hard_targets = use_cache or use_mixed
    if use_mixed:
        mode_label = "Mixed cache + parquet"
    elif use_cache:
        mode_label = "Hard + Soft targets (cache)"
    else:
        mode_label = "Teacher-only (parquet)"
    distill_config = DistillationConfig(
        epochs=args.epochs,
        batch_size=batch_size,
        lr=args.lr,
        weight_decay=1e-5,
        grad_clip=1.0,
        alpha=0.3,
        beta=0.4,
        gamma=0.2,
        delta=0.1,
        temperature=args.temperature,
        use_hard_targets=use_hard_targets,
        device=str(device),
        checkpoint_dir=str(ckpt_dir),
        log_interval=max(1, n_batches // 10),
        save_interval=args.save_interval,
    )

    trainer = DistillationTrainer(model, distill_config)

    # Load optimizer/scheduler/scaler state if resuming
    if optimizer_state is not None:
        trainer.optimizer.load_state_dict(optimizer_state)
        logger.info("  Loaded optimizer state")
    if scheduler_state is not None:
        trainer.scheduler.load_state_dict(scheduler_state)
        logger.info("  Loaded scheduler state")
    if scaler_state is not None:
        trainer.scaler.load_state_dict(scaler_state)
        logger.info("  Loaded scaler state")

    # ════ 8. Training Log ══════════════════════════════════════════
    if use_mixed:
        log_name = "phase0_mixed_log.csv"
    elif use_cache:
        log_name = "phase0_cache_log.csv"
    else:
        log_name = "phase0_parquet_log.csv"
    log_path = ckpt_dir / log_name
    if not log_path.exists() or start_epoch == 0:
        log_path.write_text(
            "epoch,loss_total,loss_soft_policy,loss_soft_value,"
            "acc_top1,acc_top5,lr,time_s\n"
        )

    # ════ 9. Training Loop ═════════════════════════════════════════
    if use_mixed:
        mode_desc = "Mixed cache + parquet"
    elif use_cache:
        mode_desc = "Hard + Soft (cache)"
    else:
        mode_desc = "Teacher-only (parquet)"
    logger.info("\n" + "=" * 60)
    logger.info(f"  Starting Training ({mode_desc}, temporal_window={temporal_window})")
    logger.info("=" * 60)
    logger.info("  Epochs: %d -> %d", start_epoch + 1, args.epochs)
    logger.info("  Checkpoints: %s", ckpt_dir)
    logger.info("  Log: %s", log_path)
    logger.info("  Mode: %s", mode_desc)

    LOG_EVERY = max(1, n_batches // 1000)
    _WINDOW = 50

    for epoch in range(start_epoch + 1, args.epochs + 1):
        model.train()
        metrics_sum: dict[str, float] = {}
        n_steps = 0
        epoch_start = time.time()

        _win_loss: list[float] = []
        _win_acc1: list[float] = []
        _win_acc5: list[float] = []

        logger.info("\n" + "=" * 60)
        logger.info(
            "  Epoch %d/%d (%d batches)", epoch, args.epochs, n_batches,
        )
        logger.info("=" * 60)

        for batch_idx, batch in enumerate(loader):
            if not batch:
                continue

            # Move data to GPU (non-blocking)
            graph_seq = [g.to(device, non_blocking=True) for g in batch["graph_seq"]]
            legal_mask = batch["legal_mask"].to(device, non_blocking=True)
            attention_mask = batch.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(device, non_blocking=True)
            has_teacher = batch.get("has_teacher")
            if has_teacher is not None:
                has_teacher = has_teacher.to(device, non_blocking=True)
            has_policy = batch.get("has_policy")
            if has_policy is not None:
                has_policy = has_policy.to(device, non_blocking=True)
            has_value = batch.get("has_value")
            if has_value is not None:
                has_value = has_value.to(device, non_blocking=True)
            has_hard_policy = batch.get("has_hard_policy")
            if has_hard_policy is not None:
                has_hard_policy = has_hard_policy.to(device, non_blocking=True)
            has_hard_value = batch.get("has_hard_value")
            if has_hard_value is not None:
                has_hard_value = has_hard_value.to(device, non_blocking=True)
            teacher_policy = batch.get("teacher_policy")
            if teacher_policy is not None:
                teacher_policy = teacher_policy.to(device, non_blocking=True)
            teacher_value = batch.get("teacher_value")
            if teacher_value is not None:
                teacher_value = teacher_value.to(device, non_blocking=True)

            # Hard targets (only in cache mode)
            policy_target = batch.get("policy_target")
            if policy_target is not None:
                policy_target = policy_target.to(device, non_blocking=True)
            value_target = batch.get("value_target")
            if value_target is not None:
                value_target = value_target.to(device, non_blocking=True)

            # Forward pass with AMP
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model.forward_phase1(
                    graph_seq,
                    legal_mask,
                    attention_mask=attention_mask,
                )
                B = legal_mask.size(0)
                student_policy = out["policy"].view(B, -1)
                student_value = out["value"].squeeze(-1)

                losses = trainer.criterion(
                    student_policy=student_policy,
                    student_value=student_value,
                    hard_policy_target=policy_target,
                    hard_value_target=value_target,
                    has_teacher=has_teacher,
                    has_policy=has_policy,
                    has_value=has_value,
                    has_hard_policy=has_hard_policy,
                    has_hard_value=has_hard_value,
                    teacher_policy=teacher_policy,
                    teacher_value=teacher_value,
                )
                loss = losses["total"]

            # Guard: skip NaN/Inf
            if not torch.isfinite(loss):
                logger.warning(
                    "Batch %d: non-finite loss (%.4f), skipping...",
                    batch_idx, loss.item(),
                )
                trainer.optimizer.zero_grad(set_to_none=True)
                continue

            # Backward
            trainer.optimizer.zero_grad(set_to_none=True)
            trainer.scaler.scale(loss).backward()
            trainer.scaler.unscale_(trainer.optimizer)
            nn.utils.clip_grad_norm_(
                model.phase1_parameters(), distill_config.grad_clip,
            )
            trainer.scaler.step(trainer.optimizer)
            trainer.scaler.update()

            # Metrics
            with torch.no_grad():
                if (
                    policy_target is not None
                    and has_hard_policy is not None
                    and has_hard_policy.any()
                ):
                    # Hard target accuracy: compare student argmax to game move.
                    pred_move = student_policy.argmax(dim=-1)
                    correct1 = (pred_move == policy_target).float()
                    _, top5_idx = student_policy.topk(5, dim=-1)
                    correct5 = (top5_idx == policy_target.unsqueeze(-1)).any(dim=-1).float()
                    mask = has_hard_policy.float()
                    denom = mask.sum().clamp(min=1.0)
                    acc1 = (correct1 * mask).sum().item() / denom.item()
                    acc5 = (correct5 * mask).sum().item() / denom.item()
                elif (
                    teacher_policy is not None
                    and has_policy is not None
                    and has_policy.any()
                ):
                    # Teacher accuracy: compare student argmax to teacher best move.
                    teacher_move = teacher_policy.argmax(dim=-1)
                    pred_move = student_policy.argmax(dim=-1)
                    correct1 = (pred_move == teacher_move).float()
                    _, top5_idx = student_policy.topk(5, dim=-1)
                    correct5 = (top5_idx == teacher_move.unsqueeze(-1)).any(dim=-1).float()
                    mask = has_policy.float()
                    denom = mask.sum().clamp(min=1.0)
                    acc1 = (correct1 * mask).sum().item() / denom.item()
                    acc5 = (correct5 * mask).sum().item() / denom.item()
                else:
                    acc1 = 0.0
                    acc5 = 0.0

            step_m = {
                k: (v.item() if torch.is_tensor(v) else v)
                for k, v in losses.items()
            }
            step_m["teacher_acc@1"] = acc1
            step_m["teacher_acc@5"] = acc5
            if has_policy is not None:
                step_m["has_policy_ratio"] = has_policy.float().mean().item()
            if has_value is not None:
                step_m["has_value_ratio"] = has_value.float().mean().item()
            if has_hard_policy is not None:
                step_m["has_hard_policy_ratio"] = has_hard_policy.float().mean().item()
            for k, v in step_m.items():
                metrics_sum[k] = metrics_sum.get(k, 0.0) + v
            n_steps += 1

            # Rolling window
            _win_loss.append(step_m["total"])
            _win_loss = _win_loss[-_WINDOW:]
            _win_acc1.append(acc1)
            _win_acc1 = _win_acc1[-_WINDOW:]
            _win_acc5.append(acc5)
            _win_acc5 = _win_acc5[-_WINDOW:]

            # Progress log
            done = batch_idx + 1
            if done % LOG_EVERY == 0 or done == n_batches:
                elapsed = time.time() - epoch_start
                speed = done / max(elapsed, 0.01)
                eta = (n_batches - done) / max(speed, 0.01)
                samples_sec = done * batch_size / max(elapsed, 0.01)
                pct = done * 100 // n_batches

                rl = sum(_win_loss) / len(_win_loss)
                ra1 = sum(_win_acc1) / len(_win_acc1)
                ra5 = sum(_win_acc5) / len(_win_acc5)
                gpu_gb = torch.cuda.memory_allocated() / 1e9

                logger.info(
                    f"  [{done:>5}/{n_batches}  {pct:>3}%  ETA {eta:>5.0f}s  "
                    f"{samples_sec:>6.0f} smp/s]\n"
                    f"    Loss: {rl:.4f}  "
                    f"TeacherAcc: top1={ra1:.4f} top5={ra5:.4f}  "
                    f"GPU: {gpu_gb:.2f}GB"
                )

        trainer.scheduler.step()

        # Epoch summary
        elapsed = time.time() - epoch_start

        if n_steps == 0:
            logger.warning("No batches processed!")
            continue

        avg = {k: v / n_steps for k, v in metrics_sum.items()}
        lr_now = trainer.scheduler.get_last_lr()[0]
        acc = avg.get("teacher_acc@1", 0.0)
        acc_label = "HardAcc" if (use_cache or use_mixed) else "TeacherAcc"
        best_for_log = max(best_acc, acc)

        logger.info(
            f"\n  === Epoch {epoch} Summary === ({elapsed:.0f}s)\n"
            f"  Loss: {avg['total']:.4f}  |  "
            f"{acc_label}: top1={acc:.4f} top5={avg.get('teacher_acc@5', 0):.4f}\n"
            f"  hard_p={avg.get('hard_policy', 0):.4f}  "
            f"hard_v={avg.get('hard_value', 0):.4f}  |  "
            f"soft_p={avg.get('soft_policy_sf', 0):.4f}  "
            f"soft_v={avg.get('soft_value_sf', 0):.4f}  |  "
            f"LR: {lr_now:.2e}  |  Best: {best_for_log:.4f}"
        )
        mem_report(f"E{epoch}")

        # CSV log
        with open(log_path, "a") as f:
            f.write(
                f"{epoch},{avg['total']:.6f},"
                f"{avg.get('soft_policy_sf', 0):.6f},"
                f"{avg.get('soft_value_sf', 0):.6f},"
                f"{acc:.6f},{avg.get('teacher_acc@5', 0):.6f},"
                f"{lr_now:.6e},{elapsed:.1f}\n"
            )

        # Save best (by accuracy)
        if acc > best_acc:
            best_acc = acc
            _save(trainer, ckpt_dir / "phase0_best.pt", epoch, avg)
            logger.info("  ★ New best %s@1: %.4f -> phase0_best.pt", acc_label, best_acc)

        # Periodic checkpoint
        if epoch % args.save_interval == 0:
            _save(trainer, ckpt_dir / f"phase0_ep{epoch:03d}.pt", epoch, avg)
            logger.info("  Checkpoint: phase0_ep%03d.pt", epoch)

        cleanup()

    # Final save
    _save(trainer, ckpt_dir / "phase0_final.pt", args.epochs, avg)

    logger.info("\n" + "=" * 60)
    logger.info("  Training Complete!")
    logger.info("=" * 60)
    logger.info("  Best acc@1: %.4f", best_acc)
    logger.info("  Final model: %s", ckpt_dir / "phase0_final.pt")
    logger.info("  Log: %s", log_path)
    mem_report("Done")

    # Plot curves
    _plot_curves(log_path, ckpt_dir)


def _save(
    trainer: DistillationTrainer,
    path: Path,
    epoch: int,
    metrics: dict,
) -> None:
    """Save a full training checkpoint (model + optimizer + scheduler + scaler)."""
    torch.save({
        "epoch": epoch,
        "phase": 0,
        "model_state_dict": trainer.model.state_dict(),
        "optimizer_state_dict": trainer.optimizer.state_dict(),
        "scheduler_state_dict": trainer.scheduler.state_dict(),
        "scaler_state_dict": trainer.scaler.state_dict(),
        "metrics": metrics,
    }, path)


def _plot_curves(log_path: Path, ckpt_dir: Path) -> None:
    """Generate training curve plots from CSV log."""
    try:
        import csv
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        rows = []
        with open(log_path, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(row)

        if not rows:
            logger.info("No log data for plots.")
            return

        epochs = [int(r["epoch"]) for r in rows]
        loss = [float(r["loss_total"]) for r in rows]
        # Support both old (acc_top1) and new (teacher_acc_top1) column names
        acc1 = [float(r.get("teacher_acc_top1", r.get("acc_top1", 0))) for r in rows]
        acc5 = [float(r.get("teacher_acc_top5", r.get("acc_top5", 0))) for r in rows]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        ax1.plot(epochs, loss, "b-o", markersize=4)
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.set_title("Training Loss")
        ax1.grid(True, alpha=0.3)

        ax2.plot(epochs, acc1, "g-o", label="Teacher Top-1", markersize=4)
        ax2.plot(epochs, acc5, "orange", label="Teacher Top-5", markersize=4, linestyle="--")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Accuracy")
        ax2.set_title("Teacher Policy Accuracy")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plot_path = ckpt_dir / "phase0_curves.png"
        plt.savefig(plot_path, dpi=120)
        plt.close()
        logger.info("  Training curves saved: %s", plot_path)
    except Exception as e:
        logger.warning("Could not generate plots: %s", e)


if __name__ == "__main__":
    main()
