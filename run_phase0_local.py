r"""
Phase 0: Knowledge Distillation — Local Runner
===============================================
Phiên bản chạy local thay thế cho Colab notebook.
Tận dụng nhiều CPU cores (64 workers) + GPU để annotation và training
nhanh hơn nhiều so với Colab (chỉ 2-4 vCPU).

Usage:
  # Chạy đầy đủ (annotation + training):
  python run_phase0_local.py --data-dir D:\data\ChessData

  # Dùng annotation cache đã có (bỏ qua annotation):
  python run_phase0_local.py --data-dir D:\data\ChessData --cache checkpoints\distill_annotations.pt

  # Resume training từ checkpoint:
  python run_phase0_local.py --data-dir D:\data\ChessData --cache checkpoints\distill_annotations.pt --resume checkpoints\phase0_best.pt

  # Tùy chỉnh annotation workers / depth:
  python run_phase0_local.py --data-dir D:\data\ChessData --n-workers 64 --depth 10 --max-positions 100000

  # Chỉ annotation, không train:
  python run_phase0_local.py --data-dir D:\data\ChessData --annotate-only

  # Chỉ training từ cache, không re-annotate:
  python run_phase0_local.py --cache checkpoints\distill_annotations.pt
"""

from __future__ import annotations

import argparse
import gc
import glob
import logging
import os
import platform
import shutil
import sys
import time
import zipfile
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

# ── Project root ────────────────────────────────────────────────────────
_HERE = Path(__file__).parent.resolve()
sys.path.insert(0, str(_HERE))

from chessgnn.knowledge_distillation import (
    DistillationConfig,
    DistillationLoss,
    CachedDistillationDataset,
    distillation_collate_fn,
)
try:
    from chessgnn.knowledge_distillation import parallel_annotate_pgn
except ImportError:
    from chessgnn.kd_backup import parallel_annotate_pgn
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
#  Stockfish auto-detect
# ════════════════════════════════════════════════════════════════════════

_STOCKFISH_DIRS = [
    _HERE / "engines" / "stockfish",
    _HERE / "engines",
    Path(r"C:\stockfish"),
    Path(r"C:\Program Files\Stockfish"),
    Path("/usr/games"),
    Path("/usr/bin"),
    Path("/usr/local/bin"),
]

def _find_stockfish() -> str | None:
    """Auto-detect Stockfish binary — checks local engines/, PATH, and common locations."""
    candidates: list[Path] = []
    for d in _STOCKFISH_DIRS:
        if d.is_dir():
            candidates.extend(d.rglob("stockfish*.exe" if platform.system() == "Windows" else "stockfish*"))
    # Prefer avx2 variants
    candidates.sort(key=lambda p: ("avx2" not in p.name.lower(), p.name))
    for p in candidates:
        if p.is_file() and not p.suffix == ".zip":
            return str(p)
    found = shutil.which("stockfish")
    if found:
        return found
    return None


def _verify_stockfish(path: str) -> bool:
    import subprocess
    try:
        r = subprocess.run(
            [path], input="quit\n", capture_output=True,
            text=True, timeout=5,
        )
        return r.returncode == 0
    except Exception:
        return False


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
        return "RAM: N/A (pip install psutil)"

def mem_report(label: str = "") -> None:
    prefix = f"[{label}] " if label else ""
    logger.info(f"  {prefix}{gpu_stats()} | {ram_stats()}")

def cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


# ════════════════════════════════════════════════════════════════════════
#  Auto-tune model config by GPU VRAM
# ════════════════════════════════════════════════════════════════════════

def _auto_config(gpu_mem_gb: float) -> dict:
    """Return model + training hyperparams tuned to available VRAM."""
    if gpu_mem_gb >= 35:        # RTX 4090, A100 40GB
        return dict(profile="High-end (35GB+)", batch_size=128, accum_steps=1,
                    n_gnn_layers=6, d_node=128, d_edge=64, d_z=256, n_heads=8)
    elif gpu_mem_gb >= 20:      # RTX 3090/4080, A6000
        return dict(profile="High (20-35GB)", batch_size=64, accum_steps=1,
                    n_gnn_layers=6, d_node=128, d_edge=64, d_z=256, n_heads=8)
    elif gpu_mem_gb >= 10:      # RTX 3080/4070, 2080Ti
        return dict(profile="Mid (10-20GB)", batch_size=96, accum_steps=1,
                    n_gnn_layers=5, d_node=128, d_edge=64, d_z=256, n_heads=8)
    elif gpu_mem_gb >= 6:       # RTX 3060/4060
        return dict(profile="Low (6-10GB)", batch_size=96, accum_steps=1,
                    n_gnn_layers=4, d_node=128, d_edge=64, d_z=256, n_heads=8)
    elif gpu_mem_gb >= 3:       # GTX 1060/1070
        return dict(profile="Very low (3-6GB)", batch_size=16, accum_steps=4,
                    n_gnn_layers=3, d_node=64, d_edge=32, d_z=128, n_heads=4)
    else:                       # CPU only
        return dict(profile="CPU", batch_size=8, accum_steps=8,
                    n_gnn_layers=2, d_node=64, d_edge=32, d_z=128, n_heads=4)


# ════════════════════════════════════════════════════════════════════════
#  Main
# ════════════════════════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 0: Knowledge Distillation — Local Runner",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ── Data ──
    io_g = parser.add_argument_group("Data I/O")
    io_g.add_argument("--data-dir", default=r"D:\data\ChessData",
                      help="Folder chứa PGN files")
    io_g.add_argument("--cache", default="checkpoints/distill_annotations.pt",
                      help="Path tới annotation cache (.pt). "
                           "Nếu file đã tồn tại sẽ skip annotation.")
    io_g.add_argument("--checkpoint-dir", default="checkpoints",
                      help="Folder lưu model checkpoints")
    io_g.add_argument("--resume", default=None,
                      help="Resume training từ checkpoint .pt cụ thể")

    # ── Annotation ──
    ann_g = parser.add_argument_group("Stockfish Annotation")
    ann_g.add_argument("--stockfish", default=None,
                       help="Path tới Stockfish binary (tự detect nếu không chỉ định)")
    ann_g.add_argument("--n-workers", type=int, default=None,
                       help="Số parallel Stockfish workers (mặc định = CPU count, tối đa 64)")
    ann_g.add_argument("--depth", type=int, default=10,
                       help="Stockfish search depth (10=nhanh, 16=mạnh)")
    ann_g.add_argument("--top-k", type=int, default=5,
                       help="Số top moves lấy từ Stockfish mỗi position")
    ann_g.add_argument("--max-positions", type=int, default=100_000,
                       help="Số positions tối đa để annotate")
    ann_g.add_argument("--min-elo", type=int, default=2000,
                       help="Bỏ qua ván có ELO < giá trị này")
    ann_g.add_argument("--annotate-only", action="store_true",
                       help="Chỉ annotation, không train")
    ann_g.add_argument("--test-mode", action="store_true",
                       help="Nhanh chóng test với 10 positions, 1 epoch")

    # ── Training ──
    train_g = parser.add_argument_group("Training")
    train_g.add_argument("--epochs", type=int, default=15,
                         help="Số epochs training")
    train_g.add_argument("--lr", type=float, default=3e-4,
                         help="Learning rate")
    train_g.add_argument("--temperature", type=float, default=2.0,
                         help="Policy distillation temperature")
    train_g.add_argument("--batch-size", type=int, default=None,
                         help="Batch size (tự động chọn theo VRAM nếu không chỉ định)")
    train_g.add_argument("--accum-steps", type=int, default=None,
                         help="Gradient accumulation steps")
    train_g.add_argument("--save-interval", type=int, default=5,
                         help="Lưu checkpoint mỗi N epochs")
    train_g.add_argument("--temporal-window", type=int, default=8,
                         help="Số moves lịch sử trong 1 sample")
    train_g.add_argument("--train-only", action="store_true",
                         help="Chỉ train (yêu cầu --cache đã tồn tại)")

    # ── Model ──
    model_g = parser.add_argument_group("Model (override auto-tune)")
    model_g.add_argument("--d-node", type=int, default=None)
    model_g.add_argument("--d-edge", type=int, default=None)
    model_g.add_argument("--d-z", type=int, default=None)
    model_g.add_argument("--n-gnn-layers", type=int, default=None)
    model_g.add_argument("--n-heads", type=int, default=None)

    args = parser.parse_args()

    # ════ Test mode override ════════════────────────────────────────
    if args.test_mode:
        args.max_positions = 1000
        args.epochs = 15
        args.batch_size = 32  # Reduce batch size for small test dataset
        args.cache = "checkpoints/distill_annotations_test.pt"  # Use separate cache
        # Force re-annotation by deleting old test cache
        test_cache_path = Path(args.cache)
        if test_cache_path.exists():
            test_cache_path.unlink()
        logger.info("TEST MODE: max_positions=1000, epochs=15, batch_size=32, cache=distill_annotations_test.pt")

    # ════ 1. Device Setup ════════════════════════════════════════════
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_mem_gb = 0.0
    if device.type == "cuda":
        prop = torch.cuda.get_device_properties(0)
        gpu_mem_gb = prop.total_memory / 1e9
        gpu_name = prop.name
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        logger.info(f"GPU: {gpu_name} ({gpu_mem_gb:.1f} GB)")
        logger.info("TF32 + cuDNN benchmark enabled")
    else:
        logger.warning("No GPU detected — training will be slow!")

    use_amp = device.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 7
    logger.info(f"Mixed Precision (AMP): {'enabled' if use_amp else 'disabled'}")
    mem_report("Start")

    # ════ 2. Auto-tune config ════════════════════════════════════════
    auto = _auto_config(gpu_mem_gb)
    logger.info(f"Auto-tune profile: {auto['profile']}")

    batch_size   = args.batch_size   or auto["batch_size"]
    accum_steps  = args.accum_steps  or auto["accum_steps"]
    d_node       = args.d_node       or auto["d_node"]
    d_edge       = args.d_edge       or auto["d_edge"]
    d_z          = args.d_z          or auto["d_z"]
    n_gnn_layers = args.n_gnn_layers or auto["n_gnn_layers"]
    n_heads      = args.n_heads      or auto["n_heads"]

    logger.info(
        f"Config: batch={batch_size} (accum={accum_steps}, effective={batch_size*accum_steps}) "
        f"| d_node={d_node} d_z={d_z} layers={n_gnn_layers}"
    )

    # ════ 3. Stockfish ═══════════════════════════════════════════════
    sf_path = args.stockfish or _find_stockfish()
    if sf_path and _verify_stockfish(sf_path):
        logger.info(f"Stockfish: {sf_path}")
    else:
        sf_path = None
        if not args.train_only:
            logger.error("Stockfish not found! Quay lại train-only mode từ cache.")
            if not os.path.isfile(args.cache):
                logger.error(f"Cache không tồn tại: {args.cache}")
                sys.exit(1)

    # ════ 4. PGN Files ═══════════════════════════════════════════════
    pgn_files: list[str] = []
    if args.data_dir and not args.train_only:
        pgn_files = sorted(glob.glob(os.path.join(args.data_dir, "*.pgn")))
        if not pgn_files:
            logger.error(f"Không tìm thấy PGN file nào trong: {args.data_dir}")
            if not os.path.isfile(args.cache):
                sys.exit(1)
        else:
            total_mb = sum(os.path.getsize(f) / 1e6 for f in pgn_files)
            logger.info(f"Found {len(pgn_files)} PGN files ({total_mb:.0f} MB total)")

    # ════ 5. Worker count ════════════════════════════════════════════
    cpu_count = os.cpu_count() or 4
    if args.n_workers is not None:
        n_workers = args.n_workers
    else:
        # Annotation là hoàn toàn CPU-bound → dùng tất cả cores
        n_workers = min(cpu_count, 64)
    sf_hash_per_worker = max(64, min(256, 4096 // max(n_workers, 1)))
    logger.info(
        f"Annotation workers: {n_workers} / {cpu_count} vCPUs "
        f"| Hash/worker: {sf_hash_per_worker} MB "
        f"(total: {sf_hash_per_worker * n_workers} MB)"
    )

    # ════ 6. Directories ═════════════════════════════════════════════
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.cache

    # ════ 6.5. Auto-detect model dims from cross-phase checkpoint ════════
    # If --resume points to a Phase 1/2 checkpoint, infer d_node/d_z/n_gnn_layers
    # from the saved weights to avoid dimension mismatch.
    _resume_for_dims = args.resume
    if _resume_for_dims is None:
        _existing = sorted(ckpt_dir.glob("phase0_ep*.pt"))
        if _existing:
            _resume_for_dims = str(_existing[-1])
    if _resume_for_dims and os.path.isfile(_resume_for_dims):
        _sd = torch.load(_resume_for_dims, map_location="cpu", weights_only=False)
        _state = _sd.get("model_state_dict", {})
        _ckpt_phase = _sd.get("phase", 0)
        if _ckpt_phase != 0 and _state:
            # gnn_encoder.node_embed.weight: [d_node, D_RAW_NODE]
            _ne = _state.get("gnn_encoder.node_embed.weight")
            # pos_to_z.weight: [d_z, d_node]
            _pz = _state.get("pos_to_z.weight")
            if _ne is not None and not args.d_node:
                d_node = _ne.shape[0]
                logger.info(f"  Auto-detected d_node={d_node} from checkpoint")
            if _pz is not None and not args.d_z:
                d_z = _pz.shape[0]
                logger.info(f"  Auto-detected d_z={d_z} from checkpoint")
            # Count GNN layers by highest index in keys
            _gnn_indices = [
                int(k.split(".")[2]) for k in _state
                if k.startswith("gnn_encoder.layers.") and k.split(".")[2].isdigit()
            ]
            if _gnn_indices and not args.n_gnn_layers:
                n_gnn_layers = max(_gnn_indices) + 1
                logger.info(f"  Auto-detected n_gnn_layers={n_gnn_layers} from checkpoint")
        del _sd, _state

    # ════ 7. Model ═══════════════════════════════════════════════════
    diffusion_steps = 20
    dropout = 0.1
    n_temporal_heads = n_heads

    model = ChessGNNModel(
        d_node=d_node,
        d_edge=d_edge,
        d_z=d_z,
        d_s=d_z // 2,
        d_p=d_z // 4,
        n_heads=n_heads,
        n_gnn_layers=n_gnn_layers,
        temporal_window=args.temporal_window,
        n_temporal_layers=2,
        n_temporal_heads=n_temporal_heads,
        diffusion_steps=diffusion_steps,
        n_diffusion_layers=min(4, n_gnn_layers),
        n_ebm_layers=3,
        n_ebm_heads=min(4, n_heads),
        d_hidden_policy=256 if d_z <= 128 else 512,
        dropout=dropout,
        include_phase3_modules=False,
    ).to(device)

    counts = model.param_count()
    total_params = counts["total"]
    logger.info(f"Model: {total_params:,} parameters ({total_params*4/1e6:.0f} MB FP32)")

    # ════ 8. Resume checkpoint ═══════════════════════════════════════
    start_epoch = 0
    best_acc = 0.0
    optimizer_state = None
    scheduler_state = None
    scaler_state = None

    resume_path = args.resume
    if resume_path is None:
        # Auto-detect latest phase0 checkpoint
        existing = sorted(ckpt_dir.glob("phase0_ep*.pt"))
        if existing:
            resume_path = str(existing[-1])
            logger.info(f"Auto-resume: {resume_path}")

    if resume_path and os.path.isfile(resume_path):
        logger.info(f"Loading checkpoint: {resume_path}")
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        ckpt_phase = ckpt.get("phase", 0)
        if ckpt_phase == 0:
            # Resume Phase 0 — restore full training state
            start_epoch     = ckpt.get("epoch", 0)
            best_acc        = ckpt.get("metrics", {}).get("acc@1", 0.0)
            optimizer_state = ckpt.get("optimizer_state_dict")
            scheduler_state = ckpt.get("scheduler_state_dict")
            scaler_state    = ckpt.get("scaler_state_dict")
            logger.info(f"Resumed Phase 0 epoch={start_epoch}, best_acc={best_acc:.4f}")
        else:
            # Cross-phase init (e.g. Phase 1/2 -> Phase 0 fine-tune)
            # Reset training state, keep only model weights
            start_epoch     = 0
            best_acc        = 0.0
            optimizer_state = None
            scheduler_state = None
            scaler_state    = None
            logger.info(
                f"Cross-phase init from phase={ckpt_phase} "
                f"(epoch {ckpt.get('epoch','?')}): starting Phase 0 from epoch 0"
            )
        del ckpt
        cleanup()

    if start_epoch >= args.epochs:
        logger.info(f"Phase 0 already complete ({start_epoch}/{args.epochs} epochs). Done.")
        return

    # ════ 9. PHASE 0-A: Annotation ═══════════════════════════════════
    logger.info("")
    logger.info("=" * 60)
    logger.info("  PHASE 0-A: Stockfish Annotation")
    logger.info("=" * 60)

    if args.train_only:
        if not os.path.isfile(cache_path):
            logger.error(f"--train-only yêu cầu cache đã tồn tại: {cache_path}")
            sys.exit(1)
        logger.info(f"--train-only: skip annotation, dùng cache: {cache_path}")

    elif os.path.isfile(cache_path):
        cache_mb = os.path.getsize(cache_path) / 1e6
        logger.info(f"Cache đã tồn tại → skip annotation: {cache_path} ({cache_mb:.0f} MB)")
        logger.info("  (Xóa file này để re-annotate)")

    else:
        if sf_path is None:
            logger.error("Stockfish không khả dụng, không thể annotate!")
            sys.exit(1)
        if not pgn_files:
            logger.error("Không có PGN files để annotate!")
            sys.exit(1)

        logger.info(f"  PGN files   : {len(pgn_files)}")
        logger.info(f"  Workers     : {n_workers}")
        logger.info(f"  Depth       : {args.depth}")
        logger.info(f"  MaxPositions: {args.max_positions:,}")
        logger.info(f"  MinElo      : {args.min_elo}")
        logger.info(f"  Output      : {cache_path}")
        logger.info("")

        t_ann = time.time()
        n_annotated = parallel_annotate_pgn(
            pgn_paths=pgn_files,
            output_path=cache_path,
            stockfish_path=sf_path,
            depth=args.depth,
            top_k=args.top_k,
            n_workers=n_workers,
            max_positions=args.max_positions,
            min_elo=args.min_elo,
            temporal_window=args.temporal_window,
            sf_threads_per_worker=1,
            sf_hash_per_worker=sf_hash_per_worker,
        )
        elapsed_ann = time.time() - t_ann
        logger.info(f"Annotation done: {n_annotated:,} positions in {elapsed_ann:.0f}s "
                    f"({n_annotated/max(elapsed_ann,1):.0f} pos/s)")
        mem_report("After annotation")

    if args.annotate_only:
        logger.info("--annotate-only: done.")
        return

    # ════ 10. PHASE 0-B: GPU Training ════════════════════════════════
    logger.info("")
    logger.info("=" * 60)
    logger.info("  PHASE 0-B: GPU Distillation Training")
    logger.info("=" * 60)

    # Dataset
    dataset = CachedDistillationDataset(cache_path)
    # Tensors are already in shared memory (set inside CachedDistillationDataset.__init__).
    # Workers on Windows use 'spawn', so the dataset is pickled into each worker;
    # with share_memory_() only the lightweight Python wrapper objects are duplicated
    # (~150 MB/worker), while the actual tensor bytes are accessed zero-copy.
    n_dl_workers = min(4, cpu_count)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=distillation_collate_fn,
        num_workers=n_dl_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(n_dl_workers > 0),
        prefetch_factor=4 if n_dl_workers > 0 else None,
        drop_last=True,
    )
    n_batches = len(loader)
    logger.info(
        f"Dataset: {len(dataset):,} positions → {n_batches} batches/epoch "
        f"(bs={batch_size}, accum={accum_steps}, "
        f"effective_bs={batch_size*accum_steps})"
    )
    logger.info(f"DataLoader: {n_dl_workers} workers, pin_memory={device.type == 'cuda'}, prefetch_factor=4")
    mem_report("Before training")

    # Loss / Optimizer / Scheduler
    criterion = DistillationLoss(
        alpha=0.3,
        beta=0.4,
        gamma=0.2,
        delta=0.1,
        temperature=args.temperature,
    )
    optimizer = torch.optim.AdamW(
        model.phase1_parameters(), lr=args.lr, weight_decay=1e-5,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=max(args.epochs // 3, 1), T_mult=2, eta_min=args.lr * 0.01,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if optimizer_state:
        optimizer.load_state_dict(optimizer_state)
    if scheduler_state:
        scheduler.load_state_dict(scheduler_state)
    if scaler_state:
        scaler.load_state_dict(scaler_state)

    # Log file
    log_path = ckpt_dir / "phase0_log.csv"
    if not log_path.exists() or start_epoch == 0:
        log_path.write_text(
            "epoch,loss_total,loss_hard_policy,loss_soft_policy,"
            "loss_soft_value,acc_top1,acc_top5,lr,time_s\n"
        )

    logger.info("")
    logger.info(f"  Epochs     : {start_epoch+1} → {args.epochs}")
    logger.info(f"  Checkpoint : {ckpt_dir}")
    logger.info(f"  Log        : {log_path}")
    logger.info("")

    # ── Epoch loop ────────────────────────────────────────────────
    LOG_EVERY = max(1, n_batches // 10)   # ~10 progress lines mỗi epoch
    _WINDOW = 50                           # rolling avg window (batches)

    for epoch in range(start_epoch + 1, args.epochs + 1):
        model.train()
        metrics_sum: dict[str, float] = {}
        n_steps = 0
        epoch_start = time.time()

        # rolling window buffers
        _win_loss:  list[float] = []
        _win_acc1:  list[float] = []
        _win_acc5:  list[float] = []
        _win_teach: list[float] = []

        logger.info(
            f"\n{'='*60}\n"
            f"  Epoch {epoch}/{args.epochs}  "
            f"({n_batches} batches, effective_bs={batch_size*accum_steps})\n"
            f"{'='*60}"
        )

        for batch_idx, batch in enumerate(loader):
            if not batch:
                continue

            nb = (device.type == "cuda")
            graph_seq    = [g.to(device) for g in batch["graph_seq"]]  # ChessGraph doesn't support non_blocking
            legal_mask   = batch["legal_mask"].to(device, non_blocking=nb)
            attention_mask = batch.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(device, non_blocking=nb)
            policy_tgt = batch.get("policy_target")
            if policy_tgt is not None:
                policy_tgt = policy_tgt.to(device, non_blocking=nb)
            value_tgt = batch.get("value_target")
            if value_tgt is not None:
                value_tgt = value_tgt.to(device, non_blocking=nb)
            has_teacher = batch.get("has_teacher")
            if has_teacher is not None:
                has_teacher = has_teacher.to(device, non_blocking=nb)
            has_policy = batch.get("has_policy")
            if has_policy is not None:
                has_policy = has_policy.to(device, non_blocking=nb)
            has_value = batch.get("has_value")
            if has_value is not None:
                has_value = has_value.to(device, non_blocking=nb)
            has_hard_policy = batch.get("has_hard_policy")
            if has_hard_policy is not None:
                has_hard_policy = has_hard_policy.to(device, non_blocking=nb)
            has_hard_value = batch.get("has_hard_value")
            if has_hard_value is not None:
                has_hard_value = has_hard_value.to(device, non_blocking=nb)

            # ── AMP Forward ──
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model.forward_phase1(
                    graph_seq,
                    legal_mask,
                    attention_mask=attention_mask,
                )
                B = legal_mask.size(0)
                student_policy = out["policy"].view(B, -1)
                student_value  = out["value"].squeeze(-1)

                tp = batch.get("teacher_policy")
                tv = batch.get("teacher_value")
                if tp is not None:
                    tp = tp.to(device, non_blocking=nb)
                if tv is not None:
                    tv = tv.to(device, non_blocking=nb)

                losses = criterion(
                    student_policy=student_policy,
                    student_value=student_value,
                    hard_policy_target=policy_tgt,
                    hard_value_target=value_tgt,
                    has_teacher=has_teacher,
                    has_policy=has_policy,
                    has_value=has_value,
                    has_hard_policy=has_hard_policy,
                    has_hard_value=has_hard_value,
                    teacher_policy=tp,
                    teacher_value=tv,
                )
                loss = losses["total"] / accum_steps

            # ── AMP Backward + Gradient Accumulation ──
            scaler.scale(loss).backward()

            if (batch_idx + 1) % accum_steps == 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.phase1_parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            # ── Metrics ──
            with torch.no_grad():
                if (
                    policy_tgt is not None
                    and has_hard_policy is not None
                    and has_hard_policy.any()
                ):
                    top1_pred = student_policy.argmax(dim=-1)
                    correct1 = (top1_pred == policy_tgt).float()
                    _, top5_idx = student_policy.topk(5, dim=-1)
                    correct5 = (top5_idx == policy_tgt.unsqueeze(-1)).any(dim=-1).float()
                    mask = has_hard_policy.float()
                    denom = mask.sum().clamp(min=1.0)
                    acc1 = (correct1 * mask).sum().item() / denom.item()
                    acc5 = (correct5 * mask).sum().item() / denom.item()
                else:
                    acc1 = 0.0
                    acc5 = 0.0

            step_m = {k: (v.item() if torch.is_tensor(v) else v) for k, v in losses.items()}
            step_m["acc@1"] = acc1
            step_m["acc@5"] = acc5
            for k, v in step_m.items():
                metrics_sum[k] = metrics_sum.get(k, 0.0) + v
            n_steps += 1

            # rolling window update
            teach_pct = has_teacher.float().mean().item() if has_teacher is not None else 0.0
            _win_loss.append(step_m["total"]);  _win_loss  = _win_loss[-_WINDOW:]
            _win_acc1.append(acc1);             _win_acc1  = _win_acc1[-_WINDOW:]
            _win_acc5.append(acc5);             _win_acc5  = _win_acc5[-_WINDOW:]
            _win_teach.append(teach_pct);       _win_teach = _win_teach[-_WINDOW:]

            # ── Progress log ──
            done = batch_idx + 1
            if done % LOG_EVERY == 0 or done == n_batches:
                elapsed_so_far = time.time() - epoch_start
                speed = done / max(elapsed_so_far, 0.01)          # batches/s
                eta   = (n_batches - done) / max(speed, 0.01)     # seconds
                samples_sec = done * batch_size / max(elapsed_so_far, 0.01)
                pct   = done * 100 // n_batches

                rl  = sum(_win_loss)  / len(_win_loss)
                ra1 = sum(_win_acc1)  / len(_win_acc1)
                ra5 = sum(_win_acc5)  / len(_win_acc5)
                rtp = sum(_win_teach) / len(_win_teach)

                hard_l  = step_m.get("hard_policy", 0.0)
                soft_pl = step_m.get("soft_policy_sf", 0.0)
                soft_vl = step_m.get("soft_value_sf", 0.0)

                gpu_gb  = torch.cuda.memory_allocated() / 1e9 if device.type == "cuda" else 0.0
                gpu_tot = gpu_mem_gb

                logger.info(
                    f"  [{done:>5}/{n_batches}  {pct:>3}%  ETA {eta:>5.0f}s  "
                    f"{samples_sec:>6.0f} smp/s]\n"
                    f"    Loss : total={rl:.4f}  hard={hard_l:.4f}  "
                    f"soft_pol={soft_pl:.4f}  soft_val={soft_vl:.4f}\n"
                    f"    Acc  : top1={ra1:.4f}  top5={ra5:.4f}  "
                    f"teacher={rtp:.0%}\n"
                    f"    HW   : GPU {gpu_gb:.2f}/{gpu_tot:.1f}GB  "
                    f"elapsed {elapsed_so_far:.0f}s"
                )

        scheduler.step()

        # ── Epoch summary ──
        elapsed = time.time() - epoch_start
        avg = {k: v / max(n_steps, 1) for k, v in metrics_sum.items()}
        lr_now = scheduler.get_last_lr()[0]
        acc = avg.get("acc@1", 0.0)
        display_best_acc = max(best_acc, acc)
        steps_per_sec = n_steps / max(elapsed, 1)

        # Handle case where no batches were processed
        if n_steps == 0:
            logger.warning(f"⚠️  No batches processed (dataset smaller than batch size)")
            continue

        logger.info(
            f"\n  === Epoch {epoch}/{args.epochs} === "
            f"({elapsed:.0f}s, {steps_per_sec:.1f} batch/s)\n"
            f"  Loss  : total={avg['total']:.4f}  "
            f"hard_policy={avg.get('hard_policy', 0):.4f}  "
            f"soft_policy={avg.get('soft_policy_sf', 0):.4f}  "
            f"soft_value={avg.get('soft_value_sf', 0):.4f}\n"
            f"  Acc   : top1={acc:.4f}  top5={avg.get('acc@5', 0):.4f}\n"
            f"  LR    : {lr_now:.2e}  | Best acc@1 (incl. this epoch): {display_best_acc:.4f}"
        )
        mem_report(f"E{epoch}")

        # ── CSV log ──
        with open(log_path, "a") as f:
            f.write(
                f"{epoch},"
                f"{avg['total']:.6f},"
                f"{avg.get('hard_policy', 0):.6f},"
                f"{avg.get('soft_policy_sf', 0):.6f},"
                f"{avg.get('soft_value_sf', 0):.6f},"
                f"{acc:.6f},"
                f"{avg.get('acc@5', 0):.6f},"
                f"{lr_now:.6e},"
                f"{elapsed:.1f}\n"
            )

        # ── Save best ──
        if acc > best_acc:
            best_acc = acc
            _save(model, optimizer, scheduler, scaler,
                  ckpt_dir / "phase0_best.pt", epoch, avg)
            logger.info(f"  ★ New best acc@1: {best_acc:.4f} → saved phase0_best.pt")

        # ── Periodic checkpoint ──
        if epoch % args.save_interval == 0:
            _save(model, optimizer, scheduler, scaler,
                  ckpt_dir / f"phase0_ep{epoch:03d}.pt", epoch, avg)
            logger.info(f"  Checkpoint saved: phase0_ep{epoch:03d}.pt")

        cleanup()

    # ── Final save ──
    _save(model, optimizer, scheduler, scaler,
          ckpt_dir / "phase0_final.pt", args.epochs, avg)
    logger.info(f"\n✅ Phase 0 complete!")
    logger.info(f"   Best acc@1 : {best_acc:.4f}")
    logger.info(f"   Final model: {ckpt_dir / 'phase0_final.pt'}")
    logger.info(f"   Training log: {log_path}")
    mem_report("Done")

    # ── Plot training curves ──
    _plot_curves(log_path, ckpt_dir)


# ════════════════════════════════════════════════════════════════════════
#  Helpers
# ════════════════════════════════════════════════════════════════════════

def _save(model, optimizer, scheduler, scaler, path, epoch, metrics):
    torch.save({
        "epoch": epoch,
        "phase": 0,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "metrics": metrics,
    }, path)


def _plot_curves(log_path: Path, ckpt_dir: Path) -> None:
    try:
        import csv
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        epochs, losses, acc1s, acc5s = [], [], [], []
        with open(log_path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                epochs.append(int(row["epoch"]))
                losses.append(float(row["loss_total"]))
                acc1s.append(float(row["acc_top1"]))
                acc5s.append(float(row["acc_top5"]))

        if not epochs:
            return

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

        ax1.plot(epochs, losses, "b-o", markersize=3)
        ax1.set_title("Distillation Loss")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.grid(True, alpha=0.3)

        ax2.plot(epochs, acc1s, "m-o", markersize=3, label="Top-1")
        ax2.plot(epochs, acc5s, "c--s", markersize=3, label="Top-5")
        ax2.set_title("Policy Accuracy")
        ax2.set_xlabel("Epoch")
        ax2.set_ylim(0, max(max(acc5s) * 1.1, 0.05))
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        out = ckpt_dir / "phase0_curves.png"
        plt.savefig(out, dpi=150)
        plt.close()
        best_acc1 = max(acc1s)
        best_epoch = epochs[acc1s.index(best_acc1)]
        logger.info(
            f"Training curves saved: {out} | Best acc@1 from log: {best_acc1:.4f} (epoch {best_epoch})"
        )

    except Exception as e:
        logger.debug(f"Could not plot curves: {e}")


# ════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    main()
