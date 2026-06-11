r"""
Knowledge Distillation Training — Phase 0

Usage examples:

  # Recommend: point to a folder of PGN files
  python train_distillation.py --data-dir D:\data\ChessData --stockfish stockfish.exe

  # Resume interrupted training automatically
  python train_distillation.py --data-dir D:\data\ChessData --stockfish stockfish.exe --checkpoint-dir checkpoints

  # Pre-annotate once, then train multiple times (cache is reused)
  python train_distillation.py --data-dir D:\data\ChessData --stockfish stockfish.exe --offline
  python train_distillation.py --annotations checkpoints/distill_annotations.pt

  # Resume from specific checkpoint
  python train_distillation.py --annotations checkpoints/distill_annotations.pt --resume checkpoints/distill_epoch_10.pt

  # Quick smoke test (no engine needed)
  python train_distillation.py --test
"""

import argparse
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

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════
#  Auto-download Stockfish if not installed
# ═══════════════════════════════════════════════════════════════════════

STOCKFISH_VERSION = "stockfish-windows-x86-64-avx2"  # Change for different arch
STOCKFISH_ZIP_URL = f"https://github.com/official-stockfish/Stockfish/releases/latest/download/{STOCKFISH_VERSION}.zip"
STOCKFISH_LOCAL_DIR = Path("engines")


def _find_stockfish_local() -> str | None:
    """Check common local locations for stockfish binary."""
    candidates = [
        STOCKFISH_LOCAL_DIR / "stockfish" / "stockfish-windows-x86-64-avx2.exe",
        STOCKFISH_LOCAL_DIR / "stockfish.exe",
        Path("stockfish.exe"),
        Path(r"C:\stockfish\stockfish.exe"),
        Path(r"C:\Program Files\Stockfish\stockfish.exe"),
    ]
    # Also check everything under engines/
    if STOCKFISH_LOCAL_DIR.is_dir():
        for exe in STOCKFISH_LOCAL_DIR.rglob("stockfish*.exe"):
            candidates.insert(0, exe)
    for p in candidates:
        if p.is_file():
            return str(p)
    # Check PATH
    if shutil.which("stockfish"):
        return shutil.which("stockfish")
    return None


def _download_stockfish() -> str:
    """Download latest Stockfish for Windows and extract to engines/."""
    import urllib.request

    STOCKFISH_LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = STOCKFISH_LOCAL_DIR / "stockfish.zip"

    logger.info("=" * 60)
    logger.info("  Stockfish not found — downloading automatically")
    logger.info(f"  URL: {STOCKFISH_ZIP_URL}")
    logger.info("=" * 60)

    # Download with progress
    def _report(block_num, block_size, total_size):
        downloaded = block_num * block_size
        if total_size > 0:
            pct = min(100, downloaded * 100 / total_size)
            mb = downloaded / 1e6
            tot_mb = total_size / 1e6
            print(f"\r  Downloading: {mb:.1f}/{tot_mb:.1f} MB ({pct:.0f}%)", end="", flush=True)
        else:
            mb = downloaded / 1e6
            print(f"\r  Downloading: {mb:.1f} MB", end="", flush=True)

    try:
        urllib.request.urlretrieve(STOCKFISH_ZIP_URL, str(zip_path), reporthook=_report)
    except Exception as e:
        logger.error(f"\n  Download failed: {e}")
        logger.error("  Please download Stockfish manually from https://stockfishchess.org/download/")
        logger.error(f"  and place stockfish.exe in {STOCKFISH_LOCAL_DIR.resolve()}/")
        sys.exit(1)

    print()  # newline after progress
    logger.info(f"  Downloaded: {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB)")

    # Extract
    logger.info("  Extracting...")
    with zipfile.ZipFile(zip_path, 'r') as zf:
        zf.extractall(STOCKFISH_LOCAL_DIR)
    zip_path.unlink()  # Remove zip

    # Find the extracted exe
    exe = _find_stockfish_local()
    if exe:
        logger.info(f"  ✅ Stockfish ready: {exe}")
        return exe

    logger.error("  Extraction succeeded but could not find stockfish.exe")
    logger.error(f"  Contents of {STOCKFISH_LOCAL_DIR}:")
    for f in STOCKFISH_LOCAL_DIR.rglob("*"):
        logger.error(f"    {f}")
    sys.exit(1)


def ensure_stockfish(stockfish_arg: str | None) -> str:
    """
    Resolve the Stockfish binary path.

    Logic:
      1. If arg is an absolute path or an existing relative path → use it directly.
      2. If arg is in PATH (e.g. 'stockfish') → use it.
      3. Otherwise (generic name like 'stockfish.exe' not found, or no arg given):
         → auto-detect in engines/ directory, then auto-download on Windows.
    """
    if stockfish_arg:
        p = Path(stockfish_arg)
        # Absolute path – must exist
        if p.is_absolute():
            if p.is_file():
                logger.info(f"Stockfish: {p}")
                return str(p)
            logger.error(f"Stockfish not found at absolute path: {p}")
            sys.exit(1)
        # Relative path that actually exists as a file → use it
        if p.is_file():
            logger.info(f"Stockfish: {p.resolve()}")
            return str(p)
        # Check PATH (handles bare 'stockfish' or 'stockfish.exe' on PATH)
        found = shutil.which(stockfish_arg)
        if found:
            logger.info(f"Stockfish (PATH): {found}")
            return found
        # Generic name not found — fall through to auto-detect/download
        logger.warning(f"Stockfish '{stockfish_arg}' not found as file or PATH entry — auto-detecting...")

    # Auto-detect in local engines/ and common locations
    found = _find_stockfish_local()
    if found:
        logger.info(f"Stockfish (auto-detected): {found}")
        return found

    # Auto-download (Windows only)
    if platform.system() != "Windows":
        logger.error("Stockfish not found. Please install it manually:")
        logger.error("  Ubuntu:  sudo apt install stockfish")
        logger.error("  macOS:   brew install stockfish")
        logger.error("  Windows: re-run without --stockfish to auto-download")
        sys.exit(1)

    return _download_stockfish()


def run_test():
    """Quick smoke test with synthetic data (no engine needed)."""
    import chess
    from chessgnn import ChessGNNModel
    from chessgnn.graph_representation import board_to_graph
    from chessgnn.data_pipeline import legal_moves_mask, move_to_index, _empty_graph
    from chessgnn.knowledge_distillation import DistillationLoss

    logger.info("=" * 50)
    logger.info("  Knowledge Distillation — Smoke Test")
    logger.info("=" * 50)

    device = torch.device("cpu")
    model = ChessGNNModel(d_node=64, d_edge=32, d_z=64, n_gnn_layers=2).to(device)

    # Create a fake batch
    board = chess.Board()
    graph = board_to_graph(board)
    T = 8
    graph_seq = [_empty_graph()] * (T - 1) + [graph]
    legal = legal_moves_mask(board).unsqueeze(0)

    # Forward pass
    out = model.forward_phase1(graph_seq, legal)
    B = 1
    student_policy = out["policy"].view(B, -1)
    student_value = out["value"].squeeze(-1)

    # Create teacher targets (synthetic)
    moves = list(board.legal_moves)
    policy_target = torch.tensor([move_to_index(moves[0])], dtype=torch.long)
    value_target = torch.tensor([0.15], dtype=torch.float)

    # Stockfish-like soft policy
    teacher_policy = torch.zeros(1, 4096)
    for i, m in enumerate(moves[:5]):
        teacher_policy[0, move_to_index(m)] = 5.0 - i
    teacher_policy = torch.softmax(teacher_policy, dim=-1)
    teacher_value = torch.tensor([0.2])

    has_teacher = torch.tensor([True])

    # Compute loss
    criterion = DistillationLoss(alpha=0.3, beta=0.4, gamma=0.2, delta=0.1)
    losses = criterion(
        student_policy=student_policy,
        student_value=student_value,
        hard_policy_target=policy_target,
        hard_value_target=value_target,
        has_teacher=has_teacher,
        teacher_policy=teacher_policy,
        teacher_value=teacher_value,
    )

    logger.info("\nLoss breakdown:")
    for k, v in losses.items():
        logger.info(f"  {k}: {v.item():.4f}")

    # Backward
    losses["total"].backward()
    logger.info("\nBackward pass OK")

    # Check gradients exist
    n_grad = sum(1 for p in model.parameters() if p.grad is not None)
    logger.info(f"Parameters with gradients: {n_grad}")

    logger.info("\n[PASS] Smoke test passed!")
    return True


def _collect_pgn_files(args) -> list:
    """Collect PGN file paths from --data-dir and/or --pgn."""
    files = []
    if args.data_dir:
        data_dir = Path(args.data_dir)
        if not data_dir.is_dir():
            logger.error(f"--data-dir not found: {data_dir}")
            sys.exit(1)
        found = sorted(glob.glob(str(data_dir / "*.pgn")))
        if not found:
            logger.error(f"No .pgn files found in: {data_dir}")
            sys.exit(1)
        logger.info(f"Found {len(found)} PGN files in {data_dir}:")
        total_mb = 0
        for f in found:
            mb = Path(f).stat().st_size / 1e6
            total_mb += mb
            logger.info(f"  {Path(f).name:50s} {mb:7.1f} MB")
        logger.info(f"  {'TOTAL':50s} {total_mb:7.1f} MB")
        files.extend(found)
    if args.pgn:
        files.extend(args.pgn)
    return files


def _find_latest_checkpoint(checkpoint_dir: str) -> tuple:
    """
    Scan checkpoint_dir for distill_epoch_*.pt files.
    Returns (path, epoch) of the latest one, or (None, 0) if none found.
    """
    ckpt_dir = Path(checkpoint_dir)
    if not ckpt_dir.is_dir():
        return None, 0
    candidates = sorted(ckpt_dir.glob("distill_epoch_*.pt"))
    if not candidates:
        return None, 0
    latest = candidates[-1]
    try:
        epoch = int(latest.stem.split("_")[-1])
    except ValueError:
        epoch = 0
    return str(latest), epoch


def run_offline_annotation(args):
    """Pre-annotate PGN with Stockfish and save to disk."""
    from chessgnn.knowledge_distillation import parallel_annotate_pgn

    sf_path = ensure_stockfish(args.stockfish)
    pgn_files = _collect_pgn_files(args)
    ckpt_dir = args.checkpoint_dir or "checkpoints"
    output = args.annotations or str(Path(ckpt_dir) / "distill_annotations.pt")
    Path(ckpt_dir).mkdir(parents=True, exist_ok=True)

    logger.info("")
    logger.info("=" * 60)
    logger.info("  OFFLINE ANNOTATION")
    logger.info(f"  Stockfish:     {sf_path}")
    logger.info(f"  PGN files:     {len(pgn_files)}")
    logger.info(f"  Workers:       {args.n_workers}")
    logger.info(f"  Depth:         {args.depth}")
    logger.info(f"  Max positions: {args.max_positions:,}")
    logger.info(f"  Output:        {output}")
    logger.info("=" * 60)

    t_start = time.time()
    n = parallel_annotate_pgn(
        pgn_paths=pgn_files,
        output_path=output,
        stockfish_path=sf_path,
        depth=args.depth,
        top_k=args.top_k,
        n_workers=args.n_workers,
        max_positions=args.max_positions,
        min_elo=args.min_elo,
    )
    elapsed = time.time() - t_start
    logger.info("")
    logger.info("=" * 60)
    logger.info(f"  ✅ ANNOTATION COMPLETE")
    logger.info(f"  Positions: {n:,}")
    logger.info(f"  Time:      {elapsed:.0f}s ({elapsed/60:.1f} min)")
    logger.info(f"  Speed:     {n/max(elapsed,1):.0f} positions/sec")
    logger.info(f"  Output:    {output} ({Path(output).stat().st_size/1e6:.1f} MB)")
    logger.info("=" * 60)


def run_training(args):
    """Main distillation training with auto-resume support."""
    from chessgnn import ChessGNNModel
    from chessgnn.knowledge_distillation import (
        DistillationConfig, DistillationTrainer,
        CachedDistillationDataset, distillation_collate_fn,
    )

    sf_path = ensure_stockfish(args.stockfish)
    pgn_files = _collect_pgn_files(args)
    ckpt_dir = args.checkpoint_dir or "checkpoints"

    # Auto-detect annotation cache inside checkpoint_dir
    default_cache = str(Path(ckpt_dir) / "distill_annotations.pt")
    annotation_cache = args.annotations or (default_cache if Path(default_cache).is_file() else "")

    config = DistillationConfig(
        stockfish_path=sf_path,
        leela_onnx_path=args.leela,
        sf_depth=args.depth,
        sf_top_k=args.top_k,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        min_elo=args.min_elo,
        sample_rate=args.sample_rate,
        max_games=args.max_games,
        n_annotation_workers=args.n_workers,
        max_positions=args.max_positions,
        annotation_cache=annotation_cache,
        checkpoint_dir=ckpt_dir,
    )

    # ── Resume: find latest checkpoint automatically ──────────────
    resume_path = args.resume
    start_epoch = 0
    if not resume_path and args.auto_resume:
        resume_path, start_epoch = _find_latest_checkpoint(ckpt_dir)
        if resume_path:
            logger.info(f"Auto-resume: found checkpoint at epoch {start_epoch} → {resume_path}")

    # ── Build model ───────────────────────────────────────────────
    model = ChessGNNModel()

    optimizer_state = None
    scheduler_state = None
    if resume_path:
        logger.info(f"Loading checkpoint: {resume_path}")
        ckpt = torch.load(resume_path, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer_state = ckpt.get("optimizer_state_dict")
        scheduler_state = ckpt.get("scheduler_state_dict")
        # epoch stored is the COMPLETED epoch; training resumes from next
        start_epoch = ckpt.get("epoch", start_epoch)
        logger.info(f"Resuming from epoch {start_epoch + 1}/{config.epochs}")
        if start_epoch >= config.epochs:
            logger.info("Training already complete (start_epoch >= total epochs).")
            return

    trainer = DistillationTrainer(model, config)

    # Restore optimizer / scheduler states so LR schedule continues correctly
    if optimizer_state is not None:
        trainer.optimizer.load_state_dict(optimizer_state)
    if scheduler_state is not None:
        trainer.scheduler.load_state_dict(scheduler_state)

    # ── Print training plan ───────────────────────────────────────
    logger.info("")
    logger.info("=" * 60)
    logger.info("  DISTILLATION TRAINING — Phase 0")
    logger.info("=" * 60)
    logger.info(f"  Stockfish:     {sf_path}")
    logger.info(f"  Device:        {trainer.device}")
    if torch.cuda.is_available():
        logger.info(f"  GPU:           {torch.cuda.get_device_name()}")
        logger.info(f"  GPU Memory:    {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")
    logger.info(f"  PGN files:     {len(pgn_files)}")
    logger.info(f"  Cache:         {annotation_cache or '(will generate)'}")
    logger.info(f"  Epochs:        {config.epochs} (start={start_epoch})")
    logger.info(f"  Batch size:    {config.batch_size}")
    logger.info(f"  LR:            {config.lr}")
    logger.info(f"  Checkpoint:    {ckpt_dir}/")
    if resume_path:
        logger.info(f"  Resume from:   {resume_path} (epoch {start_epoch})")
    logger.info("=" * 60)

    t_start = time.time()

    if annotation_cache and not pgn_files:
        # Train from pre-annotated file only (no PGN needed)
        dataloader = trainer.create_dataloader_from_cache(annotation_cache)
        logger.info(f"Training from cache: {annotation_cache}")
        trainer.model.to(trainer.device)
        trainer.train_from_dataloader(dataloader, start_epoch=start_epoch)
    else:
        trainer.train(pgn_paths=pgn_files, start_epoch=start_epoch)

    elapsed = time.time() - t_start
    logger.info("")
    logger.info("=" * 60)
    logger.info(f"  ✅ TRAINING COMPLETE")
    logger.info(f"  Total time: {elapsed:.0f}s ({elapsed/60:.1f} min)")
    logger.info(f"  Checkpoints saved in: {Path(ckpt_dir).resolve()}/")
    # List checkpoint files
    ckpt_files = sorted(Path(ckpt_dir).glob("distill_*.pt"))
    for cf in ckpt_files:
        logger.info(f"    {cf.name:40s} {cf.stat().st_size/1e6:7.1f} MB")
    logger.info("=" * 60)

    trainer.close()


def main():
    parser = argparse.ArgumentParser(
        description="Chess Knowledge Distillation Training — Phase 0",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # ── Input data ──────────────────────────────────────────────────
    data_grp = parser.add_argument_group("Input data")
    data_grp.add_argument(
        "--data-dir", type=str, default=r"D:\data\ChessData",
        help="Directory containing .pgn files (default: D:\\data\\ChessData)",
    )
    data_grp.add_argument(
        "--pgn", nargs="+",
        help="Individual PGN file(s) (combined with --data-dir if both given)",
    )
    data_grp.add_argument(
        "--annotations", type=str,
        help="Path to pre-annotated .pt cache (skips annotation step)",
    )

    # ── Engine ───────────────────────────────────────────────────────
    eng_grp = parser.add_argument_group("Stockfish engine")
    eng_grp.add_argument("--stockfish", type=str, help="Path to Stockfish binary")
    eng_grp.add_argument("--leela", type=str, help="Path to Lc0 ONNX weights")
    eng_grp.add_argument(
        "--depth", type=int, default=10,
        help="Stockfish search depth (10=fast, 16=strong, default: 10)",
    )
    eng_grp.add_argument("--top-k", type=int, default=5)
    eng_grp.add_argument(
        "--n-workers", type=int, default=4,
        help="Parallel Stockfish engines for annotation (default: 4)",
    )
    eng_grp.add_argument(
        "--max-positions", type=int, default=100000,
        help="Max positions to annotate (default: 100000)",
    )

    # ── Training ─────────────────────────────────────────────────────
    train_grp = parser.add_argument_group("Training")
    train_grp.add_argument("--epochs", type=int, default=30)
    train_grp.add_argument("--batch-size", type=int, default=128)
    train_grp.add_argument("--lr", type=float, default=3e-4)
    train_grp.add_argument("--min-elo", type=int, default=2000)
    train_grp.add_argument("--sample-rate", type=float, default=0.3)
    train_grp.add_argument("--max-games", type=int, default=0)
    train_grp.add_argument(
        "--checkpoint-dir", type=str, default="checkpoints",
        help="Directory for saving checkpoints and annotation cache (default: checkpoints)",
    )

    # ── Resume ───────────────────────────────────────────────────────
    resume_grp = parser.add_argument_group("Resume training")
    resume_grp.add_argument(
        "--resume", type=str, metavar="CHECKPOINT.pt",
        help="Resume from a specific checkpoint file",
    )
    resume_grp.add_argument(
        "--auto-resume", action="store_true", default=True,
        help="Automatically resume from latest checkpoint in --checkpoint-dir (default: on)",
    )
    resume_grp.add_argument(
        "--no-resume", dest="auto_resume", action="store_false",
        help="Start training from scratch (ignore existing checkpoints)",
    )

    # ── Misc ─────────────────────────────────────────────────────────
    parser.add_argument("--offline", action="store_true",
                        help="Only annotate PGN, do not train")
    parser.add_argument("--test", action="store_true",
                        help="Run smoke test (no engine needed)")

    args = parser.parse_args()

    if args.test:
        run_test()
    elif args.offline:
        run_offline_annotation(args)
    else:
        run_training(args)


if __name__ == "__main__":
    main()
