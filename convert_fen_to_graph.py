#!/usr/bin/env python3
"""
convert_fen_to_graph.py

Convert FEN-based annotation .pt (produced by run_annotate_vastai.py) into
graph-tensor format that CachedDistillationDataset can load directly, without
any on-the-fly board parsing during training.

Key optimizations
─────────────────
1. FEN deduplication — with a temporal window of T=8, consecutive samples
   from the same game share T-1 history FENs.  Deduplicating across the whole
   file means we call board_to_graph() once per unique FEN, not once per
   (sample, timestep) pair.  Typical speedup: 6-8×.

2. Parallel conversion — up to 512 worker processes convert FEN batches
   simultaneously.  On a 64-core machine, that is another 64× on top.

3. Single-pass workers — each FEN produces both the ChessGraph AND the
   legal-moves mask in one board construction, avoiding redundant parsing.

Usage
─────
    python convert_fen_to_graph.py \\
        --input   /workspace/output/annotations.pt \\
        --output  /workspace/output/annotations_graphs.pt \\
        --workers 64          \\
        --chunk-size 256

Memory note
───────────
The output .pt holds full tensor graphs (~9 KB/graph).  For 100 K samples
with T=8 that is roughly 7 GB.  Make sure the machine has enough RAM and
disk space before running on very large caches (>500 K samples).
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

# ── Limit BLAS threads per process ──────────────────────────────────────────
# We parallelize at the process level; each process needs only 1 BLAS thread.
# Without this, N_workers × BLAS_threads can exhaust RLIMIT_NPROC.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS",      "1")
os.environ.setdefault("MKL_NUM_THREADS",      "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS",  "1")

import torch  # noqa: E402

try:
    import chess
except ImportError:
    import subprocess
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "python-chess"], check=True)
    import chess


# ── Import graph representation from chessgnn ────────────────────────────────
try:
    from chessgnn.graph_representation import ChessGraph, board_to_graph
except ImportError:
    # Fallback: add project root to path
    _project_root = str(Path(__file__).parent)
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)
    from chessgnn.graph_representation import ChessGraph, board_to_graph


def legal_moves_mask(board: chess.Board) -> torch.Tensor:
    legal = list(board.legal_moves)
    mask  = torch.zeros(64, 64)
    if legal:
        fs = [m.from_square for m in legal]
        ts = [m.to_square   for m in legal]
        mask[fs, ts] = 1.0
    return mask


# ════════════════════════════════════════════════════════════════════════════
#  Worker function  (must be at module level for multiprocessing pickling)
# ════════════════════════════════════════════════════════════════════════════

def _worker_convert_batch(fens: List[str]) -> List[tuple]:
    """
    Convert a batch of FEN strings to graph + legal-mask tensors.

    For each FEN returns:
        (fen, node_features, edge_index, edge_features, edge_types, legal_mask)

    Raw tensors are returned rather than the ChessGraph dataclass to keep
    the pickle payload minimal when using the spawn start method.

    Workers that fail on a FEN simply skip it; missing FENs are detected in
    the reconstruction phase and the affected sample is dropped with a warning.
    """
    # Re-apply env caps (needed for spawned workers on macOS/Windows).
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS",      "1")

    results: List[tuple] = []
    for fen in fens:
        try:
            board = chess.Board(fen)
            g     = board_to_graph(board)
            mask  = legal_moves_mask(board)
            # Return numpy arrays, NOT torch tensors.
            # Torch tensors use mmap/shared-fd IPC which exhausts /dev/shm
            # when hundreds-of-thousands of tensors are in-flight.
            # numpy arrays are plain pickle bytes — no shared memory used.
            results.append((
                fen,
                g.node_features.numpy(),
                g.edge_index.numpy(),
                g.edge_features.numpy(),
                g.edge_types.numpy(),
                mask.numpy(),
            ))
        except Exception:
            pass  # failed FEN → absent from cache → sample skipped later

    return results


# ════════════════════════════════════════════════════════════════════════════
#  Core convert function
# ════════════════════════════════════════════════════════════════════════════

def convert(
    input_path : str,
    output_path: str,
    n_workers  : int,
    chunk_size : int,
) -> None:
    t_start = time.time()

    # ── Load ────────────────────────────────────────────────────────────────
    size_mb = os.path.getsize(input_path) / 1e6
    print(f"[Load] {input_path}  ({size_mb:.1f} MB) ...", flush=True)
    t_load = time.time()
    raw: List[dict] = torch.load(input_path, weights_only=False)
    N = len(raw)
    print(f"[Load] Done in {time.time()-t_load:.1f}s  →  {N:,} samples", flush=True)
    if N == 0:
        print("[Convert] Empty file — nothing to do.", flush=True)
        return

    # ── Detect format ────────────────────────────────────────────────────────
    sample0 = raw[0]
    if "graph_seq" in sample0:
        print("[Convert] File is already in graph format — no conversion needed.", flush=True)
        if os.path.abspath(input_path) != os.path.abspath(output_path):
            print(f"[Convert] Copying to {output_path} ...", flush=True)
            torch.save(raw, output_path)
        return

    if "history_fens" not in sample0:
        raise KeyError(
            f"Expected 'history_fens' key in {input_path}. "
            "Is this a FEN-based annotation file from run_annotate_vastai.py?"
        )

    T = len(sample0["history_fens"])
    n_teacher = sum(1 for s in raw if s.get("has_teacher"))

    print(f"[Convert] {N:,} samples | T={T} | {n_teacher:,} with teacher "
          f"| workers={n_workers} | chunk={chunk_size}", flush=True)

    # ════════════════════════════════════════════════════════════════════════
    #  Phase 1 — Deduplicate FENs
    # ════════════════════════════════════════════════════════════════════════
    print(f"\n{'─'*60}", flush=True)
    print(f"[Phase 1/3] Deduplicating FENs across {N:,} samples ...", flush=True)
    print(f"{'─'*60}", flush=True)
    t1 = time.time()

    unique_fen_set: set = set()
    log_every = max(1, N // 10)   # print ~10 progress lines
    for i, s in enumerate(raw):
        for f in s["history_fens"]:
            unique_fen_set.add(f)
        # s["fen"] == s["history_fens"][-1] in the vastai format,
        # but add explicitly to be safe.
        unique_fen_set.add(s["fen"])
        if (i + 1) % log_every == 0:
            print(
                f"  scanning {i+1:,}/{N:,} samples  "
                f"({(i+1)*100//N}%)  |  "
                f"unique so far: {len(unique_fen_set):,}  |  "
                f"{(time.time()-t1):.1f}s",
                flush=True,
            )

    unique_fens     = list(unique_fen_set)
    total_raw_calls = N * T + N
    dedup_ratio     = total_raw_calls / max(len(unique_fens), 1)

    print(f"  ✓ Unique FENs    : {len(unique_fens):,}", flush=True)
    print(f"  ✓ Raw FEN calls  : {total_raw_calls:,}", flush=True)
    print(f"  ✓ Calls saved    : {total_raw_calls - len(unique_fens):,}  "
          f"({dedup_ratio:.1f}× dedup ratio)", flush=True)
    print(f"  ✓ Phase 1 done in {time.time()-t1:.1f}s", flush=True)

    # ════════════════════════════════════════════════════════════════════════
    #  Phase 2 — Parallel FEN → (ChessGraph tensors + legal_mask)
    # ════════════════════════════════════════════════════════════════════════
    print(f"\n{'─'*60}", flush=True)
    print(f"[Phase 2/3] Converting {len(unique_fens):,} unique FENs  "
          f"({n_workers} workers, chunk={chunk_size})", flush=True)
    print(f"{'─'*60}", flush=True)

    chunks   = [unique_fens[i : i + chunk_size]
                for i in range(0, len(unique_fens), chunk_size)]
    n_chunks = len(chunks)

    # Use fork on Linux (workers inherit imports → no re-import overhead).
    # Fall back to spawn on Windows / macOS.
    mp_ctx = multiprocessing.get_context(
        "fork" if sys.platform.startswith("linux") else "spawn"
    )

    print(f"  mp context     : {mp_ctx.get_start_method()}", flush=True)
    print(f"  total chunks   : {n_chunks:,}", flush=True)
    print(f"  submitting tasks ...", flush=True)

    fen_cache: Dict[str, tuple] = {}   # fen → (nf, ei, ef, et, mask)
    done_chunks  = 0
    t2           = time.time()
    log_interval = max(1, n_chunks // 20)  # ~5% progress increments

    with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp_ctx) as pool:
        futures = {pool.submit(_worker_convert_batch, chunk): chunk
                   for chunk in chunks}
        print(f"  {len(futures):,} tasks submitted, workers running ...", flush=True)

        for fut in as_completed(futures):
            for entry in fut.result():
                fen, nf, ei, ef, et, mask = entry
                # Convert numpy → torch in the main process (zero-copy)
                fen_cache[fen] = (
                    torch.from_numpy(nf),
                    torch.from_numpy(ei),
                    torch.from_numpy(ef),
                    torch.from_numpy(et),
                    torch.from_numpy(mask),
                )

            done_chunks += 1
            if done_chunks % log_interval == 0 or done_chunks == n_chunks:
                n_done  = len(fen_cache)
                elapsed = time.time() - t2
                speed   = n_done / max(elapsed, 0.1)
                eta     = (len(unique_fens) - n_done) / max(speed, 0.1)
                pct     = n_done * 100 // max(len(unique_fens), 1)
                bar     = ("█" * (pct // 5)).ljust(20)
                print(
                    f"  [{bar}] {pct:3d}%  "
                    f"{n_done:,}/{len(unique_fens):,} FENs  "
                    f"chunk {done_chunks}/{n_chunks}  "
                    f"{speed:,.0f} fen/s  ETA {eta:.0f}s",
                    flush=True,
                )

    phase2_s = time.time() - t2
    n_conv   = len(fen_cache)
    n_failed = len(unique_fens) - n_conv
    print(f"  ✓ Converted : {n_conv:,}  |  Failed : {n_failed:,}  |  "
          f"Time : {phase2_s:.1f}s  "
          f"({n_conv / max(phase2_s, 0.1):,.0f} fen/s)", flush=True)

    if n_failed > 0:
        print(f"  WARNING: {n_failed:,} FEN(s) failed to convert. "
              "Samples that depend on them will be skipped.", flush=True)

    # ════════════════════════════════════════════════════════════════════════
    #  Phase 3 — Reassemble per-sample output
    # ════════════════════════════════════════════════════════════════════════
    print(f"\n{'─'*60}", flush=True)
    print(f"[Phase 3/3] Assembling {N:,} output samples ...", flush=True)
    print(f"{'─'*60}", flush=True)
    t3        = time.time()
    output    : List[dict] = []
    n_skipped = 0
    log_every3 = max(1, N // 20)   # ~5% steps

    for i, s in enumerate(raw):
        # Build graph_seq from the per-FEN cache.
        try:
            graph_seq: List[ChessGraph] = []
            for fen in s["history_fens"]:
                nf, ei, ef, et, _ = fen_cache[fen]
                graph_seq.append(ChessGraph(
                    node_features=nf,
                    edge_index   =ei,
                    edge_features=ef,
                    edge_types   =et,
                ))

            _, _, _, _, legal_mask = fen_cache[s["fen"]]

        except KeyError:
            n_skipped += 1
            continue

        sample: dict = {
            "graph_seq"    : graph_seq,
            "legal_mask"   : legal_mask,
            "policy_target": int(s["policy_target"]),
            "value_target" : float(s["value_target"]),
            "has_teacher"  : bool(s.get("has_teacher", False)),
        }

        if s.get("has_teacher"):
            if "teacher_value" in s:
                sample["teacher_value"] = float(s["teacher_value"])

            # teacher_policy may already be a tensor, or need to be built
            # from teacher_moves list (idx, prob) pairs produced by vastai script.
            if "teacher_policy" in s:
                sample["teacher_policy"] = s["teacher_policy"]
            elif "teacher_moves" in s:
                policy = torch.zeros(4096)
                for idx, prob in s["teacher_moves"]:
                    policy[idx] = prob
                sample["teacher_policy"] = policy

        output.append(sample)

        if (i + 1) % log_every3 == 0 or (i + 1) == N:
            elapsed = time.time() - t3
            speed   = (i + 1) / max(elapsed, 0.1)
            eta     = (N - i - 1) / max(speed, 0.1)
            pct     = (i + 1) * 100 // N
            bar     = ("█" * (pct // 5)).ljust(20)
            print(
                f"  [{bar}] {pct:3d}%  "
                f"{i+1:,}/{N:,} samples  "
                f"{speed:,.0f} sample/s  "
                f"skipped={n_skipped:,}  ETA {eta:.0f}s",
                flush=True,
            )

    phase3_s = time.time() - t3
    print(f"  Assembled : {len(output):,}  |  Skipped : {n_skipped:,}  |  "
          f"Time : {phase3_s:.1f}s", flush=True)

    # ── Save ────────────────────────────────────────────────────────────────
    print(f"\n[Convert] Saving {len(output):,} samples → {output_path} ...", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    t_save = time.time()
    torch.save(output, output_path)
    save_s   = time.time() - t_save
    size_mb  = os.path.getsize(output_path) / 1e6
    total_s  = time.time() - t_start

    n_teacher_out = sum(1 for s in output if s["has_teacher"])
    print()
    print("═" * 60)
    print("  convert_fen_to_graph — DONE")
    print(f"  Samples     : {len(output):,}  ({n_teacher_out:,} with teacher)")
    print(f"  Skipped     : {n_skipped:,}")
    print(f"  Output file : {output_path}")
    print(f"  File size   : {size_mb:.1f} MB")
    print(f"  Save time   : {save_s:.1f}s")
    print(f"  Total time  : {total_s:.1f}s")
    print("═" * 60)
    print(flush=True)


# ════════════════════════════════════════════════════════════════════════════
#  CLI
# ════════════════════════════════════════════════════════════════════════════

def main() -> None:
    cpu_count       = os.cpu_count() or 4
    default_workers = min(cpu_count, 64)

    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=(
            "Convert FEN-based annotations (.pt from run_annotate_vastai.py) "
            "to graph-tensor format for CachedDistillationDataset.\n"
            "Parallelises using up to 512 CPU workers with FEN deduplication."
        ),
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Input FEN-based .pt file",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output graph-tensor .pt file",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=default_workers,
        metavar="N",
        help=f"Parallel worker processes  [1-512, default {default_workers}]",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=256,
        metavar="K",
        help=(
            "FENs per worker task.  Larger = less IPC overhead but coarser "
            "load balancing.  Tune between 128 and 1024."
        ),
    )
    args = parser.parse_args()

    # Clamp to valid range
    args.workers    = max(1, min(512, args.workers))
    args.chunk_size = max(1, args.chunk_size)

    print()
    print("═" * 60)
    print("  convert_fen_to_graph.py")
    print(f"  input      : {args.input}")
    print(f"  output     : {args.output}")
    print(f"  workers    : {args.workers}  (machine CPUs: {cpu_count})")
    print(f"  chunk-size : {args.chunk_size}")
    print(f"  platform   : {sys.platform}")
    print("═" * 60)
    print()

    convert(
        input_path  = args.input,
        output_path = args.output,
        n_workers   = args.workers,
        chunk_size  = args.chunk_size,
    )


if __name__ == "__main__":
    # Required on Windows/macOS when using ProcessPoolExecutor with spawn,
    # harmless on Linux.
    multiprocessing.freeze_support()
    main()
