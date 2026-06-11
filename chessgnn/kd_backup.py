"""
Knowledge Distillation from Strong Chess Engines

Uses Stockfish and optionally Leela Chess Zero as teachers to provide
soft policy targets and accurate value targets for every position.

Why this works:
  - Game results (1/0/-1) are noisy signals — one blunder can flip the result
  - Engine evals give per-position value (much more informative)
  - Engine move rankings give soft policy distribution (not just "the" move)
  - Convergence is 5-10x faster than learning from game results alone

Teachers:
  1. Stockfish (UCI) — centipawn eval → value, top-K moves → soft policy
  2. Leela Chess Zero (ONNX) — policy head distribution + WDL value
"""

from __future__ import annotations

import logging
import math
import os
import queue
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import chess
import chess.pgn
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, IterableDataset, get_worker_info

from .graph_representation import ChessGraph, board_to_graph
from .data_pipeline import (
    move_to_index, legal_moves_mask, _empty_graph, _game_result_value,
    _batch_graphs,
)
from .model import ChessGNNModel

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════
#  Teacher 1: Stockfish
# ═══════════════════════════════════════════════════════════════════════

class StockfishTeacher:
    """
    Wraps Stockfish engine via UCI protocol to provide:
      - Centipawn evaluation → normalized value in [-1, 1]
      - Top-K moves with scores → soft policy distribution

    Requires stockfish binary. Install: pip install stockfish
    Or download from https://stockfishchess.org/download/
    """

    def __init__(
        self,
        stockfish_path: Optional[str] = None,
        depth: int = 16,
        top_k: int = 5,
        threads: int = 2,
        hash_mb: int = 256,
    ):
        self.depth = depth
        self.top_k = top_k
        self.threads = threads
        self.hash_mb = hash_mb

        # Try to find stockfish
        if stockfish_path is None:
            stockfish_path = self._find_stockfish()

        self.stockfish_path = stockfish_path
        self._engine = None

    def _find_stockfish(self) -> str:
        """Try to find stockfish binary in common locations."""
        candidates = [
            "stockfish",
            "stockfish.exe",
            r"C:\stockfish\stockfish.exe",
            r"C:\Program Files\Stockfish\stockfish.exe",
            "/usr/local/bin/stockfish",
            "/usr/bin/stockfish",
            os.path.expanduser("~/stockfish/stockfish"),
        ]
        for path in candidates:
            if os.path.isfile(path):
                return path
        # Fall back to PATH
        return "stockfish"

    def _get_engine(self):
        """Lazy-init Stockfish engine using python-chess UCI."""
        if self._engine is None:
            try:
                import chess.engine
                self._engine = chess.engine.SimpleEngine.popen_uci(
                    self.stockfish_path
                )
                self._engine.configure({
                    "Threads": self.threads,
                    "Hash": self.hash_mb,
                })
            except Exception as e:
                logger.warning(f"Could not start Stockfish: {e}")
                logger.warning("Install Stockfish or set stockfish_path correctly.")
                raise
        return self._engine

    def close(self):
        """Cleanup engine process."""
        if self._engine is not None:
            self._engine.quit()
            self._engine = None

    def evaluate(self, board: chess.Board) -> Dict[str, Any]:
        """
        Evaluate a position with Stockfish.

        Returns:
            {
                'value': float in [-1, 1],
                'soft_policy': Tensor[4096] (64*64 soft prob distribution),
                'top_moves': list of (move, score) tuples,
                'cp_score': centipawn score (raw),
            }
        """
        engine = self._get_engine()

        # Get top-K moves with multipv
        import chess.engine
        results = engine.analyse(
            board,
            chess.engine.Limit(depth=self.depth),
            multipv=min(self.top_k, len(list(board.legal_moves))),
        )

        if not isinstance(results, list):
            results = [results]

        # Extract scores and moves
        top_moves = []
        for info in results:
            move = info.get("pv", [None])[0]
            score = info.get("score")
            if move is not None and score is not None:
                cp = score.relative.score(mate_score=10000)
                if cp is None:
                    cp = 10000 if score.relative.is_mate() else -10000
                top_moves.append((move, cp))

        # Raw centipawn score from best move
        cp_score = top_moves[0][1] if top_moves else 0

        # Convert CP to value in [-1, 1] using sigmoid-like mapping
        value = self._cp_to_value(cp_score)

        # Build soft policy distribution
        soft_policy = self._build_soft_policy(board, top_moves)

        return {
            'value': value,
            'soft_policy': soft_policy,
            'top_moves': top_moves,
            'cp_score': cp_score,
        }

    @staticmethod
    def _cp_to_value(cp: float, k: float = 0.004) -> float:
        """
        Convert centipawn score to value in [-1, 1].
        Uses tanh-like mapping: value = tanh(cp * k)
        k=0.004 → cp=250 maps to ~0.76, cp=500 → ~0.96
        """
        return math.tanh(cp * k)

    @staticmethod
    def _build_soft_policy(
        board: chess.Board,
        top_moves: List[Tuple[chess.Move, float]],
        temperature: float = 10.0,
    ) -> torch.Tensor:
        """
        Build soft policy distribution from Stockfish move rankings.

        Uses softmax over centipawn scores with temperature scaling.
        Moves not in top-K get zero probability.
        """
        policy = torch.zeros(4096)  # 64*64

        if not top_moves:
            # Uniform over legal moves
            for move in board.legal_moves:
                idx = move_to_index(move)
                policy[idx] = 1.0
            return policy / (policy.sum() + 1e-8)

        # Softmax over CP scores
        scores = torch.tensor([cp for _, cp in top_moves], dtype=torch.float)
        probs = F.softmax(scores / temperature, dim=0)

        for (move, _), prob in zip(top_moves, probs):
            idx = move_to_index(move)
            policy[idx] = prob.item()

        return policy

    def __del__(self):
        self.close()


# ═══════════════════════════════════════════════════════════════════════
#  Teacher 2: Leela Chess Zero (via ONNX)
# ═══════════════════════════════════════════════════════════════════════

class LeelaTeacher:
    """
    Wraps Leela Chess Zero neural network via ONNX for fast batch inference.

    Provides:
      - Full policy distribution over all moves (1858 move encoding)
      - Win/Draw/Loss probabilities → value

    Requires: onnxruntime + Lc0 ONNX weights file.
    Download weights from: https://lczero.org/play/networks/bestnets/
    Convert to ONNX using lc0 backend or use pre-converted weights.
    """

    # Lc0 uses a 1858-move encoding (different from our 4096)
    # We'll map it to our 64*64 space

    def __init__(
        self,
        onnx_path: Optional[str] = None,
        device: str = "cpu",
    ):
        self.onnx_path = onnx_path
        self.device = device
        self._session = None
        self._available = False

        if onnx_path and os.path.isfile(onnx_path):
            self._init_onnx(onnx_path)

    def _init_onnx(self, onnx_path: str):
        """Initialize ONNX runtime session."""
        try:
            import onnxruntime as ort
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
            self._session = ort.InferenceSession(onnx_path, providers=providers)
            self._available = True
            logger.info(f"Leela ONNX model loaded from {onnx_path}")
        except ImportError:
            logger.warning(
                "onnxruntime not installed. Install with: pip install onnxruntime"
            )
        except Exception as e:
            logger.warning(f"Could not load Leela ONNX model: {e}")

    @property
    def is_available(self) -> bool:
        return self._available

    def evaluate(self, board: chess.Board) -> Dict[str, Any]:
        """
        Evaluate position using Leela Chess Zero neural network.

        Returns:
            {
                'value': float in [-1, 1] (from WDL),
                'soft_policy': Tensor[4096] (mapped to 64*64),
                'wdl': (win, draw, loss) probabilities,
            }
        """
        if not self._available:
            raise RuntimeError("Leela ONNX model not available")

        # Encode board to Lc0 input format (112 planes of 8x8)
        input_planes = self._board_to_lc0_input(board)

        # Run inference
        input_name = self._session.get_inputs()[0].name
        outputs = self._session.run(None, {input_name: input_planes})

        # Parse outputs (Lc0 network typically outputs: policy, value, [wdl])
        raw_policy = outputs[0][0]  # [1858] or similar
        raw_value = outputs[1][0]   # scalar or [3] for WDL

        # Convert value
        if len(raw_value.shape) > 0 and raw_value.shape[0] == 3:
            # WDL: win - loss
            wdl = torch.softmax(torch.tensor(raw_value), dim=0)
            value = (wdl[0] - wdl[2]).item()
            wdl_tuple = (wdl[0].item(), wdl[1].item(), wdl[2].item())
        else:
            value = float(raw_value)
            wdl_tuple = None

        # Map Lc0 policy to our 64*64 space
        soft_policy = self._map_lc0_policy(board, raw_policy)

        return {
            'value': value,
            'soft_policy': soft_policy,
            'wdl': wdl_tuple,
        }

    @staticmethod
    def _board_to_lc0_input(board: chess.Board) -> Any:
        """
        Encode board to Lc0 neural network input format.
        112 planes of 8x8 = (1, 112, 8, 8) float32 array.
        """
        import numpy as np

        planes = np.zeros((112, 8, 8), dtype=np.float32)

        # Current position: 13 planes per color (6 piece types + castling + en passant etc.)
        # We fill planes 0-12 for the position
        piece_map = {
            chess.PAWN: 0, chess.KNIGHT: 1, chess.BISHOP: 2,
            chess.ROOK: 3, chess.QUEEN: 4, chess.KING: 5,
        }

        for sq in chess.SQUARES:
            piece = board.piece_at(sq)
            if piece is not None:
                rank, file = divmod(sq, 8)
                plane_offset = 0 if piece.color == board.turn else 6
                planes[plane_offset + piece_map[piece.piece_type], rank, file] = 1.0

        # Repetition planes
        planes[12, :, :] = 0  # No repetition tracking in single position

        # Side to move
        if board.turn == chess.WHITE:
            planes[104, :, :] = 1.0

        # Castling rights
        if board.has_kingside_castling_rights(board.turn):
            planes[105, :, :] = 1.0
        if board.has_queenside_castling_rights(board.turn):
            planes[106, :, :] = 1.0
        if board.has_kingside_castling_rights(not board.turn):
            planes[107, :, :] = 1.0
        if board.has_queenside_castling_rights(not board.turn):
            planes[108, :, :] = 1.0

        # Move count (rule50 and total)
        planes[109, :, :] = board.halfmove_clock / 100.0
        planes[110, :, :] = board.fullmove_number / 200.0

        return planes.reshape(1, 112, 8, 8)

    @staticmethod
    def _map_lc0_policy(
        board: chess.Board,
        raw_policy,
    ) -> torch.Tensor:
        """
        Map Lc0's policy output to our 64*64 move encoding.
        Only considers legal moves and renormalizes.
        """
        import numpy as np
        policy = torch.zeros(4096)

        # Apply softmax to raw policy logits
        raw_probs = torch.softmax(torch.tensor(raw_policy, dtype=torch.float), dim=0)

        # For each legal move, find its probability in the Lc0 output
        # Lc0 uses a specific move encoding; we approximate by matching moves
        for move in board.legal_moves:
            idx = move_to_index(move)
            # Simple heuristic: use the raw probability at the move's Lc0 index
            lc0_idx = _move_to_lc0_index(move, board.turn)
            if lc0_idx is not None and lc0_idx < len(raw_probs):
                policy[idx] = raw_probs[lc0_idx].item()

        total = policy.sum()
        if total > 0:
            policy = policy / total

        return policy


def _move_to_lc0_index(move: chess.Move, turn: chess.Color) -> Optional[int]:
    """
    Convert chess.Move to Lc0's 1858-move index encoding.
    Returns None if move cannot be encoded.

    Lc0 encoding: 73 planes of 8x8 = 4672, but actual moves are ~1858.
    We use a simplified mapping based on (from_sq, to_sq) with queen/knight moves.
    """
    from_sq = move.from_square
    to_sq = move.to_square

    if turn == chess.BLACK:
        from_sq = chess.square_mirror(from_sq)
        to_sq = chess.square_mirror(to_sq)

    from_rank, from_file = divmod(from_sq, 8)
    to_rank, to_file = divmod(to_sq, 8)

    dr = to_rank - from_rank
    df = to_file - from_file

    # Queen-type moves: 56 planes (7 distances * 8 directions)
    if dr == 0 or df == 0 or abs(dr) == abs(df):
        # Rook or bishop direction
        if dr == 0:  # horizontal
            direction = 0 if df > 0 else 4
        elif df == 0:  # vertical
            direction = 2 if dr > 0 else 6
        elif dr > 0 and df > 0:
            direction = 1
        elif dr > 0 and df < 0:
            direction = 3
        elif dr < 0 and df < 0:
            direction = 5
        else:
            direction = 7

        distance = max(abs(dr), abs(df)) - 1
        if 0 <= distance < 7:
            plane = direction * 7 + distance
            return plane * 64 + from_sq

    # Knight moves: 8 planes
    knight_offsets = [
        (2, 1), (2, -1), (-2, 1), (-2, -1),
        (1, 2), (1, -2), (-1, 2), (-1, -2),
    ]
    for i, (kr, kf) in enumerate(knight_offsets):
        if dr == kr and df == kf:
            plane = 56 + i
            return plane * 64 + from_sq

    # Promotions (simplified): 9 planes
    if move.promotion is not None and move.promotion != chess.QUEEN:
        promo_map = {chess.KNIGHT: 0, chess.BISHOP: 1, chess.ROOK: 2}
        promo_idx = promo_map.get(move.promotion, 0)
        direction = 0 if df == 0 else (1 if df > 0 else 2)
        plane = 64 + promo_idx * 3 + direction
        return plane * 64 + from_sq

    return None



def distillation_collate_fn(batch: List[Dict]) -> Dict[str, object]:
    """Collate function for DistillationDataset."""
    if not batch:
        return {}

    # Full-game samples use a different schema and need a dedicated trainer path.
    if "graph_seq" not in batch[0]:
        if "graphs" in batch[0]:
            raise ValueError(
                "distillation_collate_fn expects per-position samples with 'graph_seq'. "
                "Received full-game schema with 'graphs'."
            )
        raise ValueError("distillation_collate_fn requires 'graph_seq' in every sample")

    required_keys = (
        "graph_seq",
        "legal_mask",
        "policy_target",
        "value_target",
        "has_teacher",
    )
    for key in required_keys:
        present = sum(1 for sample in batch if key in sample)
        if present == 0:
            raise ValueError(f"Missing required key '{key}' in all batch samples")
        if present != len(batch):
            raise ValueError(
                f"Inconsistent key presence for '{key}': "
                f"{present}/{len(batch)} samples contain it"
            )

    sequence_lengths = [len(sample["graph_seq"]) for sample in batch]
    T = sequence_lengths[0]
    if any(seq_len != T for seq_len in sequence_lengths[1:]):
        raise ValueError(
            "Inconsistent graph_seq lengths in batch: "
            f"expected {T}, got {sequence_lengths}"
        )

    result = {}

    # Graph sequences
    batched_seq = []
    for t in range(T):
        graphs_at_t = [sample["graph_seq"][t] for sample in batch]
        batched_seq.append(_batch_graphs(graphs_at_t))
    result["graph_seq"] = batched_seq

    # Standard targets
    result["legal_mask"] = torch.stack([s["legal_mask"] for s in batch])
    result["policy_target"] = torch.tensor(
        [s["policy_target"] for s in batch], dtype=torch.long
    )
    result["value_target"] = torch.tensor(
        [s["value_target"] for s in batch], dtype=torch.float
    )

    # Teacher targets (only for samples that have them)
    has_teacher = torch.tensor(
        [s["has_teacher"] for s in batch], dtype=torch.bool
    )
    result["has_teacher"] = has_teacher

    if has_teacher.any():
        missing_teacher = [
            i
            for i, sample in enumerate(batch)
            if sample["has_teacher"] and (
                "teacher_value" not in sample or "teacher_policy" not in sample
            )
        ]
        if missing_teacher:
            raise ValueError(
                "Samples marked has_teacher=True must provide teacher_value and "
                f"teacher_policy. Missing at indices: {missing_teacher}"
            )

        # Teacher value: fill non-teacher samples with game value
        teacher_values = []
        for s in batch:
            if s["has_teacher"]:
                teacher_values.append(s["teacher_value"])
            else:
                teacher_values.append(s["value_target"])
        result["teacher_value"] = torch.tensor(teacher_values, dtype=torch.float)

        # Teacher policy: fill non-teacher samples with zeros
        teacher_policies = []
        for s in batch:
            if s["has_teacher"]:
                teacher_policy = s["teacher_policy"]
                if not torch.is_tensor(teacher_policy):
                    teacher_policy = torch.tensor(teacher_policy, dtype=torch.float32)
                if teacher_policy.numel() != 4096:
                    raise ValueError(
                        "teacher_policy must have 4096 elements per sample"
                    )
                teacher_policies.append(teacher_policy.reshape(4096).float())
            else:
                teacher_policies.append(torch.zeros(4096, dtype=torch.float32))
        result["teacher_policy"] = torch.stack(teacher_policies)

        # Leela targets (optional)
        has_leela = any(
            "leela_policy" in s for s in batch if s["has_teacher"]
        )
        if has_leela:
            leela_policies = []
            leela_values = []
            for s in batch:
                if "leela_policy" in s:
                    leela_policy = s["leela_policy"]
                    if not torch.is_tensor(leela_policy):
                        leela_policy = torch.tensor(leela_policy, dtype=torch.float32)
                    if leela_policy.numel() != 4096:
                        raise ValueError(
                            "leela_policy must have 4096 elements per sample"
                        )
                    leela_policies.append(leela_policy.reshape(4096).float())
                    leela_values.append(s["leela_value"])
                else:
                    leela_policies.append(torch.zeros(4096, dtype=torch.float32))
                    leela_values.append(s["value_target"])
            result["leela_policy"] = torch.stack(leela_policies)
            result["leela_value"] = torch.tensor(leela_values, dtype=torch.float)

    return result


# ═══════════════════════════════════════════════════════════════════════
#  Threaded Prefetch DataLoader Wrapper
# ═══════════════════════════════════════════════════════════════════════

class PrefetchDataLoader:
    """
    Wraps a DataLoader and prefetches batches in a background thread so
    Stockfish CPU work overlaps with GPU forward/backward passes.

    GPU timeline without prefetch:
      [Stockfish 1.2s] → [GPU 0.02s] → [Stockfish 1.2s] → [GPU 0.02s] ...

    GPU timeline with prefetch (prefetch_factor=8):
      [GPU] while [Stockfish runs 8 batches ahead in background thread]
    """

    _SENTINEL = object()

    def __init__(self, dataloader: DataLoader, prefetch_factor: int = 8):
        self._dataloader = dataloader
        self._prefetch_factor = max(1, prefetch_factor)
        self._queue: queue.Queue = queue.Queue(maxsize=self._prefetch_factor)
        self._thread: Optional[threading.Thread] = None

    def _producer(self) -> None:
        try:
            for batch in self._dataloader:
                self._queue.put(batch)
        finally:
            self._queue.put(self._SENTINEL)

    def __iter__(self) -> Iterator[Dict]:
        self._queue = queue.Queue(maxsize=self._prefetch_factor)
        self._thread = threading.Thread(target=self._producer, daemon=True)
        self._thread.start()
        while True:
            batch = self._queue.get()
            if batch is self._SENTINEL:
                break
            yield batch
        self._thread.join()

    def __len__(self) -> int:
        try:
            return len(self._dataloader)
        except TypeError:
            return 0


# ═══════════════════════════════════════════════════════════════════════
#  Distillation Loss
# ═══════════════════════════════════════════════════════════════════════

class DistillationLoss(nn.Module):
    """
    Combined loss for knowledge distillation.

    L = α * L_hard + β * L_soft_policy + γ * L_soft_value + δ * L_leela

    Where:
      L_hard:        standard CE(policy) + MSE(value) from game results
      L_soft_policy: KL-div between student and Stockfish policy
      L_soft_value:  MSE between student value and Stockfish eval
      L_leela:       KL-div between student and Leela policy (optional)
    """

    def __init__(
        self,
        alpha: float = 0.3,     # Weight for hard targets (game results)
        beta: float = 0.4,      # Weight for Stockfish soft policy
        gamma: float = 0.2,     # Weight for Stockfish value
        delta: float = 0.1,     # Weight for Leela policy (if available)
        temperature: float = 2.0,  # Distillation temperature
    ):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.delta = delta
        self.temperature = temperature

    def forward(
        self,
        student_policy: torch.Tensor,     # [B, 4096] logits (masked, -inf for illegal)
        student_value: torch.Tensor,       # [B]
        hard_policy_target: torch.Tensor,  # [B] move indices
        hard_value_target: torch.Tensor,   # [B]
        has_teacher: torch.Tensor,         # [B] bool
        teacher_policy: Optional[torch.Tensor] = None,   # [B, 4096]
        teacher_value: Optional[torch.Tensor] = None,     # [B]
        leela_policy: Optional[torch.Tensor] = None,      # [B, 4096]
        leela_value: Optional[torch.Tensor] = None,        # [B]
    ) -> Dict[str, torch.Tensor]:
        """
        Compute combined distillation loss.

        student_policy is raw masked logits (illegal moves = -inf).
        F.cross_entropy / F.log_softmax handle this correctly.
        """
        B = student_policy.size(0)
        device = student_policy.device
        student_logits = student_policy.view(B, -1)  # [B, 4096]
        losses = {}

        # ── Hard targets (always available) ──
        hard_policy_loss = F.cross_entropy(student_logits, hard_policy_target)
        hard_value_loss = F.mse_loss(student_value, hard_value_target)
        losses["hard_policy"] = hard_policy_loss
        losses["hard_value"] = hard_value_loss

        total = self.alpha * (hard_policy_loss + hard_value_loss)

        # ── Soft targets from Stockfish (where available) ──
        if teacher_policy is not None and has_teacher.any():
            # ONLY compute KL-div on teacher samples to avoid NaN from
            # zero teacher targets: 0 * log(0) = 0 * (-inf) = NaN
            teacher_idx = has_teacher.nonzero(as_tuple=True)[0]
            n_teacher = teacher_idx.numel()

            T = self.temperature
            tp = teacher_policy.to(device)[teacher_idx]           # [N_t, 4096]
            sl = student_logits[teacher_idx]                       # [N_t, 4096]

            student_soft = F.log_softmax(sl / T, dim=-1)           # [N_t, 4096]
            # Mask illegal moves in teacher to match student's -inf positions.
            # Without this, clamp(min=1e-8) gives 1e-8 for illegal moves,
            # causing 1e-8 * (log(1e-8) - (-inf)) = inf in kl_div → NaN grads.
            legal_mask = sl.gt(-1e9)                                # [N_t, 4096]
            teacher_soft = tp.masked_fill(~legal_mask, 0.0)
            teacher_soft = teacher_soft / teacher_soft.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            teacher_soft.clamp_(min=1e-8).masked_fill_(~legal_mask, 0.0)

            # KL(teacher || student) — illegal positions contribute 0
            kl_per_sample = F.kl_div(
                student_soft, teacher_soft, reduction='none'
            ).masked_fill(~legal_mask, 0.0).sum(dim=-1)             # [N_t]
            soft_policy_loss = kl_per_sample.mean()

            losses["soft_policy_sf"] = soft_policy_loss
            total = total + self.beta * soft_policy_loss

        if teacher_value is not None and has_teacher.any():
            teacher_idx = has_teacher.nonzero(as_tuple=True)[0]
            tv = teacher_value.to(device)[teacher_idx]
            sv = student_value[teacher_idx]

            soft_value_loss = F.mse_loss(sv, tv)

            losses["soft_value_sf"] = soft_value_loss
            total = total + self.gamma * soft_value_loss

        # ── Leela Chess Zero targets (optional) ──
        if leela_policy is not None:
            lp = leela_policy.to(device)
            leela_valid = lp.sum(dim=-1) > 0  # [B] bool
            if leela_valid.any():
                leela_idx = leela_valid.nonzero(as_tuple=True)[0]
                T = self.temperature
                sl = student_logits[leela_idx]
                lp_sel = lp[leela_idx]

                student_soft = F.log_softmax(sl / T, dim=-1)
                legal_mask = sl.gt(-1e9)                            # [N_l, 4096]
                leela_soft = lp_sel.masked_fill(~legal_mask, 0.0)
                leela_soft = leela_soft / leela_soft.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                leela_soft.clamp_(min=1e-8).masked_fill_(~legal_mask, 0.0)

                kl_per_sample = F.kl_div(
                    student_soft, leela_soft, reduction='none'
                ).masked_fill(~legal_mask, 0.0).sum(dim=-1)
                leela_loss = kl_per_sample.mean()

                losses["soft_policy_lc0"] = leela_loss
                total = total + self.delta * leela_loss

        losses["total"] = total
        return losses


# ═══════════════════════════════════════════════════════════════════════
#  Distillation Trainer
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class DistillationConfig:
    """Configuration for knowledge distillation training."""

    # Engine paths
    stockfish_path: Optional[str] = None
    leela_onnx_path: Optional[str] = None

    # Stockfish settings
    sf_depth: int = 10           # Higher = stronger but slower (was 16; 10 is ~4x faster)
    sf_top_k: int = 5            # Number of top moves
    sf_threads: int = 2
    sf_hash_mb: int = 256

    # Training
    epochs: int = 30
    batch_size: int = 128        # Larger batch → better GPU utilization (was 32)
    lr: float = 3e-4
    weight_decay: float = 1e-5
    grad_clip: float = 1.0

    # Loss weights
    alpha: float = 0.3           # Hard targets
    beta: float = 0.4            # Stockfish soft policy
    gamma: float = 0.2           # Stockfish soft value
    delta: float = 0.1           # Leela soft policy
    temperature: float = 2.0

    # Data
    sample_rate: float = 0.3     # % of positions to annotate with engine
    min_elo: int = 2000
    temporal_window: int = 8
    max_games: int = 0

    # Parallel annotation
    n_annotation_workers: int = 4      # Number of parallel Stockfish engines
    max_positions: int = 100000        # Max positions to annotate
    annotation_cache: str = ""         # Path to reuse cached annotations

    # Logging
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint_dir: str = "checkpoints"
    log_interval: int = 50
    save_interval: int = 5


class DistillationTrainer:
    """
    Knowledge Distillation trainer — Phase 0 (before standard Phase 1).

    Architecture: 2-phase pipeline for maximum GPU utilization.
      Phase A (CPU, once):  Parallel Stockfish annotation → cache to disk
      Phase B (GPU, fast):  Train from cached data with multi-worker DataLoader

    Old pipeline:  [Stockfish 1.2s] → [GPU 20ms] → [Stockfish 1.2s] ...  = 1.5% GPU
    New pipeline:  [DataLoader workers load cache] → [GPU 20ms continuously]  = 80%+ GPU
    """

    def __init__(
        self,
        model: ChessGNNModel,
        config: DistillationConfig,
    ):
        self.model = model
        self.config = config
        self.device = torch.device(config.device)

        # Loss function
        self.criterion = DistillationLoss(
            alpha=config.alpha,
            beta=config.beta,
            gamma=config.gamma,
            delta=config.delta,
            temperature=config.temperature,
        )

        # Optimizer — Phase 1 parameters (GNN + ST + Policy/Value)
        self.optimizer = torch.optim.AdamW(
            model.phase1_parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=max(config.epochs // 3, 1),
            T_mult=2,
            eta_min=config.lr * 0.01,
        )

        # AMP scaler
        self._use_amp = self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self._use_amp)

        # CUDA stream for async transfer
        self._transfer_stream = (
            torch.cuda.Stream() if self.device.type == "cuda" else None
        )

    def _annotate_or_load_cache(self, pgn_paths: List[str]) -> str:
        """Annotate PGNs with parallel Stockfish or load existing cache."""
        cache_path = self.config.annotation_cache
        if cache_path and os.path.isfile(cache_path):
            logger.info(f"Using cached annotations: {cache_path}")
            return cache_path

        # Generate cache path from PGN hash
        if not cache_path:
            ckpt_dir = Path(self.config.checkpoint_dir)
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            cache_path = str(ckpt_dir / "distill_annotations.pt")

        parallel_annotate_pgn(
            pgn_paths=pgn_paths,
            output_path=cache_path,
            stockfish_path=self.config.stockfish_path,
            depth=self.config.sf_depth,
            top_k=self.config.sf_top_k,
            n_workers=self.config.n_annotation_workers,
            max_positions=self.config.max_positions,
            sample_rate=self.config.sample_rate,
            min_elo=self.config.min_elo,
            temporal_window=self.config.temporal_window,
            sf_threads_per_worker=max(1, self.config.sf_threads),
            sf_hash_per_worker=max(1, self.config.sf_hash_mb),
        )
        return cache_path

    def create_dataloader(self, pgn_paths: List[str]) -> DataLoader:
        """
        Create high-throughput DataLoader from cached annotations.

        No Stockfish during training → num_workers > 0, pin_memory=True,
        persistent_workers=True for maximum GPU feeding speed.
        """
        cache_path = self._annotate_or_load_cache(pgn_paths)
        dataset = CachedDistillationDataset(cache_path)

        n_workers = min(4, os.cpu_count() or 1)
        return DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            collate_fn=distillation_collate_fn,
            num_workers=n_workers,
            pin_memory=self.device.type == "cuda",
            persistent_workers=n_workers > 0,
            drop_last=True,
        )

    def create_dataloader_from_cache(self, cache_path: str) -> DataLoader:
        """Create DataLoader directly from a pre-annotated .pt file."""
        dataset = CachedDistillationDataset(cache_path)
        n_workers = min(4, os.cpu_count() or 1)
        return DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            collate_fn=distillation_collate_fn,
            num_workers=n_workers,
            pin_memory=self.device.type == "cuda",
            persistent_workers=n_workers > 0,
            drop_last=True,
        )

    def create_dataloader_from_shards(self, shards_dir: str) -> DataLoader:
        """
        Create DataLoader from a sharded dataset directory.

        ShardedDistillationDataset loads one shard at a time (not thread-safe),
        so num_workers MUST be 0. Prefetching is handled by multiprocessing pin_memory.
        """
        dataset = ShardedDistillationDataset(shards_dir)
        return DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=False,          # shuffle within-shard via shuffle_shards()
            collate_fn=distillation_collate_fn,
            num_workers=0,          # ShardedDataset is single-process only
            pin_memory=self.device.type == "cuda",
            persistent_workers=False,
            drop_last=True,
        )

    def _to_device(self, batch: Dict) -> Dict:
        """Move batch tensors to GPU with non-blocking transfers."""
        nb = self.device.type == "cuda"
        moved = {}
        moved["graph_seq"] = [g.to(self.device, non_blocking=nb) for g in batch["graph_seq"]]
        for key in ("legal_mask", "policy_target", "value_target", "has_teacher"):
            moved[key] = batch[key].to(self.device, non_blocking=nb)
        for key in ("teacher_policy", "teacher_value", "leela_policy", "leela_value"):
            if batch.get(key) is not None:
                moved[key] = batch[key].to(self.device, non_blocking=nb)
        return moved

    def train_step(self, batch: Dict) -> Dict[str, float]:
        """Single distillation training step with AMP + optimized GPU transfer."""
        self.model.train()

        # Non-blocking transfer
        batch = self._to_device(batch)

        # Sync before compute if using CUDA
        if self.device.type == "cuda":
            torch.cuda.current_stream().synchronize()

        # Forward pass with AMP
        with torch.amp.autocast("cuda", enabled=self._use_amp):
            out = self.model.forward_phase1(batch["graph_seq"], batch["legal_mask"])

            B = batch["policy_target"].size(0)
            student_policy = out["policy"].view(B, -1)
            student_value = out["value"].squeeze(-1)

            # Compute distillation loss
            losses = self.criterion(
                student_policy=student_policy,
                student_value=student_value,
                hard_policy_target=batch["policy_target"],
                hard_value_target=batch["value_target"],
                has_teacher=batch["has_teacher"],
                teacher_policy=batch.get("teacher_policy"),
                teacher_value=batch.get("teacher_value"),
                leela_policy=batch.get("leela_policy"),
                leela_value=batch.get("leela_value"),
            )

        # Backward with scaler
        self.optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(losses["total"]).backward()
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(
            self.model.phase1_parameters(),
            self.config.grad_clip,
        )
        self.scaler.step(self.optimizer)
        self.scaler.update()

        # Accuracy
        with torch.no_grad():
            pred_move = student_policy.argmax(dim=-1)
            acc_top1 = (pred_move == batch["policy_target"]).float().mean().item()

            _, top5 = student_policy.topk(5, dim=-1)
            acc_top5 = (top5 == batch["policy_target"].unsqueeze(-1)).any(dim=-1).float().mean().item()

        metrics = {k: v.item() if torch.is_tensor(v) else v for k, v in losses.items()}
        metrics["policy_acc_top1"] = acc_top1
        metrics["policy_acc_top5"] = acc_top5
        metrics["teacher_ratio"] = batch["has_teacher"].float().mean().item()
        metrics["lr"] = self.optimizer.param_groups[0]["lr"]

        return metrics

    def train_epoch(self, dataloader: DataLoader, epoch: int = 0) -> Dict[str, float]:
        """Train one full epoch with detailed progress logging."""
        metrics_sum: Dict[str, float] = {}
        n_steps = 0
        epoch_start = time.time()

        try:
            total_batches = len(dataloader)
        except TypeError:
            total_batches = None

        for batch in dataloader:
            if not batch:
                continue

            step_metrics = self.train_step(batch)
            for k, v in step_metrics.items():
                metrics_sum[k] = metrics_sum.get(k, 0.0) + v
            n_steps += 1

            if n_steps % self.config.log_interval == 0:
                avg = {k: v / n_steps for k, v in metrics_sum.items()}
                elapsed = time.time() - epoch_start
                speed = n_steps / max(elapsed, 0.1)
                gpu_mem = (torch.cuda.memory_allocated() / 1e9
                           if self.device.type == "cuda" else 0)
                gpu_util = ""
                if self.device.type == "cuda":
                    try:
                        util = torch.cuda.utilization()
                        gpu_util = f" util={util}%"
                    except Exception:
                        pass
                progress = f"[{n_steps}/{total_batches}]" if total_batches else f"[{n_steps}]"
                eta = ""
                if total_batches and speed > 0:
                    remaining = (total_batches - n_steps) / speed
                    eta = f" ETA={remaining:.0f}s"
                logger.info(
                    f"  {progress} loss={avg['total']:.4f} "
                    f"hard_p={avg.get('hard_policy', 0):.4f} "
                    f"soft_p={avg.get('soft_policy_sf', 0):.4f} "
                    f"acc@1={avg['policy_acc_top1']:.3f} "
                    f"acc@5={avg['policy_acc_top5']:.3f} "
                    f"lr={avg.get('lr', 0):.2e} "
                    f"| {speed:.1f} batch/s GPU={gpu_mem:.1f}G{gpu_util}{eta}"
                )

        self.scheduler.step()

        epoch_elapsed = time.time() - epoch_start
        avg_metrics = {k: v / max(n_steps, 1) for k, v in metrics_sum.items()}
        avg_metrics["epoch_time_s"] = epoch_elapsed
        avg_metrics["batch_per_sec"] = n_steps / max(epoch_elapsed, 0.1)
        return avg_metrics

    def train(
        self,
        pgn_paths: List[str],
        eval_dataloader: Optional[DataLoader] = None,
        start_epoch: int = 0,
    ) -> List[Dict[str, float]]:
        """
        Full distillation training loop.

        Two-phase pipeline:
          Phase A: Parallel Stockfish annotation → .pt cache (runs once)
          Phase B: GPU training from cache (fast, multi-worker DataLoader)

        Args:
            pgn_paths: PGN files to train on
            start_epoch: Resume from this epoch (0 = fresh start)
        """
        self.model.to(self.device)
        dataloader = self.create_dataloader(pgn_paths)

        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True

        return self.train_from_dataloader(dataloader, start_epoch=start_epoch)

    def train_from_dataloader(
        self,
        dataloader: DataLoader,
        start_epoch: int = 0,
    ) -> List[Dict[str, float]]:
        """
        Train from an already-created DataLoader, supporting resume.

        Args:
            dataloader: DataLoader backed by CachedDistillationDataset
            start_epoch: Number of epochs already completed (skip them)
        """
        self.model.to(self.device)

        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True

        all_metrics = []
        best_acc = 0.0
        ckpt_dir = Path(self.config.checkpoint_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        remaining = self.config.epochs - start_epoch
        if remaining <= 0:
            logger.info("Training already complete (start_epoch >= total epochs).")
            return []

        logger.info("=" * 60)
        logger.info("  Knowledge Distillation Training (Phase 0)")
        logger.info(f"  Pipeline: Parallel annotate → Cached training")
        logger.info(f"  Device: {self.device}")
        if self.device.type == "cuda":
            logger.info(f"  GPU: {torch.cuda.get_device_name()}")
        logger.info(f"  Dataset: {len(dataloader.dataset):,} positions | Batch: {self.config.batch_size}")
        try:
            n_batches = len(dataloader)
            logger.info(f"  Batches/epoch: {n_batches}")
        except TypeError:
            n_batches = None
        logger.info(f"  Epochs: {start_epoch + 1}..{self.config.epochs} ({remaining} remaining)")
        logger.info(f"  LR: {self.config.lr} | Grad clip: {self.config.grad_clip}")
        logger.info(f"  Checkpoint dir: {ckpt_dir}")
        logger.info("=" * 60)

        training_start = time.time()

        for epoch in range(start_epoch + 1, self.config.epochs + 1):
            logger.info(f"\n{'─'*50}")
            logger.info(f"  Epoch {epoch}/{self.config.epochs}")
            logger.info(f"{'─'*50}")

            epoch_metrics = self.train_epoch(dataloader, epoch=epoch)
            all_metrics.append(epoch_metrics)

            acc = epoch_metrics.get("policy_acc_top1", 0)
            epoch_time = epoch_metrics.get("epoch_time_s", 0)
            batch_speed = epoch_metrics.get("batch_per_sec", 0)
            gpu_mem = (torch.cuda.memory_allocated() / 1e9
                       if self.device.type == "cuda" else 0)

            # Calculate ETA for remaining epochs
            elapsed_total = time.time() - training_start
            epochs_done = epoch - start_epoch
            avg_epoch_time = elapsed_total / max(epochs_done, 1)
            epochs_remaining = self.config.epochs - epoch
            eta_s = avg_epoch_time * epochs_remaining

            logger.info(
                f"  ✓ Epoch {epoch} complete: "
                f"loss={epoch_metrics['total']:.4f} "
                f"acc@1={acc:.3f} "
                f"acc@5={epoch_metrics.get('policy_acc_top5', 0):.3f} "
            )
            logger.info(
                f"    Time: {epoch_time:.0f}s ({batch_speed:.1f} batch/s) "
                f"| GPU: {gpu_mem:.1f}G "
                f"| ETA: {eta_s/60:.0f}min ({epochs_remaining} epochs left)"
            )

            # Save checkpoint (always includes optimizer + scheduler for resume)
            if epoch % self.config.save_interval == 0 or acc > best_acc:
                ckpt_path = ckpt_dir / f"distill_epoch_{epoch}.pt"
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'scheduler_state_dict': self.scheduler.state_dict(),
                    'metrics': epoch_metrics,
                }, ckpt_path)
                logger.info(f"  Checkpoint saved: {ckpt_path.name}")

                if acc > best_acc:
                    best_acc = acc
                    best_path = ckpt_dir / "distill_best.pt"
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': self.model.state_dict(),
                        'metrics': epoch_metrics,
                    }, best_path)
                    logger.info(f"  New best acc@1: {best_acc:.3f}")

        logger.info(f"\nDistillation complete. Best acc@1: {best_acc:.3f}")
        return all_metrics

    def close(self):
        """Cleanup (no persistent engines in new pipeline)."""
        pass


# ═══════════════════════════════════════════════════════════════════════
#  Pre-annotated Dataset (for offline distillation)
# ═══════════════════════════════════════════════════════════════════════

class PreAnnotatedDataset(IterableDataset):
    """
    Load pre-computed teacher annotations from a .pt file.

    Useful when you want to run Stockfish offline once and reuse
    the annotations across multiple training runs.

    File format: list of dicts with keys matching DistillationDataset output.
    """

    def __init__(
        self,
        annotation_path: str,
        temporal_window: int = 8,
        shuffle: bool = True,
    ):
        super().__init__()
        self.annotation_path = annotation_path
        self.T = temporal_window
        self.shuffle = shuffle

    def __iter__(self):
        import random
        data = torch.load(self.annotation_path, weights_only=False)
        if self.shuffle:
            random.shuffle(data)
        for sample in data:
            yield sample


def annotate_pgn_offline(
    pgn_paths: List[str],
    output_path: str,
    stockfish_path: Optional[str] = None,
    depth: int = 16,
    top_k: int = 5,
    max_positions: int = 100000,
    sample_rate: float = 1.0,
    min_elo: int = 2000,
    temporal_window: int = 8,
) -> int:
    """
    Pre-annotate PGN positions with Stockfish and save to disk.

    This is useful for creating a reusable training dataset
    without running Stockfish during training.

    Returns number of annotated positions.
    """
    import random

    teacher = StockfishTeacher(
        stockfish_path=stockfish_path,
        depth=depth,
        top_k=top_k,
    )

    annotations = []
    positions_done = 0

    logger.info(f"Annotating PGN files with Stockfish (depth={depth})...")

    for pgn_path in pgn_paths:
        if not os.path.isfile(pgn_path):
            continue

        with open(pgn_path, encoding="utf-8", errors="ignore") as f:
            while positions_done < max_positions:
                game = chess.pgn.read_game(f)
                if game is None:
                    break

                if min_elo > 0:
                    try:
                        w_elo = int(game.headers.get("WhiteElo", "0"))
                        b_elo = int(game.headers.get("BlackElo", "0"))
                        if min(w_elo, b_elo) < min_elo:
                            continue
                    except ValueError:
                        continue

                result_str = game.headers.get("Result", "*")
                if result_str == "*":
                    continue

                board = game.board()
                history: List[ChessGraph] = []

                for move in game.mainline_moves():
                    graph = board_to_graph(board)
                    history.append(graph)

                    if len(history) >= temporal_window:
                        if random.random() < sample_rate:
                            seq = history[-temporal_window:]
                            mask = legal_moves_mask(board)
                            policy_idx = move_to_index(move)
                            game_value = _game_result_value(result_str, board.turn)

                            try:
                                sf_result = teacher.evaluate(board)
                                annotations.append({
                                    "graph_seq": seq,
                                    "legal_mask": mask,
                                    "policy_target": policy_idx,
                                    "value_target": game_value,
                                    "has_teacher": True,
                                    "teacher_value": sf_result["value"],
                                    "teacher_policy": sf_result["soft_policy"],
                                })
                                positions_done += 1

                                if positions_done % 1000 == 0:
                                    logger.info(
                                        f"  Annotated {positions_done} positions..."
                                    )

                            except Exception as e:
                                logger.debug(f"Stockfish eval failed: {e}")

                    board.push(move)

                    if positions_done >= max_positions:
                        break

    teacher.close()

    # Save
    torch.save(annotations, output_path)
    logger.info(
        f"Saved {len(annotations)} annotated positions to {output_path}"
    )
    return len(annotations)


# ═══════════════════════════════════════════════════════════════════════
#  Parallel Stockfish Annotation (N workers in threads)
# ═══════════════════════════════════════════════════════════════════════

class _WorkerEngine:
    """One Stockfish engine per thread (thread-local wrapper)."""

    def __init__(self, sf_path: str, depth: int, top_k: int,
                 threads: int = 1, hash_mb: int = 64):
        import chess.engine
        self.depth = depth
        self.top_k = top_k
        self._engine = chess.engine.SimpleEngine.popen_uci(sf_path)
        self._engine.configure({"Threads": threads, "Hash": hash_mb})

    def evaluate(self, fen: str):
        """Evaluate a FEN string. Returns (value, soft_policy, top_moves)."""
        import chess.engine as ce
        board = chess.Board(fen)
        n_legal = len(list(board.legal_moves))
        if n_legal == 0:
            return None

        results = self._engine.analyse(
            board,
            ce.Limit(depth=self.depth),
            multipv=min(self.top_k, n_legal),
        )
        if not isinstance(results, list):
            results = [results]

        top_moves = []
        for info in results:
            move = info.get("pv", [None])[0]
            score = info.get("score")
            if move is not None and score is not None:
                cp = score.relative.score(mate_score=10000)
                if cp is None:
                    cp = 10000 if score.relative.is_mate() else -10000
                top_moves.append((move, cp))

        if not top_moves:
            return None

        cp_score = top_moves[0][1]
        value = math.tanh(cp_score * 0.004)

        # Soft policy
        policy = torch.zeros(4096)
        scores = torch.tensor([cp for _, cp in top_moves], dtype=torch.float)
        probs = F.softmax(scores / 100.0, dim=0)
        for (move, _), prob in zip(top_moves, probs):
            idx = move_to_index(move)
            policy[idx] = prob.item()

        return value, policy, top_moves

    def close(self):
        self._engine.quit()


def parallel_annotate_pgn(
    pgn_paths: List[str],
    output_path: str,
    stockfish_path: Optional[str] = None,
    depth: int = 10,
    top_k: int = 5,
    n_workers: int = 4,
    max_positions: int = 100000,
    sample_rate: float = 1.0,
    min_elo: int = 2000,
    temporal_window: int = 8,
    sf_threads_per_worker: int = 1,
    sf_hash_per_worker: int = 64,
) -> int:
    """
    Pre-annotate PGN positions using N parallel Stockfish workers.

    Phase 1 (CPU parallel): Extract all positions + graph sequences from PGN
    Phase 2 (CPU parallel): Evaluate positions with N Stockfish engines
    Phase 3: Save results as .pt for fast training

    With n_workers=4 and depth=10, this is ~4x faster than single-threaded.
    """
    import random

    if not (0.0 <= sample_rate <= 1.0):
        raise ValueError(f"sample_rate must be in [0, 1], got {sample_rate}")


    if stockfish_path is None:
        stockfish_path = StockfishTeacher(stockfish_path=None).stockfish_path

    # ── Phase 1: Extract positions (single-threaded, fast) ──────────
    logger.info(f"[Annotate] Phase 1/3: Extracting positions from {len(pgn_paths)} PGN files...")
    logger.info(
        f"  min_elo={min_elo}, temporal_window={temporal_window}, "
        f"sample_rate={sample_rate:.3f}, max_positions={max_positions:,}"
    )
    positions = []  # List of (fen, graph_seq, legal_mask, policy_idx, game_value)

    for pgn_idx, pgn_path in enumerate(pgn_paths):
        if not os.path.isfile(pgn_path):
            logger.warning(f"  File not found, skipping: {pgn_path}")
            continue
        file_size_mb = os.path.getsize(pgn_path) / 1e6
        if file_size_mb < 0.001:
            logger.info(f"  [{pgn_idx+1}/{len(pgn_paths)}] {Path(pgn_path).name} — EMPTY, skipping")
            continue
        n_before = len(positions)
        n_games_file = 0
        n_skipped = 0
        logger.info(
            f"  [{pgn_idx+1}/{len(pgn_paths)}] Reading {Path(pgn_path).name} "
            f"({file_size_mb:.1f} MB) — positions so far: {len(positions):,}/{max_positions:,}"
        )
        with open(pgn_path, encoding="utf-8", errors="ignore") as f:
            while len(positions) < max_positions:
                game = chess.pgn.read_game(f)
                if game is None:
                    break

                if min_elo > 0:
                    try:
                        w_elo = int(game.headers.get("WhiteElo", "0"))
                        b_elo = int(game.headers.get("BlackElo", "0"))
                        if min(w_elo, b_elo) < min_elo:
                            n_skipped += 1
                            continue
                    except ValueError:
                        n_skipped += 1
                        continue

                result_str = game.headers.get("Result", "*")
                if result_str == "*":
                    n_skipped += 1
                    continue

                n_games_file += 1
                board = game.board()
                history: List[ChessGraph] = []

                for move in game.mainline_moves():
                    graph = board_to_graph(board)
                    history.append(graph)

                    if len(history) >= temporal_window:
                        if sample_rate >= 1.0 or random.random() <= sample_rate:
                            seq = [g for g in history[-temporal_window:]]
                            mask = legal_moves_mask(board)
                            policy_idx = move_to_index(move)
                            game_value = _game_result_value(result_str, board.turn)
                            fen = board.fen()

                            positions.append((fen, seq, mask, policy_idx, game_value))
                            if len(positions) >= max_positions:
                                break

                    board.push(move)

                # Intra-file progress every 500 games
                if n_games_file % 500 == 0:
                    n_new = len(positions) - n_before
                    logger.info(
                        f"    {n_games_file} games processed, "
                        f"+{n_new} positions (total: {len(positions):,}/{max_positions:,})"
                    )

        n_new = len(positions) - n_before
        logger.info(
            f"  [{pgn_idx+1}/{len(pgn_paths)}] Done: {n_games_file} games, "
            f"+{n_new} positions, {n_skipped} skipped [total: {len(positions):,}/{max_positions:,}]"
        )

    logger.info(f"[Annotate] Phase 1 done: {len(positions):,} positions extracted")
    if not positions:
        torch.save([], output_path)
        return 0

    # ── Phase 2: Parallel Stockfish evaluation ──────────────────────
    logger.info(f"[Annotate] Phase 2/3: Evaluating {len(positions):,} positions with {n_workers} Stockfish workers (depth={depth})...")
    logger.info(f"  Estimated time: ~{len(positions) * 0.05 / n_workers:.0f}s (varies with depth)")

    engines = []
    for _ in range(n_workers):
        engines.append(_WorkerEngine(
            stockfish_path, depth, top_k,
            threads=sf_threads_per_worker,
            hash_mb=sf_hash_per_worker,
        ))

    # Distribute FENs across engines
    fens = [p[0] for p in positions]
    results_map = [None] * len(fens)
    done_count = [0]
    lock = threading.Lock()

    def _eval_batch(worker_id: int, indices: List[int]):
        engine = engines[worker_id]
        for idx in indices:
            try:
                result = engine.evaluate(fens[idx])
                results_map[idx] = result
            except Exception as e:
                logger.debug(f"Worker {worker_id} failed on idx {idx}: {e}")
            with lock:
                done_count[0] += 1
                d = done_count[0]
                if d % 200 == 0 or d == len(fens):
                    elapsed_so_far = time.time() - t0
                    speed = d / max(elapsed_so_far, 0.1)
                    remaining = (len(fens) - d) / max(speed, 0.1)
                    logger.info(
                        f"  [Annotate] {d:,}/{len(fens):,} evaluated "
                        f"({d*100/len(fens):.0f}%) "
                        f"[{speed:.0f} pos/s, ETA {remaining:.0f}s]"
                    )

    # Split indices across workers
    chunks = [list(range(i, len(fens), n_workers)) for i in range(n_workers)]
    threads = []
    t0 = time.time()
    for wid, chunk in enumerate(chunks):
        t = threading.Thread(target=_eval_batch, args=(wid, chunk), daemon=True)
        t.start()
        threads.append(t)
    for t in threads:
        t.join()

    elapsed = time.time() - t0
    n_success = sum(1 for r in results_map if r is not None)
    logger.info(f"[Annotate] Phase 2 done in {elapsed:.1f}s ({len(fens)/max(elapsed,1):.0f} pos/s)")
    logger.info(f"  Success: {n_success:,}/{len(fens):,} ({n_success*100/max(len(fens),1):.1f}%)")

    # Close engines
    for eng in engines:
        try:
            eng.close()
        except Exception:
            pass

    # ── Phase 3: Build annotations ──────────────────────────────────
    logger.info(f"[Annotate] Phase 3/3: Building annotation cache...")
    annotations = []
    for i, (fen, seq, mask, policy_idx, game_value) in enumerate(positions):
        sample = {
            "graph_seq": seq,
            "legal_mask": mask,
            "policy_target": policy_idx,
            "value_target": game_value,
            "has_teacher": False,
        }
        sf = results_map[i]
        if sf is not None:
            value, policy, _ = sf
            sample["has_teacher"] = True
            sample["teacher_value"] = value
            sample["teacher_policy"] = policy
        annotations.append(sample)

    torch.save(annotations, output_path)
    n_with_teacher = sum(1 for a in annotations if a['has_teacher'])
    file_size_mb = os.path.getsize(output_path) / 1e6
    logger.info(f"[Annotate] Saved {len(annotations):,} positions → {output_path} ({file_size_mb:.1f} MB)")
    logger.info(f"  With teacher: {n_with_teacher:,} ({n_with_teacher*100/max(len(annotations),1):.0f}%)")
    return len(annotations)


# ═══════════════════════════════════════════════════════════════════════
#  Cached Distillation Dataset (map-style, multi-worker, fast)
# ═══════════════════════════════════════════════════════════════════════

class CachedDistillationDataset(Dataset):
    """
    Map-style dataset that loads pre-annotated positions from .pt file.

    Data is stored in a small number of large contiguous tensors placed in
    shared memory.  On Windows (spawn-based DataLoader workers) this means
    the OS shared-memory region is created **once per tensor** instead of
    once per individual tensor field, which previously required O(N*T)
    kernel calls and could take many minutes for large caches.

    Unlike IterableDataset:
      - Supports num_workers > 0 (no Stockfish in data loader)
      - Supports shuffling via DataLoader's sampler
      - Known length → proper progress bars and epoch boundaries
      - GPU gets batches as fast as DataLoader can collate them
    """

    def __init__(self, annotation_path: str):
        super().__init__()
        logger.info(f"Loading cached annotations from {annotation_path}...")
        # Ensure ChessGraph is resolvable during unpickling.
        # Caches annotated on a plain script have ChessGraph registered under
        # '__main__'; inject it there so pickle.find_class() succeeds.
        import sys as _sys
        from chessgnn.graph_representation import ChessGraph as _ChessGraph
        _main = _sys.modules.get("__main__")
        _injected = False
        if _main is not None and not hasattr(_main, "ChessGraph"):
            _main.ChessGraph = _ChessGraph
            _injected = True
        try:
            raw: List[Dict] = torch.load(annotation_path, weights_only=False)
        finally:
            if _injected and _main is not None:
                try:
                    delattr(_main, "ChessGraph")
                except AttributeError:
                    pass
        N = len(raw)
        if N == 0:
            raise ValueError("Empty annotation cache")
        
        T = len(raw[0]["graph_seq"])
           

        # ── Build columnar storage ─────────────────────────────────
        # Flatten all graphs in row-major order: sample i, step t → index i*T+t
        logger.info(f"  Building columnar storage...")
        all_graphs: List[ChessGraph] = [g for s in raw for g in s["graph_seq"]]  # N*T items

        # Fixed-size per-graph: node_features [N*T, 64, D_node]
        self._node_features = torch.stack([g.node_features for g in all_graphs])

        # Variable-size per-graph: edges stored flat with a prefix-sum offset array
        edge_counts = torch.tensor(
            [g.edge_index.shape[1] for g in all_graphs], dtype=torch.int32
        )  # [N*T]
        self._edge_offsets = torch.zeros(N * T + 1, dtype=torch.int64)
        self._edge_offsets[1:] = torch.cumsum(edge_counts.to(torch.int64), 0)
        self._edge_counts = edge_counts
        self._edge_index    = torch.cat([g.edge_index    for g in all_graphs], dim=1)  # [2, total_E]
        self._edge_features = torch.cat([g.edge_features for g in all_graphs], dim=0)  # [total_E, D_edge]
        self._edge_types    = torch.cat([g.edge_types    for g in all_graphs], dim=0)  # [total_E]

        del all_graphs  # free intermediate list before stacking per-sample data

        # Per-sample tensors
        self._legal_masks     = torch.stack([s["legal_mask"] for s in raw])
        self._policy_targets  = torch.tensor([s["policy_target"] for s in raw], dtype=torch.long)
        self._value_targets   = torch.tensor([float(s["value_target"]) for s in raw], dtype=torch.float32)
        self._has_teacher     = torch.tensor([s.get("has_teacher", False) for s in raw], dtype=torch.bool)

        # Teacher data stored for all samples; zeros where there is no teacher
        self._teacher_values  = torch.tensor(
            [float(s.get("teacher_value", 0.0)) for s in raw], dtype=torch.float32
        )
        self._teacher_policies = torch.stack([
            s["teacher_policy"] if s.get("has_teacher") else torch.zeros(4096)
            for s in raw
        ])

        del raw  # free original list now that all data is in tensors

        # ── Move to shared memory — one syscall per tensor, not per sample ──
        _shared = [
            self._node_features, self._edge_offsets, self._edge_counts,
            self._edge_index, self._edge_features, self._edge_types,
            self._legal_masks, self._policy_targets, self._value_targets,
            self._has_teacher, self._teacher_values, self._teacher_policies,
        ]
        logger.info(f"  Moving tensors to shared memory for zero-copy multiprocess access...")
        for t in _shared:
            t.share_memory_()
        logger.info(f"  {len(_shared)} tensors in shared memory.")

        self._N = N
        self._T = T

    def __len__(self) -> int:
        return self._N

    def __getitem__(self, idx: int) -> Dict:
        T = self._T
        g_start = idx * T
        graphs: List[ChessGraph] = []
        for t in range(T):
            gi = g_start + t
            es = int(self._edge_offsets[gi])
            ee = int(self._edge_offsets[gi + 1])
            graphs.append(ChessGraph(
                node_features=self._node_features[gi],
                edge_index=self._edge_index[:, es:ee],
                edge_features=self._edge_features[es:ee],
                edge_types=self._edge_types[es:ee],
            ))
        sample: Dict = {
            "graph_seq": graphs,
            "legal_mask": self._legal_masks[idx],
            "policy_target": int(self._policy_targets[idx]),
            "value_target": float(self._value_targets[idx]),
            "has_teacher": bool(self._has_teacher[idx]),
        }
        if self._has_teacher[idx]:
            sample["teacher_value"] = float(self._teacher_values[idx])
            sample["teacher_policy"] = self._teacher_policies[idx]
        return sample


def _teacher_policy_from_moves(teacher_moves: List[Tuple[int, float]]) -> torch.Tensor:
    policy = torch.zeros(4096, dtype=torch.float32)
    for move_info in teacher_moves:
        if not isinstance(move_info, (tuple, list)) or len(move_info) != 2:
            continue
        idx, prob = move_info
        idx = int(idx)
        if 0 <= idx < 4096:
            policy[idx] = float(prob)

    total = float(policy.sum().item())
    if total > 0.0:
        policy = policy / total
    return policy


def _reconstruct_raw_graph_seq(sample: Dict[str, Any], temporal_window: int) -> List[ChessGraph]:
    # Compatibility path: allow already-materialized graph sequences.
    graph_seq = sample.get("graph_seq")
    if isinstance(graph_seq, list) and graph_seq and isinstance(graph_seq[0], ChessGraph):
        trimmed = graph_seq[-temporal_window:]
        if len(trimmed) < temporal_window:
            padding = [_empty_graph() for _ in range(temporal_window - len(trimmed))]
            return padding + trimmed
        return trimmed

    history_fens = sample.get("history_fens")
    if not history_fens:
        fen = sample.get("fen")
        if fen is None:
            raise ValueError("Sample is missing both 'history_fens' and 'fen'")
        history_fens = [fen]

    fens = history_fens[-temporal_window:]
    graphs = [board_to_graph(chess.Board(fen)) for fen in fens]
    if len(graphs) < temporal_window:
        padding = [_empty_graph() for _ in range(temporal_window - len(graphs))]
        graphs = padding + graphs
    return graphs


def _raw_sample_to_distill_item(sample: Dict[str, Any], temporal_window: int) -> Dict[str, Any]:
    graph_seq = _reconstruct_raw_graph_seq(sample, temporal_window)

    fen = sample.get("fen")
    if fen is None:
        history_fens = sample.get("history_fens")
        if not history_fens:
            raise ValueError("Sample is missing 'fen' and cannot infer legal moves")
        fen = history_fens[-1]

    board = chess.Board(fen)

    if "policy_target" not in sample:
        raise ValueError("Raw sample missing required key 'policy_target'")

    value_target = float(sample.get("value_target", 0.0))
    has_teacher = bool(sample.get("has_teacher", False))

    out: Dict[str, Any] = {
        "graph_seq": graph_seq,
        "legal_mask": legal_moves_mask(board),
        "policy_target": int(sample["policy_target"]),
        "value_target": value_target,
        "has_teacher": has_teacher,
    }

    if has_teacher:
        teacher_value = float(sample.get("teacher_value", value_target))

        if "teacher_policy" in sample:
            teacher_policy = sample["teacher_policy"]
            if not torch.is_tensor(teacher_policy):
                teacher_policy = torch.tensor(teacher_policy, dtype=torch.float32)
            teacher_policy = teacher_policy.reshape(-1).float()
            if teacher_policy.numel() != 4096:
                raise ValueError("teacher_policy must have 4096 elements")
        elif "teacher_moves" in sample:
            teacher_policy = _teacher_policy_from_moves(sample["teacher_moves"])
        else:
            raise ValueError(
                "Sample has has_teacher=True but missing teacher_policy/teacher_moves"
            )

        out["teacher_value"] = teacher_value
        out["teacher_policy"] = teacher_policy

    return out


class RawFENDistillationDataset(Dataset):
    """
    Map-style dataset for raw FEN annotations (no precomputed graph cache).

    Expected input schema per sample (from run_annotate_vastai.py):
      - fen: str
      - history_fens: List[str]
      - policy_target: int
      - value_target: float
      - has_teacher: bool (optional)
      - teacher_value: float (optional)
      - teacher_moves: List[(move_idx, prob)] (optional)

    Graph tensors are reconstructed on-the-fly in __getitem__ so CPU can
    process one sample/batch at a time and release temporary graph objects
    immediately after collation.
    """

    def __init__(self, annotation_path: str, temporal_window: int = 8, max_samples: int = 0):
        super().__init__()
        if temporal_window <= 0:
            raise ValueError(f"temporal_window must be > 0, got {temporal_window}")

        logger.info(f"Loading raw FEN annotations from {annotation_path}...")
        raw: List[Dict] = torch.load(annotation_path, map_location="cpu", weights_only=False)
        if not isinstance(raw, list) or len(raw) == 0:
            raise ValueError("Raw annotation file must contain a non-empty list")

        if max_samples > 0:
            raw = raw[:max_samples]

        first = raw[0]
        if "history_fens" not in first and "graph_seq" not in first:
            raise ValueError(
                "Raw annotation samples must include 'history_fens' (or 'graph_seq')"
            )

        self._samples = raw
        self._N = len(raw)
        self._T = temporal_window

        logger.info(
            f"RawFENDistillationDataset: {self._N:,} samples, "
            f"temporal_window={self._T}"
        )
        logger.info(
            "  Raw metadata is kept in RAM; graph tensors are reconstructed "
            "on-the-fly per sample/batch"
        )

    def __len__(self) -> int:
        return self._N

    def __getitem__(self, idx: int) -> Dict:
        return _raw_sample_to_distill_item(self._samples[idx], self._T)


class RawFENStreamingDataset(IterableDataset):
    """
    Iterable raw-FEN dataset optimized for multi-worker CPU preprocessing.

    Key behavior for large raw annotations:
      - keeps raw metadata in RAM once (parent process)
      - partitions indices across workers (no duplicated samples)
      - reconstructs graph_seq on-the-fly and yields mini-batches through DataLoader
      - supports chunk-level shuffling per epoch with bounded overhead

    This mode is designed for Linux/fork workers where RAM duplication is much
    lower than map-style random indexing.
    """

    def __init__(
        self,
        annotation_path: str,
        temporal_window: int = 8,
        max_samples: int = 0,
        chunk_size: int = 2048,
        shuffle_chunks: bool = True,
        seed: int = 42,
    ):
        super().__init__()
        if temporal_window <= 0:
            raise ValueError(f"temporal_window must be > 0, got {temporal_window}")
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be > 0, got {chunk_size}")

        logger.info(f"Loading raw FEN annotations for streaming from {annotation_path}...")
        raw: List[Dict] = torch.load(annotation_path, map_location="cpu", weights_only=False)
        if not isinstance(raw, list) or len(raw) == 0:
            raise ValueError("Raw annotation file must contain a non-empty list")

        if max_samples > 0:
            raw = raw[:max_samples]

        first = raw[0]
        if "history_fens" not in first and "graph_seq" not in first:
            raise ValueError(
                "Raw annotation samples must include 'history_fens' (or 'graph_seq')"
            )

        self._samples = raw
        self._N = len(raw)
        self._T = temporal_window
        self._chunk_size = int(chunk_size)
        self._shuffle_chunks = bool(shuffle_chunks)
        self._seed = int(seed)
        self._epoch = 0

        logger.info(
            f"RawFENStreamingDataset: {self._N:,} samples, temporal_window={self._T}, "
            f"chunk_size={self._chunk_size}, shuffle_chunks={self._shuffle_chunks}"
        )

    def __len__(self) -> int:
        return self._N

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def _iter_index_ranges(self) -> Iterator[Tuple[int, int, int, int]]:
        worker = get_worker_info()
        if worker is None:
            worker_id = 0
            num_workers = 1
            start, end = 0, self._N
        else:
            worker_id = worker.id
            num_workers = worker.num_workers
            per_worker = math.ceil(self._N / max(num_workers, 1))
            start = worker_id * per_worker
            end = min(start + per_worker, self._N)

        if start >= end:
            return

        chunk_ranges: List[Tuple[int, int]] = []
        for cs in range(start, end, self._chunk_size):
            ce = min(cs + self._chunk_size, end)
            chunk_ranges.append((cs, ce))

        if self._shuffle_chunks and chunk_ranges:
            rng = np.random.default_rng(self._seed + self._epoch * 997 + worker_id)
            rng.shuffle(chunk_ranges)

        for cs, ce in chunk_ranges:
            yield worker_id, num_workers, cs, ce

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        skipped = 0
        for worker_id, _num_workers, cs, ce in self._iter_index_ranges() or []:
            local_indices = list(range(cs, ce))
            if self._shuffle_chunks and len(local_indices) > 1:
                rng = np.random.default_rng(self._seed + self._epoch * 104729 + cs)
                rng.shuffle(local_indices)

            for idx in local_indices:
                try:
                    yield _raw_sample_to_distill_item(self._samples[idx], self._T)
                except Exception as exc:
                    skipped += 1
                    if skipped <= 3 and worker_id == 0:
                        logger.warning(f"Skipping malformed raw sample #{idx}: {exc}")

        if skipped > 0 and (get_worker_info() is None or get_worker_info().id == 0):
            logger.warning(f"RawFENStreamingDataset skipped {skipped} malformed samples")


class DistillationDataset(CachedDistillationDataset):
    """Backward-compatible alias for older imports."""


# ======================================================================
#  Sharded Distillation Dataset (for large caches that don't fit in RAM)
# ======================================================================

class ShardedDistillationDataset(Dataset):
    """
    Dataset that loads one shard at a time from a directory of .pt files.

    Designed for annotation caches too large to fit in RAM (e.g. 72GB).
    Each shard is a list of sample dicts identical to CachedDistillationDataset
    format.  Only ONE shard is resident in memory at any time.

    Directory structure (created by split_annotations.py):
        shards/
            meta.json
            shard_000.pt
            shard_001.pt
            ...

    Usage:
        dataset = ShardedDistillationDataset("shards/")
        # Use with num_workers=0 to avoid multi-process shard conflicts
        loader = DataLoader(dataset, batch_size=96, shuffle=False,
                            collate_fn=distillation_collate_fn, num_workers=0)

        for epoch in range(n_epochs):
            dataset.shuffle_shards()  # re-order shards each epoch
            for batch in loader:
                ...
    """

    def __init__(self, shards_dir: str, max_samples: int = 0, preload_all: bool = False):
        """
        Args:
            shards_dir:  Directory containing meta.json + shard_*.pt files.
            max_samples: If > 0, expose only the first ``max_samples`` samples.
                         Useful for quick pipeline tests (e.g. max_samples=1000).
            preload_all: If True, load ALL shards into RAM at init (requires ~100-200GB RAM).
                         If False (default), lazy-load one shard at a time (memory-efficient).
        """
        super().__init__()
        import json

        self._shards_dir = shards_dir
        self._max_samples = max_samples
        meta_path = os.path.join(shards_dir, "meta.json")
        if not os.path.isfile(meta_path):
            raise FileNotFoundError(
                f"meta.json not found in {shards_dir}. "
                "Run split_annotations.py first."
            )

        with open(meta_path) as f:
            meta = json.load(f)

        self._total_samples = meta["total_samples"]
        self._T = meta["temporal_window"]
        self._shard_infos = meta["shards"]  # list of {filename, n_samples, ...}
        self._n_shards = len(self._shard_infos)

        # Build cumulative sample counts for global→(shard, local) mapping
        self._shard_order = list(range(self._n_shards))
        self._rebuild_offsets()

        # Current loaded shard state
        self._loaded_shard_idx: int = -1
        self._shard_node_features: Optional[torch.Tensor] = None
        self._shard_edge_offsets: Optional[torch.Tensor] = None
        self._shard_edge_counts: Optional[torch.Tensor] = None
        self._shard_edge_index: Optional[torch.Tensor] = None
        self._shard_edge_features: Optional[torch.Tensor] = None
        self._shard_edge_types: Optional[torch.Tensor] = None
        self._shard_legal_masks: Optional[torch.Tensor] = None
        self._shard_policy_targets: Optional[torch.Tensor] = None
        self._shard_value_targets: Optional[torch.Tensor] = None
        self._shard_has_teacher: Optional[torch.Tensor] = None
        self._shard_teacher_values: Optional[torch.Tensor] = None
        self._shard_teacher_policies: Optional[torch.Tensor] = None
        self._shard_N: int = 0

        self._preload_all = preload_all
        self._all_shards_data: Optional[List[Dict[str, torch.Tensor]]] = None

        logger.info(
            f"ShardedDistillationDataset: {self._total_samples:,} samples "
            f"across {self._n_shards} shards from {shards_dir}"
        )

        # Preload all shards into RAM if requested
        if self._preload_all:
            logger.info(f"Preloading ALL {self._n_shards} shards into RAM...")
            self._preload_all_shards()
            logger.info(f"Preload complete: {self._total_samples:,} samples in RAM")

    def _rebuild_offsets(self):
        """Build cumulative offsets based on current shard order."""
        self._cum_sizes = []
        total = 0
        for si in self._shard_order:
            total += self._shard_infos[si]["n_samples"]
            self._cum_sizes.append(total)

    def shuffle_shards(self, seed: Optional[int] = None):
        """Shuffle shard order. Call at the start of each epoch."""
        import random as _rng
        if seed is not None:
            _rng.seed(seed)
        _rng.shuffle(self._shard_order)
        self._rebuild_offsets()
        # Force reload on next access
        self._loaded_shard_idx = -1

    def __len__(self) -> int:
        n = self._total_samples
        if self._max_samples > 0:
            n = min(n, self._max_samples)
        return n

    def _global_to_shard_local(self, idx: int) -> Tuple[int, int]:
        """Map global index → (shard_order_position, local_index_within_shard)."""
        import bisect
        pos = bisect.bisect_right(self._cum_sizes, idx)
        if pos > 0:
            local = idx - self._cum_sizes[pos - 1]
        else:
            local = idx
        return pos, local

    def _load_shard(self, order_pos: int):
        """Load a shard into columnar tensors (same format as CachedDistillationDataset)."""
        import gc

        shard_idx = self._shard_order[order_pos]
        if self._loaded_shard_idx == shard_idx:
            return  # already loaded

        # Unload current shard
        self._shard_node_features = None
        self._shard_edge_offsets = None
        self._shard_edge_counts = None
        self._shard_edge_index = None
        self._shard_edge_features = None
        self._shard_edge_types = None
        self._shard_legal_masks = None
        self._shard_policy_targets = None
        self._shard_value_targets = None
        self._shard_has_teacher = None
        self._shard_teacher_values = None
        self._shard_teacher_policies = None
        gc.collect()

        # Load new shard
        info = self._shard_infos[shard_idx]
        shard_path = os.path.join(self._shards_dir, info["filename"])
        logger.info(f"Loading shard {shard_idx} ({info['filename']}, "
                    f"{info['n_samples']:,} samples) ...")

        # Inject ChessGraph for unpickling
        import sys as _sys
        _main = _sys.modules.get("__main__")
        _injected = False
        if _main is not None and not hasattr(_main, "ChessGraph"):
            _main.ChessGraph = ChessGraph
            _injected = True
        try:
            raw: List[Dict] = torch.load(shard_path, weights_only=False)
        finally:
            if _injected and _main is not None:
                try:
                    delattr(_main, "ChessGraph")
                except AttributeError:
                    pass

        N = len(raw)
        T = self._T

        # Build columnar storage (same as CachedDistillationDataset)
        all_graphs: List[ChessGraph] = [g for s in raw for g in s["graph_seq"]]
        self._shard_node_features = torch.stack([g.node_features for g in all_graphs])

        edge_counts = torch.tensor(
            [g.edge_index.shape[1] for g in all_graphs], dtype=torch.int32
        )
        self._shard_edge_offsets = torch.zeros(N * T + 1, dtype=torch.int64)
        self._shard_edge_offsets[1:] = torch.cumsum(edge_counts.to(torch.int64), 0)
        self._shard_edge_counts = edge_counts
        self._shard_edge_index = torch.cat([g.edge_index for g in all_graphs], dim=1)
        self._shard_edge_features = torch.cat([g.edge_features for g in all_graphs], dim=0)
        self._shard_edge_types = torch.cat([g.edge_types for g in all_graphs], dim=0)

        del all_graphs

        self._shard_legal_masks = torch.stack([s["legal_mask"] for s in raw])
        self._shard_policy_targets = torch.tensor(
            [s["policy_target"] for s in raw], dtype=torch.long
        )
        self._shard_value_targets = torch.tensor(
            [float(s["value_target"]) for s in raw], dtype=torch.float32
        )
        self._shard_has_teacher = torch.tensor(
            [s.get("has_teacher", False) for s in raw], dtype=torch.bool
        )
        self._shard_teacher_values = torch.tensor(
            [float(s.get("teacher_value", 0.0)) for s in raw], dtype=torch.float32
        )
        self._shard_teacher_policies = torch.stack([
            s["teacher_policy"] if s.get("has_teacher") else torch.zeros(4096)
            for s in raw
        ])

        del raw
        gc.collect()

        self._shard_N = N
        self._loaded_shard_idx = shard_idx
        logger.info(f"Shard {shard_idx} loaded: {N:,} samples")

    def _preload_all_shards(self):
        """
        Preload ALL shards into RAM at once (for high-RAM systems).

        Stores all shards in self._all_shards_data as a list of dicts,
        where each dict contains columnar tensors for one shard.
        """
        import gc
        import sys as _sys

        self._all_shards_data = []

        for shard_idx in range(self._n_shards):
            info = self._shard_infos[shard_idx]
            shard_path = os.path.join(self._shards_dir, info["filename"])
            logger.info(f"  Preloading shard {shard_idx+1}/{self._n_shards}: "
                       f"{info['filename']} ({info['n_samples']:,} samples)...")

            # Inject ChessGraph for unpickling (same as _load_shard)
            _main = _sys.modules.get("__main__")
            if _main and not hasattr(_main, "ChessGraph"):
                _main.ChessGraph = ChessGraph
                try:
                    raw = torch.load(shard_path, weights_only=False, map_location="cpu")
                finally:
                    try:
                        delattr(_main, "ChessGraph")
                    except AttributeError:
                        pass
            else:
                raw = torch.load(shard_path, weights_only=False, map_location="cpu")

            N = len(raw)
            T = self._T

            # Build columnar storage (same as _load_shard)
            all_graphs: List[ChessGraph] = [g for s in raw for g in s["graph_seq"]]
            node_features = torch.stack([g.node_features for g in all_graphs])

            edge_counts = torch.tensor(
                [g.edge_index.shape[1] for g in all_graphs], dtype=torch.int32
            )
            edge_offsets = torch.zeros(N * T + 1, dtype=torch.int64)
            edge_offsets[1:] = torch.cumsum(edge_counts.to(torch.int64), 0)
            edge_index = torch.cat([g.edge_index for g in all_graphs], dim=1)
            edge_features = torch.cat([g.edge_features for g in all_graphs], dim=0)
            edge_types = torch.cat([g.edge_types for g in all_graphs], dim=0)

            del all_graphs

            legal_masks = torch.stack([s["legal_mask"] for s in raw])
            policy_targets = torch.tensor([s["policy_target"] for s in raw], dtype=torch.long)
            value_targets = torch.tensor([float(s["value_target"]) for s in raw], dtype=torch.float32)
            has_teacher = torch.tensor([s.get("has_teacher", False) for s in raw], dtype=torch.bool)
            teacher_values = torch.tensor([float(s.get("teacher_value", 0.0)) for s in raw], dtype=torch.float32)
            teacher_policies = torch.stack([
                s["teacher_policy"] if s.get("has_teacher") else torch.zeros(4096)
                for s in raw
            ])

            del raw

            # Store shard data as dict
            self._all_shards_data.append({
                "node_features": node_features,
                "edge_offsets": edge_offsets,
                "edge_counts": edge_counts,
                "edge_index": edge_index,
                "edge_features": edge_features,
                "edge_types": edge_types,
                "legal_masks": legal_masks,
                "policy_targets": policy_targets,
                "value_targets": value_targets,
                "has_teacher": has_teacher,
                "teacher_values": teacher_values,
                "teacher_policies": teacher_policies,
                "n_samples": N,
            })

            gc.collect()

        logger.info(f"All {self._n_shards} shards preloaded into RAM")

    def __getitem__(self, idx: int) -> Dict:
        order_pos, local_idx = self._global_to_shard_local(idx)
        T = self._T

        if self._preload_all:
            # Preload mode: fetch from in-memory shards
            shard_idx = self._shard_order[order_pos]
            shard_data = self._all_shards_data[shard_idx]

            g_start = local_idx * T
            graphs: List[ChessGraph] = []
            for t in range(T):
                gi = g_start + t
                es = int(shard_data["edge_offsets"][gi])
                ee = int(shard_data["edge_offsets"][gi + 1])
                graphs.append(ChessGraph(
                    node_features=shard_data["node_features"][gi],
                    edge_index=shard_data["edge_index"][:, es:ee],
                    edge_features=shard_data["edge_features"][es:ee],
                    edge_types=shard_data["edge_types"][es:ee],
                ))

            sample: Dict = {
                "graph_seq": graphs,
                "legal_mask": shard_data["legal_masks"][local_idx],
                "policy_target": int(shard_data["policy_targets"][local_idx]),
                "value_target": float(shard_data["value_targets"][local_idx]),
                "has_teacher": bool(shard_data["has_teacher"][local_idx]),
            }
            if shard_data["has_teacher"][local_idx]:
                sample["teacher_value"] = float(shard_data["teacher_values"][local_idx])
                sample["teacher_policy"] = shard_data["teacher_policies"][local_idx]
            return sample

        else:
            # Lazy-load mode: load shard on-demand
            self._load_shard(order_pos)

            g_start = local_idx * T
            graphs: List[ChessGraph] = []
            for t in range(T):
                gi = g_start + t
                es = int(self._shard_edge_offsets[gi])
                ee = int(self._shard_edge_offsets[gi + 1])
                graphs.append(ChessGraph(
                    node_features=self._shard_node_features[gi],
                    edge_index=self._shard_edge_index[:, es:ee],
                    edge_features=self._shard_edge_features[es:ee],
                    edge_types=self._shard_edge_types[es:ee],
                ))

            sample: Dict = {
                "graph_seq": graphs,
                "legal_mask": self._shard_legal_masks[local_idx],
                "policy_target": int(self._shard_policy_targets[local_idx]),
                "value_target": float(self._shard_value_targets[local_idx]),
                "has_teacher": bool(self._shard_has_teacher[local_idx]),
            }
            if self._shard_has_teacher[local_idx]:
                sample["teacher_value"] = float(self._shard_teacher_values[local_idx])
                sample["teacher_policy"] = self._shard_teacher_policies[local_idx]
            return sample


# ======================================================================
#  V2: Full-Game Distillation Dataset
# ======================================================================

class FullGameDistillationDataset(IterableDataset):
    """
    Full-game distillation dataset for V2 parallel architecture.

    Yields entire games (all positions) instead of fixed windows.
    Teacher annotations are sampled for a fraction of positions per game.
    """

    def __init__(
        self,
        pgn_paths: List[str],
        teacher: StockfishTeacher,
        leela_teacher: Optional[LeelaTeacher] = None,
        max_seq_len: int = 256,
        min_elo: int = 0,
        max_games: int = 0,
        sample_rate: float = 0.3,
    ):
        super().__init__()
        self.pgn_paths = [str(p) for p in pgn_paths]
        self.max_seq_len = max_seq_len
        self.teacher = teacher
        self.leela_teacher = leela_teacher
        self.min_elo = min_elo
        self.max_games = max_games
        self.sample_rate = sample_rate

    def __iter__(self):
        import itertools
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None:
            per_worker = max(1, len(self.pgn_paths) // worker_info.num_workers)
            start = worker_info.id * per_worker
            paths = self.pgn_paths[start:start + per_worker]
        else:
            paths = self.pgn_paths

        games_yielded = 0
        for pgn_path in itertools.cycle(paths):
            if not os.path.isfile(pgn_path):
                continue
            for sample in self._process_pgn(pgn_path):
                yield sample
                games_yielded += 1
                if self.max_games > 0 and games_yielded >= self.max_games:
                    return

    def _process_pgn(self, pgn_path: str):
        import random

        with open(pgn_path, encoding="utf-8", errors="ignore") as f:
            while True:
                game = chess.pgn.read_game(f)
                if game is None:
                    break

                if self.min_elo > 0:
                    try:
                        w_elo = int(game.headers.get("WhiteElo", "0"))
                        b_elo = int(game.headers.get("BlackElo", "0"))
                        if min(w_elo, b_elo) < self.min_elo:
                            continue
                    except ValueError:
                        continue

                result_str = game.headers.get("Result", "*")
                if result_str == "*":
                    continue

                sample = self._game_to_sample(game, result_str)
                if sample is not None:
                    yield sample

    def _game_to_sample(self, game, result_str: str) -> Optional[Dict]:
        import random

        board = game.board()
        graphs: List[ChessGraph] = []
        legal_masks: List[torch.Tensor] = []
        policy_targets: List[int] = []
        value_targets: List[float] = []
        teacher_values: List[Optional[float]] = []
        teacher_policies: List[Optional[torch.Tensor]] = []
        has_teacher: List[bool] = []

        moves = list(game.mainline_moves())
        if len(moves) < 5:
            return None

        for i, move in enumerate(moves):
            if len(graphs) >= self.max_seq_len:
                break

            graph = board_to_graph(board)
            graphs.append(graph)

            mask = legal_moves_mask(board)
            legal_masks.append(mask)

            policy_idx = move_to_index(move)
            policy_targets.append(policy_idx)

            game_value = _game_result_value(result_str, board.turn)
            value_targets.append(game_value)

            # Teacher annotation (sampled)
            if random.random() < self.sample_rate:
                try:
                    sf_result = self.teacher.evaluate(board)
                    teacher_values.append(sf_result["value"])
                    teacher_policies.append(sf_result["soft_policy"])
                    has_teacher.append(True)
                except Exception:
                    teacher_values.append(None)
                    teacher_policies.append(None)
                    has_teacher.append(False)
            else:
                teacher_values.append(None)
                teacher_policies.append(None)
                has_teacher.append(False)

            board.push(move)

        seq_len = len(graphs)
        if seq_len < 5:
            return None

        return {
            "graphs": graphs,
            "legal_masks": torch.stack(legal_masks),               # [T, 64, 64]
            "policy_targets": torch.tensor(policy_targets, dtype=torch.long),
            "value_targets": torch.tensor(value_targets, dtype=torch.float32),
            "seq_len": seq_len,
            "teacher_values": teacher_values,
            "teacher_policies": teacher_policies,
            "has_teacher": has_teacher,
        }
