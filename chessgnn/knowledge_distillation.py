"""
Phase 0 — Teacher-Only Knowledge Distillation from Lichess Evaluation Data

This module has been simplified to train exclusively on Lichess chess-position-
evaluation parquet files. Each sample is a single FEN position with:
  - ``cp`` (centipawn score) → ``teacher_value = tanh(cp * 0.004)``
  - ``best_move`` (UCI) → one-hot ``teacher_policy`` at the move index

No Stockfish or Leela engines are needed. No game outcomes are used.

Legacy classes (StockfishTeacher, LeelaTeacher, PreAnnotatedDataset,
parallel_annotate_pgn, ShardedDistillationDataset, FullGameDistillationDataset,
etc.) have been removed.

CachedDistillationDataset has been restored for loading pre-annotated .pt
cache files produced by the Stockfish pipeline (kd_backup.py).
"""

from __future__ import annotations

import logging
import math
import os
import queue
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import chess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import (
    ConcatDataset,
    DataLoader,
    Dataset,
    IterableDataset,
    Subset,
    WeightedRandomSampler,
    get_worker_info,
)

try:
    import pyarrow.parquet as pq
    _HAS_PARQUET = True
except ImportError:
    _HAS_PARQUET = False
    pq = None  # type: ignore

from .graph_representation import ChessGraph, board_to_graph
from .data_pipeline import (
    index_to_move, move_to_index, legal_moves_mask, _empty_graph, _game_result_value,
    _batch_graphs,
)
from .model import ChessGNNModel

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════
#  StockfishTeacher, LeelaTeacher, _move_to_lc0_index — all removed
#  in Phase 0 cleanup. See git history for the old engine code.
# ═══════════════════════════════════════════════════════════════════════


def _legacy_distillation_collate_fn(batch: List[Dict]) -> Dict[str, object]:
    """Legacy fixed-length collate kept for reference; not used by loaders."""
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

    # Determine which keys are present in at least one sample
    has_policy_target = any("policy_target" in s for s in batch)
    has_value_target = any("value_target" in s for s in batch)
    has_teacher_key = any("has_teacher" in s for s in batch)

    required_keys = ["graph_seq", "legal_mask"]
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

    # Legal mask (always required)
    result["legal_mask"] = torch.stack([s["legal_mask"] for s in batch])

    # Standard targets (only if present to support teacher-only training)
    if has_policy_target:
        result["policy_target"] = torch.tensor(
            [s["policy_target"] for s in batch], dtype=torch.long
        )
    if has_value_target:
        result["value_target"] = torch.tensor(
            [s["value_target"] for s in batch], dtype=torch.float
        )

    # has_teacher: present if any sample has it; otherwise assume all True
    if has_teacher_key:
        has_teacher = torch.tensor(
            [s["has_teacher"] for s in batch], dtype=torch.bool
        )
    else:
        has_teacher = torch.ones(len(batch), dtype=torch.bool)
    result["has_teacher"] = has_teacher

    if has_teacher.any():
        missing_teacher = [
            i
            for i, sample in enumerate(batch)
            if sample.get("has_teacher", True) and (
                "teacher_value" not in sample or "teacher_policy" not in sample
            )
        ]
        if missing_teacher:
            raise ValueError(
                "Samples marked has_teacher=True must provide teacher_value and "
                f"teacher_policy. Missing at indices: {missing_teacher}"
            )

        # Teacher value: fill non-teacher samples with game value (if available) or 0
        teacher_values = []
        for s in batch:
            if s.get("has_teacher", True):
                teacher_values.append(s["teacher_value"])
            elif "value_target" in s:
                teacher_values.append(s["value_target"])
            else:
                teacher_values.append(0.0)
        result["teacher_value"] = torch.tensor(teacher_values, dtype=torch.float)

        # Teacher policy: fill non-teacher samples with zeros
        teacher_policies = []
        for s in batch:
            if s.get("has_teacher", True):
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

        # Leela targets (optional — removed in Phase 0 cleanup; kept for backward compat)
        pass

    return result


# ═══════════════════════════════════════════════════════════════════════
#  Threaded Prefetch DataLoader Wrapper
# ═══════════════════════════════════════════════════════════════════════

def _sample_bool(sample: Dict[str, Any], key: str, default: bool) -> bool:
    """Return a boolean sample flag while accepting tensor/list scalar values."""
    value = sample.get(key, default)
    if torch.is_tensor(value):
        return bool(value.item())
    return bool(value)


def _as_attention_mask(sample: Dict[str, Any], seq_len: int) -> torch.Tensor:
    """Build a per-sample attention mask for its unpadded graph sequence."""
    mask = sample.get("attention_mask")
    if mask is None:
        return torch.ones(seq_len, dtype=torch.bool)

    mask_t = torch.as_tensor(mask, dtype=torch.bool)
    if mask_t.numel() != seq_len:
        raise ValueError(
            f"attention_mask length {mask_t.numel()} does not match graph_seq length {seq_len}."
        )
    return mask_t.reshape(seq_len)


def distillation_collate_fn(batch: List[Dict]) -> Dict[str, object]:
    """Collate distillation samples with independent per-label masks.

    Supports mixing full-history cache samples (for example T=8) with static
    parquet samples (T=1). Shorter sequences are left-padded and
    ``attention_mask`` marks which positions are real.
    """
    if not batch:
        return {}

    if any("graph_seq" not in sample for sample in batch):
        raise ValueError("distillation_collate_fn requires 'graph_seq' in every sample")
    if any("legal_mask" not in sample for sample in batch):
        raise ValueError("distillation_collate_fn requires 'legal_mask' in every sample")

    sequence_lengths = [len(sample["graph_seq"]) for sample in batch]
    max_seq_len = max(sequence_lengths)

    padded_sequences: List[List[ChessGraph]] = []
    attention_masks: List[torch.Tensor] = []
    for sample, seq_len in zip(batch, sequence_lengths):
        seq = list(sample["graph_seq"])
        attn = _as_attention_mask(sample, seq_len)
        pad_len = max_seq_len - seq_len
        if pad_len > 0:
            seq = [_empty_graph() for _ in range(pad_len)] + seq
            attn = torch.cat([torch.zeros(pad_len, dtype=torch.bool), attn])
        padded_sequences.append(seq)
        attention_masks.append(attn)

    result: Dict[str, object] = {
        "graph_seq": [
            _batch_graphs([sample_seq[t] for sample_seq in padded_sequences])
            for t in range(max_seq_len)
        ],
        "attention_mask": torch.stack(attention_masks),
        "legal_mask": torch.stack([sample["legal_mask"] for sample in batch]),
        "source": [sample.get("source", "unknown") for sample in batch],
    }

    has_hard_policy = torch.tensor(
        [
            _sample_bool(sample, "has_hard_policy", "policy_target" in sample)
            for sample in batch
        ],
        dtype=torch.bool,
    )
    if has_hard_policy.any():
        result["policy_target"] = torch.tensor(
            [int(sample.get("policy_target", 0)) for sample in batch],
            dtype=torch.long,
        )
    result["has_hard_policy"] = has_hard_policy

    has_outcome = torch.tensor(
        [
            _sample_bool(sample, "has_outcome", "value_target" in sample)
            for sample in batch
        ],
        dtype=torch.bool,
    )
    if has_outcome.any():
        result["value_target"] = torch.tensor(
            [float(sample.get("value_target", 0.0)) for sample in batch],
            dtype=torch.float32,
        )
    result["has_outcome"] = has_outcome
    result["has_hard_value"] = has_outcome

    has_policy = torch.tensor(
        [
            _sample_bool(
                sample,
                "has_policy",
                bool(sample.get("has_teacher", False)) and "teacher_policy" in sample,
            )
            for sample in batch
        ],
        dtype=torch.bool,
    )
    if has_policy.any():
        missing = [
            i for i, sample in enumerate(batch)
            if has_policy[i] and "teacher_policy" not in sample
        ]
        if missing:
            raise ValueError(f"Samples marked has_policy=True are missing teacher_policy: {missing}")

        teacher_policies = []
        for sample, has_label in zip(batch, has_policy):
            if bool(has_label):
                teacher_policy = sample["teacher_policy"]
                if not torch.is_tensor(teacher_policy):
                    teacher_policy = torch.tensor(teacher_policy, dtype=torch.float32)
                if teacher_policy.numel() != 4096:
                    raise ValueError("teacher_policy must have 4096 elements per sample")
                teacher_policies.append(teacher_policy.reshape(4096).float())
            else:
                teacher_policies.append(torch.zeros(4096, dtype=torch.float32))
        result["teacher_policy"] = torch.stack(teacher_policies)
    result["has_policy"] = has_policy

    has_value = torch.tensor(
        [
            _sample_bool(
                sample,
                "has_value",
                bool(sample.get("has_teacher", False)) and "teacher_value" in sample,
            )
            for sample in batch
        ],
        dtype=torch.bool,
    )
    if has_value.any():
        missing = [
            i for i, sample in enumerate(batch)
            if has_value[i] and "teacher_value" not in sample
        ]
        if missing:
            raise ValueError(f"Samples marked has_value=True are missing teacher_value: {missing}")
        result["teacher_value"] = torch.tensor(
            [float(sample.get("teacher_value", 0.0)) for sample in batch],
            dtype=torch.float32,
        )
    result["has_value"] = has_value

    # Backward-compatible alias: "has_teacher" means any teacher label exists.
    result["has_teacher"] = has_policy | has_value
    return result


class PrefetchDataLoader:
    """
    Wraps a DataLoader and prefetches batches in a background thread so
    data-loading CPU work overlaps with GPU forward/backward passes.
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
    Combined loss for knowledge distillation (Phase 0 simplified).

    L = α * L_hard + β * L_soft_policy + γ * L_soft_value + δ * L_leela

    Where:
      L_hard:        standard CE(policy) + MSE(value) from game results
                     (skipped when ``use_hard_targets=False``)
      L_soft_policy: KL-div between student and teacher policy
      L_soft_value:  MSE between student value and teacher eval
      δ * L_leela:   kept for backward compatibility but unused in new pipeline
    """

    def __init__(
        self,
        alpha: float = 0.3,     # Weight for hard targets (game results) — fallback for both below
        beta: float = 0.4,      # Weight for Stockfish soft policy
        gamma: float = 0.2,     # Weight for Stockfish value
        delta: float = 0.1,     # Weight for Leela policy (if available)
        temperature: float = 2.0,  # Distillation temperature
        alpha_hard_policy: Optional[float] = None,  # Separate weight for hard policy CE
        alpha_hard_value: Optional[float] = None,    # Separate weight for hard value MSE
        use_hard_targets: bool = True,  # If False, skip hard policy/value losses
    ):
        super().__init__()
        self.alpha_hard_policy = alpha if alpha_hard_policy is None else alpha_hard_policy
        self.alpha_hard_value = alpha if alpha_hard_value is None else alpha_hard_value
        self.beta = beta
        self.gamma = gamma
        self.delta = delta
        self.temperature = temperature
        self.use_hard_targets = use_hard_targets

    @staticmethod
    def _masked_mean(losses: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Average per-sample losses over valid labels only."""
        mask_f = mask.to(device=losses.device, dtype=losses.dtype)
        return (losses * mask_f).sum() / mask_f.sum().clamp(min=1.0)

    def forward(
        self,
        student_policy: torch.Tensor,     # [B, 4096] logits (masked, -inf for illegal)
        student_value: torch.Tensor,       # [B]
        hard_policy_target: Optional[torch.Tensor] = None,  # [B] move indices (optional when use_hard_targets=False)
        hard_value_target: Optional[torch.Tensor] = None,   # [B] (optional when use_hard_targets=False)
        has_teacher: torch.Tensor = None,  # [B] bool (optional when all have teacher)
        has_policy: Optional[torch.Tensor] = None,  # [B] bool for teacher_policy
        has_value: Optional[torch.Tensor] = None,   # [B] bool for teacher_value
        has_hard_policy: Optional[torch.Tensor] = None,  # [B] bool for hard CE labels
        has_hard_value: Optional[torch.Tensor] = None,   # [B] bool for outcome labels
        teacher_policy: Optional[torch.Tensor] = None,   # [B, 4096]
        teacher_value: Optional[torch.Tensor] = None,     # [B]
        leela_policy: Optional[torch.Tensor] = None,      # [B, 4096]
        leela_value: Optional[torch.Tensor] = None,        # [B]
    ) -> Dict[str, torch.Tensor]:
        """
        Compute combined distillation loss.

        When ``use_hard_targets=True`` (default):
            L = alpha_hard_policy * CE(student, hard_policy)
              + alpha_hard_value * MSE(student, hard_value)
              + beta * T^2 * KL(teacher_policy || student)
              + gamma * MSE(student, teacher_value)
              + delta * T^2 * KL(leela_policy || student)

        When ``use_hard_targets=False``:
            L = beta * T^2 * KL(teacher_policy || student)
              + gamma * MSE(student, teacher_value)
              + delta * T^2 * KL(leela_policy || student)

        student_policy is raw masked logits (illegal moves = -inf).
        F.cross_entropy / F.log_softmax handle this correctly.
        """
        B = student_policy.size(0)
        device = student_policy.device
        student_logits = student_policy.view(B, -1)  # [B, 4096]
        losses = {}

        total = torch.tensor(0.0, device=device)

        # ── Hard targets (only when use_hard_targets=True) ──
        zero = torch.tensor(0.0, device=device)
        losses["hard_policy"] = zero
        losses["hard_value"] = zero
        if self.use_hard_targets:
            if hard_policy_target is not None:
                if has_hard_policy is None:
                    has_hard_policy = torch.ones(B, dtype=torch.bool, device=device)
                else:
                    has_hard_policy = has_hard_policy.to(device).bool()

                if has_hard_policy.any():
                    hard_idx = has_hard_policy.nonzero(as_tuple=True)[0]
                    hard_policy_loss = F.cross_entropy(
                        student_logits[hard_idx],
                        hard_policy_target.to(device)[hard_idx],
                        reduction="mean",
                    )
                    losses["hard_policy"] = hard_policy_loss
                    total = total + self.alpha_hard_policy * hard_policy_loss

            if hard_value_target is not None:
                if has_hard_value is None:
                    has_hard_value = torch.ones(B, dtype=torch.bool, device=device)
                else:
                    has_hard_value = has_hard_value.to(device).bool()

                if has_hard_value.any():
                    hard_idx = has_hard_value.nonzero(as_tuple=True)[0]
                    hard_value = hard_value_target.to(device)[hard_idx]
                    sv = student_value[hard_idx]
                    if sv.shape != hard_value.shape:
                        raise ValueError(
                            "student_value and hard_value_target shapes must match: "
                            f"got {tuple(sv.shape)} vs {tuple(hard_value.shape)}"
                        )
                    hard_value_loss = F.mse_loss(
                        sv,
                        hard_value,
                        reduction="mean",
                    )
                    losses["hard_value"] = hard_value_loss
                    total = total + self.alpha_hard_value * hard_value_loss

        # ── Soft targets from Stockfish (where available) ──
        if teacher_policy is not None:
            # Prefer the policy-specific mask; fall back to the legacy
            # has_teacher mask for older callers.
            if has_policy is not None:
                teacher_mask = has_policy.to(device).bool()
            elif has_teacher is not None:
                teacher_mask = has_teacher.to(device).bool()
            else:
                teacher_mask = torch.ones(B, dtype=torch.bool, device=device)

            if teacher_mask.any():
                # ONLY compute KL-div on teacher samples to avoid NaN from
                # zero teacher targets: 0 * log(0) = 0 * (-inf) = NaN
                teacher_idx = teacher_mask.nonzero(as_tuple=True)[0]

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
                # PyTorch kl_div direction here is KL(teacher || student).
                kl_per_sample = F.kl_div(
                    student_soft, teacher_soft, reduction='none'
                ).masked_fill(~legal_mask, 0.0).sum(dim=-1)             # [N_t]
                soft_policy_loss = kl_per_sample.mean()

                losses["soft_policy_sf"] = soft_policy_loss
                total = total + self.beta * (T ** 2) * soft_policy_loss

        if teacher_value is not None:
            if has_value is not None:
                teacher_mask = has_value.to(device).bool()
            elif has_teacher is not None:
                teacher_mask = has_teacher.to(device).bool()
            else:
                teacher_mask = torch.ones(B, dtype=torch.bool, device=device)

            if teacher_mask.any():
                teacher_idx = teacher_mask.nonzero(as_tuple=True)[0]
                tv = teacher_value.to(device)[teacher_idx]
                sv = student_value[teacher_idx]
                if sv.shape != tv.shape:
                    raise ValueError(
                        "student_value and teacher_value shapes must match after masking: "
                        f"got {tuple(sv.shape)} vs {tuple(tv.shape)}"
                    )

                soft_value_loss = F.mse_loss(sv, tv, reduction="mean")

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
                total = total + self.delta * (T ** 2) * leela_loss

        losses["total"] = total
        return losses


# ═══════════════════════════════════════════════════════════════════════
#  Distillation Trainer
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class DistillationConfig:
    """Configuration for Phase 0 knowledge distillation training.

    Simplified for teacher-only training from Lichess evaluation parquet files.
    """

    # Training
    epochs: int = 30
    batch_size: int = 128
    lr: float = 3e-4
    weight_decay: float = 1e-5
    grad_clip: float = 1.0

    # Loss weights
    alpha: float = 0.3           # Hard targets (ignored when use_hard_targets=False)
    beta: float = 0.4            # Teacher soft policy (KL)
    gamma: float = 0.2           # Teacher value (MSE)
    delta: float = 0.1           # Leela soft policy (ignored — Leela removed)
    temperature: float = 2.0
    use_hard_targets: bool = True  # If False, train on teacher signals only
    alpha_hard_policy: Optional[float] = None
    alpha_hard_value: Optional[float] = None

    # Logging
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint_dir: str = "checkpoints"
    log_interval: int = 50
    save_interval: int = 5


class DistillationTrainer:
    """
    Phase 0 Knowledge Distillation trainer — teacher-only from Lichess parquet data.

    Reads pre-evaluated positions from parquet files (``fen``, ``cp``, ``best_move``,
    ``depth``), converts them on-the-fly to ``ChessGraph``, and trains the GNN
    encoder + policy/value heads using teacher signals only (no game outcomes).

    Usage::

        config = DistillationConfig(use_hard_targets=False, ...)
        trainer = DistillationTrainer(model, config)
        train_loader = trainer.create_dataloader_from_parquet(
            "/path/to/lichess_evals",
            temporal_window=1,
        )
        trainer.train_from_dataloader(train_loader)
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
            alpha_hard_policy=config.alpha_hard_policy,
            alpha_hard_value=config.alpha_hard_value,
            use_hard_targets=config.use_hard_targets,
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

    def create_dataloader_from_parquet(
        self,
        parquet_dir: str,
        temporal_window: int = 1,
        cp_scale: float = 0.004,
        cp_perspective: str = "side_to_move",
        num_workers: Optional[int] = None,
    ) -> DataLoader:
        """
        Create DataLoader from Lichess chess-position-evaluation parquet files.

        This is the teacher-only training path (``use_hard_targets=False``).
        Each sample contains a single position (no history), with
        ``teacher_value`` derived from centipawn score and ``teacher_policy``
        as a one-hot encoding of ``best_move``.

        Args:
            parquet_dir: Directory containing ``.parquet`` files with columns
                         ``fen``, ``cp``, ``best_move``, ``depth``.
            temporal_window: Number of positions per sample. Use 1 for
                             single-position training (no history).

        Returns:
            DataLoader configured for teacher-only training.

        Usage::

            config = DistillationConfig(use_hard_targets=False, ...)
            trainer = DistillationTrainer(model, config)
            train_loader = trainer.create_dataloader_from_parquet(
                "/path/to/lichess_evals",
                temporal_window=1,
            )
            trainer.train_from_dataloader(train_loader)
        """
        dataset = TeacherOnlyParquetDataset(
            parquet_dir,
            temporal_window=temporal_window,
            cp_scale=cp_scale,
            cp_perspective=cp_perspective,
        )
        n_workers = min(4, os.cpu_count() or 1) if num_workers is None else int(num_workers)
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

    def create_dataloader_from_cache(
        self,
        cache_path: str,
        max_samples: int = 0,
        num_workers: Optional[int] = None,
    ) -> DataLoader:
        """
        Create DataLoader from a pre-annotated .pt cache file.

        The cache is produced by ``parallel_annotate_pgn()`` (from
        ``kd_backup.py``) or any pipeline that writes a list of per-position
        dicts with keys: ``graph_seq``, ``legal_mask``, ``policy_target``,
        ``value_target``, ``has_teacher``, ``teacher_value``, ``teacher_policy``.

        On first load the dataset unpacks all graph tensors into contiguous
        shared-memory arrays, then serves ``__getitem__`` with zero Python
        overhead.  Suitable for ``num_workers > 0``.

        Args:
            cache_path: Path to a ``.pt`` file containing a list of sample dicts.
            max_samples: If > 0, cap the number of samples (for quick tests).

        Returns:
            DataLoader configured for the cached dataset.

        Usage::

            config = DistillationConfig(use_hard_targets=False, ...)
            trainer = DistillationTrainer(model, config)
            train_loader = trainer.create_dataloader_from_cache(
                "annotations_output/annotations.pt",
            )
            trainer.train_from_dataloader(train_loader)
        """
        dataset = CachedDistillationDataset(cache_path, max_samples=max_samples)
        n_workers = min(4, os.cpu_count() or 1) if num_workers is None else int(num_workers)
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

    def create_mixed_dataloader(
        self,
        cache_path: str,
        parquet_dir: str,
        puzzle_ratio: float = 0.30,
        cache_max_samples: int = 0,
        parquet_max_samples: int = 0,
        parquet_temporal_window: int = 1,
        cp_scale: float = 0.004,
        cp_perspective: str = "side_to_move",
        num_samples_per_epoch: Optional[int] = None,
        num_workers: Optional[int] = None,
    ) -> DataLoader:
        """Create a weighted mixed loader for game-context and puzzle data.

        The cache side provides temporal history and soft teacher labels. The
        parquet side provides static teacher positions; these are kept as T=1
        samples and padded by ``distillation_collate_fn`` inside mixed batches.
        """
        puzzle_ratio = float(min(max(puzzle_ratio, 0.0), 1.0))
        cache_dataset: Dataset = CachedDistillationDataset(
            cache_path,
            max_samples=cache_max_samples,
        )
        parquet_dataset: Dataset = TeacherOnlyParquetDataset(
            parquet_dir,
            temporal_window=parquet_temporal_window,
            cp_scale=cp_scale,
            cp_perspective=cp_perspective,
        )
        if parquet_max_samples > 0:
            parquet_dataset = Subset(
                parquet_dataset,
                range(min(parquet_max_samples, len(parquet_dataset))),
            )

        dataset = ConcatDataset([cache_dataset, parquet_dataset])
        n_cache = len(cache_dataset)
        n_parquet = len(parquet_dataset)
        if n_cache == 0 or n_parquet == 0:
            raise ValueError("Both cache and parquet datasets must be non-empty for mixed training.")

        weights = torch.empty(n_cache + n_parquet, dtype=torch.double)
        weights[:n_cache] = (1.0 - puzzle_ratio) / max(n_cache, 1)
        weights[n_cache:] = puzzle_ratio / max(n_parquet, 1)
        if num_samples_per_epoch is None:
            num_samples_per_epoch = n_cache

        sampler = WeightedRandomSampler(
            weights,
            num_samples=int(num_samples_per_epoch),
            replacement=True,
        )
        n_workers = min(4, os.cpu_count() or 1) if num_workers is None else int(num_workers)
        return DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            sampler=sampler,
            collate_fn=distillation_collate_fn,
            num_workers=n_workers,
            pin_memory=self.device.type == "cuda",
            persistent_workers=n_workers > 0,
            drop_last=True,
        )

    def _to_device(self, batch: Dict) -> Dict:
        """Move batch tensors to GPU with non-blocking transfers."""
        nb = self.device.type == "cuda"
        moved = {}
        moved["graph_seq"] = [g.to(self.device, non_blocking=nb) for g in batch["graph_seq"]]
        # Optional keys: only move if present in batch
        for key in (
            "legal_mask",
            "attention_mask",
            "has_teacher",
            "has_policy",
            "has_value",
            "has_hard_policy",
            "has_hard_value",
            "has_outcome",
        ):
            if key in batch:
                moved[key] = batch[key].to(self.device, non_blocking=nb)
        for key in ("policy_target", "value_target"):
            if key in batch:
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
            out = self.model.forward_phase1(
                batch["graph_seq"],
                batch["legal_mask"],
                attention_mask=batch.get("attention_mask"),
            )

            # Determine batch size — fall back to teacher_value or legal_mask
            B = batch["legal_mask"].size(0)

            student_policy = out["policy"].view(B, -1)
            student_value = out["value"].squeeze(-1)

            # Compute distillation loss
            losses = self.criterion(
                student_policy=student_policy,
                student_value=student_value,
                hard_policy_target=batch.get("policy_target"),
                hard_value_target=batch.get("value_target"),
                has_teacher=batch.get("has_teacher"),
                has_policy=batch.get("has_policy"),
                has_value=batch.get("has_value"),
                has_hard_policy=batch.get("has_hard_policy"),
                has_hard_value=batch.get("has_hard_value"),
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

        # Accuracy (only when hard targets are available)
        with torch.no_grad():
            hard_policy_mask = batch.get("has_hard_policy")
            if "policy_target" in batch and hard_policy_mask is not None and hard_policy_mask.any():
                pred_move = student_policy.argmax(dim=-1)
                correct_top1 = (pred_move == batch["policy_target"]).float()
                _, top5 = student_policy.topk(5, dim=-1)
                correct_top5 = (top5 == batch["policy_target"].unsqueeze(-1)).any(dim=-1).float()
                mask_f = hard_policy_mask.float()
                denom = mask_f.sum().clamp(min=1.0)
                acc_top1 = (correct_top1 * mask_f).sum().item() / denom.item()
                acc_top5 = (correct_top5 * mask_f).sum().item() / denom.item()
            else:
                acc_top1 = 0.0
                acc_top5 = 0.0

        metrics = {k: v.item() if torch.is_tensor(v) else v for k, v in losses.items()}
        metrics["policy_acc_top1"] = acc_top1
        metrics["policy_acc_top5"] = acc_top5
        metrics["teacher_ratio"] = batch.get("has_teacher", torch.tensor([1.0])).float().mean().item()
        metrics["has_policy_ratio"] = batch.get("has_policy", torch.tensor([0.0])).float().mean().item()
        metrics["has_value_ratio"] = batch.get("has_value", torch.tensor([0.0])).float().mean().item()
        metrics["has_outcome_ratio"] = batch.get("has_outcome", torch.tensor([0.0])).float().mean().item()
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
                log_parts = [
                    f"  {progress} loss={avg['total']:.4f} ",
                    f"hard_p={avg.get('hard_policy', 0):.4f} ",
                    f"soft_p={avg.get('soft_policy_sf', 0):.4f} ",
                ]
                if self.config.use_hard_targets:
                    log_parts.append(f"acc@1={avg['policy_acc_top1']:.3f} ")
                    log_parts.append(f"acc@5={avg['policy_acc_top5']:.3f} ")
                log_parts.append(f"lr={avg.get('lr', 0):.2e} ")
                log_parts.append(f"| {speed:.1f} batch/s GPU={gpu_mem:.1f}G{gpu_util}{eta}")
                logger.info("".join(log_parts))

        self.scheduler.step()

        epoch_elapsed = time.time() - epoch_start
        avg_metrics = {k: v / max(n_steps, 1) for k, v in metrics_sum.items()}
        avg_metrics["epoch_time_s"] = epoch_elapsed
        avg_metrics["batch_per_sec"] = n_steps / max(epoch_elapsed, 0.1)
        return avg_metrics

    def train_from_dataloader(
        self,
        dataloader: DataLoader,
        start_epoch: int = 0,
    ) -> List[Dict[str, float]]:
        """
        Train from an already-created DataLoader, supporting resume.

        Use ``create_dataloader_from_parquet()`` to build a DataLoader from
        Lichess evaluation parquet files, then pass it here.

        Args:
            dataloader: DataLoader (e.g. from ``create_dataloader_from_parquet``)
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

        mode_str = "Teacher-only" if not self.config.use_hard_targets else "Hard + Soft targets"
        logger.info("=" * 60)
        logger.info("  Knowledge Distillation Training (Phase 0)")
        logger.info(f"  Mode: {mode_str}")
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

            if self.config.use_hard_targets:
                logger.info(
                    f"  ✓ Epoch {epoch} complete: "
                    f"loss={epoch_metrics['total']:.4f} "
                    f"acc@1={acc:.3f} "
                    f"acc@5={epoch_metrics.get('policy_acc_top5', 0):.3f} "
                )
            else:
                logger.info(
                    f"  ✓ Epoch {epoch} complete: "
                    f"loss={epoch_metrics['total']:.4f} "
                    f"soft_p={epoch_metrics.get('soft_policy_sf', 0):.4f} "
                    f"soft_v={epoch_metrics.get('soft_value_sf', 0):.4f} "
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

# ======================================================================
#  Cached Distillation Dataset (pre-annotated .pt files)
# ======================================================================

class CachedDistillationDataset(Dataset):
    """
        Map-style dataset that loads pre-annotated positions from a .pt file.

        Supported cache schemas:
            - Graph cache: per-sample ``graph_seq`` with prebuilt ``ChessGraph``
            - Raw FEN cache: ``fen`` + ``history_fens`` + ``teacher_moves``

        For graph caches, all per-graph tensors are unpacked into contiguous
        shared-memory arrays.
        For raw FEN caches, graph tensors are reconstructed on demand from
        ``history_fens`` and ``fen`` while preserving the same output schema.

        Expected per-sample keys in the raw FEN cache:
            - ``fen``: current position FEN
            - ``history_fens``: list of past FENs, left-padded to ``temporal_window``
            - ``policy_target``: int (src*64 + dst)
            - ``value_target``: float
            - ``has_teacher``: bool
            - ``teacher_value``: float (only meaningful when has_teacher=True)
            - ``teacher_moves``: list[(move_idx, prob)] or ``teacher_policy``

        This loader accepts both cache types so the training script can reuse a
        Stockfish-generated ``annotations.pt`` directly.

    Usage:
        dataset = CachedDistillationDataset("annotations_output/annotations.pt")
        loader = DataLoader(dataset, batch_size=128, shuffle=True,
                            collate_fn=distillation_collate_fn, num_workers=4)
    """

    def __init__(self, annotation_path: str, max_samples: int = 0):
        super().__init__()
        logger.info(f"Loading cached annotations from {annotation_path}...")

        # Ensure ChessGraph is resolvable during unpickling on Windows (spawn).
        import sys as _sys
        _main = _sys.modules.get("__main__")
        _injected = False
        if _main is not None and not hasattr(_main, "ChessGraph"):
            _main.ChessGraph = ChessGraph
            _injected = True
        try:
            raw: List[Dict] = torch.load(annotation_path, weights_only=False)
        finally:
            if _injected and _main is not None:
                try:
                    delattr(_main, "ChessGraph")
                except AttributeError:
                    pass

        if max_samples > 0:
            raw = raw[:max_samples]

        N = len(raw)
        if N == 0:
            raise ValueError("Empty annotation cache")

        first = raw[0]
        self._N = N

        if "graph_seq" in first:
            self._mode = "graph_seq"
            T = len(first["graph_seq"])

            # -- Build columnar storage -----------------------------------
            logger.info("  Building columnar storage...")
            all_graphs: List[ChessGraph] = [g for s in raw for g in s["graph_seq"]]  # N*T

            # Fixed-size per-graph: node_features [N*T, 64, D_node]
            self._node_features = torch.stack([g.node_features for g in all_graphs])

            # Variable-size per-graph: edges stored flat with prefix-sum offsets
            edge_counts = torch.tensor(
                [g.edge_index.shape[1] for g in all_graphs], dtype=torch.int32
            )
            self._edge_offsets = torch.zeros(N * T + 1, dtype=torch.int64)
            self._edge_offsets[1:] = torch.cumsum(edge_counts.to(torch.int64), 0)
            self._edge_counts = edge_counts
            self._edge_index = torch.cat([g.edge_index for g in all_graphs], dim=1)
            self._edge_features = torch.cat([g.edge_features for g in all_graphs], dim=0)
            self._edge_types = torch.cat([g.edge_types for g in all_graphs], dim=0)

            del all_graphs

            # Per-sample tensors
            self._legal_masks = torch.stack([s["legal_mask"] for s in raw])
            self._policy_targets = torch.tensor([s["policy_target"] for s in raw], dtype=torch.long)
            self._value_targets = torch.tensor([float(s["value_target"]) for s in raw], dtype=torch.float32)
            self._has_teacher = torch.tensor([s.get("has_teacher", False) for s in raw], dtype=torch.bool)

            # Teacher data stored for all samples; zeros where there is no teacher
            self._teacher_values = torch.tensor(
                [float(s.get("teacher_value", 0.0)) for s in raw], dtype=torch.float32
            )
            self._teacher_policies = torch.stack([
                s["teacher_policy"] if s.get("has_teacher") else torch.zeros(4096)
                for s in raw
            ])

            del raw

            # -- Move to shared memory (one syscall per tensor) -----------
            _shared = [
                self._node_features, self._edge_offsets, self._edge_counts,
                self._edge_index, self._edge_features, self._edge_types,
                self._legal_masks, self._policy_targets, self._value_targets,
                self._has_teacher, self._teacher_values, self._teacher_policies,
            ]
            logger.info("  Moving tensors to shared memory for zero-copy multiprocess access...")
            for t in _shared:
                t.share_memory_()
            logger.info(f"  {len(_shared)} tensors in shared memory.")

            self._T = T

        elif "history_fens" in first or "fen" in first:
            self._mode = "raw_fen"
            self._raw_samples = raw
            history_fens = first.get("history_fens")
            if isinstance(history_fens, list) and history_fens:
                self._T = len(history_fens)
            else:
                self._T = 1

            logger.info(
                "  Using raw FEN reconstruction mode (temporal_window=%d)",
                self._T,
            )
            logger.info(
                "  Raw cache will rebuild graph_seq on demand from history_fens/fen"
            )

        else:
            raise ValueError(
                "Unsupported annotation cache schema: expected 'graph_seq' or 'history_fens'/'fen'"
            )

    def __len__(self) -> int:
        return self._N

    def __getitem__(self, idx: int) -> Dict:
        if self._mode == "raw_fen":
            return _raw_sample_to_distill_item(self._raw_samples[idx], self._T)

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
            "attention_mask": torch.ones(T, dtype=torch.bool),
            "legal_mask": self._legal_masks[idx],
            "policy_target": int(self._policy_targets[idx]),
            "value_target": float(self._value_targets[idx]),
            "has_teacher": bool(self._has_teacher[idx]),
            "has_hard_policy": True,
            "has_outcome": True,
            "source": "cache",
        }
        if self._has_teacher[idx]:
            sample["teacher_value"] = float(self._teacher_values[idx])
            sample["teacher_policy"] = self._teacher_policies[idx]
            sample["has_value"] = True
            sample["has_policy"] = bool(sample["teacher_policy"].sum().item() > 0.0)
        else:
            sample["has_value"] = False
            sample["has_policy"] = False
        return sample


def cp_to_value(
    cp: float,
    *,
    turn: chess.Color = chess.WHITE,
    cp_scale: float = 0.004,
    cp_perspective: str = "side_to_move",
) -> float:
    """Convert centipawns to the model's side-to-move value target.

    Args:
        cp: Centipawn score.
        turn: Side to move in the FEN.
        cp_scale: Tanh scale. Current annotation cache uses 0.004.
        cp_perspective: ``"side_to_move"`` when cp is relative to the mover,
            or ``"white"`` when cp is always from White's perspective.

    Returns:
        Value in [-1, 1] from the side-to-move perspective.
    """
    value = math.tanh(float(cp) * float(cp_scale))
    if cp_perspective == "white":
        return value if turn == chess.WHITE else -value
    if cp_perspective != "side_to_move":
        raise ValueError(
            f"cp_perspective must be 'side_to_move' or 'white', got {cp_perspective!r}"
        )
    return value


def _policy_to_mover_perspective(policy: torch.Tensor, turn: chess.Color) -> torch.Tensor:
    """Convert a dense absolute policy vector to side-to-move coordinates."""
    policy = policy.reshape(-1).float()
    if turn == chess.WHITE:
        return policy

    canonical = torch.zeros_like(policy)
    nonzero = policy.nonzero(as_tuple=True)[0]
    for idx_tensor in nonzero:
        idx = int(idx_tensor.item())
        canonical[move_to_index(index_to_move(idx), turn)] = policy[idx]
    return canonical


def _teacher_policy_from_moves(
    teacher_moves: List[Tuple[int, float]],
    turn: Optional[chess.Color] = None,
) -> torch.Tensor:
    policy = torch.zeros(4096, dtype=torch.float32)
    for move_info in teacher_moves:
        if not isinstance(move_info, (tuple, list)) or len(move_info) != 2:
            continue
        idx, prob = move_info
        idx = int(idx)
        if turn is not None:
            idx = move_to_index(index_to_move(idx), turn)
        if 0 <= idx < 4096:
            policy[idx] = float(prob)

    total = float(policy.sum().item())
    if total > 0.0:
        policy = policy / total
    return policy


def _reconstruct_raw_graph_seq(sample: Dict[str, Any], temporal_window: int) -> List[ChessGraph]:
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

    n_valid = min(len(sample.get("history_fens") or [fen]), temporal_window)
    attention_mask = torch.tensor(
        [False] * (temporal_window - n_valid) + [True] * n_valid,
        dtype=torch.bool,
    )

    value_target = float(sample.get("value_target", 0.0))
    has_teacher = bool(sample.get("has_teacher", False))
    policy_is_canonical = bool(sample.get("policy_is_canonical", False))

    out: Dict[str, Any] = {
        "graph_seq": graph_seq,
        "attention_mask": attention_mask,
        "legal_mask": legal_moves_mask(board),
        "source": sample.get("source", "cache"),
    }

    if "policy_target" in sample:
        policy_target = int(sample["policy_target"])
        if not policy_is_canonical:
            policy_target = move_to_index(index_to_move(policy_target), board.turn)
        out["policy_target"] = policy_target
        out["has_hard_policy"] = bool(sample.get("has_hard_policy", True))

    if "value_target" in sample:
        out["value_target"] = value_target
        out["has_outcome"] = bool(sample.get("has_outcome", True))

    teacher_policy: Optional[torch.Tensor] = None
    if "teacher_policy" in sample:
        teacher_policy = sample["teacher_policy"]
        if not torch.is_tensor(teacher_policy):
            teacher_policy = torch.tensor(teacher_policy, dtype=torch.float32)
        teacher_policy = teacher_policy.reshape(-1).float()
        if teacher_policy.numel() != 4096:
            raise ValueError("teacher_policy must have 4096 elements")
        if not policy_is_canonical:
            teacher_policy = _policy_to_mover_perspective(teacher_policy, board.turn)
    elif "teacher_moves" in sample:
        turn = None if policy_is_canonical else board.turn
        teacher_policy = _teacher_policy_from_moves(sample["teacher_moves"], turn)

    has_value = bool(sample.get("has_value", has_teacher and "teacher_value" in sample))
    if has_teacher and "teacher_value" in sample:
        out["teacher_value"] = float(sample["teacher_value"])
    elif has_value:
        out["teacher_value"] = value_target

    has_policy = bool(
        sample.get(
            "has_policy",
            has_teacher and teacher_policy is not None and teacher_policy.sum().item() > 0.0,
        )
    )
    if teacher_policy is not None:
        out["teacher_policy"] = teacher_policy

    out["has_value"] = has_value
    out["has_policy"] = has_policy
    out["has_teacher"] = has_value or has_policy

    return out


# ======================================================================
#  Teacher-Only Parquet Dataset (Phase 0 — Lichess evaluations)
# ======================================================================

class TeacherOnlyParquetDataset(Dataset):
    """
    Map-style dataset that reads Lichess chess-position-evaluation parquet files
    by row group, with a small per-worker LRU cache.

    Each parquet file contains columns: ``fen``, ``cp`` (centipawn score),
    ``best_move`` (UCI string), ``depth``.

    The dataset converts each FEN to a ``ChessGraph`` via ``board_to_graph``,
    computes ``teacher_value = tanh(cp * 0.004)``, and builds a one-hot
    ``teacher_policy`` at the best_move index (if the move is legal).

    Usage:
        dataset = TeacherOnlyParquetDataset("/path/to/parquet_dir", temporal_window=1)
        sample = dataset[0]
        # sample keys: graph_seq, legal_mask, has_teacher, teacher_value, teacher_policy

    Notes:
        - ``temporal_window`` controls how many past positions are included.
          Use 1 for single-position training (no history).
        - When ``temporal_window > 1``, left-pads with ``_empty_graph()``.
    """

    def __init__(
        self,
        parquet_dir: str,
        temporal_window: int = 1,
        cp_scale: float = 0.004,
        cp_perspective: str = "side_to_move",
        row_group_cache_size: int = 2,
    ):
        super().__init__()
        if not _HAS_PARQUET:
            raise ImportError(
                "TeacherOnlyParquetDataset requires pyarrow. "
                "Install with: pip install pyarrow"
            )
        if temporal_window < 1:
            raise ValueError(f"temporal_window must be >= 1, got {temporal_window}")

        self._T = temporal_window
        self._cp_scale = float(cp_scale)
        if cp_perspective not in ("side_to_move", "white"):
            raise ValueError(
                f"cp_perspective must be 'side_to_move' or 'white', got {cp_perspective!r}"
            )
        self._cp_perspective = cp_perspective
        self._shard_info: List[Tuple[str, int, int]] = []  # (file_path, global_start, global_end)
        self._row_group_info: List[Tuple[str, int, int, int]] = []
        self._row_group_cache_size = max(1, int(row_group_cache_size))
        self._row_group_cache: OrderedDict[Tuple[str, int], Any] = OrderedDict()

        # Scan all .parquet files, record row counts for global→local indexing
        parquet_files = sorted(Path(parquet_dir).glob("*.parquet"))
        if not parquet_files:
            raise FileNotFoundError(
                f"No .parquet files found in {parquet_dir}"
            )

        global_idx = 0
        for fpath in parquet_files:
            try:
                pf = pq.ParquetFile(str(fpath))
                n_rows = pf.metadata.num_rows
                rg_start = global_idx
                for rg_idx in range(pf.metadata.num_row_groups):
                    rg_rows = pf.metadata.row_group(rg_idx).num_rows
                    if rg_rows > 0:
                        self._row_group_info.append(
                            (str(fpath), rg_idx, rg_start, rg_start + rg_rows)
                        )
                        rg_start += rg_rows
            except Exception as e:
                logger.warning(f"Could not read parquet metadata for {fpath}: {e}")
                # Fallback: read first column length
                try:
                    tbl = pq.read_table(str(fpath), columns=["fen"], use_threads=False)
                    n_rows = tbl.num_rows
                    if n_rows > 0:
                        self._row_group_info.append((str(fpath), -1, global_idx, global_idx + n_rows))
                except Exception as e2:
                    logger.warning(f"Skipping unreadable parquet file {fpath}: {e2}")
                    continue
            if n_rows > 0:
                self._shard_info.append((str(fpath), global_idx, global_idx + n_rows))
                global_idx += n_rows

        if not self._shard_info:
            raise ValueError(
                f"No readable parquet files found in {parquet_dir}"
            )

        self._N = global_idx
        logger.info(
            f"TeacherOnlyParquetDataset: {self._N:,} samples across "
            f"{len(self._shard_info)} parquet files and {len(self._row_group_info)} row groups "
            f"(temporal_window={self._T})"
        )

    def __len__(self) -> int:
        return self._N

    def __getstate__(self) -> Dict[str, Any]:
        """Drop pyarrow row-group tables before Windows spawn pickles the dataset."""
        state = dict(self.__dict__)
        state["_row_group_cache"] = OrderedDict()
        return state

    def _locate_row_group(self, idx: int) -> Tuple[str, int, int]:
        """Return (file path, row group index, local row offset) for global idx."""
        lo, hi = 0, len(self._row_group_info)
        while lo < hi:
            mid = (lo + hi) // 2
            fpath, rg_idx, start, end = self._row_group_info[mid]
            if idx < start:
                hi = mid
            elif idx >= end:
                lo = mid + 1
            else:
                return fpath, rg_idx, idx - start
        raise IndexError(f"Index {idx} out of range [0, {self._N})")

    def _read_row_group_cached(self, fpath: str, row_group_idx: int):
        """Read and LRU-cache the parquet row group containing the requested row."""
        cache_key = (fpath, row_group_idx)
        cached = self._row_group_cache.get(cache_key)
        if cached is not None:
            self._row_group_cache.move_to_end(cache_key)
            return cached

        columns = ["fen", "cp", "best_move"]
        if row_group_idx >= 0:
            table = pq.ParquetFile(fpath).read_row_group(
                row_group_idx,
                columns=columns,
                use_threads=False,
            )
        else:
            table = pq.read_table(fpath, columns=columns, use_threads=False)

        self._row_group_cache[cache_key] = table
        self._row_group_cache.move_to_end(cache_key)
        while len(self._row_group_cache) > self._row_group_cache_size:
            self._row_group_cache.popitem(last=False)
        return table

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        fpath, row_group_idx, local_idx = self._locate_row_group(idx)
        tbl = self._read_row_group_cached(fpath, row_group_idx)
        row = tbl.slice(local_idx, 1).to_pydict()
        fen: str = row["fen"][0]
        cp: float = float(row["cp"][0])
        best_move_raw: str = str(row["best_move"][0]) if row["best_move"][0] is not None else ""

        # Build chess board and graph
        board = chess.Board(fen)
        graph = board_to_graph(board)
        legal_mask = legal_moves_mask(board)

        teacher_value = cp_to_value(
            cp,
            turn=board.turn,
            cp_scale=self._cp_scale,
            cp_perspective=self._cp_perspective,
        )

        # Teacher policy: one-hot at best_move if valid and legal
        teacher_policy = torch.zeros(4096, dtype=torch.float32)
        if best_move_raw and best_move_raw.lower() != "none":
            try:
                move = chess.Move.from_uci(best_move_raw)
                if move in board.legal_moves:
                    idx_move = move_to_index(move, board.turn)
                    teacher_policy[idx_move] = 1.0
            except (ValueError, AttributeError):
                pass  # best_move is not a valid UCI string

        # Build graph_seq with optional left-padding
        graph_seq: List[ChessGraph] = [graph]
        if self._T > 1:
            pad_count = self._T - 1
            padding = [_empty_graph() for _ in range(pad_count)]
            graph_seq = padding + graph_seq
        attention_mask = torch.tensor(
            [False] * (self._T - 1) + [True],
            dtype=torch.bool,
        )

        return {
            "graph_seq": graph_seq,
            "attention_mask": attention_mask,
            "legal_mask": legal_mask,
            "source": "parquet",
            "has_teacher": True,
            "has_value": True,
            "has_policy": bool(teacher_policy.sum().item() > 0.0),
            "has_hard_policy": False,
            "has_outcome": False,
            "teacher_value": teacher_value,
            "teacher_policy": teacher_policy,
        }


# ═══════════════════════════════════════════════════════════════════════
#  FullGameDistillationDataset was removed in Phase 0 cleanup.
#  See git history if you need the old full-game schema.
# ═══════════════════════════════════════════════════════════════════════
