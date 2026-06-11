"""
Module 9c: Training Pipeline

Three-phase training:
  Phase 1 — Supervised pre-training (GNN + ST + Policy/Value)
  Phase 2 — World Model (VAE + Transition + Diffusion + EBM)
  Phase 3 — Self-Play + Hierarchical Refinement
"""

from __future__ import annotations

import logging
import math
import os
import re
import time
import copy
import gc
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .model import ChessGNNModel
from .graph_representation import ChessGraph
from .world_model_vae import (
    vae_kl_loss, free_bits_kl_loss,
    reconstruction_loss, kl_weight_schedule,
)
from .ebm_correction import contrastive_divergence_loss, EBMBatch
from .adversarial_latent import (
    nash_equilibrium_loss, contrastive_latent_loss, diversity_bonus,
)
from .self_play import (
    ReplayBuffer, LatentSearch, LatentMCTS, SelfPlayGameGenerator,
    PositionRecord, GameTrajectory,
)
from .graph_representation import board_to_graph
from .data_pipeline import legal_moves_mask, _batch_graphs

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
#  Checkpoint management
# ---------------------------------------------------------------------------

def save_checkpoint(
    model: ChessGNNModel,
    path: str,
    epoch: int,
    phase: int,
    metrics: Optional[Dict] = None,
):
    """Save model checkpoint."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({
        "epoch": epoch,
        "phase": phase,
        "model_state_dict": model.state_dict(),
        "metrics": metrics or {},
    }, path)
    print(f"  Saved checkpoint -> {path}")


def load_checkpoint(
    model: ChessGNNModel,
    path: str,
) -> Dict[str, Any]:
    """Load model checkpoint. Returns metadata dict."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    print(
        f"  Loaded checkpoint <- {path} (phase={ckpt.get('phase')}, epoch={ckpt.get('epoch')})"
    )
    return ckpt


# ---------------------------------------------------------------------------
#  Phase 2 split-pipeline helpers
# ---------------------------------------------------------------------------

PHASE2_SPLIT_STAGES: Tuple[str, ...] = ("2a", "2b", "2c", "2d")
PHASE2_STAGE_FINAL_CHECKPOINTS: Dict[str, str] = {
    "2a": "v2_phase2a_final.pt",
    "2b": "v2_phase2b_final.pt",
    "2c": "v2_phase2c_final.pt",
    "2d": "v2_phase2_final.pt",
}


def normalize_phase2_stage(stage: str) -> str:
    """Normalize and validate a split Phase 2 stage name.

    Args:
        stage: Stage name such as "2a", "2b", "2c", or "2d".

    Returns:
        Lowercase normalized stage name.

    Raises:
        ValueError: If the stage is unknown.
    """
    stage_norm = str(stage or "").lower()
    if stage_norm not in PHASE2_SPLIT_STAGES:
        raise ValueError(
            f"Unknown Phase 2 split stage {stage!r}; expected one of {PHASE2_SPLIT_STAGES}"
        )
    return stage_norm


def phase2_stage_checkpoint_name(
    stage: str,
    epoch: Optional[int] = None,
    *,
    final: bool = False,
) -> str:
    """Return the standard checkpoint filename for a split Phase 2 stage.

    Args:
        stage: Split stage name, e.g. "2a".
        epoch: Epoch number for periodic checkpoints.
        final: If True, return the final checkpoint name for the stage.

    Returns:
        Checkpoint filename.

    Raises:
        ValueError: If a periodic checkpoint is requested without epoch.
    """
    stage_norm = normalize_phase2_stage(stage)
    if final:
        return PHASE2_STAGE_FINAL_CHECKPOINTS[stage_norm]
    if epoch is None:
        raise ValueError("epoch is required when final=False")
    suffix = stage_norm[-1]
    return f"v2_phase2{suffix}_ep{int(epoch)}.pt"


def set_module_trainable(module: Optional[nn.Module], trainable: bool) -> None:
    """Set requires_grad on all parameters in a module if it exists.

    Args:
        module: Module to update. None is accepted for selective stage models.
        trainable: Whether parameters should require gradients.
    """
    if module is None:
        return
    for param in module.parameters():
        param.requires_grad_(trainable)


def freeze_module(module: Optional[nn.Module]) -> None:
    """Freeze a module's parameters if the module exists."""
    set_module_trainable(module, False)


def unfreeze_module(module: Optional[nn.Module]) -> None:
    """Unfreeze a module's parameters if the module exists."""
    set_module_trainable(module, True)


def reset_module_parameters(module: Optional[nn.Module]) -> None:
    """Reset parameters recursively for modules that expose reset_parameters."""
    if module is None:
        return
    for submodule in module.modules():
        reset_fn = getattr(submodule, "reset_parameters", None)
        if callable(reset_fn):
            reset_fn()


@dataclass
class Phase2GateMetricTracker:
    """Small metric-history helper for split-stage quality gates.

    Args:
        window: Default moving-average window.
        history: Historical metric snapshots.
    """

    window: int = 3
    history: List[Dict[str, float]] = field(default_factory=list)

    def update(self, metrics: Dict[str, Any]) -> Dict[str, float]:
        """Append a finite numeric metric snapshot.

        Args:
            metrics: Raw metrics from a train or validation epoch.

        Returns:
            The sanitized metric snapshot stored in history.
        """
        clean: Dict[str, float] = {}
        for key, value in metrics.items():
            try:
                value_f = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(value_f):
                clean[key] = value_f
        self.history.append(clean)
        return clean

    def latest(self, key: str, default: float = float("nan")) -> float:
        """Return the latest value for a metric key."""
        if not self.history:
            return default
        return self.history[-1].get(key, default)

    def moving_average(
        self,
        key: str,
        window: Optional[int] = None,
        default: float = float("nan"),
    ) -> float:
        """Return a moving average over the most recent metric values."""
        n = max(1, int(window or self.window))
        values = [row[key] for row in self.history[-n:] if key in row]
        if not values:
            return default
        return sum(values) / len(values)

    def relative_improvement(
        self,
        key: str,
        window: Optional[int] = None,
        eps: float = 1e-8,
    ) -> float:
        """Return previous-window to current-window relative improvement.

        Positive values mean the metric decreased, which is appropriate for
        loss plateau checks.
        """
        n = max(1, int(window or self.window))
        if len(self.history) < n * 2:
            return float("inf")
        prev_rows = self.history[-2 * n:-n]
        cur_rows = self.history[-n:]
        prev_values = [row[key] for row in prev_rows if key in row]
        cur_values = [row[key] for row in cur_rows if key in row]
        if not prev_values or not cur_values:
            return float("inf")
        prev_avg = sum(prev_values) / len(prev_values)
        cur_avg = sum(cur_values) / len(cur_values)
        denom = max(abs(prev_avg), eps)
        return (prev_avg - cur_avg) / denom

    def loss_plateau(
        self,
        key: str,
        threshold: float,
        window: Optional[int] = None,
    ) -> bool:
        """Return True when a loss has flattened without increasing.

        Negative relative improvement means the loss increased; that is
        divergence, not a plateau, and must not pass a quality gate.
        """
        improvement = self.relative_improvement(key, window=window)
        if not math.isfinite(improvement):
            return False
        return 0.0 <= improvement < max(0.0, float(threshold))

    def state_dict(self) -> Dict[str, Any]:
        """Serialize tracker state."""
        return {"window": self.window, "history": self.history}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore tracker state."""
        self.window = int(state.get("window", self.window))
        self.history = [
            {str(k): float(v) for k, v in row.items()}
            for row in state.get("history", [])
            if isinstance(row, dict)
        ]


def _phase2_checkpoint_epoch(path: Path) -> int:
    """Extract an epoch number from a split Phase 2 checkpoint filename."""
    match = re.search(r"_ep(\d+)\.pt$", path.name)
    if match is None:
        return -1
    return int(match.group(1))


def find_latest_phase2_stage_checkpoint(
    checkpoint_dir: str | Path,
    stage: str,
    *,
    include_final: bool = True,
) -> Optional[Path]:
    """Find the latest checkpoint for one split Phase 2 stage.

    Args:
        checkpoint_dir: Directory containing checkpoints.
        stage: Split stage name.
        include_final: Prefer the stage final checkpoint when it exists.

    Returns:
        Path to the best checkpoint, or None if no checkpoint exists.
    """
    stage_norm = normalize_phase2_stage(stage)
    ckpt_dir = Path(checkpoint_dir)
    if include_final:
        final_path = ckpt_dir / phase2_stage_checkpoint_name(stage_norm, final=True)
        if final_path.is_file():
            return final_path

    suffix = stage_norm[-1]
    periodic = sorted(
        ckpt_dir.glob(f"v2_phase2{suffix}_ep*.pt"),
        key=_phase2_checkpoint_epoch,
    )
    return periodic[-1] if periodic else None


def find_phase2_split_resume_checkpoint(checkpoint_dir: str | Path) -> Dict[str, Any]:
    """Find the split Phase 2 checkpoint and stage to resume from.

    Args:
        checkpoint_dir: Directory containing split-stage checkpoints.

    Returns:
        A dictionary with resume_stage, checkpoint_path, completed_stage,
        and checkpoint_is_final fields.
    """
    ckpt_dir = Path(checkpoint_dir)

    for index in range(len(PHASE2_SPLIT_STAGES) - 1, -1, -1):
        stage = PHASE2_SPLIT_STAGES[index]
        final_path = ckpt_dir / phase2_stage_checkpoint_name(stage, final=True)
        if final_path.is_file():
            next_stage = (
                PHASE2_SPLIT_STAGES[index + 1]
                if index + 1 < len(PHASE2_SPLIT_STAGES)
                else None
            )
            return {
                "resume_stage": next_stage,
                "checkpoint_path": final_path,
                "completed_stage": stage,
                "checkpoint_is_final": True,
            }

    for stage in PHASE2_SPLIT_STAGES:
        latest = find_latest_phase2_stage_checkpoint(
            ckpt_dir, stage, include_final=False,
        )
        if latest is not None:
            return {
                "resume_stage": stage,
                "checkpoint_path": latest,
                "completed_stage": None,
                "checkpoint_is_final": False,
            }

    return {
        "resume_stage": "2a",
        "checkpoint_path": None,
        "completed_stage": None,
        "checkpoint_is_final": False,
    }


def save_phase2_stage_checkpoint(
    model: ChessGNNModel,
    checkpoint_dir: str | Path,
    stage: str,
    epoch: int,
    *,
    trainer_state: Optional[Dict[str, Any]] = None,
    metrics: Optional[Dict[str, Any]] = None,
    gate_metrics: Optional[Dict[str, Any]] = None,
    final: bool = False,
    extra_state: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save a split Phase 2 stage checkpoint.

    Args:
        model: Model whose current state should be saved.
        checkpoint_dir: Output directory.
        stage: Split stage name.
        epoch: Stage-local epoch.
        trainer_state: Optional trainer state.
        metrics: Optional train/validation metrics.
        gate_metrics: Optional quality-gate metrics.
        final: Save using the stage-final filename.
        extra_state: Optional additional checkpoint payload.

    Returns:
        Path to the saved checkpoint.
    """
    stage_norm = normalize_phase2_stage(stage)
    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    path = ckpt_dir / phase2_stage_checkpoint_name(stage_norm, epoch, final=final)
    payload: Dict[str, Any] = {
        "epoch": epoch,
        "phase": stage_norm.upper(),
        "stage": stage_norm.upper(),
        "model_state_dict": model.state_dict(),
        "trainer_state": trainer_state,
        "metrics": metrics or {},
        "gate_metrics": gate_metrics or {},
    }
    if extra_state:
        payload.update(extra_state)
    torch.save(payload, str(path))
    print(f"  Saved Phase 2 stage {stage_norm.upper()} checkpoint -> {path}")
    return path


def load_phase2_stage_checkpoint(
    model: ChessGNNModel,
    path: str | Path,
    *,
    strict: bool = False,
) -> Dict[str, Any]:
    """Load a split Phase 2 stage checkpoint into a model.

    Args:
        model: Model to receive weights.
        path: Checkpoint path.
        strict: Forwarded to ``load_state_dict``. Defaults to False because
            split-stage checkpoints intentionally omit inactive modules.

    Returns:
        Loaded checkpoint dictionary.
    """
    ckpt_path = Path(path)
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    state_dict = ckpt["model_state_dict"]
    shape_mismatch: List[str] = []
    skipped_schedule: List[str] = []
    if strict:
        incompatible = model.load_state_dict(state_dict, strict=True)
    else:
        cur_state = model.state_dict()
        filtered_state = {}
        for key, value in state_dict.items():
            if key.startswith("diffusion.schedule."):
                skipped_schedule.append(key)
                continue
            if key in cur_state and cur_state[key].shape != value.shape:
                shape_mismatch.append(key)
                continue
            filtered_state[key] = value
        incompatible = model.load_state_dict(filtered_state, strict=False)
    if not strict:
        missing = getattr(incompatible, "missing_keys", [])
        unexpected = getattr(incompatible, "unexpected_keys", [])
        if shape_mismatch:
            print(
                f"  WARN: skipped {len(shape_mismatch)} shape-mismatched keys "
                f"while loading {ckpt_path.name}"
            )
            logger.info(
                "Loaded %s with %d shape-mismatched keys skipped.",
                ckpt_path.name, len(shape_mismatch),
            )
        if skipped_schedule:
            logger.info(
                "Loaded %s with %d derived diffusion schedule buffers skipped.",
                ckpt_path.name, len(skipped_schedule),
            )
        if missing:
            logger.info(
                "Loaded %s with %d missing keys for selective stage model.",
                ckpt_path.name, len(missing),
            )
        if unexpected:
            logger.info(
                "Loaded %s with %d unexpected keys for selective stage model.",
                ckpt_path.name, len(unexpected),
            )
    print(
        f"  Loaded Phase 2 stage checkpoint <- {ckpt_path} "
        f"(stage={ckpt.get('stage')}, epoch={ckpt.get('epoch')})"
    )
    return ckpt
@dataclass
class TrainConfig:
    """Hyper-parameters for the full training pipeline."""

    # Directories
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "logs"

    # Device
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # Phase 1
    phase1_epochs: int = 50
    phase1_lr: float = 1e-4
    phase1_batch_size: int = 64
    phase1_grad_clip: float = 1.0
    phase1_weight_decay: float = 1e-5
    phase1_max_steps_per_epoch: int = 0  # 0 = no cap, >0 = stop each epoch after this many valid steps
    phase1_use_value_loss: bool = True  # False = skip value loss (use when value head is pre-trained via distillation)

    # Phase 2
    phase2_epochs: int = 40
    phase2_lr_vae: float = 1e-4
    phase2_lr_transition: float = 3e-4
    phase2_lr_diffusion: float = 1e-4
    phase2_lr_ebm: float = 1e-4
    phase2_batch_size: int = 32
    phase2_kl_warmup: int = 10
    phase2_kl_max_beta: float = 0.5
    phase2_free_bits_per_dim: float = 0.25
    phase2_active_dim_kl_threshold: float = 0.1
    phase2_use_value_loss: bool = True  # False = skip value_z + anchor_value losses in Phase 2
    phase2_freeze_encoder_epochs: int = 10
    # NOTE: Even after freeze_encoder_epochs expires, the encoder receives
    # ZERO gradient by default because:
    #   - phase2_encoder_receives_vae_grad = False (default)
    #   - phase2_encoder_receives_diff_ebm_grad = False (default)
    # The unfreeze only sets requires_grad=True; actual gradient flow
    # requires setting one or both of the flags above to True.
    # The encoder LR scheduler (CosineAnnealingLR) runs regardless,
    # but steps on params with zero gradient (wasted compute).
    phase2_grad_clip: float = 1.0
    phase2_diffusion_weight: float = 0.5
    phase2_ebm_weight: float = 0.3
    phase2_vae_weight: float = 1.0
    phase2_value_z_weight: float = 1.0
    phase2_recon_positions: int = 4  # number of positions to decode for reconstruction
    # Phase 2 integration fixes
    phase2_policy_z_weight: float = 1.0  # Weight for policy_z loss
    phase2_anchor_policy_weight: float = 0.5  # Anchor PolicyHead (Phase1-style) during Phase2
    phase2_anchor_value_weight: float = 0.5  # Anchor ValueHead (Phase1-style) during Phase2
    phase2_bridge_weight: float = 0.1  # h_node_to_z bridge consistency loss (MSE vs VAE mu)
    phase2_recon_node_weight: float = 1.0
    phase2_recon_edge_exist_weight: float = 0.25
    phase2_recon_edge_type_weight: float = 0.25
    phase2_recon_edge_feat_weight: float = 0.05
    phase2_recon_edge_pos_weight: float = 3.0
    phase2_recon_component_norm_enabled: bool = True
    phase2_recon_norm_alpha: float = 0.01
    phase2_recon_norm_eps: float = 1e-4
    phase2_recon_norm_clip_min: float = 0.25
    phase2_recon_norm_clip_max: float = 4.0
    phase2_train_phase1_heads: bool = True  # Include Phase1 heads in Phase2 encoder optimizer
    phase2_encoder_receives_vae_grad: bool = False  # Allow encoder grad from VAE after unfreeze
    phase2_encoder_receives_diff_ebm_grad: bool = False  # Allow encoder grad from Diff/EBM after unfreeze
    phase2_separate_diff_ebm_backward: bool = False  # Run diff/ebm backward separately to avoid gradient interference with VAE/transition when encoder grad enabled
    phase2_transition_use_mu_target: bool = True  # Use deterministic mu as transition target
    phase2_transition_detach_mu: bool = True  # Detach mu before transition (True=stable, False=VAE receives transition grad)
    phase2_transition_rollout_horizon: int = 3
    phase2_transition_rollout_weight: float = 0.5
    phase2_transition_rollout_max_windows: int = 128
    phase2_target_encoder_mode: str = "ema"  # "ema", "frozen", or "online"
    phase2_target_ema_decay: float = 0.995
    phase2_ebm_use_diffusion_negatives: bool = True
    phase2_ebm_diffusion_negative_steps: int = 2
    phase2_ebm_rewire_negative_edges: bool = True
    phase2_diffusion_policy_consistency_weight: float = 0.1
    phase2_max_steps_per_epoch: int = 0  # 0 = no cap, >0 = stop each epoch after this many valid steps
    # Deprecated compatibility flag. Phase 2 now always uses the split
    # 2A -> 2B -> 2C -> 2D pipeline through TrainingOrchestrator.run_phase2().
    phase2_split_enabled: bool = True
    # Stage 2A: VAE Foundation
    phase2a_max_epochs: int = 30
    phase2a_lr: float = 1e-4
    phase2a_gate_active_dim_frac: float = 0.30
    phase2a_gate_recon_plateau_threshold: float = 0.05
    phase2a_gate_posterior_std_min: float = 0.3
    phase2a_gate_posterior_std_max: float = 2.0
    phase2a_gate_value_z_max: float = 0.5
    phase2a_gate_value_z_anchor_ratio: float = 1.05
    # Stage 2B: Transition Dynamics
    phase2b_max_epochs: int = 20
    phase2b_lr: float = 3e-4
    phase2b_gate_trans_loss_max: float = 0.10
    phase2b_gate_rollout3_loss_max: float = 0.30
    phase2b_gate_plateau_threshold: float = 0.01
    # Stage 2C: Diffusion Sharpening
    phase2c_max_epochs: int = 15
    phase2c_lr: float = 1e-4
    phase2c_gate_loss_plateau_threshold: float = 0.05
    phase2c_gate_cosine_sim_min: float = 0.70
    phase2c_gate_node_edge_ratio_max: float = 2.0
    # Stage 2D: Joint Refinement + EBM
    phase2d_epochs: int = 10
    phase2d_lr_multiplier: float = 0.3
    phase2d_ebm_lr: float = 1e-4
    phase2d_train_encoder: bool = False
    phase2d_encoder_lr_multiplier: float = 0.01
    # ── Performance tuning ──
    phase2_empty_cache_interval: int = 64  # Call torch.cuda.empty_cache() every N optimizer steps (0=never)
    phase2_compile_enabled: bool = False  # torch.compile joint Phase 2 sub-modules
    phase2_compile_mode: str = "reduce-overhead"  # torch.compile mode
    # Phase 2 per-optimizer update ratios (1=every update, N=every N updates)
    phase2_update_ratio_vae: int = 1
    phase2_update_ratio_transition: int = 1
    phase2_update_ratio_diffusion: int = 1
    phase2_update_ratio_ebm: int = 1
    phase2_update_ratio_encoder: int = 1
    # Phase 2 loss normalization by moving average
    phase2_loss_norm_enabled: bool = False
    phase2_loss_norm_alpha: float = 0.01
    phase2_loss_norm_eps: float = 1e-4
    phase2_loss_norm_clip_min: float = 0.25
    phase2_loss_norm_clip_max: float = 4.0

    # Phase 3
    phase3_epochs: int = 200
    phase3_lr_adversarial: float = 3e-4
    phase3_lr_hierarchical: float = 1e-4
    phase3_batch_size: int = 16
    phase3_max_moves: int = 40
    phase3_grad_clip: float = 1.0
    phase3_nash_weight: float = 0.5
    phase3_contrastive_weight: float = 0.2
    phase3_diversity_weight: float = 0.1
    phase3_hierarchical_weight: float = 0.3

    # Phase 3 Self-Play
    phase3_games_per_iter: int = 50
    phase3_train_steps_per_iter: int = 200
    phase3_iterations: int = 200
    phase3_replay_buffer_size: int = 500_000
    phase3_replay_trajectory_size: int = 5_000
    phase3_search_top_k: int = 8
    phase3_dream_steps: int = 0  # Keep unconditioned latent dreaming off by default
    phase3_value_weight: float = 2.0
    phase3_value_outcome_weight: float = 0.7
    phase3_outcome_gamma: float = 0.997
    phase3_self_play_temperature: float = 1.5        # Higher temp for early diversity
    phase3_temperature_decay_move: int = 60          # Delay decay for longer exploration
    phase3_temperature_final: float = 0.3            # Higher final temp to avoid locked patterns
    phase3_max_game_length: int = 200
    phase3_encoder_lr: float = 0.0       # 0 = frozen encoder
    phase3_value_lr: float = 1e-4
    phase3_policy_lr: float = 1e-4
    phase3_transition_lr: float = 3e-5
    phase3_hierarchical_lr: float = 1e-4
    phase3_adversarial_lr: float = 3e-4
    phase3_vae_lr: float = 1e-5
    phase3_hier_min_len: int = 20
    phase3_adversarial_prob: float = 0.3
    phase3_search_enabled: bool = True
    phase3_position_batch_size: int = 32
    # Phase 3 integration fixes
    phase3_policy_z_weight: float = 0.5  # Weight for policy_z loss in Phase 3
    phase3_use_vae_posterior_for_search: bool = True  # Match Phase 2 latent space in self-play

    # Phase 3 MCTS (used when phase3_use_mcts=True)
    phase3_use_mcts: bool = False          # False = LatentSearch, True = LatentMCTS
    phase3_mcts_simulations: int = 200     # N simulations per move
    phase3_mcts_c_puct: float = 2.5        # exploration constant
    phase3_mcts_dirichlet_alpha: float = 1.0     # Stronger noise to break symmetry
    phase3_mcts_dirichlet_frac: float = 0.4      # Higher noise fraction
    phase3_mcts_dream_steps: int = 0       # 0 = ValueHead only, >0 = dream rollout

    # Phase 3 Parallel self-play (0 = sequential, >0 = multi-process + batched GPU)
    phase3_parallel_workers: int = 0
    phase3_inference_batch_size: int = 64
    phase3_inference_timeout_ms: float = 5.0

    # Logging
    log_interval: int = 50
    eval_interval: int = 5
    save_interval: int = 10
    # Architecture
    max_seq_len: int = 128
    n_game_transformer_layers: int = 6
    n_transition_layers: int = 4
    d_ff: int = 1024

    # Freeze pre-trained heads
    freeze_value_head: bool = False  # If True, freeze value_head + value_head_z (protect distillation quality)

    # Phase 1 V2
    phase1_label_smoothing: float = 0.05

    # Phase 2 V2
    phase2_transition_weight: float = 1.0

    # Phase 3 V2
    phase3_hier_z_seq_len: int = 60

    # Memory optimization
    use_amp: bool = False
    gradient_accum_steps: int = 1

    @classmethod
    def kaggle_t4(cls) -> "TrainConfig":
        """Preset for Kaggle T4 (16 GB VRAM)."""
        return cls(
            use_amp=True,
            gradient_accum_steps=4,
            phase1_batch_size=16,
            phase2_batch_size=8,
            phase3_batch_size=4,
            max_seq_len=128,
        )


# ---------------------------------------------------------------------------
#  Full-Game Phase 1 Trainer
# ---------------------------------------------------------------------------

class Phase1Trainer:
    """
    Phase 1 for full-game parallel architecture.

    Difference from V1: Input is an entire game batch from FullGameDataset,
    all positions processed in parallel via GameTransformer.
    """

    def __init__(self, model: ChessGNNModel, config: TrainConfig):
        self.model = model
        self.config = config
        self.device = torch.device(config.device)

        self.optimizer = torch.optim.AdamW(
            model.phase1_parameters(),
            lr=config.phase1_lr,
            weight_decay=config.phase1_weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=config.phase1_epochs,
            eta_min=config.phase1_lr * 0.01,
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=config.use_amp)
        self._accum_steps = config.gradient_accum_steps
        self._step_count = 0
        self._optimizer_stepped = False  # track whether optimizer.step fired this epoch

        # ── Freeze value heads to protect distillation quality ──
        if config.freeze_value_head:
            for p in model.value_head.parameters():
                p.requires_grad_(False)
            for p in model.value_head_z.parameters():
                p.requires_grad_(False)
            logger.info("Phase1Trainer: value_head + value_head_z frozen (freeze_value_head=True)")

    def train_step(self, batch: Dict) -> Dict[str, float]:
        """Single training step on a full-game batch.

        Optimized: value/policy heads only run on valid (non-padded) positions,
        saving ~30-50% compute and memory on the head computations.
        """
        self.model.train()

        # Legacy fallback: window-style batch ({graph_seq, legal_mask, policy_target, value_target}).
        if "graphs_flat" not in batch and "graph_seq" in batch:
            graph_seq = [g.to(self.device) for g in batch["graph_seq"]]
            legal_mask = batch.get("legal_mask")
            if legal_mask is not None:
                legal_mask = legal_mask.to(self.device)

            policy_targets = batch["policy_target"].to(self.device)
            value_targets = batch["value_target"].to(self.device)

            with torch.amp.autocast("cuda", enabled=self.config.use_amp):
                out = self.model.forward_phase1(graph_seq, legal_mask)
                policy_logits = out.get("policy_logits", out["policy"]).view(policy_targets.size(0), -1)
                values = out["value"].squeeze(-1)

                policy_loss = F.cross_entropy(policy_logits, policy_targets)
                if self.config.phase1_use_value_loss:
                    value_loss = F.mse_loss(values, value_targets)
                else:
                    value_loss = torch.tensor(0.0, device=self.device)
                loss = (policy_loss + value_loss) / self._accum_steps

            if not torch.isfinite(loss):
                return {
                    "loss": float('nan'),
                    "policy_loss": float('nan'),
                    "value_loss": float('nan'),
                    "policy_acc_top1": 0.0,
                    "n_valid_positions": int(policy_targets.numel()),
                    "lr": self.optimizer.param_groups[0]["lr"],
                }

            self.scaler.scale(loss).backward()
            self._step_count += 1

            if self._step_count % self._accum_steps == 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.phase1_parameters(), self.config.phase1_grad_clip,
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                self._step_count = 0
                self._optimizer_stepped = True

            with torch.no_grad():
                pred = policy_logits.argmax(dim=-1)
                acc = (pred == policy_targets).float().mean().item()

            return {
                "loss": loss.item() * self._accum_steps,
                "policy_loss": policy_loss.item(),
                "value_loss": value_loss.item(),
                "policy_acc_top1": acc,
                "n_valid_positions": int(policy_targets.numel()),
                "lr": self.optimizer.param_groups[0]["lr"],
            }

        graphs_flat = batch["graphs_flat"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)
        policy_targets = batch["policy_targets"].to(self.device)
        value_targets = batch["value_targets"].to(self.device)
        # Keep legal_masks as bool for VRAM efficiency — PolicyHead already uses .bool()
        legal_masks = batch["legal_masks"].to(self.device)
        B = batch["batch_size"]
        T = batch["max_seq_len"]

        with torch.amp.autocast("cuda", enabled=self.config.use_amp):
            # 1. Encode all positions (causal attention needs full sequence)
            enc = self.model.encode_game(graphs_flat, B, T, attention_mask)
            game_emb = enc["game_emb"]       # [B, T, d_z]
            h_node_seq = enc["h_node_seq"]   # [B, T, 64, d_node]

            # 2. Extract ONLY valid (non-padded) positions for heads
            valid_idx = attention_mask.view(-1).nonzero(as_tuple=True)[0]
            n_valid = valid_idx.numel()

            z_valid = game_emb.reshape(B * T, -1)[valid_idx]          # [N_valid, d_z]
            h_valid = h_node_seq.reshape(B * T, 64, -1)[valid_idx]    # [N_valid, 64, d_node]
            masks_valid = legal_masks.reshape(B * T, 64, 64)[valid_idx]

            # 3. Value + Policy on valid positions only
            values = self.model.value_head(z_valid).squeeze(-1)        # [N_valid]
            policy_logits = self.model.policy_head(
                z_valid, h_valid, masks_valid,
            ).view(n_valid, -1)                                        # [N_valid, 4096]

            # 4. Losses — targets already filtered by valid_idx
            policy_tgt = policy_targets.view(-1)[valid_idx]
            value_tgt = value_targets.view(-1)[valid_idx]

            # Defensive: if any target points to an illegal move (data pipeline
            # bug), the log_softmax of -inf logit → inf loss → NaN.  Catch it
            # early with a clear diagnostic instead of a silent NaN.
            legal_flat = masks_valid.view(n_valid, -1).gt(0)  # [N_valid, 4096]
            tgt_legal = legal_flat[torch.arange(n_valid, device=legal_flat.device), policy_tgt]
            if not tgt_legal.all():
                n_bad = int((~tgt_legal).sum().item())
                logger.warning(
                    "Phase 1: %d/%d policy targets are on illegal moves — "
                    "data pipeline may be corrupted. Clamping targets to first legal move.",
                    n_bad, n_valid,
                )
                # Clamp each bad target to its first legal move index
                first_legal = legal_flat.float().argmax(dim=-1)  # [N_valid]
                policy_tgt = torch.where(tgt_legal, policy_tgt, first_legal)

            # NOTE: F.cross_entropy(label_smoothing>0) with -inf masked
            # logits produces inf loss (smoothing averages -log_softmax
            # over ALL classes, including illegal moves at -inf).
            # Fix: apply label smoothing only over legal moves.
            eps = self.config.phase1_label_smoothing
            if eps > 0:
                log_probs = F.log_softmax(policy_logits, dim=-1)
                nll = -log_probs.gather(1, policy_tgt.unsqueeze(1)).squeeze(1)
                legal_flat = masks_valid.view(n_valid, -1).bool()
                n_legal = legal_flat.float().sum(dim=-1).clamp(min=1)
                log_probs_safe = log_probs.masked_fill(~legal_flat, 0.0)
                smooth = -log_probs_safe.sum(dim=-1) / n_legal
                policy_loss = ((1 - eps) * nll + eps * smooth).mean()
            else:
                policy_loss = F.cross_entropy(policy_logits, policy_tgt)
            if self.config.phase1_use_value_loss:
                value_loss = F.mse_loss(values, value_tgt)
            else:
                value_loss = torch.tensor(0.0, device=self.device)

            loss = (policy_loss + value_loss) / self._accum_steps

        # Guard: don't backward NaN/Inf (corrupts accumulated grads
        # and desyncs _step_count with gradient accumulation)
        if not torch.isfinite(loss):
            return {
                "loss": float('nan'),
                "policy_loss": float('nan'),
                "value_loss": float('nan'),
                "policy_acc_top1": 0.0,
                "n_valid_positions": n_valid,
                "lr": self.optimizer.param_groups[0]["lr"],
            }

        self.scaler.scale(loss).backward()
        self._step_count += 1

        if self._step_count % self._accum_steps == 0:
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                self.model.phase1_parameters(), self.config.phase1_grad_clip,
            )
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad(set_to_none=True)
            self._step_count = 0
            self._optimizer_stepped = True

        with torch.no_grad():
            pred = policy_logits.argmax(dim=-1)
            acc = (pred == policy_tgt).float().mean().item()

        return {
            "loss": loss.item() * self._accum_steps,
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "policy_acc_top1": acc,
            "n_valid_positions": n_valid,
            "lr": self.optimizer.param_groups[0]["lr"],
        }

    def end_epoch(self):
        # Flush any remaining accumulated gradients
        if self._step_count % self._accum_steps != 0:
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                self.model.phase1_parameters(), self.config.phase1_grad_clip,
            )
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad(set_to_none=True)
            self._step_count = 0
            self._optimizer_stepped = True

        # Only advance LR schedule after optimizer has actually stepped
        if self._optimizer_stepped:
            self.scheduler.step()
        self._optimizer_stepped = False

    def train_epoch(self, dataloader: DataLoader, epoch: int = 0) -> Dict[str, float]:
        metrics_sum: Dict[str, float] = {}
        n_steps = 0
        cfg_cap = int(getattr(self.config, "phase1_max_steps_per_epoch", 0) or 0)
        max_steps = cfg_cap if cfg_cap > 0 else None
        dataset = getattr(dataloader, "dataset", None)
        if hasattr(dataset, "set_epoch"):
            dataset.set_epoch(epoch)

        try:
            n_batches = len(dataloader)
        except TypeError:
            n_batches = None

        if n_batches is not None and n_batches > 0:
            log_every = max(1, min(self.config.log_interval, n_batches // 4 or 1))
        else:
            log_every = max(1, self.config.log_interval)

        for batch in dataloader:
            # Guard: collate_fn returns {} for empty batches (exhausted IterableDataset).
            if not batch:
                continue

            step_metrics = self.train_step(batch)

            # Skip NaN/Inf steps (AMP overflow or bad data)
            if not math.isfinite(step_metrics.get("loss", 0.0)):
                print(f"  [WARNING] Inf/NaN loss at step {n_steps + 1}, skipping accumulation")
                self.optimizer.zero_grad(set_to_none=True)
                self._step_count = 0
                continue

            for k, v in step_metrics.items():
                metrics_sum[k] = metrics_sum.get(k, 0.0) + v
            n_steps += 1

            if max_steps is not None and n_steps >= max_steps:
                break

            if n_steps % log_every == 0:
                avg = {k: v / n_steps for k, v in metrics_sum.items()}
                progress = f"{n_steps}/{n_batches}" if n_batches is not None else f"{n_steps}"
                print(
                    f"  [E{epoch} {progress}] "
                    f"loss={avg['loss']:.4f} "
                    f"policy={avg['policy_loss']:.4f} "
                    f"value={avg['value_loss']:.4f} "
                    f"acc={avg['policy_acc_top1']:.3f}"
                )

        self.end_epoch()
        if n_steps == 0:
            return {"loss": float("nan"), "n_steps": 0, "hit_max_steps": False}
        avg = {k: v / n_steps for k, v in metrics_sum.items()}
        avg["n_steps"] = n_steps
        avg["hit_max_steps"] = bool(max_steps is not None and n_steps >= max_steps)
        return avg


# ---------------------------------------------------------------------------
#  Full-Game Phase 2 Trainer
# ---------------------------------------------------------------------------

class Phase2Trainer:
    """
    Phase 2 world model for full-game parallel architecture.

    All transitions computed in a single causal Transformer pass.

    Features:
      - NaN guard: ALL losses checked before any backward
      - Config-driven loss weights (vae/transition/diffusion/ebm)
      - Multi-position VAE reconstruction (not just last position)
      - LR schedulers (CosineAnnealing) for all optimizers
      - Hard negative samples for EBM training
      - Optimizer state save/load for proper resume
      - Adjacency extraction helper (clean, reusable)
      - Recon loss clamping to prevent gradient explosion
      - Adaptive VAE weight reduction when recon spikes
    """

    def __init__(self, model: ChessGNNModel, config: TrainConfig):
        self.model = model
        self.config = config
        self.device = torch.device(config.device)

        p2 = model.phase2_parameters()
        self._phase1_head_params = (
            list(model.value_head.parameters())
            + list(model.policy_head.parameters())
        )
        self._param_category: Dict[int, str] = {}
        for cat_name, params in p2.items():
            for p in params:
                self._param_category[id(p)] = cat_name
        for p in self._phase1_head_params:
            self._param_category[id(p)] = "phase1_heads"
        self._param_name: Dict[int, str] = {
            id(p): name for name, p in model.named_parameters()
        }
        for p in self._phase1_head_params:
            p.requires_grad_(config.phase2_train_phase1_heads)

        # ── Freeze value heads to protect distillation quality ──
        if config.freeze_value_head:
            for p in model.value_head.parameters():
                p.requires_grad_(False)
            for p in model.value_head_z.parameters():
                p.requires_grad_(False)
            logger.info("Phase2Trainer: value_head + value_head_z frozen (freeze_value_head=True)")

        encoder_opt_params = list(p2["encoder"])
        if config.phase2_train_phase1_heads:
            encoder_opt_params += self._phase1_head_params

        # ── Encoder optimizer (frozen initially, activated after warmup) ──
        self.opt_encoder = torch.optim.AdamW(
            encoder_opt_params,
            lr=config.phase2_lr_vae * 0.1,  # slower LR for encoder fine-tuning
        )

        self.opt_vae = torch.optim.AdamW(
            p2["vae"] + p2["value_z"] + p2["policy_z"],
            lr=config.phase2_lr_vae,
        )
        self.opt_transition = torch.optim.Adam(
            p2["transition"], lr=config.phase2_lr_transition,
        )
        self.opt_diffusion = torch.optim.Adam(
            p2["diffusion"], lr=config.phase2_lr_diffusion,
        )
        self.opt_ebm = torch.optim.Adam(
            p2["ebm"], lr=config.phase2_lr_ebm,
        )

        # ── LR Schedulers ──
        # T_max = 2× epochs so cosine decay is gentler: at epoch N (the last
        # epoch) LR sits at ~55% of initial instead of <1%.  eta_min floor
        # raised to 10% of initial LR (was 1%) to avoid vanishing updates.
        T_max = max(config.phase2_epochs * 2, 1)
        _eta_ratio = 0.1  # floor = 10% of initial LR (was 0.01)
        self.sched_vae = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.opt_vae, T_max=T_max, eta_min=config.phase2_lr_vae * _eta_ratio,
        )
        self.sched_transition = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.opt_transition, T_max=T_max, eta_min=config.phase2_lr_transition * _eta_ratio,
        )
        self.sched_diffusion = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.opt_diffusion, T_max=T_max, eta_min=config.phase2_lr_diffusion * _eta_ratio,
        )
        self.sched_ebm = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.opt_ebm, T_max=T_max, eta_min=config.phase2_lr_ebm * _eta_ratio,
        )
        self.sched_encoder = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.opt_encoder, T_max=T_max, eta_min=config.phase2_lr_vae * _eta_ratio * 0.1,
        )

        self.scaler = torch.amp.GradScaler("cuda", enabled=config.use_amp, growth_interval=2000, backoff_factor=0.25)
        self._accum_steps = config.gradient_accum_steps
        self._step_count = 0
        self._optimizer_stepped = False
        self._opt_stepped_in_epoch = {
            "vae": False,
            "transition": False,
            "diffusion": False,
            "ebm": False,
            "encoder": False,
        }
        self._opt_update_event = 0
        self._update_ratio = {
            "vae": max(1, int(getattr(config, "phase2_update_ratio_vae", 1) or 1)),
            "transition": max(1, int(getattr(config, "phase2_update_ratio_transition", 1) or 1)),
            "diffusion": max(1, int(getattr(config, "phase2_update_ratio_diffusion", 1) or 1)),
            "ebm": max(1, int(getattr(config, "phase2_update_ratio_ebm", 1) or 1)),
            "encoder": max(1, int(getattr(config, "phase2_update_ratio_encoder", 1) or 1)),
        }
        self._opt_stats_epoch: Dict[str, Dict[str, int]] = {}
        self._reset_optimizer_stats_epoch()

        # ── Recon loss tracking for adaptive weight ──
        self._recon_ema: Optional[float] = None  # initialized on first valid recon value
        self._recon_ema_alpha = 0.01   # slow-moving average
        self._recon_clamp_max = 5.0    # hard cap to prevent gradient explosion
        self._recon_spike_threshold = 2.0  # if recon > 2x EMA → reduce VAE weight
        # EMA-normalized multi-objective loss balancing.
        self._loss_norm_enabled = bool(getattr(config, "phase2_loss_norm_enabled", False))
        self._loss_norm_alpha = float(getattr(config, "phase2_loss_norm_alpha", 0.01))
        self._loss_norm_eps = float(getattr(config, "phase2_loss_norm_eps", 1e-4))
        self._loss_norm_clip_min = float(getattr(config, "phase2_loss_norm_clip_min", 0.25))
        self._loss_norm_clip_max = float(getattr(config, "phase2_loss_norm_clip_max", 4.0))
        self._loss_ema = {
            "vae": 1.0,
            "transition": 1.0,
            "diffusion": 1.0,
            "ebm": 1.0,
        }
        self._recon_component_norm_enabled = bool(
            getattr(config, "phase2_recon_component_norm_enabled", False)
        )
        self._recon_norm_alpha = float(getattr(config, "phase2_recon_norm_alpha", 0.01))
        self._recon_norm_eps = float(getattr(config, "phase2_recon_norm_eps", 1e-4))
        self._recon_norm_clip_min = float(
            getattr(config, "phase2_recon_norm_clip_min", 0.25)
        )
        self._recon_norm_clip_max = float(
            getattr(config, "phase2_recon_norm_clip_max", 4.0)
        )
        self._recon_component_ema = {
            "node": 1.0,
            "edge_exist": 1.0,
            "edge_type": 1.0,
            "edge_feat": 1.0,
        }
        self._warned_encoder_isolated = False
        self._warned_encoder_no_grad = False
        self._last_encoder_has_grad = False

        # ── Target encoder for stable transition targets ──
        self._target_encoder_mode = str(
            getattr(config, "phase2_target_encoder_mode", "ema") or "ema"
        ).lower()
        if self._target_encoder_mode not in {"ema", "frozen", "online"}:
            logger.warning(
                "Unknown phase2_target_encoder_mode=%s; falling back to 'ema'.",
                self._target_encoder_mode,
            )
            self._target_encoder_mode = "ema"
        self._target_ema_decay = float(getattr(config, "phase2_target_ema_decay", 0.995))
        self.target_game_encoder = None
        self.target_pos_to_z = None
        self.target_game_transformer = None
        self.target_square_cross_attn = None
        self.target_vae_posterior = None
        if self._target_encoder_mode in {"ema", "frozen"}:
            self.target_game_encoder = copy.deepcopy(model.game_encoder).to(self.device)
            self.target_pos_to_z = copy.deepcopy(model.pos_to_z).to(self.device)
            self.target_game_transformer = copy.deepcopy(model.game_transformer).to(self.device)
            self.target_square_cross_attn = copy.deepcopy(model.square_cross_attn).to(self.device)
            self.target_vae_posterior = copy.deepcopy(model.vae_posterior).to(self.device)
            for module in self._target_modules():
                module.eval()
                for p in module.parameters():
                    p.requires_grad_(False)

        # ── torch.compile support (optional, off by default) ──
        self._compile_enabled = bool(getattr(config, "phase2_compile_enabled", False))
        if self._compile_enabled and hasattr(torch, "compile"):
            compile_mode = str(getattr(config, "phase2_compile_mode", "reduce-overhead") or "reduce-overhead")
            _compile_opts = {"mode": compile_mode} if compile_mode != "default" else {}
            try:
                # Compile heaviest sub-modules independently to avoid
                # recompilation cascades from variable edge counts.
                model.game_encoder.gnn = torch.compile(
                    model.game_encoder.gnn, **_compile_opts,
                )
                model.game_transformer = torch.compile(
                    model.game_transformer, **_compile_opts,
                )
                model.vae_decoder = torch.compile(
                    model.vae_decoder, **_compile_opts,
                )
                logger.info("Phase2Trainer: torch.compile enabled (mode=%s) for gnn, transformer, vae_decoder", compile_mode)
            except Exception as exc:
                logger.warning("Phase2Trainer: torch.compile failed (%s) — continuing without compilation", exc)
                self._compile_enabled = False

        # ── Performance: cache expensive attribute lookups ──
        self._cfg_device = self.device
        self._cfg_use_amp = config.use_amp
        self._cfg_grad_clip = config.phase2_grad_clip
        self._cfg_vae_weight = config.phase2_vae_weight
        self._cfg_transition_weight = config.phase2_transition_weight
        self._cfg_diffusion_weight = config.phase2_diffusion_weight
        self._cfg_ebm_weight = config.phase2_ebm_weight
        self._cfg_value_z_weight = config.phase2_value_z_weight
        self._cfg_policy_z_weight = config.phase2_policy_z_weight
        self._cfg_anchor_value_weight = config.phase2_anchor_value_weight
        self._cfg_anchor_policy_weight = config.phase2_anchor_policy_weight
        self._cfg_bridge_weight = config.phase2_bridge_weight
        self._cfg_recon_positions = config.phase2_recon_positions
        self._cfg_kl_warmup = config.phase2_kl_warmup
        self._cfg_kl_max_beta = float(getattr(config, "phase2_kl_max_beta", 1.0))
        self._cfg_freeze_encoder_epochs = config.phase2_freeze_encoder_epochs
        self._cfg_transition_use_mu_target = config.phase2_transition_use_mu_target
        self._cfg_empty_cache_interval = max(0, int(getattr(config, "phase2_empty_cache_interval", 64) or 0))
        self._all_opts = [self.opt_vae, self.opt_transition, self.opt_diffusion, self.opt_ebm, self.opt_encoder]

    @staticmethod
    def _phase2_nan_metrics() -> Dict[str, float]:
        """Standard payload for skipped/invalid phase-2 steps."""
        return {
            k: float("nan")
            for k in (
                "vae", "kl", "recon", "value_z", "policy_z", "anchor_value", "anchor_policy", "beta",
                "transition", "diffusion", "ebm", "weighted_loss",
            )
        }

    def _extract_last_timestep_edges(
        self,
        edge_index: torch.Tensor,  # [2, E_total]
        h_edge_flat: torch.Tensor,  # [E_total, d_edge]
        B: int, T: int,
    ):
        """Extract edges for last timestep, rebase to per-sample [0, B*64)."""
        t_index = torch.full(
            (B,),
            max(T - 1, 0),
            dtype=torch.long,
            device=self.device,
        )
        return self._extract_timestep_edges(edge_index, h_edge_flat, B, T, t_index)

    def _sample_valid_timesteps(self, attention_mask: torch.Tensor) -> torch.Tensor:
        """Sample one valid timestep index per sample from the True mask positions.

        Attention masks in this pipeline are left-padded ([False ... True]), so
        sampling from [0, valid_len) can hit padded indices. We sample directly
        over true positions instead.
        """
        valid_mask = attention_mask.bool()  # [B, T]
        B, T = valid_mask.shape
        has_valid = valid_mask.any(dim=1)

        # Argmax over random scores masked to valid positions gives a uniform
        # sample over the valid set for each row.
        rand_scores = torch.rand(B, T, device=attention_mask.device)
        rand_scores = rand_scores.masked_fill(~valid_mask, -1.0)
        sampled = rand_scores.argmax(dim=1)

        if not has_valid.all():
            fallback = torch.full_like(sampled, T - 1)
            sampled = torch.where(has_valid, sampled, fallback)

        return sampled.long()

    def _extract_timestep_edges(
        self,
        edge_index: torch.Tensor,      # [2, E_total], node ids in [0, B*T*64)
        h_edge_flat: torch.Tensor,     # [E_total, d_edge]
        B: int,
        T: int,
        t_index: torch.Tensor,         # [B], selected timestep per sample
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract edges at per-sample timesteps and rebase to [0, B*64)."""
        if edge_index.size(1) == 0:
            return (
                torch.zeros(2, 0, dtype=torch.long, device=self.device),
                torch.zeros(0, self.model.d_edge, device=self.device),
            )

        src_nodes = edge_index[0]
        edge_batch_item = src_nodes // (T * 64)                 # [E]
        edge_local_t = (src_nodes % (T * 64)) // 64             # [E]
        sel_mask = edge_local_t == t_index[edge_batch_item]     # [E]

        if not sel_mask.any():
            return (
                torch.zeros(2, 0, dtype=torch.long, device=self.device),
                torch.zeros(0, self.model.d_edge, device=self.device),
            )

        e_idx_sel = edge_index[:, sel_mask]
        h_edge_sel = h_edge_flat[sel_mask]
        e_batch = edge_batch_item[sel_mask]
        e_t = t_index[e_batch]

        base_offset = e_batch * T * 64 + e_t * 64
        e_idx_local = e_idx_sel - base_offset.unsqueeze(0)
        e_idx_rebased = e_idx_local + (e_batch * 64).unsqueeze(0)

        return e_idx_rebased, h_edge_sel

    def _build_target_adjacency(
        self,
        edge_index: torch.Tensor,
        B: int, T: int,
    ) -> torch.Tensor:
        """Build [B, 64, 64] adjacency matrix from flat edge_index for last timestep."""
        target_adj = torch.zeros(B, 64, 64, device=self.device)
        if edge_index.size(1) == 0:
            return target_adj

        src_nodes = edge_index[0]
        edge_batch_item = src_nodes // (T * 64)
        edge_local_t = (src_nodes % (T * 64)) // 64
        last_t_mask = (edge_local_t == (T - 1))

        e_idx_last = edge_index[:, last_t_mask]
        e_batch = edge_batch_item[last_t_mask]
        base_offset = e_batch * T * 64 + (T - 1) * 64
        e_local = e_idx_last - base_offset.unsqueeze(0)
        target_adj[e_batch, e_local[0], e_local[1]] = 1.0

        return target_adj

    def _build_recon_targets_for_samples(
        self,
        edge_index: torch.Tensor,        # [2, E_total]
        edge_types: torch.Tensor,        # [E_total]
        edge_features: torch.Tensor,     # [E_total, d_raw_edge]
        sample_idx: torch.Tensor,        # [N], graph ids in [0, B*T)
        pred_src: torch.Tensor,          # [N, top_k]
        pred_dst: torch.Tensor,          # [N, top_k]
        n_graphs: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build reconstruction targets for sampled positions.

        Decoder predicts one edge type per (src, dst) pair. When GT contains
        multiple edge types for the same pair, mark it ambiguous and exclude
        that prediction from edge-type/edge-feature supervision.
        """
        n_samples = int(sample_idx.numel())
        top_k = int(pred_src.size(1)) if pred_src.dim() == 2 else 0
        d_raw_edge = int(edge_features.size(-1)) if edge_features.dim() == 2 else 0

        target_adj = torch.zeros(n_samples, 64, 64, device=self.device)
        target_edge_types = torch.zeros(
            n_samples, top_k, dtype=torch.long, device=self.device,
        )
        target_edge_mask = torch.zeros(
            n_samples, top_k, dtype=torch.bool, device=self.device,
        )
        target_edge_features = torch.zeros(
            n_samples, top_k, d_raw_edge, device=self.device,
        )
        target_edge_feature_mask = torch.zeros(
            n_samples, top_k, dtype=torch.bool, device=self.device,
        )

        if n_samples == 0 or edge_index.size(1) == 0 or top_k == 0:
            return (
                target_adj,
                target_edge_types,
                target_edge_mask,
                target_edge_features,
                target_edge_feature_mask,
            )

        if edge_features.dim() != 2:
            raise ValueError(
                f"edge_features must be rank-2 [E, d_raw_edge], got rank={edge_features.dim()}"
            )
        if edge_index.size(1) != edge_types.numel() or edge_index.size(1) != edge_features.size(0):
            raise ValueError(
                "edge_index/edge_types/edge_features length mismatch: "
                f"E_index={edge_index.size(1)} E_types={edge_types.numel()} E_feat={edge_features.size(0)}"
            )

        sample_idx = sample_idx.long()
        src_all = edge_index[0].long()
        dst_all = edge_index[1].long()
        edge_types_all = edge_types.to(self.device).long()
        edge_features_all = edge_features.to(self.device)

        graph_of_edge = src_all // 64  # [E]
        valid_graph = (graph_of_edge >= 0) & (graph_of_edge < n_graphs)
        if not valid_graph.all():
            src_all = src_all[valid_graph]
            dst_all = dst_all[valid_graph]
            edge_types_all = edge_types_all[valid_graph]
            edge_features_all = edge_features_all[valid_graph]
            graph_of_edge = graph_of_edge[valid_graph]

        if graph_of_edge.numel() == 0:
            return (
                target_adj,
                target_edge_types,
                target_edge_mask,
                target_edge_features,
                target_edge_feature_mask,
            )

        sample_lookup = torch.full(
            (n_graphs,), -1, dtype=torch.long, device=self.device,
        )
        sample_lookup[sample_idx] = torch.arange(
            n_samples, dtype=torch.long, device=self.device,
        )

        edge_sample_row = sample_lookup[graph_of_edge]  # [E], -1 if edge graph not sampled
        selected = edge_sample_row >= 0
        if not selected.any():
            return (
                target_adj,
                target_edge_types,
                target_edge_mask,
                target_edge_features,
                target_edge_feature_mask,
            )

        edge_sample_row = edge_sample_row[selected]
        local_src = (src_all[selected] % 64).long()
        local_dst = (dst_all[selected] % 64).long()
        edge_t = edge_types_all[selected]
        edge_feat = edge_features_all[selected]

        # Adjacency labels for sampled positions.
        target_adj[edge_sample_row, local_src, local_dst] = 1.0

        # Build pair-level type table with ambiguity flags.
        pair_id = local_src * 64 + local_dst  # [0..4095]
        packed_key = edge_sample_row * 4096 + pair_id
        sort_idx = torch.argsort(packed_key)
        packed_sorted = packed_key[sort_idx]
        type_sorted = edge_t[sort_idx]
        feat_sorted = edge_feat[sort_idx]

        unique_keys, counts = torch.unique_consecutive(
            packed_sorted, return_counts=True,
        )
        group_ids = torch.repeat_interleave(
            torch.arange(unique_keys.numel(), device=self.device), counts,
        )

        min_types = torch.full(
            (unique_keys.numel(),),
            torch.iinfo(torch.long).max,
            dtype=torch.long,
            device=self.device,
        )
        max_types = torch.full(
            (unique_keys.numel(),),
            torch.iinfo(torch.long).min,
            dtype=torch.long,
            device=self.device,
        )
        min_types.scatter_reduce_(0, group_ids, type_sorted, reduce="amin", include_self=True)
        max_types.scatter_reduce_(0, group_ids, type_sorted, reduce="amax", include_self=True)
        ambiguous = min_types != max_types

        feat_sum = torch.zeros(
            unique_keys.numel(), edge_feat.size(-1),
            dtype=feat_sorted.dtype, device=self.device,
        )
        feat_sum.index_add_(0, group_ids, feat_sorted)
        feat_mean = feat_sum / counts.to(feat_sum.dtype).unsqueeze(1).clamp(min=1.0)

        pred_pair_id = pred_src.long() * 64 + pred_dst.long()  # [N, top_k]
        sample_offsets = (
            torch.arange(n_samples, device=self.device, dtype=torch.long).unsqueeze(1)
            * 4096
        )
        pred_flat_keys = (sample_offsets + pred_pair_id).reshape(-1)

        if unique_keys.numel() > 0 and pred_flat_keys.numel() > 0:
            insert_pos = torch.searchsorted(unique_keys, pred_flat_keys)
            clamped_pos = insert_pos.clamp(max=unique_keys.numel() - 1)
            found = (insert_pos < unique_keys.numel()) & (unique_keys[clamped_pos] == pred_flat_keys)

            valid_flat = torch.zeros_like(found)
            valid_flat[found] = ~ambiguous[clamped_pos[found]]

            if valid_flat.any():
                pred_type_flat = min_types[clamped_pos[valid_flat]]
                pred_feat_flat = feat_mean[clamped_pos[valid_flat]]

                target_edge_types.view(-1)[valid_flat] = pred_type_flat
                target_edge_features.view(-1, edge_feat.size(-1))[valid_flat] = pred_feat_flat

            target_edge_mask = valid_flat.view(n_samples, top_k)
            target_edge_feature_mask = target_edge_mask.clone()

        return (
            target_adj,
            target_edge_types,
            target_edge_mask,
            target_edge_features,
            target_edge_feature_mask,
        )

    def _generate_hard_negatives(
        self, h_node: torch.Tensor, B: int,
    ) -> torch.Tensor:
        """Generate hard negative samples for EBM by shuffling piece embeddings.

        Vectorized over batch — no Python for-loop.
        """
        # Random permutation per sample: argsort over random keys
        rand_keys = torch.rand(B, 64, device=h_node.device)
        perm = torch.argsort(rand_keys, dim=1)  # [B, 64]
        neg = h_node[torch.arange(B, device=h_node.device).unsqueeze(1), perm]
        # Add small noise for diversity
        neg = neg + 0.1 * torch.randn_like(neg)
        return neg

    def _apply_phase2_freeze_state(self, freeze_enc: bool) -> None:
        """Apply freeze/unfreeze policy for encoder and Phase1 anchor heads."""
        for p in self.model.phase2_parameters()["encoder"]:
            p.requires_grad_(not freeze_enc)

        # Keep Phase1 heads frozen while encoder is frozen to avoid stale gradient buildup.
        train_phase1_heads = self.config.phase2_train_phase1_heads and (not freeze_enc)
        for p in self._phase1_head_params:
            p.requires_grad_(train_phase1_heads)

        if freeze_enc:
            self.opt_encoder.zero_grad(set_to_none=True)

    def _encoder_grad_policy(self, freeze_enc: bool) -> Dict[str, bool]:
        """Centralized encoder gradient policy for Phase 2.

        Returns a dict with keys:
          - detach_vae:       True → detach game_emb before VAE posterior
          - detach_diff_ebm:  True → detach h_node/h_edge before Diffusion/EBM

        IMPORTANT: With both phase2_encoder_receives_vae_grad=False and
        phase2_encoder_receives_diff_ebm_grad=False (defaults), the encoder
        receives NO gradient from any Phase 2 component even after unfreeze.
        Only the anchor heads (value_head, policy_head) can flow gradient
        to the encoder, and they are also detached when detach_vae=True.
        
        To actually train the encoder in Phase 2, set one or both flags to True.
        """
        cfg = self.config
        return {
            "detach_vae": freeze_enc or not bool(getattr(cfg, "phase2_encoder_receives_vae_grad", False)),
            "detach_diff_ebm": freeze_enc or not bool(getattr(cfg, "phase2_encoder_receives_diff_ebm_grad", False)),
        }

    def _reset_optimizer_stats_epoch(self) -> None:
        """Reset per-optimizer step counters for the current epoch."""
        self._opt_stats_epoch = {
            name: {
                "attempted": 0,
                "stepped": 0,
                "nonfinite_skipped": 0,
                "ratio_skipped": 0,
            }
            for name in ("vae", "transition", "diffusion", "ebm", "encoder")
        }

    def _epoch_optimizer_metrics(self) -> Dict[str, float]:
        """Export per-optimizer training diagnostics for logging/checkpoint metadata."""
        metrics: Dict[str, float] = {}
        for name, stat in self._opt_stats_epoch.items():
            attempted = int(stat.get("attempted", 0))
            stepped = int(stat.get("stepped", 0))
            nonfinite_skipped = int(stat.get("nonfinite_skipped", 0))
            ratio_skipped = int(stat.get("ratio_skipped", 0))
            success_rate = (stepped / attempted) if attempted > 0 else 0.0
            prefix = f"opt_{name}_"
            metrics[prefix + "attempted"] = float(attempted)
            metrics[prefix + "stepped"] = float(stepped)
            metrics[prefix + "nonfinite_skipped"] = float(nonfinite_skipped)
            metrics[prefix + "ratio_skipped"] = float(ratio_skipped)
            metrics[prefix + "success_rate"] = float(success_rate)
        return metrics

    def _target_modules(self) -> List[nn.Module]:
        """Return EMA/frozen target modules when target encoding is enabled."""
        modules = [
            self.target_game_encoder,
            self.target_pos_to_z,
            self.target_game_transformer,
            self.target_square_cross_attn,
            self.target_vae_posterior,
        ]
        return [m for m in modules if m is not None]

    def _encode_target_posterior(
        self,
        graphs_flat: ChessGraph,
        batch_size: int,
        max_seq_len: int,
        attention_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode transition targets through the frozen/EMA teacher branch."""
        if self._target_encoder_mode == "online" or not self._target_modules():
            enc_t1 = self.model.encode_game(
                graphs_flat, batch_size, max_seq_len, attention_mask,
            )
            game_emb_t1 = enc_t1["game_emb"]
            mu_t1, logvar_t1 = self.model.vae_posterior(game_emb_t1)
            return mu_t1, logvar_t1

        assert self.target_game_encoder is not None
        assert self.target_pos_to_z is not None
        assert self.target_game_transformer is not None
        assert self.target_square_cross_attn is not None
        assert self.target_vae_posterior is not None

        h_node_seq, graph_emb_raw, _, _ = self.target_game_encoder(
            graphs_flat,
            batch_size,
            max_seq_len,
            attention_mask,
        )
        z_input = self.target_pos_to_z(graph_emb_raw)
        game_emb = self.target_game_transformer(
            z_input,
            attention_mask=attention_mask,
            is_causal=True,
        )
        game_emb = self.target_square_cross_attn(game_emb, h_node_seq)
        mu_t1, logvar_t1 = self.target_vae_posterior(game_emb)
        return mu_t1, logvar_t1

    @torch.no_grad()
    def _update_target_encoder(self) -> None:
        """EMA-update the target encoder stack after successful optimizer steps."""
        if self._target_encoder_mode != "ema" or not self._target_modules():
            return

        online_modules = [
            self.model.game_encoder,
            self.model.pos_to_z,
            self.model.game_transformer,
            self.model.square_cross_attn,
            self.model.vae_posterior,
        ]
        decay = self._target_ema_decay
        for target_module, online_module in zip(self._target_modules(), online_modules):
            for target_param, online_param in zip(
                target_module.parameters(),
                online_module.parameters(),
            ):
                target_param.mul_(decay).add_(online_param.detach(), alpha=1.0 - decay)
            for target_buffer, online_buffer in zip(
                target_module.buffers(),
                online_module.buffers(),
            ):
                if target_buffer.shape == online_buffer.shape:
                    target_buffer.copy_(online_buffer)

    def _update_recon_component_ema(self, components: Dict[str, torch.Tensor]) -> None:
        """Track moving averages for heterogeneous reconstruction terms."""
        for name, tensor in components.items():
            val = float(tensor.detach().item())
            if not math.isfinite(val) or val <= 0:
                continue
            prev = self._recon_component_ema.get(name, val)
            self._recon_component_ema[name] = (
                (1.0 - self._recon_norm_alpha) * prev
                + self._recon_norm_alpha * val
            )

    def _normalize_recon_component(self, name: str, tensor: torch.Tensor) -> torch.Tensor:
        """EMA-normalize one reconstruction component while preserving scale bounds."""
        if not self._recon_component_norm_enabled:
            return tensor
        ema = max(float(self._recon_component_ema.get(name, 1.0)), self._recon_norm_eps)
        scale = max(
            self._recon_norm_clip_min,
            min(self._recon_norm_clip_max, 1.0 / ema),
        )
        return tensor * scale

    def _transition_rollout_loss(
        self,
        z_trans: torch.Tensor,
        z_target_explicit: Optional[torch.Tensor],
        action_seq: Optional[torch.Tensor],
        attention_mask: torch.Tensor,
        attention_mask_t1: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Open-loop multi-step latent rollout loss on action-conditioned dynamics."""
        cfg = self.config
        horizon = max(1, int(getattr(cfg, "phase2_transition_rollout_horizon", 1) or 1))
        if (
            horizon <= 1
            or z_target_explicit is None
            or action_seq is None
            or attention_mask_t1 is None
        ):
            return torch.tensor(0.0, device=self.device)

        B, T, _ = z_trans.shape
        T_eff = min(T, z_target_explicit.size(1), action_seq.size(1), attention_mask_t1.size(1))
        if T_eff < horizon:
            return torch.tensor(0.0, device=self.device)

        starts: List[torch.Tensor] = []
        actions: List[torch.Tensor] = []
        targets: List[torch.Tensor] = []
        for b in range(B):
            for t in range(0, T_eff - horizon + 1):
                src_ok = attention_mask[b, t : t + horizon].all()
                tgt_ok = attention_mask_t1[b, t : t + horizon].all()
                if not bool(src_ok and tgt_ok):
                    continue
                starts.append(z_trans[b, t])
                actions.append(action_seq[b, t : t + horizon])
                targets.append(z_target_explicit[b, t : t + horizon])

        if not starts:
            return torch.tensor(0.0, device=self.device)

        max_windows = max(1, int(getattr(cfg, "phase2_transition_rollout_max_windows", 128) or 128))
        if len(starts) > max_windows:
            keep = torch.randperm(len(starts), device=self.device)[:max_windows].tolist()
            starts = [starts[i] for i in keep]
            actions = [actions[i] for i in keep]
            targets = [targets[i] for i in keep]

        z0 = torch.stack(starts, dim=0)
        action_windows = torch.stack(actions, dim=0)
        target_windows = torch.stack(targets, dim=0)
        rollout = self.model.transition.rollout_with_actions(
            z0,
            action_windows,
            deterministic=True,
        )
        sq_err = (rollout[:, 1:] - target_windows).pow(2).mean(dim=-1)
        return sq_err.mean()

    def _select_phase2_optimizers_for_step(
        self,
        freeze_enc: bool,
    ) -> List[Tuple[str, torch.optim.Optimizer]]:
        """Select optimizers to step this update based on freeze state and update ratio."""
        opt_items = [
            ("vae", self.opt_vae),
            ("transition", self.opt_transition),
            ("diffusion", self.opt_diffusion),
            ("ebm", self.opt_ebm),
        ]
        if not freeze_enc:
            opt_items.append(("encoder", self.opt_encoder))

        selected: List[Tuple[str, torch.optim.Optimizer]] = []
        for name, opt in opt_items:
            ratio = max(1, int(self._update_ratio.get(name, 1)))
            if ((self._opt_update_event - 1) % ratio) != 0:
                if name in self._opt_stats_epoch:
                    self._opt_stats_epoch[name]["ratio_skipped"] += 1
                opt.zero_grad(set_to_none=True)
                continue

            selected.append((name, opt))

        return selected

    def _normalize_loss_component(self, name: str, loss_tensor: torch.Tensor) -> torch.Tensor:
        """Normalize a component loss by its moving average baseline."""
        if not self._loss_norm_enabled:
            return loss_tensor

        baseline = max(float(self._loss_ema.get(name, 1.0)), self._loss_norm_eps)
        normalized = loss_tensor / baseline
        return normalized.clamp(min=self._loss_norm_clip_min, max=self._loss_norm_clip_max)

    def _update_loss_ema(self, raw_losses: Dict[str, torch.Tensor]) -> None:
        """Update moving-average baselines used by loss normalization."""
        alpha = min(max(float(self._loss_norm_alpha), 0.0), 1.0)
        if alpha <= 0.0:
            return

        with torch.no_grad():
            for name, loss_tensor in raw_losses.items():
                if name not in self._loss_ema:
                    continue
                val = float(loss_tensor.detach().item())
                if not math.isfinite(val):
                    continue
                val = max(val, self._loss_norm_eps)
                prev = float(self._loss_ema[name])
                self._loss_ema[name] = (1.0 - alpha) * prev + alpha * val

    def _nonfinite_grad_report(
        self,
        params: List[torch.nn.Parameter],
    ) -> Tuple[Dict[str, int], Optional[Dict[str, object]]]:
        """Summarize non-finite gradients for diagnostics."""
        category_counts: Dict[str, int] = {}
        first_bad: Optional[Dict[str, object]] = None

        for p in params:
            g = p.grad
            if g is None:
                continue
            finite_mask = torch.isfinite(g)
            if finite_mask.all():
                continue

            cat = self._param_category.get(id(p), "other")
            category_counts[cat] = category_counts.get(cat, 0) + 1

            if first_bad is None:
                has_finite = bool(finite_mask.any().item())
                max_finite = (
                    g[finite_mask].abs().max().item()
                    if has_finite else float("nan")
                )
                first_bad = {
                    "name": self._param_name.get(id(p), "<unknown>"),
                    "category": cat,
                    "shape": tuple(g.shape),
                    "nan_count": int(torch.isnan(g).sum().item()),
                    "inf_count": int(torch.isinf(g).sum().item()),
                    "max_finite_abs": max_finite,
                }

        return category_counts, first_bad

    def _step_unscaled_optimizers(
        self,
        opt_items: List[Tuple[str, torch.optim.Optimizer]],
        grad_clip: float,
        gnorm_metrics: Optional[Dict[str, float]] = None,
        end_epoch_flush: bool = False,
    ) -> Tuple[List[str], List[str]]:
        """Step optimizers with per-optimizer unscale, finite-grad checks, and clipping.

        Each optimizer is unscaled individually before stepping.  This prevents
        a single optimizer with inf/nan grads from poisoning GradScaler's
        _found_inf_per_device flag for all other optimizers (Bug 3 fix).
        """
        stepped_names: List[str] = []
        skipped_names: List[str] = []

        for name, opt in opt_items:
            # Per-optimizer unscale (not batched) so _found_inf_per_device
            # is scoped to this optimizer only.
            self.scaler.unscale_(opt)

            params = [p for g in opt.param_groups for p in g["params"]]
            has_grad = False
            finite_grads = True
            for p in params:
                if p.grad is None:
                    continue
                has_grad = True
                if not torch.isfinite(p.grad).all():
                    finite_grads = False
                    break

            if not has_grad:
                if name == "encoder":
                    self._last_encoder_has_grad = False
                    if not self._warned_encoder_no_grad:
                        logger.warning(
                            "Phase 2 encoder optimizer was selected but received no gradients "
                            "on this update."
                        )
                        self._warned_encoder_no_grad = True
                continue

            if name in self._opt_stats_epoch:
                self._opt_stats_epoch[name]["attempted"] += 1

            if not finite_grads:
                skipped_names.append(name)
                if name in self._opt_stats_epoch:
                    self._opt_stats_epoch[name]["nonfinite_skipped"] += 1
                bad_counts, first_bad = self._nonfinite_grad_report(params)
                if first_bad is not None:
                    if end_epoch_flush:
                        logger.warning(
                            "Non-finite grads during end_epoch in optimizer '%s': categories=%s, "
                            "first_bad=(name=%s, category=%s, shape=%s, nan=%d, inf=%d, max_finite_abs=%.3e)",
                            name,
                            bad_counts,
                            first_bad["name"],
                            first_bad["category"],
                            first_bad["shape"],
                            first_bad["nan_count"],
                            first_bad["inf_count"],
                            first_bad["max_finite_abs"],
                        )
                    else:
                        logger.warning(
                            "Non-finite grads in optimizer '%s': categories=%s, "
                            "first_bad=(name=%s, category=%s, shape=%s, nan=%d, inf=%d, max_finite_abs=%.3e)",
                            name,
                            bad_counts,
                            first_bad["name"],
                            first_bad["category"],
                            first_bad["shape"],
                            first_bad["nan_count"],
                            first_bad["inf_count"],
                            first_bad["max_finite_abs"],
                        )
                opt.zero_grad(set_to_none=True)
                continue

            if gnorm_metrics is not None:
                # Compute total gradient norm once; clip immediately after.
                # Previously called clip_grad_norm_ twice (first with inf
                # to measure, then with grad_clip to clip) — wasted compute.
                total_norm = torch.nn.utils.clip_grad_norm_(params, grad_clip)
                metric_key = f"gnorm_{name}"
                if metric_key in gnorm_metrics:
                    gnorm_metrics[metric_key] = (
                        total_norm.item() if torch.isfinite(total_norm) else 0.0
                    )
            else:
                torch.nn.utils.clip_grad_norm_(params, grad_clip)
            self.scaler.step(opt)
            opt.zero_grad(set_to_none=True)
            stepped_names.append(name)
            if name == "encoder":
                self._last_encoder_has_grad = True
            if name in self._opt_stats_epoch:
                self._opt_stats_epoch[name]["stepped"] += 1

        if skipped_names:
            if end_epoch_flush:
                logger.warning(
                    f"Inf/NaN grads detected during end_epoch flush — skipped optimizers: {','.join(skipped_names)}"
                )
            else:
                logger.warning(
                    f"Inf/NaN grads detected after unscale — skipped optimizers: {','.join(skipped_names)}"
                )

        if stepped_names:
            self._optimizer_stepped = True
            for name in stepped_names:
                if name in self._opt_stepped_in_epoch:
                    self._opt_stepped_in_epoch[name] = True

        return stepped_names, skipped_names

    # ------------------------------------------------------------------
    #  State dict for save/resume
    # ------------------------------------------------------------------

    def state_dict(self) -> Dict:
        """Save all optimizer + scheduler + scaler states."""
        return {
            "opt_vae": self.opt_vae.state_dict(),
            "opt_transition": self.opt_transition.state_dict(),
            "opt_diffusion": self.opt_diffusion.state_dict(),
            "opt_ebm": self.opt_ebm.state_dict(),
            "opt_encoder": self.opt_encoder.state_dict(),
            "sched_vae": self.sched_vae.state_dict(),
            "sched_transition": self.sched_transition.state_dict(),
            "sched_diffusion": self.sched_diffusion.state_dict(),
            "sched_ebm": self.sched_ebm.state_dict(),
            "sched_encoder": self.sched_encoder.state_dict(),
            "scaler": self.scaler.state_dict(),
            "step_count": self._step_count,
            "recon_ema": self._recon_ema,
            "recon_component_ema": self._recon_component_ema,
            "loss_ema": self._loss_ema,
            "opt_update_event": self._opt_update_event,
            "target_encoder_mode": self._target_encoder_mode,
            "target_modules": {
                "game_encoder": (
                    None if self.target_game_encoder is None
                    else self.target_game_encoder.state_dict()
                ),
                "pos_to_z": (
                    None if self.target_pos_to_z is None
                    else self.target_pos_to_z.state_dict()
                ),
                "game_transformer": (
                    None if self.target_game_transformer is None
                    else self.target_game_transformer.state_dict()
                ),
                "square_cross_attn": (
                    None if self.target_square_cross_attn is None
                    else self.target_square_cross_attn.state_dict()
                ),
                "vae_posterior": (
                    None if self.target_vae_posterior is None
                    else self.target_vae_posterior.state_dict()
                ),
            },
        }

    def load_state_dict(self, state: Dict):
        """Restore optimizer + scheduler + scaler states."""
        for key, obj in [
            ("opt_vae", self.opt_vae),
            ("opt_transition", self.opt_transition),
            ("opt_diffusion", self.opt_diffusion),
            ("opt_ebm", self.opt_ebm),
            ("opt_encoder", self.opt_encoder),
            ("sched_vae", self.sched_vae),
            ("sched_transition", self.sched_transition),
            ("sched_diffusion", self.sched_diffusion),
            ("sched_ebm", self.sched_ebm),
            ("sched_encoder", self.sched_encoder),
            ("scaler", self.scaler),
        ]:
            if key in state:
                try:
                    obj.load_state_dict(state[key])
                except Exception as e:
                    logger.warning(f"Failed to load {key}: {e}")
        self._step_count = state.get("step_count", 0)
        recon_ema = state.get("recon_ema", None)
        if recon_ema is not None:
            try:
                recon_ema_val = float(recon_ema)
                if math.isfinite(recon_ema_val) and recon_ema_val > 0:
                    self._recon_ema = recon_ema_val
            except (TypeError, ValueError):
                logger.warning("Invalid recon_ema in checkpoint state; keeping current value.")
        # Note: self._recon_ema stays None if never set — spike detection
        # will self-initialize on first valid recon value.

        loss_ema = state.get("loss_ema", None)
        if isinstance(loss_ema, dict):
            for key in self._loss_ema.keys():
                if key not in loss_ema:
                    continue
                try:
                    val = float(loss_ema[key])
                    if math.isfinite(val) and val > 0:
                        self._loss_ema[key] = val
                except (TypeError, ValueError):
                    logger.warning("Invalid loss_ema[%s] in checkpoint state; keeping default.", key)

        recon_component_ema = state.get("recon_component_ema", None)
        if isinstance(recon_component_ema, dict):
            for key in self._recon_component_ema.keys():
                if key not in recon_component_ema:
                    continue
                try:
                    val = float(recon_component_ema[key])
                    if math.isfinite(val) and val > 0:
                        self._recon_component_ema[key] = val
                except (TypeError, ValueError):
                    logger.warning(
                        "Invalid recon_component_ema[%s] in checkpoint state; keeping default.",
                        key,
                    )

        target_modules_state = state.get("target_modules", None)
        if isinstance(target_modules_state, dict) and self._target_modules():
            target_pairs = [
                ("game_encoder", self.target_game_encoder),
                ("pos_to_z", self.target_pos_to_z),
                ("game_transformer", self.target_game_transformer),
                ("square_cross_attn", self.target_square_cross_attn),
                ("vae_posterior", self.target_vae_posterior),
            ]
            for key, module in target_pairs:
                payload = target_modules_state.get(key)
                if payload is None or module is None:
                    continue
                try:
                    module.load_state_dict(payload)
                except Exception as exc:
                    logger.warning("Failed to load target module %s: %s", key, exc)

        opt_update_event = state.get("opt_update_event", None)
        if opt_update_event is not None:
            try:
                self._opt_update_event = max(0, int(opt_update_event))
            except (TypeError, ValueError):
                logger.warning("Invalid opt_update_event in checkpoint state; keeping default.")

    # ------------------------------------------------------------------
    #  Training step
    # ------------------------------------------------------------------

    def train_step(self, batch: Dict, epoch: int) -> Dict[str, float]:
        self.model.train()
        losses = {}
        cfg = self.config
        freeze_enc = epoch <= cfg.phase2_freeze_encoder_epochs
        self._apply_phase2_freeze_state(freeze_enc)

        # ── Legacy fallback: window-style batch ({graph_seq_t, graph_seq_t1}) ──
        if "graphs_flat" not in batch and "graph_seq_t" in batch:
            seq_t = [g.to(self.device, non_blocking=True) for g in batch["graph_seq_t"]]
            seq_t1 = None
            if "graph_seq_t1" in batch and batch["graph_seq_t1"] is not None:
                seq_t1 = [g.to(self.device, non_blocking=True) for g in batch["graph_seq_t1"]]

            with torch.amp.autocast("cuda", enabled=cfg.use_amp):
                out = self.model.forward_phase2(seq_t, seq_t1)
                vae_loss = out["decoded"]["node_logits"].pow(2).mean()
                transition_loss_v = torch.tensor(0.0, device=self.device)
                if "z_next" in out and "z_target" in out:
                    transition_loss_v = F.mse_loss(out["z_next"], out["z_target"])

                total = (vae_loss + cfg.phase2_transition_weight * transition_loss_v) / self._accum_steps

            if not torch.isfinite(total):
                return self._phase2_nan_metrics()

            self.scaler.scale(total).backward()
            self._step_count += 1

            do_step = self._step_count % self._accum_steps == 0
            if do_step:
                self.scaler.unscale_(self.opt_vae)
                self.scaler.unscale_(self.opt_transition)
                torch.nn.utils.clip_grad_norm_(
                    self.model.phase2_parameters()["vae"]
                    + self.model.phase2_parameters()["value_z"]
                    + self.model.phase2_parameters()["policy_z"],
                    cfg.phase2_grad_clip,
                )
                torch.nn.utils.clip_grad_norm_(
                    self.model.phase2_parameters()["transition"],
                    cfg.phase2_grad_clip,
                )
                self.scaler.step(self.opt_vae)
                self.scaler.step(self.opt_transition)
                self.scaler.update()
                self.opt_vae.zero_grad(set_to_none=True)
                self.opt_transition.zero_grad(set_to_none=True)
                # Zero other optimizers to avoid stale gradient accumulation
                self.opt_diffusion.zero_grad(set_to_none=True)
                self.opt_ebm.zero_grad(set_to_none=True)
                if not freeze_enc:
                    self.opt_encoder.zero_grad(set_to_none=True)
                self._optimizer_stepped = True
                self._opt_stepped_in_epoch["vae"] = True
                self._opt_stepped_in_epoch["transition"] = True
                self._update_target_encoder()

            return {
                "vae": vae_loss.item(),
                "transition": transition_loss_v.item(),
                "diffusion": 0.0,
                "ebm": 0.0,
                "weighted_loss": (total.detach() * self._accum_steps).item(),
                "lr_vae": self.opt_vae.param_groups[0]["lr"],
            }

        graphs_flat = batch["graphs_flat"].to(self.device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(self.device, non_blocking=True)
        graphs_flat_t1 = batch.get("graphs_flat_t1")
        attention_mask_t1 = batch.get("attention_mask_t1")
        has_explicit_t1 = graphs_flat_t1 is not None and attention_mask_t1 is not None
        if has_explicit_t1:
            graphs_flat_t1 = graphs_flat_t1.to(self.device, non_blocking=True)
            attention_mask_t1 = attention_mask_t1.to(self.device, non_blocking=True)
        B = batch["batch_size"]
        T = batch["max_seq_len"]

        nonfinite_fields: List[str] = []
        for name, tensor in (
            ("graphs_flat.node_features", graphs_flat.node_features),
            ("graphs_flat.edge_features", graphs_flat.edge_features),
            ("attention_mask", attention_mask.float()),
            ("value_targets", batch.get("value_targets")),
            ("legal_masks", batch.get("legal_masks")),
        ):
            if tensor is None:
                continue
            t = tensor if isinstance(tensor, torch.Tensor) else None
            if t is None:
                continue
            if not torch.is_floating_point(t):
                continue
            if not torch.isfinite(t).all():
                nonfinite_fields.append(name)

        if has_explicit_t1:
            for name, tensor in (
                ("graphs_flat_t1.node_features", graphs_flat_t1.node_features),
                ("graphs_flat_t1.edge_features", graphs_flat_t1.edge_features),
                ("attention_mask_t1", attention_mask_t1.float()),
            ):
                if not torch.is_floating_point(tensor):
                    continue
                if not torch.isfinite(tensor).all():
                    nonfinite_fields.append(name)

        if nonfinite_fields:
            logger.warning(
                "Non-finite values in phase-2 batch fields %s — skipping step",
                ", ".join(nonfinite_fields),
            )
            for opt in [self.opt_vae, self.opt_transition, self.opt_diffusion, self.opt_ebm, self.opt_encoder]:
                opt.zero_grad(set_to_none=True)
            return self._phase2_nan_metrics()

        if not attention_mask.any():
            logger.warning("attention_mask has no valid timesteps — skipping phase-2 step")
            for opt in [self.opt_vae, self.opt_transition, self.opt_diffusion, self.opt_ebm, self.opt_encoder]:
                opt.zero_grad(set_to_none=True)
            return self._phase2_nan_metrics()
        if has_explicit_t1 and not attention_mask_t1.any():
            logger.warning("attention_mask_t1 has no valid timesteps — skipping phase-2 step")
            for opt in [self.opt_vae, self.opt_transition, self.opt_diffusion, self.opt_ebm, self.opt_encoder]:
                opt.zero_grad(set_to_none=True)
            return self._phase2_nan_metrics()

        # ── Keep raw node features for reconstruction ──
        raw_node_feats = graphs_flat.node_features.detach()

        # ==============================================================
        #  Compute ALL sub-losses first (no backward yet)
        # ==============================================================

        with torch.amp.autocast("cuda", enabled=cfg.use_amp):
            # ── Single encode ──
            enc = self.model.encode_game(graphs_flat, B, T, attention_mask)
            game_emb = enc["game_emb"]             # [B, T, d_z]
            h_node_seq = enc["h_node_seq"]         # [B, T, 64, d_node]
            h_edge_flat = enc["h_edge_flat"]       # [E_total, d_edge]
            edge_index = enc["edge_index"]         # [2, E_total]
            edge_types = graphs_flat.edge_types     # [E_total]
            edge_features = graphs_flat.edge_features  # [E_total, d_raw_edge]

            # ── Centralized encoder gradient policy ──
            grad_pol = self._encoder_grad_policy(freeze_enc)
            encoder_grad_path_enabled = not (
                grad_pol["detach_vae"] and grad_pol["detach_diff_ebm"]
            )
            if (
                not freeze_enc
                and not encoder_grad_path_enabled
                and not self._warned_encoder_isolated
            ):
                logger.warning(
                    "Phase 2 encoder is unfrozen but isolated from all Phase-2 losses. "
                    "Set phase2_encoder_receives_vae_grad=True and/or "
                    "phase2_encoder_receives_diff_ebm_grad=True if encoder fine-tuning "
                    "is intended."
                )
                self._warned_encoder_isolated = True

            # Diffusion/EBM branch: detach h_node/h_edge from encoder when policy says so
            if grad_pol["detach_diff_ebm"]:
                h_node_seq_aux = h_node_seq.detach()
                h_edge_aux = h_edge_flat.detach()
            else:
                h_node_seq_aux = h_node_seq
                h_edge_aux = h_edge_flat

            # ── VAE: KL + multi-position reconstruction ──
            # Posterior network has its own gradient path (MLP bottleneck).
            if grad_pol["detach_vae"]:
                mu, logvar = self.model.vae_posterior(game_emb.detach())
            else:
                mu, logvar = self.model.vae_posterior(game_emb)  # Allow gradient flow

            # Explicit world-model pairing: z_t -> z_{t+1} from graph_seq_t1.
            z_target_explicit = None
            if has_explicit_t1:
                T_t1 = batch.get("max_seq_len_t1", T)
                # Target branch does not require gradients; avoid building a second
                # encoder autograd graph to reduce peak VRAM usage.
                with torch.no_grad():
                    mu_t1, logvar_t1 = self._encode_target_posterior(
                        graphs_flat_t1,
                        B,
                        T_t1,
                        attention_mask_t1,
                    )
                if cfg.phase2_transition_use_mu_target:
                    z_target_explicit = mu_t1
                else:
                    std_t1 = torch.exp(0.5 * logvar_t1)
                    z_target_explicit = mu_t1 + std_t1 * torch.randn_like(std_t1)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            std = torch.exp(0.5 * logvar)
            z_seq = mu + std * torch.randn_like(std)

            kl_per_dim = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
            kl = free_bits_kl_loss(
                mu,
                logvar,
                free_bits=float(getattr(cfg, "phase2_free_bits_per_dim", 0.25)),
            )
            beta = kl_weight_schedule(
                epoch,
                warmup_epochs=cfg.phase2_kl_warmup,
                end=float(getattr(cfg, "phase2_kl_max_beta", 1.0)),
            )

            # Multi-position reconstruction: sample K valid positions
            K = min(cfg.phase2_recon_positions, T)
            valid_mask_flat = attention_mask.view(-1)  # [B*T]
            valid_indices = valid_mask_flat.nonzero(as_tuple=True)[0]

            if len(valid_indices) > K * B:
                sample_idx = valid_indices[
                    torch.randperm(len(valid_indices), device=self.device)[:K * B]
                ]
            else:
                sample_idx = valid_indices

            z_sampled = z_seq.reshape(B * T, -1)[sample_idx]       # [N, d_z]
            decoded = self.model.vae_decoder(z_sampled)

            target_node_sampled = raw_node_feats.view(B * T, 64, -1)[sample_idx]

            # Build adjacency for sampled positions
            (
                target_adj_sampled,
                target_edge_types_sampled,
                target_edge_type_mask,
                target_edge_features_sampled,
                target_edge_feature_mask,
            ) = (
                self._build_recon_targets_for_samples(
                    edge_index=edge_index,
                    edge_types=edge_types,
                    edge_features=edge_features,
                    sample_idx=sample_idx,
                    pred_src=decoded["edge_index_src"],
                    pred_dst=decoded["edge_index_dst"],
                    n_graphs=B * T,
                )
            )

            recon_dict = reconstruction_loss(
                decoded, target_node_sampled,
                target_adj=target_adj_sampled,
                target_edge_types=target_edge_types_sampled,
                target_edge_type_mask=target_edge_type_mask,
                target_edge_features=target_edge_features_sampled,
                target_edge_feature_mask=target_edge_feature_mask,
                edge_pos_weight=float(getattr(cfg, "phase2_recon_edge_pos_weight", 3.0)),
            )
            recon_components_raw = {
                "node": recon_dict["node"],
                "edge_exist": recon_dict["edge_exist"],
                "edge_type": recon_dict["edge_type"],
                "edge_feat": recon_dict["edge_feat"],
            }
            self._update_recon_component_ema(recon_components_raw)
            recon_components_effective = {
                name: self._normalize_recon_component(name, tensor)
                for name, tensor in recon_components_raw.items()
            }
            recon_weights = {
                "node": float(getattr(cfg, "phase2_recon_node_weight", 1.0)),
                "edge_exist": float(getattr(cfg, "phase2_recon_edge_exist_weight", 0.25)),
                "edge_type": float(getattr(cfg, "phase2_recon_edge_type_weight", 0.25)),
                "edge_feat": float(getattr(cfg, "phase2_recon_edge_feat_weight", 0.05)),
            }
            recon_raw = sum(
                recon_weights[name] * recon_components_raw[name]
                for name in recon_components_raw
            )
            recon = sum(
                recon_weights[name] * recon_components_effective[name]
                for name in recon_components_effective
            )

            # Recon EMA update is deferred to after the NaN guard (Bug fix:
            # previously updated here, before the guard, so a single NaN/Inf
            # recon value would permanently corrupt the EMA).
            _recon_raw_val = recon_raw.item()

            # ── h_node_to_z bridge consistency loss ──
            # Trains the projection bridge that maps GNN node embeddings → VAE latent z,
            # closing the gap between training and inference (diffusion_refine decode_to_raw).
            bridge_loss = torch.tensor(0.0, device=self.device)
            if cfg.phase2_bridge_weight > 0:
                # Pool node embeddings over 64 squares → project to d_z
                h_node_for_bridge = h_node_seq.detach() if grad_pol["detach_vae"] else h_node_seq
                h_node_pooled = h_node_for_bridge.mean(dim=2)  # [B, T, d_node]
                z_bridge = self.model.h_node_to_z(h_node_pooled)  # [B, T, d_z]
                bridge_loss = F.mse_loss(z_bridge, mu.detach())

            # value_head_z loss
            value_z_loss = torch.tensor(0.0, device=self.device)
            anchor_value_loss = torch.tensor(0.0, device=self.device)
            if cfg.phase2_use_value_loss and "value_targets" in batch:
                value_targets = batch["value_targets"].to(self.device, non_blocking=True)

                # ── One-time diagnostic: report value-target distribution ──
                if not getattr(self, "_value_diag_done", False):
                    self._value_diag_done = True
                    with torch.no_grad():
                        vt_flat = value_targets.reshape(-1)
                        pos = (vt_flat > 0.1).sum().item()
                        neg = (vt_flat < -0.1).sum().item()
                        zero = ((vt_flat >= -0.1) & (vt_flat <= 0.1)).sum().item()
                        total = int(vt_flat.numel())
                    logger.warning(
                        "Phase 2 value_targets distribution (first batch): "
                        "+1: %d (%.1f%%), -1: %d (%.1f%%), 0: %d (%.1f%%) | total=%d",
                        pos, 100.0 * pos / max(total, 1),
                        neg, 100.0 * neg / max(total, 1),
                        zero, 100.0 * zero / max(total, 1),
                        total,
                    )
                    if pos == 0 and neg == 0:
                        logger.error(
                            "ALL value_targets are ZERO! Value head will NOT learn. "
                            "Check PGN Result headers (1-0/0-1/1/2-1/2) — "
                            "if missing, value_target will always be 0."
                        )
                valid_mask_f = attention_mask.float()
                # Use deterministic mu for value head (consistent with policy_head_z, Bug 5 fix)
                z_flat = mu.reshape(B * T, -1)
                values_z = self.model.value_head_z(z_flat).squeeze(-1)
                value_tgt_flat = value_targets.reshape(B * T)
                valid_flat = valid_mask_f.reshape(B * T)
                n_valid = valid_flat.sum().clamp(min=1)
                value_z_loss = (
                    valid_flat * (values_z - value_tgt_flat).pow(2)
                ).sum() / n_valid

                game_emb_flat = game_emb.reshape(B * T, -1)
                if grad_pol["detach_vae"]:
                    game_emb_flat = game_emb_flat.detach()
                values_anchor = self.model.value_head(game_emb_flat).squeeze(-1)
                anchor_value_loss = (
                    valid_flat * (values_anchor - value_tgt_flat).pow(2)
                ).sum() / n_valid

            # policy_head_z loss (trains the previously unused head)
            policy_z_loss = torch.tensor(0.0, device=self.device)
            anchor_policy_loss = torch.tensor(0.0, device=self.device)
            if "policy_targets" in batch and "legal_masks" in batch:
                legal_masks = batch["legal_masks"].to(self.device, non_blocking=True)  # [B, T, 64, 64]
                policy_targets = batch["policy_targets"].to(self.device, non_blocking=True)  # [B, T] flat indices

                # Use VAE mu (deterministic) for stable policy prediction
                mu_flat = mu.reshape(B * T, -1)  # [B*T, d_z]

                # h_node for policy head — uses encoder features (high-quality).
                # NOTE: At dream-time inference, encoder h_node is unavailable;
                # the policy head would receive decoder-reconstructed h_node instead.
                # This is an intentional train-inference gap: training with encoder
                # features gives a cleaner signal; at inference the denoised/diffused
                # h_node approximates this. (Bug 10 — documented design choice.)
                h_node_flat = h_node_seq.reshape(B * T, 64, self.model.d_node)
                if freeze_enc or grad_pol["detach_vae"]:
                    h_node_flat = h_node_flat.detach()

                masks_flat = legal_masks.reshape(B * T, 64, 64)
                valid_flat_p = attention_mask.reshape(B * T).float()

                policy_logits_z = self.model.policy_head_z(mu_flat, h_node_flat, masks_flat)
                policy_logits_z = policy_logits_z.view(B * T, -1)  # [B*T, 4096]
                policy_tgt_flat = policy_targets.reshape(B * T)

                # Use valid indices directly to avoid NaN from padded rows where logits are all -inf.
                valid_idx_p = valid_flat_p.nonzero(as_tuple=True)[0]
                if valid_idx_p.numel() > 0:
                    logits_valid = policy_logits_z[valid_idx_p]
                    targets_valid = policy_tgt_flat[valid_idx_p]

                    # Defensive: if target is illegal → log_softmax(-inf) = -inf → cross_entropy = inf.
                    masks_view = masks_flat.view(B * T, -1)[valid_idx_p]
                    tgt_legal_z = masks_view[
                        torch.arange(valid_idx_p.numel(), device=masks_view.device),
                        targets_valid,
                    ].gt(0)
                    n_bad_z = int((~tgt_legal_z).sum().item())
                    if n_bad_z > 0:
                        logger.warning(
                            "Phase 2 policy_z: %d/%d targets illegal — clamping.",
                            n_bad_z, valid_idx_p.numel(),
                        )
                        first_legal_z = masks_view.float().argmax(dim=-1)
                        targets_valid = torch.where(tgt_legal_z, targets_valid, first_legal_z)

                    has_legal_move = (masks_view.sum(dim=-1) > 0)
                    if has_legal_move.any():
                        policy_z_loss = F.cross_entropy(
                            logits_valid[has_legal_move],
                            targets_valid[has_legal_move],
                        )

                game_emb_flat = game_emb.reshape(B * T, -1)
                h_node_anchor_flat = h_node_seq.reshape(B * T, 64, self.model.d_node)
                # Apply same encoder isolation policy as other auxiliary losses
                if grad_pol["detach_vae"]:
                    game_emb_flat = game_emb_flat.detach()
                    h_node_anchor_flat = h_node_anchor_flat.detach()
                policy_logits_anchor = self.model.policy_head(
                    game_emb_flat,
                    h_node_anchor_flat,
                    masks_flat,
                )
                policy_logits_anchor = policy_logits_anchor.view(B * T, -1)
                if valid_idx_p.numel() > 0:
                    anchor_logits_valid = policy_logits_anchor[valid_idx_p]
                    anchor_targets_valid = policy_tgt_flat[valid_idx_p]

                    # Same defensive check as policy_z above.
                    masks_view_a = masks_flat.view(B * T, -1)[valid_idx_p]
                    tgt_legal_a = masks_view_a[
                        torch.arange(valid_idx_p.numel(), device=masks_view_a.device),
                        anchor_targets_valid,
                    ].gt(0)
                    if not tgt_legal_a.all():
                        n_bad_a = int((~tgt_legal_a).sum().item())
                        logger.warning(
                            "Phase 2 anchor_policy: %d/%d targets illegal — clamping.",
                            n_bad_a, valid_idx_p.numel(),
                        )
                        first_legal_a = masks_view_a.float().argmax(dim=-1)
                        anchor_targets_valid = torch.where(tgt_legal_a, anchor_targets_valid, first_legal_a)

                    has_legal_move_anchor = (masks_view_a.sum(dim=-1) > 0)
                    if has_legal_move_anchor.any():
                        anchor_policy_loss = F.cross_entropy(
                            anchor_logits_valid[has_legal_move_anchor],
                            anchor_targets_valid[has_legal_move_anchor],
                        )

            vae_loss = (
                recon
                + beta * kl
                + cfg.phase2_value_z_weight * value_z_loss
                + cfg.phase2_policy_z_weight * policy_z_loss
                + cfg.phase2_anchor_value_weight * anchor_value_loss
                + cfg.phase2_anchor_policy_weight * anchor_policy_loss
                + cfg.phase2_bridge_weight * bridge_loss
            )

        action_seq = None
        if "policy_targets" in batch:
            action_seq = batch["policy_targets"].to(
                self.device,
                non_blocking=True,
            ).long()

        # Transition
        # Select input/target based on config (mu = deterministic, z_seq = sampled)
        detach_transition = bool(getattr(cfg, "phase2_transition_detach_mu", True))
        if cfg.phase2_transition_use_mu_target:
            z_trans = mu.detach() if detach_transition else mu
        else:
            z_trans = z_seq.detach() if detach_transition else z_seq

        with torch.amp.autocast("cuda", enabled=cfg.use_amp):
            z_next, z_next_mu, z_next_logvar = self.model.transition(
                z_trans,
                attention_mask,
                action_sequence=action_seq,
            )
        if has_explicit_t1 and z_target_explicit is not None:
            # Explicit pairwise target from graph_seq_t1 at matching timestep index.
            T_eff = min(
                z_next_mu.size(1),
                z_target_explicit.size(1),
                attention_mask.size(1),
                attention_mask_t1.size(1),
            )
            if T_eff == 0:
                trans_loss = torch.tensor(0.0, device=self.device)
            else:
                trans_mask = attention_mask[:, :T_eff] & attention_mask_t1[:, :T_eff]
                # MSE transition loss avoids logvar-gaming in the transition model.
                target_next = z_target_explicit[:, :T_eff].float()
                z_mu = z_next_mu[:, :T_eff].float()
                sq_err = (target_next - z_mu).pow(2)  # [B, T_eff, d_z]
        else:
            # Fallback: implicit shift within a single sequence.
            trans_mask = attention_mask[:, :-1] & attention_mask[:, 1:]  # [B, T-1]
            z_mu = z_next_mu[:, :-1].float()
            sq_err = (z_trans[:, 1:].float() - z_mu).pow(2)  # [B, T-1, d_z]

        if not (has_explicit_t1 and z_target_explicit is not None and T_eff == 0):
            sq_err = sq_err.mean(dim=-1)
            n_valid_trans = trans_mask.float().sum().clamp(min=1)
            trans_loss = (sq_err * trans_mask.float()).sum() / n_valid_trans
            rollout_loss = self._transition_rollout_loss(
                z_trans=z_trans,
                z_target_explicit=z_target_explicit,
                action_seq=action_seq,
                attention_mask=attention_mask,
                attention_mask_t1=attention_mask_t1 if has_explicit_t1 else None,
            )
            trans_loss = (
                trans_loss
                + float(getattr(cfg, "phase2_transition_rollout_weight", 0.0))
                * rollout_loss
            )
        else:
            rollout_loss = torch.tensor(0.0, device=self.device)

        # Diffusion/EBM shared data
        diff_t_idx = self._sample_valid_timesteps(attention_mask)
        batch_idx = torch.arange(B, device=self.device)
        h_node_diff = h_node_seq_aux[batch_idx, diff_t_idx]
        e_idx_rebased, h_edge_diff = self._extract_timestep_edges(
            edge_index, h_edge_aux, B, T, diff_t_idx,
        )
        # Use deterministic mu for diffusion conditioning (not sampled z_seq).
        # Respect detach_diff_ebm policy: when False, gradient can flow from
        # diffusion loss back through VAE posterior to encoder.
        if grad_pol["detach_diff_ebm"]:
            z_diff = mu[batch_idx, diff_t_idx].detach()
        else:
            z_diff = mu[batch_idx, diff_t_idx]

        # Diffusion
        with torch.amp.autocast("cuda", enabled=cfg.use_amp):
            (
                diff_loss_base,
                diff_node_loss,
                diff_edge_loss,
                pred_x0_node,
                pred_x0_edge,
            ) = self.model.diffusion.training_loss(
                h_node_diff,
                h_edge_diff,
                e_idx_rebased,
                z_diff,
                return_pred_x0=True,
            )

        diffusion_policy_consistency_loss = torch.tensor(0.0, device=self.device)
        if (
            float(getattr(cfg, "phase2_diffusion_policy_consistency_weight", 0.0)) > 0.0
            and "policy_targets" in batch
            and "legal_masks" in batch
        ):
            legal_masks_all = batch["legal_masks"].to(self.device, non_blocking=True)
            policy_targets_all = batch["policy_targets"].to(self.device, non_blocking=True)
            legal_masks_diff = legal_masks_all[batch_idx, diff_t_idx]
            policy_targets_diff = policy_targets_all[batch_idx, diff_t_idx].long()

            policy_dtype = next(self.model.policy_head_z.parameters()).dtype
            z_diff_policy = z_diff.to(policy_dtype)
            pred_x0_node_policy = pred_x0_node.to(policy_dtype)
            pred_logits = self.model.policy_head_z(
                z_diff_policy,
                pred_x0_node_policy,
                legal_masks_diff,
            ).view(B, -1)
            with torch.no_grad():
                clean_logits = self.model.policy_head_z(
                    z_diff_policy.detach(),
                    h_node_diff.detach().to(policy_dtype),
                    legal_masks_diff,
                ).view(B, -1)

            legal_flat = legal_masks_diff.view(B, -1)
            has_legal = legal_flat.any(dim=-1)
            if has_legal.any():
                pred_valid = pred_logits[has_legal]
                clean_valid = clean_logits[has_legal]
                legal_valid = legal_flat[has_legal]
                # Bounded distillation on legal logits only. Raw CE/KL can
                # explode early because diffusion-generated x0 embeddings are
                # still poor; centering + tanh keeps this auxiliary term
                # informative without letting it dominate denoising.
                legal_count = legal_valid.sum(dim=-1, keepdim=True).clamp(min=1)
                pred_center = (
                    pred_valid.masked_fill(~legal_valid, 0.0).sum(dim=-1, keepdim=True)
                    / legal_count
                )
                clean_center = (
                    clean_valid.masked_fill(~legal_valid, 0.0).sum(dim=-1, keepdim=True)
                    / legal_count
                )
                pred_scores = torch.tanh((pred_valid - pred_center) / 5.0)
                clean_scores = torch.tanh((clean_valid - clean_center) / 5.0)
                diffusion_policy_consistency_loss = F.smooth_l1_loss(
                    pred_scores[legal_valid],
                    clean_scores[legal_valid],
                )

        diff_loss = (
            diff_loss_base
            + float(getattr(cfg, "phase2_diffusion_policy_consistency_weight", 0.0))
            * diffusion_policy_consistency_loss
        )

        # EBM: hard negatives (nodes + edges perturbed)
        # Keep EBM + gradient penalty in fp32 for stability under AMP.
        with torch.amp.autocast("cuda", enabled=False):
            # Single fp32 cast to avoid duplicate copies from AMP fp16
            h_node_fp32 = h_node_diff.float()
            h_edge_fp32 = h_edge_diff.float()
            use_diffusion_negatives = bool(
                getattr(cfg, "phase2_ebm_use_diffusion_negatives", True)
            )
            if use_diffusion_negatives:
                with torch.no_grad():
                    neg_node_d, neg_h_edge_d = self.model.diffusion.sample_ddim(
                        z_diff.detach().float(),
                        e_idx_rebased,
                        e_idx_rebased.size(1),
                        n_steps=max(
                            1,
                            int(getattr(cfg, "phase2_ebm_diffusion_negative_steps", 2) or 2),
                        ),
                    )
                neg_node = neg_node_d.float()
                neg_h_edge = neg_h_edge_d.float()
            else:
                neg_node = self._generate_hard_negatives(h_node_fp32, B)
                neg_h_edge = (
                    h_edge_fp32 + 0.1 * torch.randn_like(h_edge_fp32)
                    if h_edge_fp32.size(0) > 0 else h_edge_fp32
                )

            neg_edge_index = e_idx_rebased
            if (
                bool(getattr(cfg, "phase2_ebm_rewire_negative_edges", True))
                and e_idx_rebased.size(1) > 0
            ):
                edge_batch_neg = e_idx_rebased[0] // 64
                neg_dst = edge_batch_neg * 64 + torch.randint(
                    0,
                    64,
                    (e_idx_rebased.size(1),),
                    device=e_idx_rebased.device,
                )
                neg_edge_index = torch.stack([e_idx_rebased[0], neg_dst], dim=0)
            pos_batch = EBMBatch(h_node_fp32, h_edge_fp32, e_idx_rebased)
            neg_batch = EBMBatch(neg_node, neg_h_edge, neg_edge_index)
            ebm_loss, ebm_info = contrastive_divergence_loss(
                self.model.ebm, pos_batch, neg_batch,
            )

        # ==============================================================
        #  NaN guard: check ALL losses BEFORE any backward
        # ==============================================================
        all_loss_tensors = {
            "vae": vae_loss, "transition": trans_loss,
            "diffusion": diff_loss, "ebm": ebm_loss,
        }
        if not all(torch.isfinite(l) for l in all_loss_tensors.values()):
            bad = [k for k, v in all_loss_tensors.items() if not torch.isfinite(v)]
            logger.warning(f"NaN/Inf in losses: {bad} — skipping step")
            for opt in [self.opt_vae, self.opt_transition,
                        self.opt_diffusion, self.opt_ebm, self.opt_encoder]:
                opt.zero_grad(set_to_none=True)
            return self._phase2_nan_metrics()

        # ==============================================================
        #  Apply weights and backward once
        # ==============================================================
        w_vae = cfg.phase2_vae_weight / self._accum_steps
        w_trans = cfg.phase2_transition_weight / self._accum_steps
        w_diff = cfg.phase2_diffusion_weight / self._accum_steps
        w_ebm = cfg.phase2_ebm_weight / self._accum_steps

        # ── Update recon EMA (moved here from before NaN guard; Bug fix) ──
        recon_val = _recon_raw_val
        if math.isfinite(recon_val):
            if self._recon_ema is None:
                # First valid recon value — seed the EMA so spike detection
                # doesn't misfire on epoch 1 step 1.
                self._recon_ema = float(recon_val)
            else:
                self._recon_ema = (
                    (1 - self._recon_ema_alpha) * self._recon_ema
                    + self._recon_ema_alpha * recon_val
                )

        # ── Adaptive VAE weight: reduce when recon spikes ──
        # Prevents recon explosion from dominating gradients and
        # corrupting the shared encoder → causing NaN in diff/ebm
        if (
            self._recon_ema is not None
            and math.isfinite(recon_val)
            and self._recon_ema > 0
            and recon_val > self._recon_spike_threshold * self._recon_ema
        ):
            spike_ratio = recon_val / max(self._recon_ema, 0.1)
            # Scale down VAE weight proportionally (min 0.1x)
            w_vae *= max(0.1, 1.0 / spike_ratio)
            if self._step_count % 500 == 0:
                logger.warning(
                    f"Recon spike: {recon_val:.2f} vs EMA {self._recon_ema:.2f}, "
                    f"reducing w_vae to {w_vae:.4f}"
                )

        raw_component_losses = {
            "vae": vae_loss,
            "transition": trans_loss,
            "diffusion": diff_loss,
            "ebm": ebm_loss,
        }
        self._update_loss_ema(raw_component_losses)

        vae_loss_for_sum = self._normalize_loss_component("vae", vae_loss)
        trans_loss_for_sum = self._normalize_loss_component("transition", trans_loss)
        diff_loss_for_sum = self._normalize_loss_component("diffusion", diff_loss)
        ebm_loss_for_sum = self._normalize_loss_component("ebm", ebm_loss)

        # ── Separate backward for diff/ebm when encoder receives their grad ──
        # Prevents gradient interference between VAE/transition and diff/ebm
        # on shared encoder parameters when encoder grad is enabled for diff/ebm.
        separate_backward = (
            bool(getattr(cfg, "phase2_separate_diff_ebm_backward", False))
            and not grad_pol["detach_diff_ebm"]
        )

        if separate_backward:
            # Backward 1: VAE + transition (retain graph for diff/ebm)
            loss_vt = (
                w_vae * vae_loss_for_sum + w_trans * trans_loss_for_sum
            )
            # Include encoder so diff/ebm backward can reuse computation graph;
            # graph freed after second backward.
            self.scaler.scale(loss_vt).backward(retain_graph=True)

            # Backward 2: Diffusion + EBM
            loss_de = (
                w_diff * diff_loss_for_sum + w_ebm * ebm_loss_for_sum
            )
            self.scaler.scale(loss_de).backward(retain_graph=False)

            weighted_loss = (loss_vt + loss_de).detach() * self._accum_steps
        else:
            total_weighted_loss = (
                w_vae * vae_loss_for_sum
                + w_trans * trans_loss_for_sum
                + w_diff * diff_loss_for_sum
                + w_ebm * ebm_loss_for_sum
            )
            weighted_loss = total_weighted_loss.detach() * self._accum_steps
            self.scaler.scale(total_weighted_loss).backward()

        self._step_count += 1
        do_step = self._step_count % self._accum_steps == 0
        gnorm_metrics = {
            "gnorm_vae": 0.0,
            "gnorm_transition": 0.0,
            "gnorm_diffusion": 0.0,
            "gnorm_ebm": 0.0,
            "gnorm_encoder": 0.0,
        }

        # ── Unified optimizer step ──
        if do_step:
            self._opt_update_event += 1
            opt_items = self._select_phase2_optimizers_for_step(
                freeze_enc=freeze_enc,
            )

            if opt_items:
                # Per-optimizer unscale is handled inside _step_unscaled_optimizers (Bug 3 fix)
                stepped_names, _ = self._step_unscaled_optimizers(
                    opt_items,
                    grad_clip=cfg.phase2_grad_clip,
                    gnorm_metrics=gnorm_metrics,
                    end_epoch_flush=False,
                )

                self.scaler.update()
                if stepped_names:
                    self._update_target_encoder()
            else:
                for opt in [self.opt_vae, self.opt_transition, self.opt_diffusion, self.opt_ebm, self.opt_encoder]:
                    opt.zero_grad(set_to_none=True)

        # ── Periodic VRAM cleanup: free cached allocator blocks after backward+step ──
        # Default interval = 64 optimizer steps (configurable via phase2_empty_cache_interval).
        # 0 = never call empty_cache (fastest but may accumulate fragmentation).
        if (
            do_step
            and self._cfg_empty_cache_interval > 0
            and self._step_count % (self._accum_steps * self._cfg_empty_cache_interval) == 0
        ):
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # ── Collect metrics ──
        losses["vae"] = vae_loss.item()
        losses["kl"] = kl.item()
        losses["kl_raw"] = kl_per_dim.sum(dim=-1).mean().item()
        kl_dim_mean = kl_per_dim.mean(dim=(0, 1))
        active_dim_threshold = float(
            getattr(cfg, "phase2_active_dim_kl_threshold", 0.1)
        )
        active_dims = (kl_dim_mean > active_dim_threshold).sum()
        posterior_std = torch.exp(0.5 * logvar)
        losses["kl_per_dim_mean"] = kl_per_dim.mean().item()
        losses["active_dims"] = float(active_dims.item())
        losses["active_dim_frac"] = float(active_dims.item() / max(kl_dim_mean.numel(), 1))
        losses["posterior_std_mean"] = posterior_std.mean().item()
        losses["posterior_std_min"] = posterior_std.min().item()
        losses["posterior_std_max"] = posterior_std.max().item()
        losses["posterior_mu_abs_mean"] = mu.abs().mean().item()
        losses["recon"] = recon_raw.item()  # report raw (unclamped) for monitoring
        losses["recon_effective"] = recon.item()
        losses["recon_clamped"] = recon.item()  # Backward-compatible alias.
        losses["recon_node"] = recon_components_raw["node"].item()
        losses["recon_edge_exist"] = recon_components_raw["edge_exist"].item()
        losses["recon_edge_type"] = recon_components_raw["edge_type"].item()
        losses["recon_edge_feat"] = recon_components_raw["edge_feat"].item()
        losses["recon_norm_node"] = recon_components_effective["node"].item()
        losses["recon_norm_edge_exist"] = recon_components_effective["edge_exist"].item()
        losses["recon_norm_edge_type"] = recon_components_effective["edge_type"].item()
        losses["recon_norm_edge_feat"] = recon_components_effective["edge_feat"].item()
        losses["value_z"] = value_z_loss.item()
        losses["policy_z"] = policy_z_loss.item()
        losses["anchor_value"] = anchor_value_loss.item()
        losses["anchor_policy"] = anchor_policy_loss.item()
        losses["bridge"] = bridge_loss.item()
        losses["beta"] = beta
        losses["transition"] = trans_loss.item()
        losses["transition_rollout"] = rollout_loss.item()
        losses["diffusion"] = diff_loss.item()
        losses["diffusion_node"] = diff_node_loss.item()
        losses["diffusion_edge"] = diff_edge_loss.item()
        losses["diffusion_policy_consistency"] = diffusion_policy_consistency_loss.item()
        losses["ebm"] = ebm_loss.item()
        losses["norm_vae"] = vae_loss_for_sum.item()
        losses["norm_transition"] = trans_loss_for_sum.item()
        losses["norm_diffusion"] = diff_loss_for_sum.item()
        losses["norm_ebm"] = ebm_loss_for_sum.item()
        losses["weighted_loss"] = weighted_loss.item()
        losses["ebm_gap"] = ebm_info["energy_gap"]
        losses["lr_vae"] = self.opt_vae.param_groups[0]["lr"]
        losses["recon_ema"] = self._recon_ema
        losses["loss_ema_vae"] = float(self._loss_ema["vae"])
        losses["loss_ema_transition"] = float(self._loss_ema["transition"])
        losses["loss_ema_diffusion"] = float(self._loss_ema["diffusion"])
        losses["loss_ema_ebm"] = float(self._loss_ema["ebm"])
        losses["encoder_grad_path_enabled"] = float(
            not (grad_pol["detach_vae"] and grad_pol["detach_diff_ebm"])
        )
        losses["encoder_last_has_grad"] = float(self._last_encoder_has_grad)
        losses["target_encoder_mode"] = {
            "online": 0.0,
            "frozen": 1.0,
            "ema": 2.0,
        }.get(self._target_encoder_mode, -1.0)
        losses.update(gnorm_metrics)

        return losses

    def end_epoch(self):
        """Flush remaining gradients and step LR schedulers."""
        # Flush accumulated gradients
        if self._step_count % self._accum_steps != 0:
            freeze_enc = not any(
                p.requires_grad for p in self.model.gnn_encoder.parameters()
            )
            self._opt_update_event += 1
            opt_items = self._select_phase2_optimizers_for_step(
                freeze_enc=freeze_enc,
            )

            if opt_items:
                # Per-optimizer unscale is handled inside _step_unscaled_optimizers (Bug 3 fix)
                stepped_names, _ = self._step_unscaled_optimizers(
                    opt_items,
                    grad_clip=self.config.phase2_grad_clip,
                    gnorm_metrics=None,
                    end_epoch_flush=True,
                )

                self.scaler.update()
                if stepped_names:
                    self._update_target_encoder()
            else:
                for opt in [self.opt_vae, self.opt_transition, self.opt_diffusion, self.opt_ebm, self.opt_encoder]:
                    opt.zero_grad(set_to_none=True)

        # Step LR schedulers only for optimizers that actually ran during the epoch.
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", ".*lr_scheduler.step.*optimizer.step.*")
            if self._opt_stepped_in_epoch.get("vae", False):
                self.sched_vae.step()
            if self._opt_stepped_in_epoch.get("transition", False):
                self.sched_transition.step()
            if self._opt_stepped_in_epoch.get("diffusion", False):
                self.sched_diffusion.step()
            if self._opt_stepped_in_epoch.get("ebm", False):
                self.sched_ebm.step()
            if self._opt_stepped_in_epoch.get("encoder", False):
                self.sched_encoder.step()

        for name in self._opt_stepped_in_epoch:
            self._opt_stepped_in_epoch[name] = False
        self._optimizer_stepped = False

    def train_epoch(
        self,
        dataloader: DataLoader,
        epoch: int,
        max_steps: Optional[int] = None,
    ) -> Dict[str, float]:
        metrics_sum: Dict[str, float] = {}
        n_steps = 0
        nan_streak = 0

        if max_steps is None:
            cfg_cap = int(getattr(self.config, "phase2_max_steps_per_epoch", 0) or 0)
            max_steps = cfg_cap if cfg_cap > 0 else None

        self._reset_optimizer_stats_epoch()

        for batch in dataloader:
            # Guard: collate_fn returns {} for empty batches (exhausted IterableDataset).
            if not batch:
                continue

            step_metrics = self.train_step(batch, epoch)

            # Skip NaN steps
            if any(not math.isfinite(v) for v in step_metrics.values()
                   if isinstance(v, float)):
                nan_streak += 1
                if nan_streak >= 100:
                    logger.error(f"Hit 100 consecutive NaN steps — ending epoch {epoch} early.")
                    break
                continue
            
            nan_streak = 0

            for k, v in step_metrics.items():
                metrics_sum[k] = metrics_sum.get(k, 0.0) + v
            n_steps += 1

            if max_steps is not None and n_steps >= max_steps:
                logger.info(
                    "Phase 2 epoch %s reached max_steps=%s; ending epoch early.",
                    epoch,
                    max_steps,
                )
                break

            if n_steps % max(1, self.config.log_interval) == 0:
                avg = {k: v / n_steps for k, v in metrics_sum.items()}
                opt_diag = self._epoch_optimizer_metrics()
                print(
                    f"    [Step {n_steps}] vae={avg.get('vae',0):.4f} "
                    f"wloss={avg.get('weighted_loss',0):.4f} "
                    f"recon={avg.get('recon',0):.4f} "
                    f"val_z={avg.get('value_z',0):.4f} "
                    f"anc_v={avg.get('anchor_value',0):.4f} "
                    f"anc_p={avg.get('anchor_policy',0):.4f} "
                    f"trans={avg.get('transition',0):.4f} "
                    f"diff={avg.get('diffusion',0):.4f} "
                    f"ebm={avg.get('ebm',0):.4f} "
                    f"succ(v/t/d/e)={opt_diag.get('opt_vae_success_rate',0.0):.2f}/"
                    f"{opt_diag.get('opt_transition_success_rate',0.0):.2f}/"
                    f"{opt_diag.get('opt_diffusion_success_rate',0.0):.2f}/"
                    f"{opt_diag.get('opt_ebm_success_rate',0.0):.2f} "
                    f"lr={avg.get('lr_vae',0):.2e}"
                )

        self.end_epoch()

        if n_steps == 0:
            logger.error(f"No valid training steps completed in epoch {epoch}; reporting NaN loss.")
            out = {"loss": float("nan"), "n_steps": 0}
            out.update(self._epoch_optimizer_metrics())
            return out

        avg = {k: v / max(n_steps, 1) for k, v in metrics_sum.items()}
        avg["loss_unweighted"] = (
            avg.get("vae", 0) + avg.get("transition", 0)
            + avg.get("diffusion", 0) + avg.get("ebm", 0)
        )
        avg["loss"] = avg.get("weighted_loss", avg["loss_unweighted"])
        avg["n_steps"] = n_steps
        avg["max_steps"] = float(max_steps) if max_steps is not None else 0.0
        avg["hit_max_steps"] = bool(max_steps is not None and n_steps >= max_steps)
        avg.update(self._epoch_optimizer_metrics())
        return avg



# ---------------------------------------------------------------------------
#  Phase 2A Trainer: VAE Foundation
# ---------------------------------------------------------------------------

class Phase2SharedHelpers:
    """Shared helper mixin for split Phase 2 trainers.

    The split trainers intentionally do not inherit from ``Phase2Trainer``:
    they only need stateless tensor helpers, not the full joint trainer
    initialization surface.
    """

    _extract_last_timestep_edges = Phase2Trainer._extract_last_timestep_edges
    _sample_valid_timesteps = Phase2Trainer._sample_valid_timesteps
    _extract_timestep_edges = Phase2Trainer._extract_timestep_edges
    _build_target_adjacency = Phase2Trainer._build_target_adjacency
    _build_recon_targets_for_samples = Phase2Trainer._build_recon_targets_for_samples
    _update_recon_component_ema = Phase2Trainer._update_recon_component_ema
    _normalize_recon_component = Phase2Trainer._normalize_recon_component
    _transition_rollout_loss = Phase2Trainer._transition_rollout_loss


class Phase2ATrainer(Phase2SharedHelpers):
    """Stage 2A trainer for isolated VAE foundation training.

    This trainer freezes the Phase-1 encoder stack, runs encoder forward passes
    under ``torch.no_grad()``, and trains only the VAE posterior/decoder, bridge,
    and z-space value/policy heads. Transition, diffusion, EBM, target encoder,
    and encoder optimizers are intentionally absent.
    """

    def __init__(self, model: ChessGNNModel, config: TrainConfig):
        self.model = model
        self.config = config
        self.device = torch.device(config.device)

        model.require_phase2_modules(
            "vae_decoder",
            "h_node_to_z",
            "value_head_z",
            "policy_head_z",
        )

        # Encoder stack and Phase-1 anchor heads are frozen for the whole stage.
        freeze_module(model.gnn_encoder)
        freeze_module(model.game_encoder)
        freeze_module(model.pos_to_z)
        freeze_module(model.game_transformer)
        freeze_module(model.square_cross_attn)
        freeze_module(model.value_head)
        freeze_module(model.policy_head)

        unfreeze_module(model.vae_posterior)
        unfreeze_module(model.vae_decoder)
        unfreeze_module(model.h_node_to_z)
        unfreeze_module(model.value_head_z)
        unfreeze_module(model.policy_head_z)

        p2 = model.phase2_parameters()
        self._trainable_params = (
            p2["vae"] + p2["value_z"] + p2["policy_z"]
        )
        if not self._trainable_params:
            raise ValueError("Phase2ATrainer found no trainable Stage 2A parameters.")

        self.opt_vae = torch.optim.AdamW(
            [
                {
                    "params": p2["vae"],
                    "lr": float(getattr(config, "phase2a_lr", config.phase2_lr_vae)),
                    "weight_decay": 1e-5,
                },
                {
                    "params": p2["value_z"] + p2["policy_z"],
                    "lr": float(getattr(config, "phase2a_lr", config.phase2_lr_vae)),
                    "weight_decay": 1e-5,
                },
            ]
        )
        phase2a_epochs = max(1, int(getattr(config, "phase2a_max_epochs", 30) or 30))
        lr = float(getattr(config, "phase2a_lr", config.phase2_lr_vae))
        self.sched_vae = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.opt_vae,
            T_max=max(phase2a_epochs * 2, 1),
            eta_min=lr * 0.1,
        )
        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=config.use_amp,
            growth_interval=2000,
            backoff_factor=0.25,
        )

        self._accum_steps = config.gradient_accum_steps
        self._step_count = 0
        self._optimizer_stepped = False
        self._recon_ema: Optional[float] = None
        self._recon_ema_alpha = 0.01
        self._recon_spike_threshold = 2.0
        self._recon_component_norm_enabled = bool(
            getattr(config, "phase2_recon_component_norm_enabled", False)
        )
        self._recon_norm_alpha = float(getattr(config, "phase2_recon_norm_alpha", 0.01))
        self._recon_norm_eps = float(getattr(config, "phase2_recon_norm_eps", 1e-4))
        self._recon_norm_clip_min = float(
            getattr(config, "phase2_recon_norm_clip_min", 0.25)
        )
        self._recon_norm_clip_max = float(
            getattr(config, "phase2_recon_norm_clip_max", 4.0)
        )
        self._recon_component_ema = {
            "node": 1.0,
            "edge_exist": 1.0,
            "edge_type": 1.0,
            "edge_feat": 1.0,
        }
        self.gate_tracker = Phase2GateMetricTracker(window=3)
        self._value_diag_done = False

    @staticmethod
    def _phase2a_nan_metrics() -> Dict[str, float]:
        """Standard payload for skipped/invalid Stage 2A steps."""
        return {
            k: float("nan")
            for k in (
                "vae", "kl", "recon", "value_z", "policy_z",
                "anchor_value", "anchor_policy", "bridge", "weighted_loss",
            )
        }

    def _zero_grad(self) -> None:
        """Clear Stage 2A optimizer gradients."""
        self.opt_vae.zero_grad(set_to_none=True)

    def _step_optimizer(self, grad_clip: float) -> float:
        """Unscale, clip, and step the Stage 2A optimizer.

        Args:
            grad_clip: Maximum gradient norm.

        Returns:
            Gradient norm, or 0 if the step was skipped.
        """
        self.scaler.unscale_(self.opt_vae)
        has_grad = any(p.grad is not None for p in self._trainable_params)
        if not has_grad:
            self.scaler.update()
            return 0.0

        finite_grads = all(
            p.grad is None or torch.isfinite(p.grad).all()
            for p in self._trainable_params
        )
        if not finite_grads:
            logger.warning("Stage 2A encountered non-finite gradients; skipping optimizer step.")
            self._zero_grad()
            self.scaler.update()
            return 0.0

        total_norm = torch.nn.utils.clip_grad_norm_(
            self._trainable_params,
            grad_clip,
        )
        self.scaler.step(self.opt_vae)
        self.scaler.update()
        self._zero_grad()
        self._optimizer_stepped = True
        return total_norm.item() if torch.isfinite(total_norm) else 0.0

    def train_step(self, batch: Dict, epoch: int) -> Dict[str, float]:
        """Run one Stage 2A VAE foundation training step.

        Args:
            batch: Collated full-game/world-model batch.
            epoch: Stage-local epoch index.

        Returns:
            Metric dictionary for the step.
        """
        self.model.train()
        self.model.gnn_encoder.eval()
        self.model.game_encoder.eval()
        self.model.pos_to_z.eval()
        self.model.game_transformer.eval()
        self.model.square_cross_attn.eval()
        self.model.value_head.eval()
        self.model.policy_head.eval()

        if "graphs_flat" not in batch:
            raise ValueError("Phase2ATrainer requires a collated batch with 'graphs_flat'.")

        graphs_flat = batch["graphs_flat"].to(self.device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(self.device, non_blocking=True)
        B = int(batch["batch_size"])
        T = int(batch["max_seq_len"])

        if not attention_mask.any():
            logger.warning("Stage 2A attention_mask has no valid timesteps; skipping step.")
            self._zero_grad()
            return self._phase2a_nan_metrics()

        nonfinite_fields: List[str] = []
        for name, tensor in (
            ("graphs_flat.node_features", graphs_flat.node_features),
            ("graphs_flat.edge_features", graphs_flat.edge_features),
            ("attention_mask", attention_mask.float()),
            ("value_targets", batch.get("value_targets")),
            ("legal_masks", batch.get("legal_masks")),
        ):
            if tensor is None or not isinstance(tensor, torch.Tensor):
                continue
            if torch.is_floating_point(tensor) and not torch.isfinite(tensor).all():
                nonfinite_fields.append(name)
        if nonfinite_fields:
            logger.warning(
                "Non-finite values in Stage 2A batch fields %s; skipping step.",
                ", ".join(nonfinite_fields),
            )
            self._zero_grad()
            return self._phase2a_nan_metrics()

        raw_node_feats = graphs_flat.node_features.detach()

        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=self.config.use_amp):
                enc = self.model.encode_game(graphs_flat, B, T, attention_mask)
            game_emb = enc["game_emb"].detach()
            h_node_seq = enc["h_node_seq"].detach()
            edge_index = enc["edge_index"]

        edge_types = graphs_flat.edge_types
        edge_features = graphs_flat.edge_features

        with torch.amp.autocast("cuda", enabled=self.config.use_amp):
            mu, logvar = self.model.vae_posterior(game_emb)
            std = torch.exp(0.5 * logvar)
            z_seq = mu + std * torch.randn_like(std)

            kl_per_dim = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
            kl = free_bits_kl_loss(
                mu,
                logvar,
                free_bits=float(getattr(self.config, "phase2_free_bits_per_dim", 0.25)),
            )
            beta = kl_weight_schedule(
                epoch,
                warmup_epochs=self.config.phase2_kl_warmup,
                end=float(getattr(self.config, "phase2_kl_max_beta", 1.0)),
            )

            K = min(int(getattr(self.config, "phase2_recon_positions", 4)), T)
            valid_indices = attention_mask.view(-1).nonzero(as_tuple=True)[0]
            if valid_indices.numel() > K * B:
                sample_idx = valid_indices[
                    torch.randperm(valid_indices.numel(), device=self.device)[:K * B]
                ]
            else:
                sample_idx = valid_indices

            z_sampled = z_seq.reshape(B * T, -1)[sample_idx]
            decoded = self.model.vae_decoder(z_sampled)
            target_node_sampled = raw_node_feats.view(B * T, 64, -1)[sample_idx]

            (
                target_adj_sampled,
                target_edge_types_sampled,
                target_edge_type_mask,
                target_edge_features_sampled,
                target_edge_feature_mask,
            ) = self._build_recon_targets_for_samples(
                edge_index=edge_index,
                edge_types=edge_types,
                edge_features=edge_features,
                sample_idx=sample_idx,
                pred_src=decoded["edge_index_src"],
                pred_dst=decoded["edge_index_dst"],
                n_graphs=B * T,
            )

            recon_dict = reconstruction_loss(
                decoded,
                target_node_sampled,
                target_adj=target_adj_sampled,
                target_edge_types=target_edge_types_sampled,
                target_edge_type_mask=target_edge_type_mask,
                target_edge_features=target_edge_features_sampled,
                target_edge_feature_mask=target_edge_feature_mask,
                edge_pos_weight=float(getattr(self.config, "phase2_recon_edge_pos_weight", 3.0)),
            )
            recon_components_raw = {
                "node": recon_dict["node"],
                "edge_exist": recon_dict["edge_exist"],
                "edge_type": recon_dict["edge_type"],
                "edge_feat": recon_dict["edge_feat"],
            }
            self._update_recon_component_ema(recon_components_raw)
            recon_components_effective = {
                name: self._normalize_recon_component(name, tensor)
                for name, tensor in recon_components_raw.items()
            }
            recon_weights = {
                "node": float(getattr(self.config, "phase2_recon_node_weight", 1.0)),
                "edge_exist": float(getattr(self.config, "phase2_recon_edge_exist_weight", 0.25)),
                "edge_type": float(getattr(self.config, "phase2_recon_edge_type_weight", 0.25)),
                "edge_feat": float(getattr(self.config, "phase2_recon_edge_feat_weight", 0.05)),
            }
            recon_raw = sum(
                recon_weights[name] * recon_components_raw[name]
                for name in recon_components_raw
            )
            recon = sum(
                recon_weights[name] * recon_components_effective[name]
                for name in recon_components_effective
            )

            bridge_loss = torch.tensor(0.0, device=self.device)
            if float(getattr(self.config, "phase2_bridge_weight", 0.0)) > 0:
                z_bridge = self.model.h_node_to_z(h_node_seq.mean(dim=2))
                bridge_loss = F.mse_loss(z_bridge, mu.detach())

            value_z_loss = torch.tensor(0.0, device=self.device)
            anchor_value_loss = torch.tensor(0.0, device=self.device)
            if self.config.phase2_use_value_loss and "value_targets" in batch:
                value_targets = batch["value_targets"].to(self.device, non_blocking=True)
                if not self._value_diag_done:
                    self._value_diag_done = True
                    with torch.no_grad():
                        vt_flat = value_targets.reshape(-1)
                        pos = (vt_flat > 0.1).sum().item()
                        neg = (vt_flat < -0.1).sum().item()
                        zero = ((vt_flat >= -0.1) & (vt_flat <= 0.1)).sum().item()
                        total = int(vt_flat.numel())
                    logger.info(
                        "Stage 2A value_targets distribution: +1=%d %.1f%%, "
                        "-1=%d %.1f%%, 0=%d %.1f%%, total=%d",
                        pos, 100.0 * pos / max(total, 1),
                        neg, 100.0 * neg / max(total, 1),
                        zero, 100.0 * zero / max(total, 1),
                        total,
                    )

                valid_flat = attention_mask.reshape(B * T).float()
                n_valid = valid_flat.sum().clamp(min=1)
                value_tgt_flat = value_targets.reshape(B * T)
                values_z = self.model.value_head_z(mu.reshape(B * T, -1)).squeeze(-1)
                value_z_loss = (
                    valid_flat * (values_z - value_tgt_flat).pow(2)
                ).sum() / n_valid

                with torch.no_grad():
                    values_anchor = self.model.value_head(
                        game_emb.reshape(B * T, -1)
                    ).squeeze(-1)
                anchor_value_loss = (
                    valid_flat * (values_anchor - value_tgt_flat).pow(2)
                ).sum() / n_valid

            policy_z_loss = torch.tensor(0.0, device=self.device)
            anchor_policy_loss = torch.tensor(0.0, device=self.device)
            if "policy_targets" in batch and "legal_masks" in batch:
                legal_masks = batch["legal_masks"].to(self.device, non_blocking=True)
                policy_targets = batch["policy_targets"].to(self.device, non_blocking=True)
                masks_flat = legal_masks.reshape(B * T, 64, 64)
                policy_tgt_flat = policy_targets.reshape(B * T).long()
                valid_idx = attention_mask.reshape(B * T).nonzero(as_tuple=True)[0]

                if valid_idx.numel() > 0:
                    mu_flat = mu.reshape(B * T, -1)
                    h_node_flat = h_node_seq.reshape(B * T, 64, self.model.d_node)
                    policy_logits_z = self.model.policy_head_z(
                        mu_flat, h_node_flat, masks_flat,
                    ).view(B * T, -1)

                    logits_valid = policy_logits_z[valid_idx]
                    targets_valid = policy_tgt_flat[valid_idx]
                    masks_view = masks_flat.view(B * T, -1)[valid_idx]
                    tgt_legal = masks_view[
                        torch.arange(valid_idx.numel(), device=self.device),
                        targets_valid,
                    ].gt(0)
                    if not tgt_legal.all():
                        first_legal = masks_view.float().argmax(dim=-1)
                        targets_valid = torch.where(tgt_legal, targets_valid, first_legal)
                    has_legal = masks_view.sum(dim=-1) > 0
                    if has_legal.any():
                        policy_z_loss = F.cross_entropy(
                            logits_valid[has_legal],
                            targets_valid[has_legal],
                        )

                    with torch.no_grad():
                        anchor_logits = self.model.policy_head(
                            game_emb.reshape(B * T, -1),
                            h_node_flat,
                            masks_flat,
                        ).view(B * T, -1)
                    anchor_logits_valid = anchor_logits[valid_idx]
                    anchor_targets_valid = policy_tgt_flat[valid_idx]
                    masks_view_a = masks_flat.view(B * T, -1)[valid_idx]
                    tgt_legal_a = masks_view_a[
                        torch.arange(valid_idx.numel(), device=self.device),
                        anchor_targets_valid,
                    ].gt(0)
                    if not tgt_legal_a.all():
                        first_legal_a = masks_view_a.float().argmax(dim=-1)
                        anchor_targets_valid = torch.where(
                            tgt_legal_a, anchor_targets_valid, first_legal_a,
                        )
                    has_legal_a = masks_view_a.sum(dim=-1) > 0
                    if has_legal_a.any():
                        anchor_policy_loss = F.cross_entropy(
                            anchor_logits_valid[has_legal_a],
                            anchor_targets_valid[has_legal_a],
                        )

            vae_loss = (
                recon
                + beta * kl
                + self.config.phase2_value_z_weight * value_z_loss
                + self.config.phase2_policy_z_weight * policy_z_loss
                + self.config.phase2_bridge_weight * bridge_loss
            )

        active_losses = (
            vae_loss,
            kl,
            recon,
            value_z_loss,
            policy_z_loss,
            bridge_loss,
        )
        if not all(torch.isfinite(loss) for loss in active_losses):
            logger.warning("NaN/Inf in Stage 2A losses; skipping step.")
            self._zero_grad()
            return self._phase2a_nan_metrics()

        recon_val = float(recon_raw.detach().item())
        if math.isfinite(recon_val):
            if self._recon_ema is None:
                self._recon_ema = recon_val
            else:
                self._recon_ema = (
                    (1.0 - self._recon_ema_alpha) * self._recon_ema
                    + self._recon_ema_alpha * recon_val
                )

        weight = float(getattr(self.config, "phase2_vae_weight", 1.0))
        if (
            self._recon_ema is not None
            and math.isfinite(recon_val)
            and self._recon_ema > 0
            and recon_val > self._recon_spike_threshold * self._recon_ema
        ):
            spike_ratio = recon_val / max(self._recon_ema, 0.1)
            weight *= max(0.1, 1.0 / spike_ratio)

        total_loss = (weight * vae_loss) / self._accum_steps
        weighted_loss = total_loss.detach() * self._accum_steps
        self.scaler.scale(total_loss).backward()

        self._step_count += 1
        gnorm_vae = 0.0
        if self._step_count % self._accum_steps == 0:
            gnorm_vae = self._step_optimizer(self.config.phase2_grad_clip)

        kl_dim_mean = kl_per_dim.mean(dim=(0, 1))
        active_dim_threshold = float(
            getattr(self.config, "phase2_active_dim_kl_threshold", 0.1)
        )
        active_dims = (kl_dim_mean > active_dim_threshold).sum()
        posterior_std = torch.exp(0.5 * logvar)

        losses = {
            "vae": float(vae_loss.detach().item()),
            "kl": float(kl.detach().item()),
            "kl_raw": float(kl_per_dim.sum(dim=-1).mean().detach().item()),
            "kl_per_dim_mean": float(kl_per_dim.mean().detach().item()),
            "active_dims": float(active_dims.detach().item()),
            "active_dim_frac": float(active_dims.detach().item() / max(kl_dim_mean.numel(), 1)),
            "posterior_std_mean": float(posterior_std.mean().detach().item()),
            "posterior_std_min": float(posterior_std.min().detach().item()),
            "posterior_std_max": float(posterior_std.max().detach().item()),
            "posterior_mu_abs_mean": float(mu.abs().mean().detach().item()),
            "recon": float(recon_raw.detach().item()),
            "recon_effective": float(recon.detach().item()),
            "recon_clamped": float(recon.detach().item()),
            "recon_node": float(recon_components_raw["node"].detach().item()),
            "recon_edge_exist": float(recon_components_raw["edge_exist"].detach().item()),
            "recon_edge_type": float(recon_components_raw["edge_type"].detach().item()),
            "recon_edge_feat": float(recon_components_raw["edge_feat"].detach().item()),
            "recon_norm_node": float(recon_components_effective["node"].detach().item()),
            "recon_norm_edge_exist": float(recon_components_effective["edge_exist"].detach().item()),
            "recon_norm_edge_type": float(recon_components_effective["edge_type"].detach().item()),
            "recon_norm_edge_feat": float(recon_components_effective["edge_feat"].detach().item()),
            "value_z": float(value_z_loss.detach().item()),
            "policy_z": float(policy_z_loss.detach().item()),
            "anchor_value": float(anchor_value_loss.detach().item()),
            "anchor_policy": float(anchor_policy_loss.detach().item()),
            "bridge": float(bridge_loss.detach().item()),
            "beta": float(beta),
            "weighted_loss": float(weighted_loss.item()),
            "loss": float(weighted_loss.item()),
            "lr_vae": float(self.opt_vae.param_groups[0]["lr"]),
            "recon_ema": float(self._recon_ema or 0.0),
            "gnorm_vae": float(gnorm_vae),
            "n_valid_positions": float(attention_mask.sum().item()),
        }
        return losses

    def end_epoch(self) -> None:
        """Flush accumulated gradients and advance the Stage 2A scheduler."""
        if self._step_count % self._accum_steps != 0:
            self._step_optimizer(self.config.phase2_grad_clip)

        if self._optimizer_stepped:
            import warnings
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", ".*lr_scheduler.step.*optimizer.step.*")
                self.sched_vae.step()
        self._optimizer_stepped = False

    def gate_metrics(self, metrics: Optional[Dict[str, float]] = None) -> Dict[str, float]:
        """Compute Gate A metric values from epoch metrics and history."""
        if metrics is not None:
            self.gate_tracker.update(metrics)

        active_dim_frac = self.gate_tracker.latest("active_dim_frac", 0.0)
        recon_improvement = self.gate_tracker.relative_improvement("recon", window=3)
        posterior_std_mean = self.gate_tracker.latest("posterior_std_mean", float("inf"))
        value_z = self.gate_tracker.latest("value_z", float("inf"))
        anchor_value = self.gate_tracker.latest("anchor_value", float("inf"))
        value_z_limit = float(getattr(self.config, "phase2a_gate_value_z_max", 0.5))
        anchor_ratio = float(getattr(self.config, "phase2a_gate_value_z_anchor_ratio", 1.05))
        if math.isfinite(anchor_value) and anchor_value > 0 and anchor_ratio > 0:
            value_z_limit = max(value_z_limit, anchor_value * anchor_ratio)
        gate = {
            "active_dim_frac": active_dim_frac,
            "recon_improvement_3ep": recon_improvement,
            "posterior_std_mean": posterior_std_mean,
            "value_z": value_z,
            "anchor_value": anchor_value,
            "value_z_limit": value_z_limit,
            "active_dim_ok": float(
                active_dim_frac > float(getattr(self.config, "phase2a_gate_active_dim_frac", 0.30))
            ),
            "recon_plateau_ok": float(
                self.gate_tracker.loss_plateau(
                    "recon",
                    float(getattr(self.config, "phase2a_gate_recon_plateau_threshold", 0.05)),
                    window=3,
                )
            ),
            "posterior_std_ok": float(
                float(getattr(self.config, "phase2a_gate_posterior_std_min", 0.3))
                < posterior_std_mean
                < float(getattr(self.config, "phase2a_gate_posterior_std_max", 2.0))
            ),
            "value_z_ok": float(
                value_z <= value_z_limit
            ),
        }
        gate["passed"] = float(
            gate["active_dim_ok"]
            and gate["recon_plateau_ok"]
            and gate["posterior_std_ok"]
            and gate["value_z_ok"]
        )
        return gate

    def gate_passed(self, metrics: Optional[Dict[str, float]] = None) -> bool:
        """Return whether Gate A passes for the latest epoch metrics."""
        return bool(self.gate_metrics(metrics).get("passed", 0.0))

    def train_epoch(
        self,
        dataloader: DataLoader,
        epoch: int,
        max_steps: Optional[int] = None,
    ) -> Dict[str, float]:
        """Train Stage 2A for one epoch."""
        metrics_sum: Dict[str, float] = {}
        n_steps = 0
        nan_streak = 0

        if max_steps is None:
            cfg_cap = int(getattr(self.config, "phase2_max_steps_per_epoch", 0) or 0)
            max_steps = cfg_cap if cfg_cap > 0 else None

        for batch in dataloader:
            if not batch:
                continue

            step_metrics = self.train_step(batch, epoch)
            if any(
                not math.isfinite(v)
                for v in step_metrics.values()
                if isinstance(v, float)
            ):
                nan_streak += 1
                if nan_streak >= 100:
                    logger.error("Stage 2A hit 100 consecutive NaN steps; ending epoch early.")
                    break
                continue

            nan_streak = 0
            for key, value in step_metrics.items():
                metrics_sum[key] = metrics_sum.get(key, 0.0) + value
            n_steps += 1

            if max_steps is not None and n_steps >= max_steps:
                logger.info(
                    "Stage 2A epoch %s reached max_steps=%s; ending epoch early.",
                    epoch,
                    max_steps,
                )
                break

            if n_steps % max(1, self.config.log_interval) == 0:
                avg = {k: v / n_steps for k, v in metrics_sum.items()}
                print(
                    f"    [2A Step {n_steps}] vae={avg.get('vae',0):.4f} "
                    f"recon={avg.get('recon',0):.4f} "
                    f"kl={avg.get('kl',0):.4f} "
                    f"val_z={avg.get('value_z',0):.4f} "
                    f"pol_z={avg.get('policy_z',0):.4f} "
                    f"active={avg.get('active_dim_frac',0):.2f} "
                    f"lr={avg.get('lr_vae',0):.2e}"
                )

        self.end_epoch()

        if n_steps == 0:
            out = {"loss": float("nan"), "n_steps": 0}
            out.update(self.gate_metrics())
            return out

        avg = {k: v / max(n_steps, 1) for k, v in metrics_sum.items()}
        avg["loss"] = avg.get("weighted_loss", avg.get("vae", 0.0))
        avg["n_steps"] = float(n_steps)
        avg["max_steps"] = float(max_steps) if max_steps is not None else 0.0
        avg["hit_max_steps"] = float(max_steps is not None and n_steps >= max_steps)
        gate = self.gate_metrics(avg)
        avg.update({f"gate_{key}": value for key, value in gate.items()})
        return avg

    def state_dict(self) -> Dict[str, Any]:
        """Save Stage 2A optimizer, scheduler, scaler, and trackers."""
        return {
            "opt_vae": self.opt_vae.state_dict(),
            "sched_vae": self.sched_vae.state_dict(),
            "scaler": self.scaler.state_dict(),
            "step_count": self._step_count,
            "recon_ema": self._recon_ema,
            "recon_component_ema": self._recon_component_ema,
            "gate_tracker": self.gate_tracker.state_dict(),
            "value_diag_done": self._value_diag_done,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore Stage 2A optimizer, scheduler, scaler, and trackers."""
        for key, obj in [
            ("opt_vae", self.opt_vae),
            ("sched_vae", self.sched_vae),
            ("scaler", self.scaler),
        ]:
            if key in state:
                try:
                    obj.load_state_dict(state[key])
                except Exception as exc:
                    logger.warning("Failed to load Stage 2A %s: %s", key, exc)

        self._step_count = int(state.get("step_count", 0) or 0)
        recon_ema = state.get("recon_ema")
        if recon_ema is not None:
            try:
                recon_ema_val = float(recon_ema)
                if math.isfinite(recon_ema_val) and recon_ema_val > 0:
                    self._recon_ema = recon_ema_val
            except (TypeError, ValueError):
                logger.warning("Invalid Stage 2A recon_ema in checkpoint.")

        recon_component_ema = state.get("recon_component_ema")
        if isinstance(recon_component_ema, dict):
            for key in self._recon_component_ema:
                if key not in recon_component_ema:
                    continue
                try:
                    val = float(recon_component_ema[key])
                    if math.isfinite(val) and val > 0:
                        self._recon_component_ema[key] = val
                except (TypeError, ValueError):
                    logger.warning("Invalid Stage 2A recon_component_ema[%s].", key)

        gate_tracker_state = state.get("gate_tracker")
        if isinstance(gate_tracker_state, dict):
            self.gate_tracker.load_state_dict(gate_tracker_state)
        self._value_diag_done = bool(state.get("value_diag_done", False))


# ---------------------------------------------------------------------------
#  Phase 2B Trainer: Transition Dynamics
# ---------------------------------------------------------------------------

class Phase2BTrainer(Phase2SharedHelpers):
    """Stage 2B trainer for isolated latent transition dynamics.

    Encoder and VAE posterior are frozen. The trainer only updates
    ``model.transition`` using deterministic VAE means as stable targets.
    """

    def __init__(self, model: ChessGNNModel, config: TrainConfig):
        self.model = model
        self.config = config
        self.device = torch.device(config.device)

        model.require_phase2_modules("transition")

        freeze_module(model.gnn_encoder)
        freeze_module(model.game_encoder)
        freeze_module(model.pos_to_z)
        freeze_module(model.game_transformer)
        freeze_module(model.square_cross_attn)
        freeze_module(model.vae_posterior)
        freeze_module(model.vae_decoder)
        freeze_module(model.h_node_to_z)
        freeze_module(model.value_head)
        freeze_module(model.policy_head)
        freeze_module(model.value_head_z)
        freeze_module(model.policy_head_z)
        freeze_module(model.diffusion)
        freeze_module(model.ebm)
        unfreeze_module(model.transition)

        self._trainable_params = list(model.transition.parameters())
        if not self._trainable_params:
            raise ValueError("Phase2BTrainer found no transition parameters.")

        lr = float(getattr(config, "phase2b_lr", config.phase2_lr_transition))
        self.opt_transition = torch.optim.AdamW(
            self._trainable_params,
            lr=lr,
            weight_decay=1e-5,
        )
        phase2b_epochs = max(1, int(getattr(config, "phase2b_max_epochs", 20) or 20))
        self.sched_transition = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.opt_transition,
            T_max=max(phase2b_epochs * 2, 1),
            eta_min=lr * 0.1,
        )
        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=config.use_amp,
            growth_interval=2000,
            backoff_factor=0.25,
        )
        self._accum_steps = config.gradient_accum_steps
        self._step_count = 0
        self._optimizer_stepped = False
        self.gate_tracker = Phase2GateMetricTracker(window=3)

    @staticmethod
    def _phase2b_nan_metrics() -> Dict[str, float]:
        """Standard payload for skipped/invalid Stage 2B steps."""
        return {
            "transition": float("nan"),
            "transition_rollout": float("nan"),
            "weighted_loss": float("nan"),
            "loss": float("nan"),
        }

    def _zero_grad(self) -> None:
        self.opt_transition.zero_grad(set_to_none=True)

    def _step_optimizer(self, grad_clip: float) -> float:
        self.scaler.unscale_(self.opt_transition)
        has_grad = any(p.grad is not None for p in self._trainable_params)
        if not has_grad:
            self.scaler.update()
            return 0.0
        finite_grads = all(
            p.grad is None or torch.isfinite(p.grad).all()
            for p in self._trainable_params
        )
        if not finite_grads:
            logger.warning("Stage 2B encountered non-finite gradients; skipping step.")
            self._zero_grad()
            self.scaler.update()
            return 0.0

        total_norm = torch.nn.utils.clip_grad_norm_(
            self._trainable_params,
            grad_clip,
        )
        self.scaler.step(self.opt_transition)
        self.scaler.update()
        self._zero_grad()
        self._optimizer_stepped = True
        return total_norm.item() if torch.isfinite(total_norm) else 0.0

    @torch.no_grad()
    def _encode_mu(
        self,
        graphs_flat: ChessGraph,
        batch_size: int,
        max_seq_len: int,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Encode a batch into frozen deterministic VAE means."""
        enc = self.model.encode_game(graphs_flat, batch_size, max_seq_len, attention_mask)
        mu, _ = self.model.vae_posterior(enc["game_emb"])
        return mu.detach()

    def train_step(self, batch: Dict, epoch: int) -> Dict[str, float]:
        """Run one Stage 2B transition training step."""
        del epoch
        self.model.train()
        self.model.gnn_encoder.eval()
        self.model.game_encoder.eval()
        self.model.pos_to_z.eval()
        self.model.game_transformer.eval()
        self.model.square_cross_attn.eval()
        self.model.vae_posterior.eval()

        if "graphs_flat" not in batch:
            raise ValueError("Phase2BTrainer requires a collated batch with 'graphs_flat'.")

        graphs_flat = batch["graphs_flat"].to(self.device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(self.device, non_blocking=True)
        B = int(batch["batch_size"])
        T = int(batch["max_seq_len"])
        if not attention_mask.any():
            self._zero_grad()
            return self._phase2b_nan_metrics()

        with torch.no_grad():
            mu_t = self._encode_mu(graphs_flat, B, T, attention_mask)
            mu_target: Optional[torch.Tensor] = None
            attention_mask_t1: Optional[torch.Tensor] = None
            if "graphs_flat_t1" in batch and "attention_mask_t1" in batch:
                graphs_flat_t1 = batch["graphs_flat_t1"].to(self.device, non_blocking=True)
                attention_mask_t1 = batch["attention_mask_t1"].to(self.device, non_blocking=True)
                T_t1 = int(batch.get("max_seq_len_t1", T))
                mu_target = self._encode_mu(graphs_flat_t1, B, T_t1, attention_mask_t1)

        action_seq = None
        if "policy_targets" in batch:
            action_seq = batch["policy_targets"].to(self.device, non_blocking=True).long()

        with torch.amp.autocast("cuda", enabled=self.config.use_amp):
            _, z_next_mu, _ = self.model.transition(
                mu_t,
                attention_mask,
                action_sequence=action_seq,
            )

            if mu_target is not None and attention_mask_t1 is not None:
                T_eff = min(
                    z_next_mu.size(1),
                    mu_target.size(1),
                    attention_mask.size(1),
                    attention_mask_t1.size(1),
                )
                if T_eff == 0:
                    trans_loss = torch.tensor(0.0, device=self.device)
                    trans_mask = torch.zeros(B, 0, dtype=torch.bool, device=self.device)
                else:
                    trans_mask = attention_mask[:, :T_eff] & attention_mask_t1[:, :T_eff]
                    sq_err = (
                        z_next_mu[:, :T_eff].float() - mu_target[:, :T_eff].float()
                    ).pow(2).mean(dim=-1)
                    trans_loss = (
                        sq_err * trans_mask.float()
                    ).sum() / trans_mask.float().sum().clamp(min=1)
            else:
                trans_mask = attention_mask[:, :-1] & attention_mask[:, 1:]
                sq_err = (
                    z_next_mu[:, :-1].float() - mu_t[:, 1:].float()
                ).pow(2).mean(dim=-1)
                trans_loss = (
                    sq_err * trans_mask.float()
                ).sum() / trans_mask.float().sum().clamp(min=1)

            rollout_loss = self._transition_rollout_loss(
                z_trans=mu_t,
                z_target_explicit=mu_target,
                action_seq=action_seq,
                attention_mask=attention_mask,
                attention_mask_t1=attention_mask_t1,
            )
            total_loss_raw = (
                trans_loss
                + float(getattr(self.config, "phase2_transition_rollout_weight", 0.0))
                * rollout_loss
            )

        if not torch.isfinite(total_loss_raw):
            logger.warning("NaN/Inf in Stage 2B loss; skipping step.")
            self._zero_grad()
            return self._phase2b_nan_metrics()

        total_loss = total_loss_raw / self._accum_steps
        weighted_loss = total_loss.detach() * self._accum_steps
        self.scaler.scale(total_loss).backward()
        self._step_count += 1
        gnorm = 0.0
        if self._step_count % self._accum_steps == 0:
            gnorm = self._step_optimizer(self.config.phase2_grad_clip)

        return {
            "transition": float(trans_loss.detach().item()),
            "transition_rollout": float(rollout_loss.detach().item()),
            "weighted_loss": float(weighted_loss.item()),
            "loss": float(weighted_loss.item()),
            "lr_transition": float(self.opt_transition.param_groups[0]["lr"]),
            "gnorm_transition": float(gnorm),
            "n_valid_transitions": float(trans_mask.float().sum().item()),
        }

    def end_epoch(self) -> None:
        if self._step_count % self._accum_steps != 0:
            self._step_optimizer(self.config.phase2_grad_clip)
        if self._optimizer_stepped:
            import warnings
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", ".*lr_scheduler.step.*optimizer.step.*")
                self.sched_transition.step()
        self._optimizer_stepped = False

    def gate_metrics(self, metrics: Optional[Dict[str, float]] = None) -> Dict[str, float]:
        if metrics is not None:
            self.gate_tracker.update(metrics)
        transition = self.gate_tracker.latest("transition", float("inf"))
        rollout = self.gate_tracker.latest("transition_rollout", float("inf"))
        improvement = self.gate_tracker.relative_improvement("transition", window=3)
        gate = {
            "transition": transition,
            "transition_rollout": rollout,
            "transition_improvement_3ep": improvement,
            "transition_ok": float(
                transition < float(getattr(self.config, "phase2b_gate_trans_loss_max", 0.10))
            ),
            "rollout_ok": float(
                rollout < float(getattr(self.config, "phase2b_gate_rollout3_loss_max", 0.30))
            ),
            "plateau_ok": float(
                self.gate_tracker.loss_plateau(
                    "transition",
                    float(getattr(self.config, "phase2b_gate_plateau_threshold", 0.01)),
                    window=3,
                )
            ),
        }
        gate["passed"] = float(gate["transition_ok"] and gate["rollout_ok"] and gate["plateau_ok"])
        return gate

    def gate_passed(self, metrics: Optional[Dict[str, float]] = None) -> bool:
        return bool(self.gate_metrics(metrics).get("passed", 0.0))

    def train_epoch(
        self,
        dataloader: DataLoader,
        epoch: int,
        max_steps: Optional[int] = None,
    ) -> Dict[str, float]:
        metrics_sum: Dict[str, float] = {}
        n_steps = 0
        nan_streak = 0
        if max_steps is None:
            cfg_cap = int(getattr(self.config, "phase2_max_steps_per_epoch", 0) or 0)
            max_steps = cfg_cap if cfg_cap > 0 else None

        for batch in dataloader:
            if not batch:
                continue
            step_metrics = self.train_step(batch, epoch)
            if any(not math.isfinite(v) for v in step_metrics.values() if isinstance(v, float)):
                nan_streak += 1
                if nan_streak >= 100:
                    logger.error("Stage 2B hit 100 consecutive NaN steps; ending epoch early.")
                    break
                continue
            nan_streak = 0
            for key, value in step_metrics.items():
                metrics_sum[key] = metrics_sum.get(key, 0.0) + value
            n_steps += 1
            if max_steps is not None and n_steps >= max_steps:
                break
            if n_steps % max(1, self.config.log_interval) == 0:
                avg = {k: v / n_steps for k, v in metrics_sum.items()}
                print(
                    f"    [2B Step {n_steps}] trans={avg.get('transition',0):.4f} "
                    f"rollout={avg.get('transition_rollout',0):.4f} "
                    f"lr={avg.get('lr_transition',0):.2e}"
                )

        self.end_epoch()
        if n_steps == 0:
            out = {"loss": float("nan"), "n_steps": 0}
            out.update(self.gate_metrics())
            return out

        avg = {k: v / max(n_steps, 1) for k, v in metrics_sum.items()}
        avg["loss"] = avg.get("weighted_loss", avg.get("transition", 0.0))
        avg["n_steps"] = float(n_steps)
        avg["max_steps"] = float(max_steps) if max_steps is not None else 0.0
        avg["hit_max_steps"] = float(max_steps is not None and n_steps >= max_steps)
        gate = self.gate_metrics(avg)
        avg.update({f"gate_{key}": value for key, value in gate.items()})
        return avg

    def state_dict(self) -> Dict[str, Any]:
        return {
            "opt_transition": self.opt_transition.state_dict(),
            "sched_transition": self.sched_transition.state_dict(),
            "scaler": self.scaler.state_dict(),
            "step_count": self._step_count,
            "gate_tracker": self.gate_tracker.state_dict(),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        for key, obj in [
            ("opt_transition", self.opt_transition),
            ("sched_transition", self.sched_transition),
            ("scaler", self.scaler),
        ]:
            if key in state:
                try:
                    obj.load_state_dict(state[key])
                except Exception as exc:
                    logger.warning("Failed to load Stage 2B %s: %s", key, exc)
        self._step_count = int(state.get("step_count", 0) or 0)
        gate_tracker_state = state.get("gate_tracker")
        if isinstance(gate_tracker_state, dict):
            self.gate_tracker.load_state_dict(gate_tracker_state)


# ---------------------------------------------------------------------------
#  Phase 2C Trainer: Diffusion Sharpening
# ---------------------------------------------------------------------------

class Phase2CTrainer(Phase2SharedHelpers):
    """Stage 2C trainer for isolated conditional graph diffusion."""

    def __init__(self, model: ChessGNNModel, config: TrainConfig):
        self.model = model
        self.config = config
        self.device = torch.device(config.device)

        model.require_phase2_modules("diffusion")
        if float(getattr(config, "phase2_diffusion_policy_consistency_weight", 0.0)) > 0:
            model.require_phase2_modules("policy_head_z")

        freeze_module(model.gnn_encoder)
        freeze_module(model.game_encoder)
        freeze_module(model.pos_to_z)
        freeze_module(model.game_transformer)
        freeze_module(model.square_cross_attn)
        freeze_module(model.vae_posterior)
        freeze_module(model.vae_decoder)
        freeze_module(model.h_node_to_z)
        freeze_module(model.value_head)
        freeze_module(model.policy_head)
        freeze_module(model.value_head_z)
        freeze_module(model.policy_head_z)
        freeze_module(model.transition)
        freeze_module(model.ebm)
        unfreeze_module(model.diffusion)

        self._trainable_params = list(model.diffusion.parameters())
        if not self._trainable_params:
            raise ValueError("Phase2CTrainer found no diffusion parameters.")

        lr = float(getattr(config, "phase2c_lr", config.phase2_lr_diffusion))
        self.opt_diffusion = torch.optim.AdamW(
            self._trainable_params,
            lr=lr,
            weight_decay=1e-5,
        )
        phase2c_epochs = max(1, int(getattr(config, "phase2c_max_epochs", 15) or 15))
        self.sched_diffusion = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.opt_diffusion,
            T_max=max(phase2c_epochs * 2, 1),
            eta_min=lr * 0.1,
        )
        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=config.use_amp,
            growth_interval=2000,
            backoff_factor=0.25,
        )
        self._accum_steps = config.gradient_accum_steps
        self._step_count = 0
        self._optimizer_stepped = False
        self.gate_tracker = Phase2GateMetricTracker(window=3)

    @staticmethod
    def _phase2c_nan_metrics() -> Dict[str, float]:
        return {
            "diffusion": float("nan"),
            "diffusion_node": float("nan"),
            "diffusion_edge": float("nan"),
            "weighted_loss": float("nan"),
            "loss": float("nan"),
        }

    def _zero_grad(self) -> None:
        self.opt_diffusion.zero_grad(set_to_none=True)

    def _step_optimizer(self, grad_clip: float) -> float:
        self.scaler.unscale_(self.opt_diffusion)
        has_grad = any(p.grad is not None for p in self._trainable_params)
        if not has_grad:
            self.scaler.update()
            return 0.0
        finite_grads = all(
            p.grad is None or torch.isfinite(p.grad).all()
            for p in self._trainable_params
        )
        if not finite_grads:
            logger.warning("Stage 2C encountered non-finite gradients; skipping step.")
            self._zero_grad()
            self.scaler.update()
            return 0.0
        total_norm = torch.nn.utils.clip_grad_norm_(
            self._trainable_params,
            grad_clip,
        )
        self.scaler.step(self.opt_diffusion)
        self.scaler.update()
        self._zero_grad()
        self._optimizer_stepped = True
        return total_norm.item() if torch.isfinite(total_norm) else 0.0

    @torch.no_grad()
    def _encode_frozen(
        self,
        graphs_flat: ChessGraph,
        batch_size: int,
        max_seq_len: int,
        attention_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        enc = self.model.encode_game(graphs_flat, batch_size, max_seq_len, attention_mask)
        mu, _ = self.model.vae_posterior(enc["game_emb"])
        enc["mu"] = mu.detach()
        enc["h_node_seq"] = enc["h_node_seq"].detach()
        enc["h_edge_flat"] = enc["h_edge_flat"].detach()
        return enc

    @torch.no_grad()
    def _sample_cosine_metric(
        self,
        z_cond: torch.Tensor,
        h_node_target: torch.Tensor,
        edge_index: torch.Tensor,
        n_edges: int,
    ) -> float:
        """Sample diffusion output and compare node embeddings with target."""
        if n_edges <= 0:
            edge_index = torch.zeros(2, 0, dtype=torch.long, device=self.device)
        h_node_sampled, _ = self.model.diffusion.sample_ddim(
            z_cond,
            edge_index,
            n_edges,
            n_steps=min(5, int(getattr(self.model.diffusion, "K", 5))),
        )
        sim = F.cosine_similarity(
            h_node_sampled.reshape(h_node_sampled.size(0), -1),
            h_node_target.reshape(h_node_target.size(0), -1),
            dim=-1,
        )
        return float(sim.mean().item())

    def train_step(
        self,
        batch: Dict,
        epoch: int,
        compute_sample_metric: bool = True,
    ) -> Dict[str, float]:
        """Run one Stage 2C diffusion training step."""
        del epoch
        self.model.train()
        self.model.gnn_encoder.eval()
        self.model.game_encoder.eval()
        self.model.pos_to_z.eval()
        self.model.game_transformer.eval()
        self.model.square_cross_attn.eval()
        self.model.vae_posterior.eval()
        if self.model.policy_head_z is not None:
            self.model.policy_head_z.eval()

        if "graphs_flat" not in batch:
            raise ValueError("Phase2CTrainer requires a collated batch with 'graphs_flat'.")

        graphs_flat = batch["graphs_flat"].to(self.device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(self.device, non_blocking=True)
        B = int(batch["batch_size"])
        T = int(batch["max_seq_len"])
        if not attention_mask.any():
            self._zero_grad()
            return self._phase2c_nan_metrics()

        with torch.no_grad():
            enc = self._encode_frozen(graphs_flat, B, T, attention_mask)
            diff_t_idx = self._sample_valid_timesteps(attention_mask)
            batch_idx = torch.arange(B, device=self.device)
            h_node_target = enc["h_node_seq"][batch_idx, diff_t_idx]
            z_cond = enc["mu"][batch_idx, diff_t_idx]
            e_idx_rebased, h_edge_target = self._extract_timestep_edges(
                enc["edge_index"],
                enc["h_edge_flat"],
                B,
                T,
                diff_t_idx,
            )

        if (
            not torch.isfinite(h_node_target).all()
            or not torch.isfinite(z_cond).all()
            or not torch.isfinite(h_edge_target).all()
        ):
            logger.warning("Non-finite Stage 2C encoded target/conditioning; skipping step.")
            self._zero_grad()
            return self._phase2c_nan_metrics()

        # Diffusion is sensitive to fp16 overflow during bootstrap because the
        # denoiser is randomly initialized while FiLM conditioning is unbounded.
        # Keep this isolated stage in fp32 even when the rest of Phase 2 uses AMP.
        h_node_target_f = h_node_target.float()
        h_edge_target_f = h_edge_target.float()
        z_cond_f = z_cond.float()

        with torch.amp.autocast("cuda", enabled=False):
            (
                diff_loss_base,
                diff_node_loss,
                diff_edge_loss,
                pred_x0_node,
                _pred_x0_edge,
            ) = self.model.diffusion.training_loss(
                h_node_target_f,
                h_edge_target_f,
                e_idx_rebased,
                z_cond_f,
                return_pred_x0=True,
            )

            consistency_loss = torch.tensor(0.0, device=self.device)
            consistency_weight = float(
                getattr(self.config, "phase2_diffusion_policy_consistency_weight", 0.0)
            )
            if (
                consistency_weight > 0.0
                and self.model.policy_head_z is not None
                and "policy_targets" in batch
                and "legal_masks" in batch
            ):
                legal_masks_all = batch["legal_masks"].to(self.device, non_blocking=True)
                legal_masks_diff = legal_masks_all[batch_idx, diff_t_idx]
                policy_dtype = next(self.model.policy_head_z.parameters()).dtype
                z_cond_policy = z_cond_f.to(policy_dtype)
                pred_x0_node_policy = pred_x0_node.to(policy_dtype)
                pred_logits = self.model.policy_head_z(
                    z_cond_policy,
                    pred_x0_node_policy,
                    legal_masks_diff,
                ).view(B, -1)
                with torch.no_grad():
                    clean_logits = self.model.policy_head_z(
                        z_cond_policy.detach(),
                        h_node_target_f.detach().to(policy_dtype),
                        legal_masks_diff,
                    ).view(B, -1)
                legal_flat = legal_masks_diff.view(B, -1)
                has_legal = legal_flat.any(dim=-1)
                if has_legal.any():
                    pred_valid = pred_logits[has_legal]
                    clean_valid = clean_logits[has_legal]
                    legal_valid = legal_flat[has_legal]
                    legal_count = legal_valid.sum(dim=-1, keepdim=True).clamp(min=1)
                    pred_center = (
                        pred_valid.masked_fill(~legal_valid, 0.0).sum(dim=-1, keepdim=True)
                        / legal_count
                    )
                    clean_center = (
                        clean_valid.masked_fill(~legal_valid, 0.0).sum(dim=-1, keepdim=True)
                        / legal_count
                    )
                    pred_scores = torch.tanh((pred_valid - pred_center) / 5.0)
                    clean_scores = torch.tanh((clean_valid - clean_center) / 5.0)
                    consistency_loss = F.smooth_l1_loss(
                        pred_scores[legal_valid],
                        clean_scores[legal_valid],
                    )

            diff_loss = diff_loss_base + consistency_weight * consistency_loss

        if not torch.isfinite(diff_loss):
            logger.warning("NaN/Inf in Stage 2C loss; skipping step.")
            self._zero_grad()
            return self._phase2c_nan_metrics()

        total_loss = diff_loss / self._accum_steps
        weighted_loss = total_loss.detach() * self._accum_steps
        self.scaler.scale(total_loss).backward()
        self._step_count += 1
        gnorm = 0.0
        if self._step_count % self._accum_steps == 0:
            gnorm = self._step_optimizer(self.config.phase2_grad_clip)

        pred_x0_cosine = F.cosine_similarity(
            pred_x0_node.detach().reshape(B, -1),
            h_node_target_f.reshape(B, -1),
            dim=-1,
        ).mean()
        sampled_cosine = float("nan")
        if compute_sample_metric:
            sampled_cosine = self._sample_cosine_metric(
                z_cond_f.detach(),
                h_node_target_f.detach(),
                e_idx_rebased,
                int(h_edge_target_f.size(0)),
            )

        edge_val = float(diff_edge_loss.detach().item())
        node_edge_ratio = float(diff_node_loss.detach().item()) / max(edge_val, 1e-8)
        return {
            "diffusion": float(diff_loss.detach().item()),
            "diffusion_base": float(diff_loss_base.detach().item()),
            "diffusion_node": float(diff_node_loss.detach().item()),
            "diffusion_edge": edge_val,
            "diffusion_node_edge_ratio": node_edge_ratio,
            "diffusion_policy_consistency": float(consistency_loss.detach().item()),
            "pred_x0_cosine_sim": float(pred_x0_cosine.detach().item()),
            "cosine_sim_sampled_vs_real": sampled_cosine,
            "weighted_loss": float(weighted_loss.item()),
            "loss": float(weighted_loss.item()),
            "lr_diffusion": float(self.opt_diffusion.param_groups[0]["lr"]),
            "gnorm_diffusion": float(gnorm),
        }

    def end_epoch(self) -> None:
        if self._step_count % self._accum_steps != 0:
            self._step_optimizer(self.config.phase2_grad_clip)
        if self._optimizer_stepped:
            import warnings
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", ".*lr_scheduler.step.*optimizer.step.*")
                self.sched_diffusion.step()
        self._optimizer_stepped = False

    def gate_metrics(self, metrics: Optional[Dict[str, float]] = None) -> Dict[str, float]:
        if metrics is not None:
            self.gate_tracker.update(metrics)
        diffusion = self.gate_tracker.latest("diffusion", float("inf"))
        improvement = self.gate_tracker.relative_improvement("diffusion", window=3)
        cosine = self.gate_tracker.latest("cosine_sim_sampled_vs_real", float("-inf"))
        ratio = self.gate_tracker.latest("diffusion_node_edge_ratio", float("inf"))
        gate = {
            "diffusion": diffusion,
            "diffusion_improvement_3ep": improvement,
            "cosine_sim_sampled_vs_real": cosine,
            "diffusion_node_edge_ratio": ratio,
            "plateau_ok": float(
                self.gate_tracker.loss_plateau(
                    "diffusion",
                    float(getattr(self.config, "phase2c_gate_loss_plateau_threshold", 0.05)),
                    window=3,
                )
            ),
            "cosine_ok": float(
                cosine > float(getattr(self.config, "phase2c_gate_cosine_sim_min", 0.70))
            ),
            "node_edge_ratio_ok": float(
                ratio < float(getattr(self.config, "phase2c_gate_node_edge_ratio_max", 2.0))
            ),
        }
        gate["passed"] = float(gate["plateau_ok"] and gate["cosine_ok"] and gate["node_edge_ratio_ok"])
        return gate

    def gate_passed(self, metrics: Optional[Dict[str, float]] = None) -> bool:
        return bool(self.gate_metrics(metrics).get("passed", 0.0))

    def train_epoch(
        self,
        dataloader: DataLoader,
        epoch: int,
        max_steps: Optional[int] = None,
    ) -> Dict[str, float]:
        metrics_sum: Dict[str, float] = {}
        metrics_count: Dict[str, int] = {}
        n_steps = 0
        nan_streak = 0
        sample_metric_done = False
        if max_steps is None:
            cfg_cap = int(getattr(self.config, "phase2_max_steps_per_epoch", 0) or 0)
            max_steps = cfg_cap if cfg_cap > 0 else None

        for batch in dataloader:
            if not batch:
                continue
            step_metrics = self.train_step(
                batch,
                epoch,
                compute_sample_metric=not sample_metric_done,
            )
            if math.isfinite(step_metrics.get("cosine_sim_sampled_vs_real", float("nan"))):
                sample_metric_done = True
            if any(not math.isfinite(v) for k, v in step_metrics.items() if isinstance(v, float) and k != "cosine_sim_sampled_vs_real"):
                nan_streak += 1
                if nan_streak >= 100:
                    logger.error("Stage 2C hit 100 consecutive NaN steps; ending epoch early.")
                    break
                continue
            nan_streak = 0
            for key, value in step_metrics.items():
                if key == "cosine_sim_sampled_vs_real" and not math.isfinite(value):
                    continue
                metrics_sum[key] = metrics_sum.get(key, 0.0) + value
                metrics_count[key] = metrics_count.get(key, 0) + 1
            n_steps += 1
            if max_steps is not None and n_steps >= max_steps:
                break
            if n_steps % max(1, self.config.log_interval) == 0:
                avg = {
                    k: v / max(metrics_count.get(k, n_steps), 1)
                    for k, v in metrics_sum.items()
                }
                print(
                    f"    [2C Step {n_steps}] diff={avg.get('diffusion',0):.4f} "
                    f"node={avg.get('diffusion_node',0):.4f} "
                    f"edge={avg.get('diffusion_edge',0):.4f} "
                    f"cos={avg.get('cosine_sim_sampled_vs_real',0):.3f} "
                    f"lr={avg.get('lr_diffusion',0):.2e}"
                )

        self.end_epoch()
        if n_steps == 0:
            out = {"loss": float("nan"), "n_steps": 0}
            out.update(self.gate_metrics())
            return out

        avg = {
            k: v / max(metrics_count.get(k, n_steps), 1)
            for k, v in metrics_sum.items()
        }
        avg["loss"] = avg.get("weighted_loss", avg.get("diffusion", 0.0))
        avg["n_steps"] = float(n_steps)
        avg["max_steps"] = float(max_steps) if max_steps is not None else 0.0
        avg["hit_max_steps"] = float(max_steps is not None and n_steps >= max_steps)
        gate = self.gate_metrics(avg)
        avg.update({f"gate_{key}": value for key, value in gate.items()})
        return avg

    def state_dict(self) -> Dict[str, Any]:
        return {
            "opt_diffusion": self.opt_diffusion.state_dict(),
            "sched_diffusion": self.sched_diffusion.state_dict(),
            "scaler": self.scaler.state_dict(),
            "step_count": self._step_count,
            "gate_tracker": self.gate_tracker.state_dict(),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        for key, obj in [
            ("opt_diffusion", self.opt_diffusion),
            ("sched_diffusion", self.sched_diffusion),
            ("scaler", self.scaler),
        ]:
            if key in state:
                try:
                    obj.load_state_dict(state[key])
                except Exception as exc:
                    logger.warning("Failed to load Stage 2C %s: %s", key, exc)
        self._step_count = int(state.get("step_count", 0) or 0)
        gate_tracker_state = state.get("gate_tracker")
        if isinstance(gate_tracker_state, dict):
            self.gate_tracker.load_state_dict(gate_tracker_state)


# ---------------------------------------------------------------------------
#  Phase 2D Trainer: Joint Refinement + EBM
# ---------------------------------------------------------------------------

class Phase2DTrainer(Phase2Trainer):
    """Stage 2D trainer for low-LR joint refinement with EBM enabled.

    Stage 2D reuses the shared joint-training step from ``Phase2Trainer``,
    forces all components active, disables target-encoder cloning by default,
    and scales component learning rates for fine-tuning.
    """

    def __init__(self, model: ChessGNNModel, config: TrainConfig):
        model.require_phase2_modules(
            "vae_decoder",
            "h_node_to_z",
            "transition",
            "value_head_z",
            "policy_head_z",
            "diffusion",
            "ebm",
        )

        d_cfg = copy.copy(config)
        lr_mult = float(getattr(config, "phase2d_lr_multiplier", 0.3))
        d_cfg.phase2_epochs = max(1, int(getattr(config, "phase2d_epochs", 10) or 10))
        d_cfg.phase2_lr_vae = float(config.phase2_lr_vae) * lr_mult
        d_cfg.phase2_lr_transition = float(config.phase2_lr_transition) * lr_mult
        d_cfg.phase2_lr_diffusion = float(config.phase2_lr_diffusion) * lr_mult
        d_cfg.phase2_lr_ebm = float(getattr(config, "phase2d_ebm_lr", config.phase2_lr_ebm))
        d_cfg.phase2_target_encoder_mode = "online"
        d_cfg.phase2_update_ratio_vae = 1
        d_cfg.phase2_update_ratio_transition = 1
        d_cfg.phase2_update_ratio_diffusion = 1
        d_cfg.phase2_update_ratio_ebm = 1
        d_cfg.phase2_update_ratio_encoder = 1

        train_encoder = bool(getattr(config, "phase2d_train_encoder", False))
        if train_encoder:
            d_cfg.phase2_freeze_encoder_epochs = 0
        else:
            d_cfg.phase2_freeze_encoder_epochs = d_cfg.phase2_epochs + 10_000
            d_cfg.phase2_train_phase1_heads = False
            d_cfg.phase2_encoder_receives_vae_grad = False
            d_cfg.phase2_encoder_receives_diff_ebm_grad = False
            d_cfg.phase2_anchor_value_weight = 0.0
            d_cfg.phase2_anchor_policy_weight = 0.0

        super().__init__(model, d_cfg)
        self.original_config = config
        self.stage = "2D"
        self._phase2d_train_encoder = train_encoder

        if train_encoder:
            encoder_lr = float(config.phase2_lr_vae) * float(
                getattr(config, "phase2d_encoder_lr_multiplier", 0.01)
            )
            for group in self.opt_encoder.param_groups:
                group["lr"] = encoder_lr
                group["initial_lr"] = encoder_lr
            self.sched_encoder = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.opt_encoder,
                T_max=max(d_cfg.phase2_epochs * 2, 1),
                eta_min=encoder_lr * 0.1,
            )
        else:
            freeze_module(model.gnn_encoder)
            freeze_module(model.game_encoder)
            freeze_module(model.pos_to_z)
            freeze_module(model.game_transformer)
            freeze_module(model.square_cross_attn)
            self._frozen_encoder_optimizer_param = nn.Parameter(
                torch.zeros((), device=self.device),
                requires_grad=False,
            )
            self.opt_encoder = torch.optim.AdamW(
                [self._frozen_encoder_optimizer_param],
                lr=0.0,
            )
            self.sched_encoder = torch.optim.lr_scheduler.LambdaLR(
                self.opt_encoder,
                lr_lambda=lambda _: 1.0,
            )
            self._all_opts = [
                self.opt_vae,
                self.opt_transition,
                self.opt_diffusion,
                self.opt_ebm,
                self.opt_encoder,
            ]

        logger.info(
            "Phase2DTrainer initialized: lr_mult=%.3f ebm_lr=%.2e train_encoder=%s",
            lr_mult,
            d_cfg.phase2_lr_ebm,
            train_encoder,
        )


# ---------------------------------------------------------------------------
#  Full-Game Phase 3 Trainer
# ---------------------------------------------------------------------------

class Phase3TrainerLegacy:
    """
    Phase 3 for full-game parallel: adversarial + hierarchical game transformer.

    Key difference: HierarchicalGameTransformer handles ALL levels in one
    parallel forward pass (no sequential rollout loops).
    """

    def __init__(self, model: ChessGNNModel, config: TrainConfig):
        self.model = model
        self.config = config
        self.device = torch.device(config.device)

        p3 = model.phase3_parameters()

        self.opt_adversarial = torch.optim.Adam(
            p3["adversarial"], lr=config.phase3_lr_adversarial,
        )
        self.opt_hierarchical = torch.optim.Adam(
            p3["hierarchical"], lr=config.phase3_lr_hierarchical,
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=config.use_amp)
        self._accum_steps = config.gradient_accum_steps
        self._step_count = 0

    def train_step(self, batch: Dict) -> Dict[str, float]:
        """Train step on a full-game batch for Phase 3."""
        self.model.train()
        losses = {}

        # Legacy fallback: batch is z_start tensor [B, d_z].
        if isinstance(batch, torch.Tensor):
            z_start = batch.to(self.device)

            with torch.amp.autocast("cuda", enabled=self.config.use_amp):
                adv_out = self.model.forward_phase3_adversarial(
                    z_start, max_moves=self.config.phase3_max_moves,
                )
                adv_loss = (
                    adv_out["policy_loss_w"]
                    + adv_out["policy_loss_b"]
                    + adv_out["value_loss"]
                )

                z_w, _, _ = self.model.adversarial.step(z_start, is_white=True)
                z_b, _, _ = self.model.adversarial.step(z_start, is_white=False)
                nash_loss = nash_equilibrium_loss(
                    self.model.adversarial.value_net, z_w, z_b,
                )
                div_loss = diversity_bonus(z_start)

                total_adv = (
                    adv_loss
                    + self.config.phase3_nash_weight * nash_loss
                    + self.config.phase3_diversity_weight * div_loss
                ) / self._accum_steps

            if not torch.isfinite(total_adv):
                return {
                    "adv_policy_w": float('nan'),
                    "adv_policy_b": float('nan'),
                    "adv_value": float('nan'),
                    "nash": float('nan'),
                    "diversity": float('nan'),
                }

            self.scaler.scale(total_adv).backward()
            self._step_count += 1

            if self._step_count % self._accum_steps == 0:
                self.scaler.unscale_(self.opt_adversarial)
                torch.nn.utils.clip_grad_norm_(
                    self.model.adversarial.parameters(),
                    self.config.phase3_grad_clip,
                )
                self.scaler.step(self.opt_adversarial)
                self.scaler.update()
                self.opt_adversarial.zero_grad(set_to_none=True)

            return {
                "adv_policy_w": adv_out["policy_loss_w"].item(),
                "adv_policy_b": adv_out["policy_loss_b"].item(),
                "adv_value": adv_out["value_loss"].item(),
                "nash": nash_loss.item(),
                "diversity": div_loss.item(),
            }

        graphs_flat = batch["graphs_flat"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)
        B = batch["batch_size"]
        T = batch["max_seq_len"]

        # Encode full game → z-sequence
        with torch.no_grad():
            z_seq, _, _ = self.model.encode_to_z(
                graphs_flat, B, T, attention_mask,
            )
        z_seq = z_seq.detach()
        z_start = z_seq[:, -1]  # last-position encoding

        # ── Adversarial self-play ──
        with torch.amp.autocast("cuda", enabled=self.config.use_amp):
            adv_out = self.model.forward_phase3_adversarial(
                z_start, max_moves=self.config.phase3_max_moves,
            )
            adv_loss = (
                adv_out["policy_loss_w"]
                + adv_out["policy_loss_b"]
                + adv_out["value_loss"]
            )
            losses["adv_policy_w"] = adv_out["policy_loss_w"].item()
            losses["adv_policy_b"] = adv_out["policy_loss_b"].item()
            losses["adv_value"] = adv_out["value_loss"].item()

            # Nash + diversity
            z_w, _, _ = self.model.adversarial.step(z_start, is_white=True)
            z_b, _, _ = self.model.adversarial.step(z_start, is_white=False)
            nash_loss = nash_equilibrium_loss(
                self.model.adversarial.value_net, z_w, z_b,
            )
            div_loss = diversity_bonus(z_start)
            losses["nash"] = nash_loss.item()
            losses["diversity"] = div_loss.item()

            total_adv = (
                adv_loss
                + self.config.phase3_nash_weight * nash_loss
                + self.config.phase3_diversity_weight * div_loss
            ) / self._accum_steps

        # NaN guard: don't backward NaN losses
        finite_adv = torch.isfinite(total_adv)

        # ── Hierarchical: parallel multi-scale loss ──
        with torch.amp.autocast("cuda", enabled=self.config.use_amp):
            hier_total, hier_losses = self.model.forward_phase3_hierarchical(
                z_seq, attention_mask,
            )
            hier_total = self.config.phase3_hierarchical_weight * hier_total

            # Contrastive
            contr_loss = contrastive_latent_loss(z_seq)
            losses["contrastive"] = contr_loss.item()
            hier_total = (hier_total + self.config.phase3_contrastive_weight * contr_loss) / self._accum_steps

        for k, v in hier_losses.items():
            losses[f"hier_{k}"] = v.item()

        finite_hier = torch.isfinite(hier_total)

        # ── Combined backward (single scaler.scale+backward per step) ──
        # Accumulate both losses before backward to avoid GradScaler
        # scale-factor drift between multiple backward() calls.
        total_loss = torch.tensor(0.0, device=self.device)
        if finite_adv:
            total_loss = total_loss + total_adv
        else:
            return {"adv_policy_w": float('nan'), "adv_policy_b": float('nan'),
                    "adv_value": float('nan'), "nash": float('nan'), "diversity": float('nan')}

        if finite_hier:
            total_loss = total_loss + hier_total

        self.scaler.scale(total_loss).backward()
        self._step_count += 1

        do_step = self._step_count % self._accum_steps == 0

        if do_step:
            # Unscale both optimizers before stepping either
            self.scaler.unscale_(self.opt_adversarial)
            self.scaler.unscale_(self.opt_hierarchical)

            torch.nn.utils.clip_grad_norm_(
                self.model.adversarial.parameters(),
                self.config.phase3_grad_clip,
            )
            torch.nn.utils.clip_grad_norm_(
                self.model.hierarchical.parameters(),
                self.config.phase3_grad_clip,
            )

            self.scaler.step(self.opt_adversarial)
            self.scaler.step(self.opt_hierarchical)
            self.scaler.update()

            self.opt_adversarial.zero_grad(set_to_none=True)
            self.opt_hierarchical.zero_grad(set_to_none=True)

        return losses

    def train_epoch(self, dataloader: DataLoader) -> Dict[str, float]:
        metrics_sum: Dict[str, float] = {}
        n_steps = 0

        for batch in dataloader:
            step_metrics = self.train_step(batch)

            # Skip NaN steps
            if any(not math.isfinite(v) for v in step_metrics.values() if isinstance(v, float)):
                print(f"  [WARNING] NaN/Inf in Phase 3 step {n_steps + 1}, skipping")
                self.opt_adversarial.zero_grad(set_to_none=True)
                self.opt_hierarchical.zero_grad(set_to_none=True)
                continue

            for k, v in step_metrics.items():
                metrics_sum[k] = metrics_sum.get(k, 0.0) + v
            n_steps += 1

            if n_steps % max(1, self.config.log_interval) == 0:
                avg = {k: v / n_steps for k, v in metrics_sum.items()}
                print(
                    f"    [Step {n_steps}] adv_v={avg.get('adv_value',0):.4f} "
                    f"nash={avg.get('nash',0):.4f} "
                    f"hier_L0={avg.get('hier_L0',0):.4f}"
                )

        avg = {k: v / max(n_steps, 1) for k, v in metrics_sum.items()}
        # Add total "loss" key for notebook compatibility
        avg["loss"] = (avg.get("adv_policy_w", 0) + avg.get("adv_policy_b", 0)
                       + avg.get("adv_value", 0) + avg.get("nash", 0)
                       + avg.get("contrastive", 0))
        avg["n_steps"] = n_steps
        return avg


# Backward compat alias
Phase3Trainer = Phase3TrainerLegacy


# ---------------------------------------------------------------------------
#  Phase 3 Self-Play Trainer (AlphaZero-style)
# ---------------------------------------------------------------------------

def save_checkpoint_selfplay(
    model: ChessGNNModel,
    trainer: "Phase3SelfPlayTrainer",
    path: str,
    iteration: int,
    metrics: Optional[Dict] = None,
):
    """Save checkpoint including replay buffer and optimizer state."""
    path_obj = Path(path)
    path_obj.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "iteration": iteration,
        "phase": 3,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": trainer.optimizer.state_dict(),
        "scaler_state_dict": trainer.scaler.state_dict(),
        "replay_buffer": trainer.replay_buffer.state_dict(),
        "metrics": metrics or {},
    }

    # Write through a same-directory temp file, then atomically replace the
    # target. This protects the last good checkpoint if a spot/preemptible
    # instance is killed while torch.save is still writing.
    tmp_path = path_obj.with_name(
        f".{path_obj.name}.tmp-{os.getpid()}-{time.time_ns()}"
    )
    try:
        torch.save(payload, str(tmp_path))
        try:
            with open(tmp_path, "ab") as handle:
                handle.flush()
                os.fsync(handle.fileno())
        except OSError:
            pass
        os.replace(tmp_path, path_obj)
        try:
            dir_fd = os.open(str(path_obj.parent), getattr(os, "O_DIRECTORY", 0))
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except (AttributeError, OSError):
            pass
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    print(f"  Saved self-play checkpoint -> {path_obj}")


class Phase3SelfPlayTrainer:
    """
    Phase 3: True AlphaZero-style Self-Play RL.

    Key differences from Phase3TrainerLegacy:
      - No PGN DataLoader — data is generated by self-play
      - Bot plays complete games against itself on real python-chess board
      - LatentSearch (dream + evaluate) replaces MCTS
      - ReplayBuffer stores positions, sampled for training
      - Trains value, policy, transition, hierarchical, and adversarial heads
    """

    def __init__(self, model: ChessGNNModel, config: TrainConfig):
        self.model = model
        self.config = config
        self.device = torch.device(config.device)
        self._encoder_frozen = getattr(config, "phase3_encoder_lr", 0.0) <= 0
        if self._encoder_frozen:
            self._freeze_encoder_path()

        # Replay buffer (CPU)
        self.replay_buffer = ReplayBuffer(
            max_positions=config.phase3_replay_buffer_size,
            max_trajectories=config.phase3_replay_trajectory_size,
        )

        # Search engine: MCTS or simple LatentSearch
        search = None
        use_vae = getattr(config, "phase3_use_vae_posterior_for_search", True)
        if config.phase3_search_enabled:
            if config.phase3_use_mcts:
                search = LatentMCTS(
                    model=model,
                    n_simulations=config.phase3_mcts_simulations,
                    c_puct=config.phase3_mcts_c_puct,
                    dirichlet_alpha=config.phase3_mcts_dirichlet_alpha,
                    dirichlet_frac=config.phase3_mcts_dirichlet_frac,
                    dream_steps=config.phase3_mcts_dream_steps,
                    use_vae_posterior=use_vae,
                )
            else:
                search = LatentSearch(
                    model=model,
                    top_k=config.phase3_search_top_k,
                    dream_steps=config.phase3_dream_steps,
                    value_weight=config.phase3_value_weight,
                    use_vae_posterior=use_vae,
                )

        # Game generator
        self.game_generator = SelfPlayGameGenerator(
            model=model,
            search=search,
            max_moves=config.phase3_max_game_length,
            temperature=config.phase3_self_play_temperature,
            temp_decay_move=config.phase3_temperature_decay_move,
            temp_final=config.phase3_temperature_final,
            outcome_gamma=config.phase3_outcome_gamma,
        )

        # Single optimizer with param groups
        param_groups = model.phase3_selfplay_parameters(config)
        self.optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-5)
        self.scaler = torch.amp.GradScaler("cuda", enabled=config.use_amp)

        # Parallel self-play manager (optional)
        self.parallel_manager = None
        if getattr(config, "phase3_parallel_workers", 0) > 0:
            from .parallel_self_play import ParallelSelfPlayManager
            self.parallel_manager = ParallelSelfPlayManager(model, config)

    def _encoder_modules(self) -> Tuple[nn.Module, ...]:
        """Modules that form the Phase 1/2 encoder path used by Phase 3."""
        modules = [
            self.model.gnn_encoder,
            self.model.game_encoder,
            self.model.pos_to_z,
            self.model.game_transformer,
            self.model.square_cross_attn,
        ]
        return tuple(m for m in modules if m is not None)

    def _freeze_encoder_path(self) -> None:
        """Freeze the pretrained encoder path when Phase 3 encoder LR is zero."""
        for module in self._encoder_modules():
            freeze_module(module)
            module.eval()

    def _keep_frozen_encoder_eval(self) -> None:
        """Keep frozen encoder modules out of train mode after model.train()."""
        if not self._encoder_frozen:
            return
        for module in self._encoder_modules():
            module.eval()

    # ------------------------------------------------------------------
    #  Game generation
    # ------------------------------------------------------------------

    def generate_games(self, n_games: int) -> Dict[str, float]:
        """Generate n self-play games and add to replay buffer."""
        if self.parallel_manager is not None:
            return self._generate_games_parallel(n_games)
        return self._generate_games_sequential(n_games)

    def _generate_games_sequential(self, n_games: int) -> Dict[str, float]:
        """Sequential game generation (original implementation)."""
        total_moves = 0
        results = {"1-0": 0, "0-1": 0, "1/2-1/2": 0}
        terminations: Dict[str, int] = {}

        for _ in range(n_games):
            trajectory = self.game_generator.play_game(self.device)
            self.replay_buffer.add_game(trajectory)
            total_moves += trajectory.total_moves
            results[trajectory.result] = results.get(trajectory.result, 0) + 1
            terminations[trajectory.termination] = terminations.get(trajectory.termination, 0) + 1

        torch.cuda.empty_cache()

        avg_len = total_moves / max(n_games, 1)
        cutoffs = terminations.get("cutoff", 0)
        return {
            "games_played": n_games,
            "avg_length": avg_len,
            "white_wins": results["1-0"],
            "black_wins": results["0-1"],
            "draws": results["1/2-1/2"],
            "true_draws": max(0, results["1/2-1/2"] - cutoffs),
            "cutoffs": cutoffs,
            "buffer_size": len(self.replay_buffer),
        }

    def _generate_games_parallel(self, n_games: int) -> Dict[str, float]:
        """Parallel game generation (multi-process + batched GPU inference)."""
        trajectories = self.parallel_manager.generate_games(n_games)

        total_moves = 0
        results = {"1-0": 0, "0-1": 0, "1/2-1/2": 0}
        terminations: Dict[str, int] = {}
        for trajectory in trajectories:
            self.replay_buffer.add_game(trajectory)
            total_moves += trajectory.total_moves
            results[trajectory.result] = results.get(trajectory.result, 0) + 1
            terminations[trajectory.termination] = terminations.get(trajectory.termination, 0) + 1

        torch.cuda.empty_cache()

        avg_len = total_moves / max(len(trajectories), 1)
        cutoffs = terminations.get("cutoff", 0)
        return {
            "games_played": len(trajectories),
            "avg_length": avg_len,
            "white_wins": results["1-0"],
            "black_wins": results["0-1"],
            "draws": results["1/2-1/2"],
            "true_draws": max(0, results["1/2-1/2"] - cutoffs),
            "cutoffs": cutoffs,
            "buffer_size": len(self.replay_buffer),
        }

    # ------------------------------------------------------------------
    #  Batch re-encoding helpers
    # ------------------------------------------------------------------

    def _encode_positions(
        self, positions: List[PositionRecord],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Re-encode a list of PositionRecords from FEN.
        Returns: game_emb [B, d_z], h_node [B, 64, d_node] on device.
        """
        import chess as _chess

        graphs = []
        for pos in positions:
            board = _chess.Board(pos.fen)
            graphs.append(board_to_graph(board))

        batched = _batch_graphs(graphs).to(self.device)
        B = len(positions)

        # GNN encode all positions
        h_node, _ = self.model.gnn_encoder.encode(
            batched.node_features, batched.edge_features,
            batched.edge_index, batched.edge_types,
        )
        h_node = h_node.view(B, 64, self.model.d_node)  # [B, 64, d_node]

        # Attentive readout → graph embedding → z (match GameLevelEncoder path)
        # readout_attn expects [B, T, 64, d_node]; we have independent positions → T=1
        h_node_4d = h_node.unsqueeze(1)  # [B, 1, 64, d_node]
        attn_w = torch.sigmoid(self.model.game_encoder.readout_attn(h_node_4d))
        graph_emb = (attn_w * h_node_4d).sum(dim=2).squeeze(1)  # [B, d_node]
        z_input = self.model.pos_to_z(graph_emb).unsqueeze(1)    # [B, 1, d_z]

        # ── GameTransformer + SquareCrossAttention (match training distribution) ──
        # Each position is independent (T=1), so causal mask is a no-op per-row,
        # but we use is_causal=True to match the training code path exactly
        # (same attention mask construction, same SDPA backend selection).
        game_emb_seq = self.model.game_transformer(
            z_input, attention_mask=None, is_causal=True,
        )  # [B, 1, d_z]
        game_emb_seq = self.model.square_cross_attn(game_emb_seq, h_node_4d)
        game_emb = game_emb_seq.squeeze(1)  # [B, d_z]

        return game_emb, h_node

    def _encode_trajectory_to_z_seq(
        self, trajectory: GameTrajectory, max_len: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Re-encode a full game trajectory through encoder + GameTransformer.
        Returns:
            z_seq [1, T, d_z], attention_mask [1, T], action_seq [1, T].
        """
        import chess as _chess

        positions = trajectory.positions[:max_len]
        T = len(positions)

        graphs = []
        for pos in positions:
            board = _chess.Board(pos.fen)
            graphs.append(board_to_graph(board))

        # Pad and batch as though B=1, T=T
        batched = _batch_graphs(graphs).to(self.device)
        attention_mask = torch.ones(1, T, dtype=torch.bool, device=self.device)
        action_seq = torch.tensor(
            [[pos.move_played for pos in positions]],
            dtype=torch.long,
            device=self.device,
        )

        with torch.no_grad():
            z_seq, _, _ = self.model.encode_to_z(batched, 1, T, attention_mask)

        return z_seq.detach(), attention_mask, action_seq

    # ------------------------------------------------------------------
    #  Training step
    # ------------------------------------------------------------------

    def train_step(self) -> Dict[str, float]:
        """Single training step from the replay buffer."""
        self.model.train()
        self._keep_frozen_encoder_eval()
        losses = {}
        B = self.config.phase3_position_batch_size

        # ── 1. Position-level loss (value + policy) ──
        positions = self.replay_buffer.sample_positions(B)
        if not positions:
            return {"value": 0.0, "policy": 0.0}

        with torch.amp.autocast("cuda", enabled=self.config.use_amp):
            game_emb, h_node = self._encode_positions(positions)
            # game_emb: [B, d_z], h_node: [B, 64, d_node]

            # Value targets: softly anchor real game outcome while preserving
            # the calibrated value scale from the Phase 2/value-ft checkpoint.
            game_outcomes = torch.tensor(
                [p.game_outcome for p in positions],
                dtype=torch.float, device=self.device,
            )
            outcome_discounts = torch.tensor(
                [p.outcome_discount for p in positions],
                dtype=torch.float, device=self.device,
            )
            bootstrap_values = torch.tensor(
                [p.value_bootstrap for p in positions],
                dtype=torch.float, device=self.device,
            ).clamp(-1.0, 1.0)
            outcome_weight = min(
                1.0,
                max(0.0, float(self.config.phase3_value_outcome_weight)),
            )
            value_targets = (
                outcome_weight * game_outcomes * outcome_discounts
                + (1.0 - outcome_weight) * bootstrap_values
            ).clamp(-1.0, 1.0)
            value_pred = self.model.value_head(game_emb).squeeze(-1)  # [B]
            value_loss = F.mse_loss(value_pred, value_targets)

            # Also train value_head_z via VAE posterior mu
            z_vae, _ = self.model.vae_posterior(game_emb)
            value_z_pred = self.model.value_head_z(z_vae).squeeze(-1)
            value_z_loss = F.mse_loss(value_z_pred, value_targets)

            # Policy targets (KL divergence)
            import chess as _chess
            legal_masks = []
            policy_targets = []
            for pos in positions:
                board = _chess.Board(pos.fen)
                legal_masks.append(legal_moves_mask(board))
                policy_targets.append(pos.dense_policy())

            legal_masks_t = torch.stack(legal_masks).to(self.device)  # [B, 64, 64]
            policy_targets_t = torch.stack(policy_targets).to(self.device)  # [B, 4096]

            policy_logits = self.model.policy_head(
                game_emb, h_node, legal_masks_t,
            )  # [B, 64, 64]
            policy_log_probs = F.log_softmax(policy_logits.view(B, -1), dim=-1)

            # Soft cross-entropy: -sum(target * log_prob)
            # Clamp log_probs to avoid 0 * (-inf) = nan at illegal moves
            policy_loss = -(
                policy_targets_t * policy_log_probs.clamp(min=-100)
            ).sum(dim=-1).mean()

            # Also train policy_head_z via VAE posterior mu
            policy_logits_z = self.model.policy_head_z(
                z_vae, h_node, legal_masks_t,
            )  # [B, 64, 64]
            policy_log_probs_z = F.log_softmax(policy_logits_z.view(B, -1), dim=-1)
            policy_z_loss = -(
                policy_targets_t * policy_log_probs_z.clamp(min=-100)
            ).sum(dim=-1).mean()

            position_loss = (
                value_loss
                + value_z_loss
                + policy_loss
                + self.config.phase3_policy_z_weight * policy_z_loss
            )
            losses["value"] = value_loss.item()
            losses["value_z"] = value_z_loss.item()
            losses["value_target_abs"] = value_targets.detach().abs().mean().item()
            losses["value_outcome_abs"] = (
                game_outcomes.detach() * outcome_discounts.detach()
            ).abs().mean().item()
            losses["value_bootstrap_abs"] = bootstrap_values.detach().abs().mean().item()
            losses["policy"] = policy_loss.item()
            losses["policy_z"] = policy_z_loss.item()

        # ── Accumulate all losses, backward once (avoids GradScaler scale-factor drift) ──
        if not torch.isfinite(position_loss):
            # Position loss is NaN/Inf — skip entire step to avoid corrupting gradients
            self.optimizer.zero_grad(set_to_none=True)
            return {"value": float('nan'), "policy": float('nan')}

        total_loss = position_loss

        # ── 2. Hierarchical loss (on full game z-sequences) ──
        trajectories = self.replay_buffer.sample_trajectories(
            2, min_len=self.config.phase3_hier_min_len,
        )
        if trajectories:
            max_len = min(
                max(t.total_moves for t in trajectories),
                self.config.phase3_hier_z_seq_len,
            )
            z_seqs = []
            masks = []
            action_seqs = []
            for traj in trajectories:
                z_s, m, a = self._encode_trajectory_to_z_seq(traj, max_len)
                z_seqs.append(z_s)
                masks.append(m)
                action_seqs.append(a)

            # Pad to same length
            T_max = max(z.size(1) for z in z_seqs)
            B_h = len(z_seqs)
            z_padded = torch.zeros(B_h, T_max, self.model.d_z, device=self.device)
            mask_padded = torch.zeros(B_h, T_max, dtype=torch.bool, device=self.device)
            action_padded = torch.full(
                (B_h, T_max),
                self.model.transition.null_action_id,
                dtype=torch.long,
                device=self.device,
            )
            for i, (z_s, m, a) in enumerate(zip(z_seqs, masks, action_seqs)):
                T_i = z_s.size(1)
                z_padded[i, :T_i] = z_s[0]
                mask_padded[i, :T_i] = m[0]
                action_padded[i, :T_i] = a[0]

            with torch.amp.autocast("cuda", enabled=self.config.use_amp):
                hier_total, hier_losses = self.model.forward_phase3_hierarchical(
                    z_padded, mask_padded,
                )
                hier_total = self.config.phase3_hierarchical_weight * hier_total

                contr_loss = contrastive_latent_loss(z_padded)
                hier_total = hier_total + self.config.phase3_contrastive_weight * contr_loss

                # Transition fine-tune (masked — MSE, same as Phase 2)
                z_next, z_next_mu, z_next_logvar = self.model.transition(
                    z_padded,
                    mask_padded,
                    action_sequence=action_padded,
                )
                trans_mask_h = mask_padded[:, :-1] & mask_padded[:, 1:]
                sq_err_h = (z_padded[:, 1:].detach() - z_next_mu[:, :-1]).pow(2)
                sq_err_h = sq_err_h.mean(dim=-1)  # avg over d_z
                n_valid_h = trans_mask_h.float().sum().clamp(min=1)
                trans_loss = (sq_err_h * trans_mask_h.float()).sum() / n_valid_h
                hier_total = hier_total + trans_loss

                for k, v in hier_losses.items():
                    losses[f"hier_{k}"] = v.item()
                losses["contrastive"] = contr_loss.item()
                losses["transition"] = trans_loss.item()

            if torch.isfinite(hier_total):
                total_loss = total_loss + hier_total

        # ── 3. Adversarial loss (probabilistic) ──
        import random as _random
        if _random.random() < self.config.phase3_adversarial_prob:
            adv_positions = self.replay_buffer.sample_positions(min(B, 16))
            if adv_positions:
                with torch.amp.autocast("cuda", enabled=self.config.use_amp):
                    adv_emb, _ = self._encode_positions(adv_positions)
                    z_start = adv_emb.detach()

                    adv_out = self.model.forward_phase3_adversarial(
                        z_start, max_moves=self.config.phase3_max_moves,
                    )
                    adv_loss = (
                        adv_out["policy_loss_w"]
                        + adv_out["policy_loss_b"]
                        + adv_out["value_loss"]
                    )

                    # Nash consistency
                    z_w, _, _ = self.model.adversarial.step(z_start, is_white=True)
                    z_b, _, _ = self.model.adversarial.step(z_start, is_white=False)
                    nash_loss = nash_equilibrium_loss(
                        self.model.adversarial.value_net, z_w, z_b,
                    )
                    adv_total = adv_loss + self.config.phase3_nash_weight * nash_loss

                    losses["adv_policy_w"] = adv_out["policy_loss_w"].item()
                    losses["adv_policy_b"] = adv_out["policy_loss_b"].item()
                    losses["adv_value"] = adv_out["value_loss"].item()
                    losses["nash"] = nash_loss.item()

                if torch.isfinite(adv_total):
                    total_loss = total_loss + adv_total

        # ── Single backward + optimizer step (all losses combined) ──
        if torch.isfinite(total_loss):
            self.scaler.scale(total_loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for g in self.optimizer.param_groups for p in g["params"]],
                self.config.phase3_grad_clip,
            )
            self.scaler.step(self.optimizer)
            self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)

        return losses

    # ------------------------------------------------------------------
    #  Full iteration: generate + train
    # ------------------------------------------------------------------

    def train_iteration(self, iteration: int) -> Dict[str, float]:
        """One full iteration = generate games + train steps."""
        # Phase A: Generate self-play games
        gen_stats = self.generate_games(self.config.phase3_games_per_iter)

        # Phase B: Train from replay buffer
        if len(self.replay_buffer) < self.config.phase3_position_batch_size:
            return gen_stats

        train_metrics: Dict[str, float] = {}
        n_steps = 0

        for step in range(self.config.phase3_train_steps_per_iter):
            step_metrics = self.train_step()

            # Skip NaN steps
            if any(not math.isfinite(v) for v in step_metrics.values()
                   if isinstance(v, float)):
                self.optimizer.zero_grad(set_to_none=True)
                continue

            for k, v in step_metrics.items():
                train_metrics[k] = train_metrics.get(k, 0.0) + v
            n_steps += 1

        # Average
        if n_steps > 0:
            train_metrics = {k: v / n_steps for k, v in train_metrics.items()}

        train_metrics.update(gen_stats)
        train_metrics["train_steps"] = n_steps

        # Composite loss for compatibility
        train_metrics["loss"] = (
            train_metrics.get("value", 0)
            + train_metrics.get("policy", 0)
            + train_metrics.get("hier_L0", 0)
        )

        return train_metrics

class TrainingOrchestrator:
    """
    Top-level training manager for V2 (full-game parallel) architecture.

    Usage:
        model = ChessGNNModel()
        config = TrainConfig(...)
        orch = TrainingOrchestrator(model, config)
        orch.run_phase1(dataloader)
        orch.run_phase2(dataloader)
        orch.run_phase3(dataloader)
    """

    def __init__(self, model: ChessGNNModel, config: TrainConfig):
        self.model = model
        self.config = config
        self.device = torch.device(config.device)
        self.model.to(self.device)

    def _release_cuda_cache(self) -> None:
        """Release Python refs and cached CUDA allocator blocks between stages."""
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _make_phase2_stage_model(self, phase2_stage: str) -> ChessGNNModel:
        """Build a same-shape model with only one split-stage module set."""
        clone_fn = getattr(self.model, "clone_for_phase2_stage", None)
        if not callable(clone_fn):
            raise RuntimeError(
                "Split Phase 2 needs ChessGNNModel.clone_for_phase2_stage() "
                "to instantiate memory-scoped stage models."
            )
        stage_model = clone_fn(phase2_stage, include_phase3_modules=False)
        incompatible = stage_model.load_state_dict(self.model.state_dict(), strict=False)
        missing = getattr(incompatible, "missing_keys", [])
        unexpected = getattr(incompatible, "unexpected_keys", [])
        if missing:
            logger.info(
                "Stage %s selective model init missing %d keys.",
                phase2_stage.upper(),
                len(missing),
            )
        if unexpected:
            logger.info(
                "Stage %s selective model init ignored %d unexpected keys.",
                phase2_stage.upper(),
                len(unexpected),
            )
        for attr in (
            "_phase2_launcher_init_source",
            "_phase2_launcher_init_checkpoint",
        ):
            if hasattr(self.model, attr):
                setattr(stage_model, attr, getattr(self.model, attr))
        return stage_model

    def _run_phase2_stage_isolated(
        self,
        phase2_stage: str,
        dataloader: DataLoader,
    ) -> List[Dict[str, float]]:
        """Run one split stage with a stage-specific model to lower VRAM."""
        stage_norm = normalize_phase2_stage(phase2_stage)
        if stage_norm == "full":
            raise ValueError("Isolated split stage must be one of 2a/2b/2c/2d.")

        print(f"  Preparing isolated Stage {stage_norm.upper()} model")
        self.model.to("cpu")
        self._release_cuda_cache()

        stage_model = self._make_phase2_stage_model(stage_norm)
        stage_orch = TrainingOrchestrator(stage_model, self.config)
        history: List[Dict[str, float]] = []
        try:
            run_stage = getattr(stage_orch, f"run_phase2{stage_norm[-1]}")
            history = run_stage(dataloader)

            final_path = (
                Path(self.config.checkpoint_dir)
                / phase2_stage_checkpoint_name(stage_norm, final=True)
            )
            if final_path.is_file():
                load_phase2_stage_checkpoint(self.model, final_path, strict=False)
            else:
                incompatible = self.model.load_state_dict(
                    stage_orch.model.state_dict(),
                    strict=False,
                )
                missing = getattr(incompatible, "missing_keys", [])
                unexpected = getattr(incompatible, "unexpected_keys", [])
                if missing:
                    logger.info(
                        "Stage %s sync-back missing %d keys.",
                        stage_norm.upper(),
                        len(missing),
                    )
                if unexpected:
                    logger.info(
                        "Stage %s sync-back ignored %d unexpected keys.",
                        stage_norm.upper(),
                        len(unexpected),
                    )
        finally:
            stage_orch.model.to("cpu")
            del stage_orch
            del stage_model
            self._release_cuda_cache()

        return history

    def run_phase1(self, dataloader: DataLoader) -> List[Dict[str, float]]:
        print("=" * 60)
        print("Phase 1 (V2): Full-Game Supervised Pre-training")
        print("=" * 60)

        # Auto-resume from phase1 checkpoint
        ckpt_dir = Path(self.config.checkpoint_dir)
        start_epoch = 0
        trainer = Phase1Trainer(self.model, self.config)

        phase1_ckpts = sorted(ckpt_dir.glob("v2_phase1_ep*.pt"))
        resume_path = phase1_ckpts[-1] if phase1_ckpts else ckpt_dir / "v2_phase1_final.pt"
        if resume_path.is_file():
            print(f"  Auto-resume: {resume_path.name}")
            ckpt = torch.load(str(resume_path), weights_only=False, map_location="cpu")
            self.model.load_state_dict(ckpt["model_state_dict"])
            start_epoch = ckpt.get("epoch", 0)
            print(f"  Resumed from epoch {start_epoch}")
            del ckpt

        if start_epoch >= self.config.phase1_epochs:
            print(f"  Phase 1 already complete ({start_epoch}/{self.config.phase1_epochs}). Skipping.")
            return []

        history = []
        for epoch in range(start_epoch + 1, self.config.phase1_epochs + 1):
            t0 = time.time()
            metrics = trainer.train_epoch(dataloader, epoch=epoch)
            elapsed = time.time() - t0
            metrics["epoch"] = epoch
            metrics["time_s"] = elapsed
            history.append(metrics)

            print(
                f"  Epoch {epoch}/{self.config.phase1_epochs} "
                f"({elapsed:.1f}s) — loss={metrics.get('loss', float('nan')):.4f} "
                f"acc={metrics.get('policy_acc_top1', 0):.3f} "
                f"lr={metrics.get('lr', 0):.2e}"
            )

            if epoch % self.config.save_interval == 0:
                save_checkpoint(
                    self.model,
                    os.path.join(self.config.checkpoint_dir, f"v2_phase1_ep{epoch}.pt"),
                    epoch, phase=1, metrics=metrics,
                )

        save_checkpoint(
            self.model,
            os.path.join(self.config.checkpoint_dir, "v2_phase1_final.pt"),
            self.config.phase1_epochs, phase=1,
            metrics=history[-1] if history else {},
        )
        return history

    def run_phase2a(self, dataloader: DataLoader) -> List[Dict[str, float]]:
        """Run Stage 2A VAE foundation training as a standalone stage.

        Args:
            dataloader: Phase 2/world-model dataloader.

        Returns:
            Per-epoch training history.
        """
        print("Stage 2A: VAE Foundation")
        print("=" * 60)

        if getattr(self.model, "phase2_stage", "full") != "2a":
            logger.warning(
                "run_phase2a() is using model.phase2_stage=%s. For the intended "
                "VRAM reduction, construct ChessGNNModel(phase2_stage='2a', "
                "include_phase3_modules=False).",
                getattr(self.model, "phase2_stage", "full"),
            )

        ckpt_dir = Path(self.config.checkpoint_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        final_path = ckpt_dir / phase2_stage_checkpoint_name("2a", final=True)
        if final_path.is_file():
            print(f"  Stage 2A already complete: {final_path.name}. Skipping.")
            return []

        start_epoch = 0
        trainer_state = None
        resume_path = find_latest_phase2_stage_checkpoint(
            ckpt_dir, "2a", include_final=False,
        )
        if resume_path is not None:
            print(f"  Auto-resume Stage 2A: {resume_path.name}")
            ckpt = load_phase2_stage_checkpoint(self.model, resume_path, strict=False)
            start_epoch = int(ckpt.get("epoch", 0) or 0)
            trainer_state = ckpt.get("trainer_state")
            print(
                f"  Resumed Stage 2A from epoch {start_epoch} "
                f"(trainer_state={'yes' if trainer_state else 'no'})"
            )
            del ckpt
        else:
            launcher_source = getattr(
                self.model, "_phase2_launcher_init_source", None,
            )
            launcher_ckpt = getattr(
                self.model, "_phase2_launcher_init_checkpoint", None,
            )
            if launcher_source in {"phase1", "phase2"} and launcher_ckpt:
                source_label = "Phase 2" if launcher_source == "phase2" else "Phase 1"
                print(
                    f"  Using launcher-loaded {source_label} checkpoint for Stage 2A: "
                    f"{Path(launcher_ckpt).name}"
                )
            else:
                p1_final = ckpt_dir / "v2_phase1_final.pt"
                p1_best = ckpt_dir / "v2_phase1_best.pt"
                p1_ckpts = sorted(ckpt_dir.glob("v2_phase1_ep*.pt"))
                if p1_final.is_file():
                    p1_path = p1_final
                elif p1_best.is_file():
                    p1_path = p1_best
                else:
                    p1_path = p1_ckpts[-1] if p1_ckpts else None

                if p1_path and p1_path.is_file():
                    print(f"  Loading Phase 1 checkpoint for Stage 2A: {p1_path.name}")
                    ckpt = torch.load(str(p1_path), weights_only=False, map_location="cpu")
                    incompatible = self.model.load_state_dict(
                        ckpt["model_state_dict"], strict=False,
                    )
                    missing = getattr(incompatible, "missing_keys", [])
                    unexpected = getattr(incompatible, "unexpected_keys", [])
                    if missing:
                        logger.info("Stage 2A Phase 1 load missing %d keys.", len(missing))
                    if unexpected:
                        logger.info("Stage 2A Phase 1 load ignored %d unexpected keys.", len(unexpected))
                    print(f"  Phase 1 weights loaded (epoch={ckpt.get('epoch', '?')})")
                    del ckpt
                else:
                    print("  WARNING: No Phase 1 checkpoint found; Stage 2A starts from scratch")

        max_epochs = max(1, int(getattr(self.config, "phase2a_max_epochs", 30) or 30))
        if start_epoch >= max_epochs:
            print(f"  Stage 2A reached hard cap ({start_epoch}/{max_epochs}). Saving final.")
            trainer = Phase2ATrainer(self.model, self.config)
            if trainer_state is not None:
                trainer.load_state_dict(trainer_state)
            gate = trainer.gate_metrics()
            save_phase2_stage_checkpoint(
                self.model,
                ckpt_dir,
                "2a",
                start_epoch,
                trainer_state=trainer.state_dict(),
                metrics={},
                gate_metrics=gate,
                final=True,
            )
            return []

        trainer = Phase2ATrainer(self.model, self.config)
        if trainer_state is not None:
            trainer.load_state_dict(trainer_state)
            print("  Stage 2A trainer state restored")

        history: List[Dict[str, float]] = []
        current_epoch = start_epoch
        try:
            for epoch in range(start_epoch + 1, max_epochs + 1):
                current_epoch = epoch
                t0 = time.time()
                metrics = trainer.train_epoch(dataloader, epoch)
                elapsed = time.time() - t0
                metrics["epoch"] = float(epoch)
                metrics["time_s"] = elapsed
                history.append(metrics)

                gate = trainer.gate_metrics()
                passed = bool(gate.get("passed", 0.0))
                print(
                    f"  Stage 2A Epoch {epoch}/{max_epochs} ({elapsed:.1f}s) "
                    f"loss={metrics.get('loss', 0):.4f} "
                    f"recon={metrics.get('recon', 0):.4f} "
                    f"kl={metrics.get('kl', 0):.4f} "
                    f"active={metrics.get('active_dim_frac', 0):.2f} "
                    f"std={metrics.get('posterior_std_mean', 0):.2f} "
                    f"value_z={metrics.get('value_z', 0):.4f} "
                    f"vlim={gate.get('value_z_limit', 0):.4f} "
                    f"gate={'PASS' if passed else 'FAIL'}"
                )

                if epoch % self.config.save_interval == 0:
                    save_phase2_stage_checkpoint(
                        self.model,
                        ckpt_dir,
                        "2a",
                        epoch,
                        trainer_state=trainer.state_dict(),
                        metrics=metrics,
                        gate_metrics=gate,
                        final=False,
                    )

                if passed:
                    save_phase2_stage_checkpoint(
                        self.model,
                        ckpt_dir,
                        "2a",
                        epoch,
                        trainer_state=trainer.state_dict(),
                        metrics=metrics,
                        gate_metrics=gate,
                        final=True,
                    )
                    print("  Stage 2A Gate A passed; saved final checkpoint.")
                    return history
        except KeyboardInterrupt:
            interrupted_epoch = max(start_epoch, current_epoch - 1)
            gate = trainer.gate_metrics()
            save_phase2_stage_checkpoint(
                self.model,
                ckpt_dir,
                "2a",
                interrupted_epoch,
                trainer_state=trainer.state_dict(),
                metrics=history[-1] if history else {"interrupted": True},
                gate_metrics=gate,
                final=False,
                extra_state={"interrupted": True, "interrupted_during_epoch": current_epoch},
            )
            print(
                f"  Stage 2A interrupted during epoch {current_epoch}; "
                f"saved resume checkpoint at completed_epoch={interrupted_epoch}.",
                flush=True,
            )
            raise

        final_metrics = history[-1] if history else {}
        final_gate = trainer.gate_metrics()
        if not bool(final_gate.get("passed", 0.0)):
            logger.warning(
                "Stage 2A reached hard cap without passing Gate A; saving final "
                "checkpoint for downstream experimentation."
            )
        save_phase2_stage_checkpoint(
            self.model,
            ckpt_dir,
            "2a",
            max_epochs,
            trainer_state=trainer.state_dict(),
            metrics=final_metrics,
            gate_metrics=final_gate,
            final=True,
        )
        return history

    def run_phase2b(self, dataloader: DataLoader) -> List[Dict[str, float]]:
        """Run Stage 2B transition dynamics training as a standalone stage."""
        print("=" * 60)
        print("Stage 2B: Transition Dynamics")
        print("=" * 60)

        if getattr(self.model, "transition", None) is None:
            raise RuntimeError(
                "Stage 2B requires model.transition. Construct the model with "
                "phase2_stage='2b', '2d', or 'full'."
            )

        ckpt_dir = Path(self.config.checkpoint_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        final_path = ckpt_dir / phase2_stage_checkpoint_name("2b", final=True)
        if final_path.is_file():
            print(f"  Stage 2B already complete: {final_path.name}. Skipping.")
            return []

        start_epoch = 0
        trainer_state = None
        resume_path = find_latest_phase2_stage_checkpoint(
            ckpt_dir, "2b", include_final=False,
        )
        if resume_path is not None:
            print(f"  Auto-resume Stage 2B: {resume_path.name}")
            ckpt = load_phase2_stage_checkpoint(self.model, resume_path, strict=False)
            start_epoch = int(ckpt.get("epoch", 0) or 0)
            trainer_state = ckpt.get("trainer_state")
            print(
                f"  Resumed Stage 2B from epoch {start_epoch} "
                f"(trainer_state={'yes' if trainer_state else 'no'})"
            )
            del ckpt
        else:
            p2a_final = ckpt_dir / phase2_stage_checkpoint_name("2a", final=True)
            if p2a_final.is_file():
                print(f"  Loading Stage 2A checkpoint for Stage 2B: {p2a_final.name}")
                ckpt = load_phase2_stage_checkpoint(self.model, p2a_final, strict=False)
                print(f"  Stage 2A weights loaded (epoch={ckpt.get('epoch', '?')})")
                del ckpt
            else:
                raise FileNotFoundError(
                    f"Stage 2B requires {p2a_final}. Run Stage 2A first."
                )

        max_epochs = max(1, int(getattr(self.config, "phase2b_max_epochs", 20) or 20))
        trainer = Phase2BTrainer(self.model, self.config)
        if trainer_state is not None:
            trainer.load_state_dict(trainer_state)
            print("  Stage 2B trainer state restored")

        history: List[Dict[str, float]] = []
        if start_epoch >= max_epochs:
            gate = trainer.gate_metrics()
            save_phase2_stage_checkpoint(
                self.model,
                ckpt_dir,
                "2b",
                start_epoch,
                trainer_state=trainer.state_dict(),
                metrics={},
                gate_metrics=gate,
                final=True,
            )
            return []

        for epoch in range(start_epoch + 1, max_epochs + 1):
            t0 = time.time()
            metrics = trainer.train_epoch(dataloader, epoch)
            elapsed = time.time() - t0
            metrics["epoch"] = float(epoch)
            metrics["time_s"] = elapsed
            history.append(metrics)

            gate = trainer.gate_metrics()
            passed = bool(gate.get("passed", 0.0))
            print(
                f"  Stage 2B Epoch {epoch}/{max_epochs} ({elapsed:.1f}s) "
                f"trans={metrics.get('transition', 0):.4f} "
                f"rollout={metrics.get('transition_rollout', 0):.4f} "
                f"gate={'PASS' if passed else 'FAIL'}"
            )

            if epoch % self.config.save_interval == 0:
                save_phase2_stage_checkpoint(
                    self.model,
                    ckpt_dir,
                    "2b",
                    epoch,
                    trainer_state=trainer.state_dict(),
                    metrics=metrics,
                    gate_metrics=gate,
                    final=False,
                )

            if passed:
                save_phase2_stage_checkpoint(
                    self.model,
                    ckpt_dir,
                    "2b",
                    epoch,
                    trainer_state=trainer.state_dict(),
                    metrics=metrics,
                    gate_metrics=gate,
                    final=True,
                )
                print("  Stage 2B Gate B passed; saved final checkpoint.")
                return history

        final_metrics = history[-1] if history else {}
        final_gate = trainer.gate_metrics()
        if not bool(final_gate.get("passed", 0.0)):
            logger.warning(
                "Stage 2B reached hard cap without passing Gate B; saving final checkpoint."
            )
        save_phase2_stage_checkpoint(
            self.model,
            ckpt_dir,
            "2b",
            max_epochs,
            trainer_state=trainer.state_dict(),
            metrics=final_metrics,
            gate_metrics=final_gate,
            final=True,
        )
        return history

    def run_phase2c(self, dataloader: DataLoader) -> List[Dict[str, float]]:
        """Run Stage 2C diffusion sharpening training as a standalone stage."""
        print("=" * 60)
        print("Stage 2C: Diffusion Sharpening")
        print("=" * 60)

        if getattr(self.model, "diffusion", None) is None:
            raise RuntimeError(
                "Stage 2C requires model.diffusion. Construct the model with "
                "phase2_stage='2c', '2d', or 'full'."
            )

        ckpt_dir = Path(self.config.checkpoint_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        final_path = ckpt_dir / phase2_stage_checkpoint_name("2c", final=True)
        if final_path.is_file():
            print(f"  Stage 2C already complete: {final_path.name}. Skipping.")
            return []

        start_epoch = 0
        trainer_state = None
        resume_path = find_latest_phase2_stage_checkpoint(
            ckpt_dir, "2c", include_final=False,
        )
        if resume_path is not None:
            print(f"  Auto-resume Stage 2C: {resume_path.name}")
            ckpt = load_phase2_stage_checkpoint(self.model, resume_path, strict=False)
            start_epoch = int(ckpt.get("epoch", 0) or 0)
            trainer_state = ckpt.get("trainer_state")
            print(
                f"  Resumed Stage 2C from epoch {start_epoch} "
                f"(trainer_state={'yes' if trainer_state else 'no'})"
            )
            del ckpt
        else:
            p2a_final = ckpt_dir / phase2_stage_checkpoint_name("2a", final=True)
            p2b_final = ckpt_dir / phase2_stage_checkpoint_name("2b", final=True)
            loaded_any = False
            if p2a_final.is_file():
                print(f"  Loading Stage 2A checkpoint for Stage 2C: {p2a_final.name}")
                ckpt = load_phase2_stage_checkpoint(self.model, p2a_final, strict=False)
                print(f"  Stage 2A weights loaded (epoch={ckpt.get('epoch', '?')})")
                del ckpt
                loaded_any = True
            if p2b_final.is_file():
                print(f"  Loading Stage 2B checkpoint overlay for Stage 2C: {p2b_final.name}")
                ckpt = load_phase2_stage_checkpoint(self.model, p2b_final, strict=False)
                print(f"  Stage 2B-compatible weights loaded (epoch={ckpt.get('epoch', '?')})")
                del ckpt
                loaded_any = True
            if not loaded_any:
                raise FileNotFoundError(
                    f"Stage 2C requires {p2a_final} or {p2b_final}. Run Stage 2A first."
                )

        max_epochs = max(1, int(getattr(self.config, "phase2c_max_epochs", 15) or 15))
        trainer = Phase2CTrainer(self.model, self.config)
        if trainer_state is not None:
            trainer.load_state_dict(trainer_state)
            print("  Stage 2C trainer state restored")

        history: List[Dict[str, float]] = []
        if start_epoch >= max_epochs:
            gate = trainer.gate_metrics()
            save_phase2_stage_checkpoint(
                self.model,
                ckpt_dir,
                "2c",
                start_epoch,
                trainer_state=trainer.state_dict(),
                metrics={},
                gate_metrics=gate,
                final=True,
            )
            return []

        for epoch in range(start_epoch + 1, max_epochs + 1):
            t0 = time.time()
            metrics = trainer.train_epoch(dataloader, epoch)
            elapsed = time.time() - t0
            metrics["epoch"] = float(epoch)
            metrics["time_s"] = elapsed
            history.append(metrics)

            gate = trainer.gate_metrics()
            passed = bool(gate.get("passed", 0.0))
            print(
                f"  Stage 2C Epoch {epoch}/{max_epochs} ({elapsed:.1f}s) "
                f"diff={metrics.get('diffusion', 0):.4f} "
                f"node={metrics.get('diffusion_node', 0):.4f} "
                f"edge={metrics.get('diffusion_edge', 0):.4f} "
                f"cos={metrics.get('cosine_sim_sampled_vs_real', 0):.3f} "
                f"gate={'PASS' if passed else 'FAIL'}"
            )

            if epoch % self.config.save_interval == 0:
                save_phase2_stage_checkpoint(
                    self.model,
                    ckpt_dir,
                    "2c",
                    epoch,
                    trainer_state=trainer.state_dict(),
                    metrics=metrics,
                    gate_metrics=gate,
                    final=False,
                )

            if passed:
                save_phase2_stage_checkpoint(
                    self.model,
                    ckpt_dir,
                    "2c",
                    epoch,
                    trainer_state=trainer.state_dict(),
                    metrics=metrics,
                    gate_metrics=gate,
                    final=True,
                )
                print("  Stage 2C Gate C passed; saved final checkpoint.")
                return history

        final_metrics = history[-1] if history else {}
        final_gate = trainer.gate_metrics()
        if not bool(final_gate.get("passed", 0.0)):
            logger.warning(
                "Stage 2C reached hard cap without passing Gate C; saving final checkpoint."
            )
        save_phase2_stage_checkpoint(
            self.model,
            ckpt_dir,
            "2c",
            max_epochs,
            trainer_state=trainer.state_dict(),
            metrics=final_metrics,
            gate_metrics=final_gate,
            final=True,
        )
        return history

    def run_phase2d(self, dataloader: DataLoader) -> List[Dict[str, float]]:
        """Run Stage 2D joint refinement and save the final Phase 2 checkpoint."""
        print("=" * 60)
        print("Stage 2D: Joint Refinement + EBM")
        print("=" * 60)

        required = (
            "vae_decoder",
            "h_node_to_z",
            "transition",
            "value_head_z",
            "policy_head_z",
            "diffusion",
            "ebm",
        )
        self.model.require_phase2_modules(*required)

        ckpt_dir = Path(self.config.checkpoint_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        final_path = ckpt_dir / phase2_stage_checkpoint_name("2d", final=True)
        if final_path.is_file():
            print(f"  Stage 2D / Phase 2 already complete: {final_path.name}. Skipping.")
            return []

        start_epoch = 0
        trainer_state = None
        resume_path = find_latest_phase2_stage_checkpoint(
            ckpt_dir, "2d", include_final=False,
        )
        if resume_path is not None:
            print(f"  Auto-resume Stage 2D: {resume_path.name}")
            ckpt = load_phase2_stage_checkpoint(self.model, resume_path, strict=False)
            start_epoch = int(ckpt.get("epoch", 0) or 0)
            trainer_state = ckpt.get("trainer_state")
            print(
                f"  Resumed Stage 2D from epoch {start_epoch} "
                f"(trainer_state={'yes' if trainer_state else 'no'})"
            )
            del ckpt
        else:
            p2a_final = ckpt_dir / phase2_stage_checkpoint_name("2a", final=True)
            p2b_final = ckpt_dir / phase2_stage_checkpoint_name("2b", final=True)
            p2c_final = ckpt_dir / phase2_stage_checkpoint_name("2c", final=True)
            missing = [
                str(path.name)
                for path in (p2a_final, p2b_final, p2c_final)
                if not path.is_file()
            ]
            if missing:
                raise FileNotFoundError(
                    "Stage 2D requires completed Stage 2A/2B/2C checkpoints; "
                    f"missing: {', '.join(missing)}"
                )

            for label, path in (
                ("2A", p2a_final),
                ("2B", p2b_final),
                ("2C", p2c_final),
            ):
                print(f"  Loading Stage {label} checkpoint for Stage 2D: {path.name}")
                ckpt = load_phase2_stage_checkpoint(self.model, path, strict=False)
                print(f"  Stage {label} weights loaded (epoch={ckpt.get('epoch', '?')})")
                del ckpt

            # Intermediate checkpoints from full/2D models may contain an
            # untrained random EBM. Reset it explicitly before 2D starts.
            reset_module_parameters(self.model.ebm)
            print("  EBM reset for fresh Stage 2D training")

        max_epochs = max(1, int(getattr(self.config, "phase2d_epochs", 10) or 10))
        trainer = Phase2DTrainer(self.model, self.config)
        if trainer_state is not None:
            trainer.load_state_dict(trainer_state)
            print("  Stage 2D trainer state restored")

        history: List[Dict[str, float]] = []
        if start_epoch >= max_epochs:
            save_phase2_stage_checkpoint(
                self.model,
                ckpt_dir,
                "2d",
                start_epoch,
                trainer_state=trainer.state_dict(),
                metrics={},
                gate_metrics={},
                final=True,
                extra_state={"phase": 2},
            )
            return []

        for epoch in range(start_epoch + 1, max_epochs + 1):
            t0 = time.time()
            metrics = trainer.train_epoch(dataloader, epoch)
            elapsed = time.time() - t0
            metrics["epoch"] = float(epoch)
            metrics["time_s"] = elapsed
            history.append(metrics)

            print(
                f"  Stage 2D Epoch {epoch}/{max_epochs} ({elapsed:.1f}s) "
                f"loss={metrics.get('loss', 0):.4f} "
                f"vae={metrics.get('vae', 0):.4f} "
                f"trans={metrics.get('transition', 0):.4f} "
                f"diff={metrics.get('diffusion', 0):.4f} "
                f"ebm={metrics.get('ebm', 0):.4f}"
            )

            if epoch % self.config.save_interval == 0:
                save_phase2_stage_checkpoint(
                    self.model,
                    ckpt_dir,
                    "2d",
                    epoch,
                    trainer_state=trainer.state_dict(),
                    metrics=metrics,
                    gate_metrics={},
                    final=False,
                )

        final_metrics = history[-1] if history else {}
        save_phase2_stage_checkpoint(
            self.model,
            ckpt_dir,
            "2d",
            max_epochs,
            trainer_state=trainer.state_dict(),
            metrics=final_metrics,
            gate_metrics={},
            final=True,
            extra_state={"phase": 2},
        )
        print(f"  Saved final Phase 2 checkpoint -> {final_path}")
        return history

    def run_phase2(self, dataloader: DataLoader) -> List[Dict[str, float]]:
        """Run the split Phase 2 pipeline."""
        return self._run_phase2_split(dataloader)

    def _run_phase2_split(self, dataloader: DataLoader) -> List[Dict[str, float]]:
        """Entrypoint for the metric-gated split Phase 2 pipeline.

        Args:
            dataloader: Phase 2 dataloader.

        Returns:
            Training history for implemented split stages.
        """
        print("=" * 60)
        print("Phase 2 Split Pipeline")
        print("=" * 60)
        resume = find_phase2_split_resume_checkpoint(self.config.checkpoint_dir)
        checkpoint_path = resume.get("checkpoint_path")
        checkpoint_name = checkpoint_path.name if isinstance(checkpoint_path, Path) else None
        print(
            "  Resume probe: "
            f"resume_stage={resume.get('resume_stage')} "
            f"completed_stage={resume.get('completed_stage')} "
            f"checkpoint={checkpoint_name}"
        )

        history: List[Dict[str, float]] = []
        ckpt_dir = Path(self.config.checkpoint_dir)
        p2_final = ckpt_dir / phase2_stage_checkpoint_name("2d", final=True)
        if p2_final.is_file():
            print(f"  Phase 2 already complete: {p2_final.name}. Skipping.")
            load_phase2_stage_checkpoint(self.model, p2_final, strict=False)
            self.model.to(self.device)
            return []

        for stage in ("2a", "2b", "2c", "2d"):
            final_path = ckpt_dir / phase2_stage_checkpoint_name(stage, final=True)
            if final_path.is_file():
                print(f"  Stage {stage.upper()} already complete: {final_path.name}. Skipping.")
                load_phase2_stage_checkpoint(self.model, final_path, strict=False)
                continue
            history.extend(self._run_phase2_stage_isolated(stage, dataloader))

        final_path = ckpt_dir / phase2_stage_checkpoint_name("2d", final=True)
        if final_path.is_file():
            load_phase2_stage_checkpoint(self.model, final_path, strict=False)
        self.model.to(self.device)
        return history

    def run_phase3(self, dataloader: DataLoader = None) -> List[Dict[str, float]]:
        """
        Phase 3: True Self-Play RL.

        No DataLoader needed — data is generated by self-play.
        The dataloader param is kept for backward compat but ignored.
        """
        print("=" * 60)
        print("Phase 3 (V2): True Self-Play Reinforcement Learning")
        print("=" * 60)

        # Auto-resume from phase3 checkpoint
        ckpt_dir = Path(self.config.checkpoint_dir)
        start_iter = 0

        # Check for self-play iter checkpoints first, then legacy epoch checkpoints
        phase3_sp_ckpts = sorted(ckpt_dir.glob("v2_phase3_iter*.pt"))
        phase3_ep_ckpts = sorted(ckpt_dir.glob("v2_phase3_ep*.pt"))

        trainer = Phase3SelfPlayTrainer(self.model, self.config)

        if phase3_sp_ckpts:
            resume_path = phase3_sp_ckpts[-1]
            print(f"  Auto-resume Phase 3 (self-play): {resume_path.name}")
            ckpt = torch.load(str(resume_path), weights_only=False, map_location="cpu")
            self.model.load_state_dict(ckpt["model_state_dict"])
            start_iter = ckpt.get("iteration", 0)
            if "replay_buffer" in ckpt:
                trainer.replay_buffer.load_state_dict(ckpt["replay_buffer"])
            if "optimizer_state_dict" in ckpt:
                trainer.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            print(f"  Resumed from iteration {start_iter}, "
                  f"buffer={len(trainer.replay_buffer)} positions")
            del ckpt
        elif phase3_ep_ckpts:
            # Resume from legacy epoch checkpoint (model weights only)
            resume_path = phase3_ep_ckpts[-1]
            print(f"  Loading legacy Phase 3 checkpoint: {resume_path.name}")
            ckpt = torch.load(str(resume_path), weights_only=False, map_location="cpu")
            self.model.load_state_dict(ckpt["model_state_dict"])
            print(f"  Legacy weights loaded (epoch={ckpt.get('epoch', '?')})")
            del ckpt
        else:
            # Check for phase3 final
            p3_final = ckpt_dir / "v2_phase3_final.pt"
            if p3_final.is_file():
                ckpt = torch.load(str(p3_final), weights_only=False, map_location="cpu")
                self.model.load_state_dict(ckpt["model_state_dict"])
                print(f"  Loaded phase3 final checkpoint")
                del ckpt
            else:
                # Load Phase 2 checkpoint as starting point
                p2_final = ckpt_dir / "v2_phase2_final.pt"
                p2_ckpts = sorted(ckpt_dir.glob("v2_phase2_ep*.pt"))
                p2_path = p2_final if p2_final.is_file() else (p2_ckpts[-1] if p2_ckpts else None)
                if p2_path and p2_path.is_file():
                    print(f"  Loading Phase 2 checkpoint: {p2_path.name}")
                    ckpt = torch.load(str(p2_path), weights_only=False, map_location="cpu")
                    incompatible = self.model.load_state_dict(
                        ckpt["model_state_dict"], strict=False,
                    )
                    missing = getattr(incompatible, "missing_keys", [])
                    unexpected = getattr(incompatible, "unexpected_keys", [])
                    if missing:
                        logger.info(
                            "Phase 3 Phase-2 load missing %d keys, usually Phase-3-only modules.",
                            len(missing),
                        )
                    if unexpected:
                        logger.info(
                            "Phase 3 Phase-2 load ignored %d unexpected keys.",
                            len(unexpected),
                        )
                    print(f"  Phase 2 weights loaded (epoch={ckpt.get('epoch', '?')})")
                    del ckpt
                else:
                    print("  WARNING: No Phase 2 checkpoint found — "
                          "training Phase 3 from scratch")

        if start_iter >= self.config.phase3_iterations:
            print(f"  Phase 3 already complete "
                  f"({start_iter}/{self.config.phase3_iterations}). Skipping.")
            return []

        history = []
        for iteration in range(start_iter + 1, self.config.phase3_iterations + 1):
            t0 = time.time()
            metrics = trainer.train_iteration(iteration)
            elapsed = time.time() - t0
            metrics["iteration"] = iteration
            metrics["time_s"] = elapsed
            history.append(metrics)

            print(
                f"  Iter {iteration}/{self.config.phase3_iterations} "
                f"({elapsed:.1f}s) — loss={metrics.get('loss', 0):.4f} "
                f"value={metrics.get('value', 0):.4f} "
                f"policy={metrics.get('policy', 0):.4f} "
                f"buf={metrics.get('buffer_size', 0)} "
                f"game_len={metrics.get('avg_length', 0):.0f}"
            )

            if iteration % self.config.save_interval == 0:
                save_checkpoint_selfplay(
                    self.model, trainer,
                    os.path.join(self.config.checkpoint_dir,
                                 f"v2_phase3_iter{iteration}.pt"),
                    iteration, metrics=metrics,
                )

        save_checkpoint_selfplay(
            self.model, trainer,
            os.path.join(self.config.checkpoint_dir, "v2_phase3_final.pt"),
            self.config.phase3_iterations,
            metrics=history[-1] if history else {},
        )
        return history

    def run_all(
        self,
        phase1_loader: DataLoader,
        phase2_loader: DataLoader,
        phase3_loader: DataLoader = None,
    ) -> Dict[str, List[Dict[str, float]]]:
        return {
            "phase1": self.run_phase1(phase1_loader),
            "phase2": self.run_phase2(phase2_loader),
            "phase3": self.run_phase3(),
        }
