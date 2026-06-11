"""
Module 7: Adversarial Latent Dynamics — Self-Play in Latent Space

Components:
  LatentPolicy             — residual MLP policy: z_t → z_{t+1} (one player)
  LatentValueNetwork       — V(z) ∈ [-1, 1] game evaluation
  AdversarialDynamics      — combines π_W, π_B, V into a single module
  nash_equilibrium_loss    — negamax consistency auxiliary loss
  contrastive_latent_loss  — temporal contrastive structure on z sequences
  diversity_bonus          — RBF-kernel DPP diversity regularization
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Policy Network
# ---------------------------------------------------------------------------

class LatentPolicy(nn.Module):
    """
    Policy operating in latent space:  z_t → z_{t+1}  (one player's move).

    Residual design — predicts delta, since most of z is unchanged per move.
    Stochastic for exploration; deterministic for evaluation.
    """

    def __init__(self, d_z: int = 256, d_hidden: int = 512):
        super().__init__()
        self.d_z = d_z

        self.net = nn.Sequential(
            nn.Linear(d_z, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.GELU(),
        )

        # Deterministic component (expected delta)
        self.delta_mu = nn.Linear(d_hidden, d_z)
        # Stochastic component (exploration)
        self.delta_logvar = nn.Linear(d_hidden, d_z)
        # Learnable action magnitude scaling
        self.action_scale = nn.Parameter(torch.tensor(0.1))

    def forward(
        self, z_t: torch.Tensor, deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            z_t: [B, d_z]
        Returns:
            z_next:       [B, d_z]
            delta_mu:     [B, d_z]  (mean delta for log-prob)
            delta_logvar: [B, d_z]
        """
        h = self.net(z_t)

        delta_mu = self.delta_mu(h) * self.action_scale
        delta_logvar = self.delta_logvar(h).clamp(-20, 10)

        if deterministic:
            return z_t + delta_mu, delta_mu, delta_logvar

        # Reparameterize
        std = torch.exp(0.5 * delta_logvar)
        z_next = z_t + delta_mu + std * torch.randn_like(std)

        return z_next, delta_mu, delta_logvar


# ---------------------------------------------------------------------------
# Value Network
# ---------------------------------------------------------------------------

class LatentValueNetwork(nn.Module):
    """
    Game evaluation from latent state.
    V(z) ∈ [-1, 1]:  +1 = White wins,  -1 = Black wins.
    """

    def __init__(self, d_z: int = 256, d_hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_z, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_hidden // 2),
            nn.GELU(),
            nn.Linear(d_hidden // 2, 1),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z: [B, d_z]  →  value: [B, 1]"""
        return self.net(z)


# ---------------------------------------------------------------------------
# Adversarial Dynamics (wraps both policies + value network)
# ---------------------------------------------------------------------------

class AdversarialDynamics(nn.Module):
    """
    Full adversarial latent dynamics module.

    Contains π_W (White policy), π_B (Black policy), and V_ψ (value network).
    Provides:
        - step():           single half-move by the appropriate player
        - play_episode():   full latent game from z_start
        - training_losses():compute policy-gradient + value losses for a trajectory
    """

    def __init__(self, d_z: int = 256, d_hidden: int = 512, gamma: float = 0.99):
        super().__init__()
        self.d_z = d_z
        self.gamma = gamma

        self.pi_w = LatentPolicy(d_z, d_hidden)
        self.pi_b = LatentPolicy(d_z, d_hidden)
        self.value_net = LatentValueNetwork(d_z, d_hidden)

    # ------------------------------------------------------------------
    # Inference helpers
    # ------------------------------------------------------------------

    def step(
        self,
        z_t: torch.Tensor,
        is_white: bool,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single half-move. Returns (z_next, delta_mu, delta_logvar)."""
        policy = self.pi_w if is_white else self.pi_b
        return policy(z_t, deterministic=deterministic)

    @torch.no_grad()
    def play_episode(
        self,
        z_start: torch.Tensor,   # [1, d_z] or [B, d_z]
        max_moves: int = 80,
        deterministic: bool = False,
    ) -> List[Dict[str, torch.Tensor]]:
        """
        Play a full game in latent space (no grad for speed).

        Returns list of dicts with keys:
            z, z_next, delta_mu, delta_logvar, value, is_white
        """
        trajectory: list = []
        z = z_start

        for move_num in range(max_moves):
            is_white = (move_num % 2 == 0)
            policy = self.pi_w if is_white else self.pi_b
            v = self.value_net(z)

            z_next, delta_mu, delta_logvar = policy(z, deterministic=deterministic)

            trajectory.append({
                'z': z,
                'z_next': z_next,
                'delta_mu': delta_mu,
                'delta_logvar': delta_logvar,
                'value': v,
                'is_white': is_white,
            })

            z = z_next

            # Early stop if decisive
            if v.abs().mean().item() > 0.95:
                break

        return trajectory

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def compute_returns(
        self, trajectory: List[Dict], device: torch.device,
    ) -> torch.Tensor:
        """Discounted returns (White perspective). Shape: [T]."""
        T = len(trajectory)
        returns = torch.zeros(T, device=device)
        returns[-1] = trajectory[-1]['value'].mean()

        for t in range(T - 2, -1, -1):
            returns[t] = trajectory[t]['value'].mean() + self.gamma * returns[t + 1]
        return returns

    def training_losses(
        self,
        z_start: torch.Tensor,   # [B, d_z]
        max_moves: int = 40,
    ) -> Dict[str, torch.Tensor]:
        """
        Run self-play **with gradients** for all B samples in parallel, compute:
            - REINFORCE policy losses for π_W and π_B
            - MSE value loss for V_ψ

        All B samples advance together each step; samples are masked out when
        decisive (|v| > 0.95).  Returns dict of scalar losses.
        """
        B = z_start.size(0)
        device = z_start.device
        zero = torch.tensor(0.0, device=device)

        z = z_start                                       # [B, d_z]
        done = torch.zeros(B, dtype=torch.bool, device=device)

        # Trajectory accumulators
        values_list:      list = []
        delta_mus_list:   list = []
        delta_logvars_list: list = []
        z_list:           list = [z_start]   # z_list[t] = state before step t
        is_white_list:    list = []
        mask_list:        list = []          # active samples at each step

        for move_num in range(max_moves):
            is_white = (move_num % 2 == 0)
            z_next, delta_mu, delta_logvar = self.step(z, is_white)
            v = self.value_net(z)                         # [B, 1]

            active = (~done).float()                      # [B]
            values_list.append(v.squeeze(-1))             # [B]
            delta_mus_list.append(delta_mu)               # [B, d_z]
            delta_logvars_list.append(delta_logvar)
            is_white_list.append(is_white)
            mask_list.append(active)

            done = done | (v.squeeze(-1).abs() > 0.95)
            z = z_next
            z_list.append(z_next)

            if done.all():
                break

        T = len(values_list)
        if T == 0:
            return {'policy_loss_w': zero, 'policy_loss_b': zero,
                    'value_loss': zero, 'n_steps': 0}

        # Stack trajectory tensors: [T, B, ...]
        values_t      = torch.stack(values_list)           # [T, B]
        delta_mus_t   = torch.stack(delta_mus_list)        # [T, B, d_z]
        delta_logvars_t = torch.stack(delta_logvars_list)  # [T, B, d_z]
        z_starts_t    = torch.stack(z_list[:-1])           # [T, B, d_z]
        z_nexts_t     = torch.stack(z_list[1:T + 1])       # [T, B, d_z]
        mask_t        = torch.stack(mask_list)             # [T, B]
        white_t       = torch.tensor(
            is_white_list, dtype=torch.bool, device=device,
        )                                                   # [T]

        # Discounted returns [T, B]
        returns = torch.zeros(T, B, device=device)
        with torch.no_grad():
            returns[-1] = values_t[-1]
            for t in range(T - 2, -1, -1):
                returns[t] = values_t[t] + self.gamma * returns[t + 1]

        # REINFORCE log-prob of each action [T, B]
        actions   = z_nexts_t - z_starts_t
        # Clamp logvar for numerical stability in exp() and log-prob
        delta_logvars_clamped = delta_logvars_t.clamp(-20, 10)
        log_probs = -0.5 * (
            delta_logvars_clamped
            + (actions - delta_mus_t).pow(2) / (delta_logvars_clamped.exp() + 1e-6)
        ).sum(dim=-1)                                      # [T, B]
        log_probs = log_probs.clamp(-1000, 1000)           # prevent extreme magnitude

        advantages = returns - values_t.detach()           # [T, B]

        # Separate white/black active masks [T, B]
        white_step = white_t.unsqueeze(1).float()          # [T, 1]
        w_mask = white_step * mask_t                       # [T, B]
        b_mask = (1.0 - white_step) * mask_t              # [T, B]

        n_w   = w_mask.sum().clamp(min=1)
        n_b   = b_mask.sum().clamp(min=1)
        n_all = mask_t.sum().clamp(min=1)

        policy_loss_w = -(log_probs * advantages * w_mask).sum() / n_w
        policy_loss_b = -(log_probs * (-advantages) * b_mask).sum() / n_b
        value_loss    = (
            F.mse_loss(values_t, returns.detach(), reduction='none') * mask_t
        ).sum() / n_all

        return {
            'policy_loss_w': policy_loss_w,
            'policy_loss_b': policy_loss_b,
            'value_loss':    value_loss,
            'n_steps':       int(n_all.item()),
        }


# ---------------------------------------------------------------------------
# Auxiliary losses
# ---------------------------------------------------------------------------

def nash_equilibrium_loss(
    value_net: nn.Module,
    z_after_white: torch.Tensor,  # [B, d_z]
    z_after_black: torch.Tensor,  # [B, d_z]
) -> torch.Tensor:
    """
    Negamax consistency: V(z_after_white) ≈ -V(z_after_black).
    In perfect play the evaluation flips sign each half-move.
    """
    v_w = value_net(z_after_white)   # [B, 1]
    v_b = value_net(z_after_black)   # [B, 1]
    return (v_w + v_b).pow(2).mean()


def contrastive_latent_loss(
    z_sequence: torch.Tensor,   # [B, T, d_z]
    tau: float = 0.1,
) -> torch.Tensor:
    """
    Temporal contrastive loss on a sequence of latent states (vectorized).

    Positive pair: (z_t, z_{t+1}) — consecutive positions in the same game.
    Negative:      (z_t, z_rand)  — random timestep per step.
    """
    B, T, D = z_sequence.shape
    if T < 2:
        return torch.tensor(0.0, device=z_sequence.device)

    # Sample random negative indices that avoid anchor (t) and positive (t+1)
    # Use offset trick: pick from [2, T) relative to anchor, then wrap
    anchor_idx = torch.arange(T - 1, device=z_sequence.device)           # [T-1]
    offsets = torch.randint(2, max(T, 3), (T - 1,), device=z_sequence.device)
    neg_indices = (anchor_idx + offsets) % T                              # [T-1]

    anchors   = z_sequence[:, :-1]            # [B, T-1, D]
    positives = z_sequence[:, 1:]             # [B, T-1, D]
    negatives = z_sequence[:, neg_indices]    # [B, T-1, D]

    pos_sim = F.cosine_similarity(anchors, positives, dim=-1) / tau   # [B, T-1]
    neg_sim = F.cosine_similarity(anchors, negatives, dim=-1) / tau   # [B, T-1]

    # InfoNCE: target is always class 0 (positive)
    logits  = torch.stack([pos_sim, neg_sim], dim=-1).reshape(-1, 2)  # [B*(T-1), 2]
    targets = torch.zeros(B * (T - 1), dtype=torch.long, device=z_sequence.device)

    return F.cross_entropy(logits, targets)


def diversity_bonus(
    z_batch: torch.Tensor,   # [B, d_z]
    tau: float = 1.0,
) -> torch.Tensor:
    """
    Encourages diverse latent states in a batch via RBF kernel log-det (DPP-like).
    Minimise this value to maximise diversity.
    """
    # Guard: NaN/Inf z makes kernel and logdet NaN
    if not torch.isfinite(z_batch).all():
        return torch.tensor(0.0, device=z_batch.device)
    pairwise_dist = torch.cdist(z_batch, z_batch, p=2)   # [B, B]
    kernel = torch.exp(-pairwise_dist.pow(2) / (2 * tau ** 2))
    # Regularise for numerical stability
    reg = 1e-3 * torch.eye(kernel.size(0), device=kernel.device)
    logdet = torch.logdet(kernel + reg)
    # logdet can still be NaN for near-singular matrices
    if not torch.isfinite(logdet):
        return torch.tensor(0.0, device=z_batch.device)
    return -logdet
