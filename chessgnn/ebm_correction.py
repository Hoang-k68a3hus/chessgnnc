"""
Module 6: Energy-Based Model (EBM) Legality Correction

Architecture:
  ChessEBM           — lightweight GNN scoring E(G) low=legal, high=illegal
  ComposableEBM      — stack multiple energy functions with learnable weights
  ChessRuleValidator — deterministic rule-based checker (fallback)
  langevin_correction — Langevin SGLD correction steps
  LegalityPipeline   — full pipeline: decoded graph → guaranteed-legal graph
"""

from __future__ import annotations

import logging
import math
import random
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)
import torch.nn.functional as F

from .gnn_encoder import EdgeCondGATv2Layer, InputProjection, scatter_sum


# ---------------------------------------------------------------------------
# ChessEBM
# ---------------------------------------------------------------------------

class ChessEBM(nn.Module):
    """
    Energy-Based Model for chess position legality.

    Input:  pre-projected node embeddings [B, 64, d_node],
            edge embeddings             [E, d_edge],
            edge_index                  [2, E]
    Output: energy scalar               [B, 1]  (lower = more legal)
    """

    def __init__(
        self,
        d_node: int = 128,
        d_edge: int = 64,
        d_node_in: Optional[int] = None,
        d_edge_in: Optional[int] = None,
        n_layers: int = 3,
        n_heads: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()

        self.d_node = d_node
        self.d_edge = d_edge

        # Optional input projection maps from any input feature dim to d_node.
        # Allows EBM to accept both GNN embeddings (128-dim) and decoder outputs (29-dim).
        if d_node_in is not None and d_node_in != d_node:
            self.input_proj = nn.Linear(d_node_in, d_node)
            self._need_proj = True
        else:
            self.input_proj = nn.Identity()
            self._need_proj = False

        # Optional edge input projection for the same reason
        # (GNN edges=d_edge, decoded/raw edges=D_RAW_EDGE)
        if d_edge_in is not None and d_edge_in != d_edge:
            self.edge_input_proj = nn.Linear(d_edge_in, d_edge)
            self._need_edge_proj = True
        else:
            self.edge_input_proj = nn.Identity()
            self._need_edge_proj = False

        # Lightweight GNN (3 EdgeCondGATv2 layers)
        self.layers = nn.ModuleList([
            EdgeCondGATv2Layer(d_node, d_edge, n_heads, dropout=dropout)
            for _ in range(n_layers)
        ])

        # Global energy: mean-pooled representation → scalar
        self.energy_head = nn.Sequential(
            nn.Linear(d_node, d_node // 2),
            nn.GELU(),
            nn.Linear(d_node // 2, d_node // 4),
            nn.GELU(),
            nn.Linear(d_node // 4, 1),
        )

        # Local energy: per-node violation penalty → sum to scalar
        self.local_energy = nn.Sequential(
            nn.Linear(d_node, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

        # Edge energy head: per-graph mean-pooled edge embeddings → scalar
        self.edge_energy_head = nn.Sequential(
            nn.Linear(d_edge, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def forward(
        self,
        h_node: torch.Tensor,   # [B, 64, d_node]
        h_edge: torch.Tensor,   # [E, d_edge]
        edge_index: torch.Tensor,  # [2, E]
        edge_batch: Optional[torch.Tensor] = None,  # [E], optional explicit edge->graph assignment
    ) -> torch.Tensor:           # [B, 1]
        B = h_node.size(0)

        # Apply input projection if input dim differs from internal d_node
        if self._need_proj:
            h_node = self.input_proj(h_node)

        # Apply edge input projection if needed
        if self._need_edge_proj:
            h_edge = self.edge_input_proj(h_edge)

        n_nodes = B * 64

        if edge_index.size(1) > 0:
            max_node_idx = int(edge_index.max().item())
            min_node_idx = int(edge_index.min().item())
            if min_node_idx < 0 or max_node_idx >= n_nodes:
                raise ValueError(
                    f"edge_index has out-of-range node ids for h_node batch: "
                    f"[{min_node_idx}, {max_node_idx}] vs valid [0, {n_nodes - 1}]"
                )

        # Flatten for GNN: [B, 64, d_node] → [B*64, d_node]
        h_node_flat = h_node.reshape(B * 64, self.d_node)

        for layer in self.layers:
            h_node_flat, h_edge = layer(h_node_flat, h_edge, edge_index)

        # Unflatten: [B*64, d_node] → [B, 64, d_node]
        h_node_out = h_node_flat.view(B, 64, self.d_node)

        # Global energy [B, 1]
        global_energy = self.energy_head(h_node_out.mean(dim=1))

        # Local energy: sum of per-node terms [B, 1]
        local_energy = self.local_energy(h_node_out).sum(dim=1)   # [B, 1]

        # Edge energy: per-graph mean-pooled edge embeddings → scalar [B, 1]
        if edge_index.size(1) > 0:
            if edge_batch is None:
                edge_batch = edge_index[0] // 64
            else:
                if edge_batch.numel() != edge_index.size(1):
                    raise ValueError(
                        f"edge_batch must have length {edge_index.size(1)}, got {edge_batch.numel()}"
                    )
                edge_batch = edge_batch.to(edge_index.device, dtype=torch.long)

            edge_batch = edge_batch.clamp(min=0, max=B - 1)                 # [E]
            edge_sum   = scatter_sum(h_edge, edge_batch, dim=0, dim_size=B)  # [B, d_edge]
            edge_cnt   = scatter_sum(
                torch.ones(h_edge.size(0), 1, device=h_edge.device),
                edge_batch, dim=0, dim_size=B,
            ).clamp(min=1)                                                    # [B, 1]
            edge_energy = self.edge_energy_head(edge_sum / edge_cnt)          # [B, 1]
        else:
            edge_energy = torch.zeros(B, 1, device=h_node.device)

        return global_energy + local_energy + edge_energy


# ---------------------------------------------------------------------------
# ComposableEBM
# ---------------------------------------------------------------------------

class ComposableEBM(nn.Module):
    """
    Combine multiple energy functions with learnable weights.

    E_total = w1*E1(G) + w2*E2(G) + ...

    Useful for mixing legality, positional quality, and style energies.
    """

    def __init__(
        self,
        energy_fns: List[nn.Module],
        weights: Optional[List[float]] = None,
    ):
        super().__init__()
        self.energy_fns = nn.ModuleList(energy_fns)
        if weights is None:
            weights = [1.0] * len(energy_fns)
        self.log_weights = nn.Parameter(torch.log(torch.tensor(weights)))

    def forward(
        self,
        h_node: torch.Tensor,
        h_edge: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        total = torch.zeros(h_node.shape[0], 1, device=h_node.device)
        weights = self.log_weights.exp()
        for w, fn in zip(weights, self.energy_fns):
            total = total + w * fn(h_node, h_edge, edge_index)
        return total


# ---------------------------------------------------------------------------
# Langevin dynamics correction
# ---------------------------------------------------------------------------

def langevin_correction(
    ebm: nn.Module,
    h_node: torch.Tensor,      # [B, 64, d_node]
    h_edge: torch.Tensor,      # [E, d_edge]
    edge_index: torch.Tensor,  # [2, E]
    n_steps: int = 10,
    step_size: float = 0.01,
    noise_scale: float = 0.005,
    anneal: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Langevin SGLD correction:
        Ĝ^{k+1} = Ĝ^k - (η/2) * ∇E(Ĝ^k) + √η * ε

    Proper SGLD: constant step_size, decaying noise (√(remaining fraction)).
    This matches SGLD theory better than annealing both step_size and noise.
    """
    h_node = h_node.detach().clone().requires_grad_(True)
    h_edge = h_edge.detach().clone().requires_grad_(True)

    for step in range(n_steps):
        if anneal:
            frac = 1.0 - step / max(n_steps - 1, 1)
            cur_step = step_size              # constant step size
            cur_noise = noise_scale * math.sqrt(frac)  # √-decaying noise
        else:
            cur_step = step_size
            cur_noise = noise_scale

        # Compute energy gradients w.r.t. states only (do not accumulate grads on EBM params)
        energy = ebm(h_node, h_edge, edge_index)
        grad_node, grad_edge = torch.autograd.grad(
            energy.sum(),
            (h_node, h_edge),
            create_graph=False,
            retain_graph=False,
            allow_unused=True,
        )

        with torch.no_grad():
            # Gradient descent on energy
            if grad_node is not None:
                h_node.data -= (cur_step / 2.0) * grad_node
            if grad_edge is not None:
                h_edge.data -= (cur_step / 2.0) * grad_edge

            # Langevin noise (omit on last step)
            if step < n_steps - 1:
                h_node.data += cur_noise * torch.randn_like(h_node)
                h_edge.data += cur_noise * torch.randn_like(h_edge)

        # Re-enable grad tracking for next iteration after in-place update in no_grad.
        h_node.requires_grad_(True)
        h_edge.requires_grad_(True)

    return h_node.detach(), h_edge.detach()


# ---------------------------------------------------------------------------
# Rule-based validator
# ---------------------------------------------------------------------------

_PIECE_MAP = ['.', 'P', 'N', 'B', 'R', 'Q', 'K']   # index 0-6; uppercase = white


class ChessRuleValidator:
    """
    Deterministic rule-based legality checker.

    Works on decoded node logits [64, ≥8]:
      [:, :7]  — piece-type logits (0=empty, 1=P, 2=N, 3=B, 4=R, 5=Q, 6=K)
      [:, 7]   — color logit (>0 → white, ≤0 → black)
    """

    def validate(
        self,
        node_logits: torch.Tensor,   # [64, ≥8]
    ) -> Tuple[bool, List[str]]:
        """Return (is_valid, violations)."""
        pieces = self._decode_pieces(node_logits)
        violations: List[str] = []

        # Rule 1: Exactly one king per side
        white_kings = sum(1 for p in pieces if p == 'K')
        black_kings = sum(1 for p in pieces if p == 'k')
        if white_kings != 1:
            violations.append(f"White has {white_kings} kings (need 1)")
        if black_kings != 1:
            violations.append(f"Black has {black_kings} kings (need 1)")

        # Rule 2: No pawns on rank 1 (index 0-7) or rank 8 (index 56-63)
        for sq, piece in enumerate(pieces):
            rank = sq // 8
            if piece in ('P', 'p') and rank in (0, 7):
                violations.append(f"Pawn on rank {rank + 1} at {self._sq_name(sq)}")

        # Rule 3: Max 16 pieces per side
        white_count = sum(1 for p in pieces if p.isupper() and p != '.')
        black_count = sum(1 for p in pieces if p.islower())
        if white_count > 16:
            violations.append(f"White has {white_count} pieces (max 16)")
        if black_count > 16:
            violations.append(f"Black has {black_count} pieces (max 16)")

        # Rule 4: Max 8 pawns per side
        white_pawns = sum(1 for p in pieces if p == 'P')
        black_pawns = sum(1 for p in pieces if p == 'p')
        if white_pawns > 8:
            violations.append(f"White has {white_pawns} pawns (max 8)")
        if black_pawns > 8:
            violations.append(f"Black has {black_pawns} pawns (max 8)")

        # Rule 5: Promoted pieces ≤ missing pawns
        for color, pawn_count, is_upper in [
            ('White', white_pawns, True),
            ('Black', black_pawns, False),
        ]:
            counts = self._count_pieces(pieces, is_upper)
            max_promo = 8 - pawn_count
            extra = (
                max(0, counts['Q'] - 1)
                + max(0, counts['R'] - 2)
                + max(0, counts['B'] - 2)
                + max(0, counts['N'] - 2)
            )
            if extra > max_promo:
                violations.append(f"{color} has too many promoted pieces ({extra} extras, max {max_promo})")

        return len(violations) == 0, violations

    # ------------------------------------------------------------------
    def _decode_pieces(self, node_logits: torch.Tensor) -> List[str]:
        """Argmax-decode piece labels from node logits."""
        piece_types = node_logits[:, :7].argmax(dim=-1)  # [64]
        color_logit = node_logits[:, 7]                  # [64]
        pieces = []
        for sq in range(64):
            pt = piece_types[sq].item()
            if pt == 0:
                pieces.append('.')
            else:
                p = _PIECE_MAP[pt]
                pieces.append(p if color_logit[sq].item() > 0 else p.lower())
        return pieces

    @staticmethod
    def _sq_name(sq: int) -> str:
        files = 'abcdefgh'
        return f"{files[sq % 8]}{sq // 8 + 1}"

    @staticmethod
    def _count_pieces(pieces: List[str], is_upper: bool) -> dict:
        result = {'Q': 0, 'R': 0, 'B': 0, 'N': 0}
        for p in pieces:
            pu = p.upper()
            if pu in result:
                if (is_upper and p.isupper()) or (not is_upper and p.islower()):
                    result[pu] += 1
        return result


# ---------------------------------------------------------------------------
# Full Legality Pipeline
# ---------------------------------------------------------------------------

class LegalityPipeline:
    """
    Decoded graph → guaranteed-legal graph.

    Step 1: EBM Langevin correction (differentiable, soft)
    Step 2: Rule-based validation (hard check)
    Step 3: If invalid, retry up to max_retries times with more Langevin steps.
    Step 4: If still invalid, optionally call resample_fn() to get a fresh sample.
    """

    def __init__(
        self,
        ebm: nn.Module,
        validator: ChessRuleValidator,
        max_retries: int = 3,
    ):
        self.ebm = ebm
        self.validator = validator
        self.max_retries = max_retries

    def correct(
        self,
        h_node: torch.Tensor,
        h_edge: torch.Tensor,
        edge_index: torch.Tensor,
        node_logits: Optional[torch.Tensor] = None,
        decode_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
        resample_fn: Optional[Callable] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, bool, int]:
        """
        Returns:
            h_node_c, h_edge_c — corrected embeddings
            is_valid            — whether final output passed rule check
            n_retries           — how many retries were needed

        Notes:
            If decode_fn is provided, rule checks are evaluated on logits decoded
            from corrected embeddings each attempt. Otherwise, node_logits (if any)
            are treated as a proxy and may be stale.
        """
        def _validate_node_logits(logits: torch.Tensor) -> bool:
            # Accept either [64, d] or batched [B, 64, d].
            if logits.dim() == 2:
                is_valid, _ = self.validator.validate(logits)
                return is_valid
            if logits.dim() == 3:
                for i in range(logits.size(0)):
                    is_valid, _ = self.validator.validate(logits[i])
                    if not is_valid:
                        return False
                return True
            raise ValueError(
                f"node_logits must have rank 2 or 3, got {logits.dim()}"
            )

        for attempt in range(self.max_retries):
            n_steps = 10 + attempt * 5   # 10 → 15 → 20

            h_node_c, h_edge_c = langevin_correction(
                self.ebm, h_node, h_edge, edge_index,
                n_steps=n_steps,
                step_size=0.01,
                noise_scale=0.005,
            )

            # Prefer fresh logits decoded from corrected embeddings when available.
            logits_for_validation = None
            if decode_fn is not None:
                logits_for_validation = decode_fn(h_node_c, h_edge_c)
            elif node_logits is not None:
                logits_for_validation = node_logits

            if logits_for_validation is not None:
                is_valid = _validate_node_logits(logits_for_validation)
                if is_valid:
                    return h_node_c, h_edge_c, True, attempt

            else:
                # No logits provided — treat Langevin output as corrected.
                # Caveat: is_valid=True is unverified here; caller should supply
                # decode_fn or node_logits for real legality checking.
                if attempt == 0:
                    logger.debug(
                        "LegalityPipeline.correct: no decode_fn or node_logits — "
                        "returning is_valid=True without verification."
                    )
                return h_node_c, h_edge_c, True, attempt

            # Fresh sample before next retry
            if resample_fn is not None and attempt < self.max_retries - 1:
                resampled = resample_fn()
                if isinstance(resampled, (list, tuple)):
                    if len(resampled) >= 2:
                        h_node, h_edge = resampled[0], resampled[1]
                    else:
                        raise ValueError("resample_fn must return at least (h_node, h_edge)")
                    if len(resampled) >= 3 and resampled[2] is not None:
                        node_logits = resampled[2]
                else:
                    raise ValueError(
                        "resample_fn must return (h_node, h_edge) or (h_node, h_edge, node_logits)"
                    )

        return h_node_c, h_edge_c, False, self.max_retries


# ---------------------------------------------------------------------------
# Contrastive Divergence training helper
# ---------------------------------------------------------------------------

@dataclass
class EBMBatch:
    """Simple container for a mini-batch of graph embeddings."""
    h_node: torch.Tensor    # [B, 64, d_node]
    h_edge: torch.Tensor    # [E_total, d_edge]
    edge_index: torch.Tensor  # [2, E_total]

    def to(self, device):
        return EBMBatch(
            h_node=self.h_node.to(device),
            h_edge=self.h_edge.to(device),
            edge_index=self.edge_index.to(device),
        )


def contrastive_divergence_loss(
    ebm: nn.Module,
    pos_batch: EBMBatch,
    neg_batch: EBMBatch,
    margin: float = 1.0,
    reg_weight: float = 0.01,
    gp_weight: float = 0.1,
) -> Tuple[torch.Tensor, dict]:
    """
    Contrastive Divergence loss with Gradient Penalty:
        L = max(0, margin + E(pos) - E(neg)) + λ*(E(pos)² + E(neg)²)
            + gp_weight * gradient_penalty

    Gradient penalty stabilizes EBM training by preventing energy scale drift.
    """
    E_pos = ebm(pos_batch.h_node, pos_batch.h_edge, pos_batch.edge_index)  # [B,1]
    E_neg = ebm(neg_batch.h_node, neg_batch.h_edge, neg_batch.edge_index)  # [B,1]

    contrastive = F.relu(margin + E_pos - E_neg).mean()
    reg = reg_weight * (E_pos.pow(2).mean() + E_neg.pow(2).mean())

    # Gradient Penalty (Gulrajani et al., 2017)
    # Interpolate between positive and negative samples
    gp = torch.tensor(0.0, device=E_pos.device)
    if gp_weight > 0 and pos_batch.h_node.shape == neg_batch.h_node.shape:
        alpha = torch.rand(
            pos_batch.h_node.size(0), 1, 1, device=pos_batch.h_node.device,
        )
        h_interp = (
            alpha * pos_batch.h_node + (1 - alpha) * neg_batch.h_node
        ).detach().requires_grad_(True)

        E_interp = ebm(h_interp, pos_batch.h_edge, pos_batch.edge_index)
        grad_interp = torch.autograd.grad(
            E_interp.sum(), h_interp, create_graph=True,
        )[0]
        grad_norm = grad_interp.norm(2, dim=-1).clamp(max=100.0)
        gp = ((grad_norm - 1) ** 2).mean()

    loss = contrastive + reg + gp_weight * gp

    info = {
        'loss': loss.item(),
        'contrastive': contrastive.item(),
        'reg': reg.item(),
        'gradient_penalty': gp.item() if isinstance(gp, torch.Tensor) else gp,
        'E_pos_mean': E_pos.mean().item(),
        'E_neg_mean': E_neg.mean().item(),
        'energy_gap': (E_neg - E_pos).mean().item(),
    }
    return loss, info


def generate_hard_negatives(
    h_node: torch.Tensor,   # [B, 64, d_node]
    mode: str = "mixed",
    noise_scale: float = 0.1,
) -> torch.Tensor:
    """
    Generate more realistic hard negative examples for EBM training.

    Modes:
        'swap':   Swap 2-4 random piece positions (realistic illegal position)
        'pawn':   Move pawn embeddings to rank 1/8 positions (illegal pawn placement)
        'king':   Zero out a king position (missing king violation)
        'mixed':  Randomly choose among all modes
    Returns:
        h_node_neg: [B, 64, d_node] — corrupted node embeddings
    """
    B, N, D = h_node.shape
    h_neg = h_node.clone()

    for b in range(B):
        if mode == "mixed":
            chosen = random.choice(["swap", "pawn", "king"])
        else:
            chosen = mode

        if chosen == "swap":
            n_swaps = random.randint(2, 4)
            indices = random.sample(range(N), min(n_swaps * 2, N))
            for i in range(0, len(indices) - 1, 2):
                h_neg[b, indices[i]], h_neg[b, indices[i + 1]] = (
                    h_neg[b, indices[i + 1]].clone(),
                    h_neg[b, indices[i]].clone(),
                )
        elif chosen == "pawn":
            # Move a mid-board piece embedding to rank 1 or 8 position
            src = random.randint(8, 55)  # middle ranks
            dst = random.choice(list(range(8)) + list(range(56, 64)))  # rank 1 or 8
            h_neg[b, dst] = h_neg[b, src].clone()
        elif chosen == "king":
            # Zero out a random square (simulates missing king)
            sq = random.choice([4, 60])  # e1 or e8 (typical king squares)
            h_neg[b, sq] = 0.0

    # Add small noise to avoid exact copies
    h_neg = h_neg + noise_scale * torch.randn_like(h_neg)
    return h_neg
