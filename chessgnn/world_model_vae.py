"""
Module 4: World Model — Graph VAE

Allows the AI to "dream" future positions in latent space without playing them out.
Instead of MCTS tree search (expand→simulate→backprop × 800), we:
    G_t → encode → z_t → transition → z_{t+1} → ... → z_{t+k}

Components:
    - VAEPosteriorNetwork:          game_emb → (μ, logvar)  (MLP bottleneck)
    - GraphVAEDecoder:              z → (X̂_v, Â, edge_types, edge_features)
    - TransformerTransitionModel:   z_seq → z_next_seq  (parallel, causal)
    - ValueHead:                    z → scalar ∈ [-1, 1]
    - PolicyHead:                   z + h_node → move logits (masked)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple

from .graph_representation import ChessGraph, NUM_EDGE_TYPES
from .gnn_encoder import D_RAW_NODE, D_RAW_EDGE


# ---------------------------------------------------------------------------
#  VAE Posterior Network — Replaces bare Linear(μ) + Linear(logvar)
# ---------------------------------------------------------------------------

class VAEPosteriorNetwork(nn.Module):
    """Separate posterior network: game_emb → (μ, logvar).

    Replaces the 2 bare Linear layers with a proper MLP bottleneck
    that has its own gradient path, preventing VAE gradients from
    corrupting the shared encoder.
    """

    def __init__(self, d_z: int = 256, d_hidden: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_z, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.GELU(),
        )
        self.mu_head = nn.Linear(d_hidden, d_z)
        self.logvar_head = nn.Linear(d_hidden, d_z)

    def forward(
        self, game_emb: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            game_emb: [B, T, d_z] or [B, d_z]
        Returns:
            mu:     same shape as input
            logvar: same shape as input, clamped [-20, 20]
        """
        h = self.net(game_emb)
        mu = self.mu_head(h)
        logvar = self.logvar_head(h).clamp(-20, 20)
        return mu, logvar


# ---------------------------------------------------------------------------
#  Decoder: Latent → Graph
# ---------------------------------------------------------------------------

class GraphVAEDecoder(nn.Module):
    """
    Decode latent vector z back to chess graph components.

    Strategy:
      1. z → per-node features via broadcast + MLP
      2. Node pairs → edge existence (adjacency)
      3. Connected node pairs → edge type + edge features
    """

    def __init__(
        self,
        d_z: int = 256,
        d_node: int = 128,
        d_raw_node: int = D_RAW_NODE,
        d_raw_edge: int = D_RAW_EDGE,
        n_edge_types: int = NUM_EDGE_TYPES,
        n_refine_layers: int = 3,
    ):
        super().__init__()
        self.d_node = d_node
        self.n_edge_types = n_edge_types

        # z → initial node states
        self.z_to_nodes = nn.Sequential(
            nn.Linear(d_z, 64 * d_node),
            nn.GELU(),
        )

        # Refine node features with self-attention (no edges yet)
        self.node_refine = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=d_node,
                nhead=8,
                dim_feedforward=d_node * 4,
                dropout=0.1,
                batch_first=True,
            ),
            num_layers=n_refine_layers,
        )

        # Node embedding → raw node features
        self.node_head = nn.Sequential(
            nn.Linear(d_node, d_node),
            nn.GELU(),
            nn.Linear(d_node, d_raw_node),
        )

        # Edge existence prediction: bilinear scoring (avoids [B,64,64,2d] expansion)
        self.edge_src_proj = nn.Linear(d_node, d_node)
        self.edge_dst_proj = nn.Linear(d_node, d_node)

        # Edge type classification
        self.edge_type_head = nn.Sequential(
            nn.Linear(d_node * 2, d_node),
            nn.GELU(),
            nn.Linear(d_node, n_edge_types),
        )

        # Edge feature regression
        self.edge_feat_head = nn.Sequential(
            nn.Linear(d_node * 2 + n_edge_types, d_node),
            nn.GELU(),
            nn.Linear(d_node, d_raw_edge),
        )

        # Fixed square positional embeddings
        self.register_buffer("square_pe", self._build_square_pe(d_node))

    @staticmethod
    def _build_square_pe(d_node: int) -> torch.Tensor:
        pe = torch.zeros(64, d_node)
        for sq in range(64):
            rank, file = sq // 8, sq % 8
            for i in range(0, d_node, 4):
                freq = 1.0 / (10000.0 ** (i / d_node))
                pe[sq, i] = math.sin(rank * freq)
                pe[sq, i + 1] = math.cos(rank * freq)
                pe[sq, i + 2] = math.sin(file * freq)
                pe[sq, i + 3] = math.cos(file * freq)
        return pe

    def forward(self, z: torch.Tensor, top_k_edges: int = 400) -> Dict[str, torch.Tensor]:
        """
        Args:
            z:           [B, d_z]
            top_k_edges: number of candidate edges to decode per graph
        Returns dict:
            node_logits:      [B, 64, d_raw_node]
            edge_scores:      [B, 64, 64]
            edge_index_src:   [B, top_k]
            edge_index_dst:   [B, top_k]
            edge_type_logits: [B, top_k, n_edge_types]
            edge_features:    [B, top_k, d_raw_edge]
        """
        B = z.size(0)

        # 1. Decode node features
        h = self.z_to_nodes(z).view(B, 64, self.d_node)       # [B, 64, d_node]
        h = h + self.square_pe.unsqueeze(0)                     # add positional info
        h = self.node_refine(h)                                 # [B, 64, d_node]
        node_logits = self.node_head(h)                         # [B, 64, d_raw_node]

        # 2. Edge existence — bilinear: h_src @ h_dst.T  (no [B,64,64,2d] expansion)
        h_src_all = self.edge_src_proj(h)                          # [B, 64, d_node]
        h_dst_all = self.edge_dst_proj(h)                          # [B, 64, d_node]
        edge_scores = torch.bmm(h_src_all, h_dst_all.transpose(1, 2))  # [B, 64, 64]

        # Top-k edges per graph
        flat_scores = edge_scores.view(B, -1)                      # [B, 4096]
        _, top_indices = flat_scores.topk(top_k_edges, dim=1)

        src = top_indices // 64
        dst = top_indices % 64

        # 3. Gather src/dst node features directly — no full [B,4096,2d] pair tensor
        h_src_sel = h.gather(1, src.unsqueeze(-1).expand(-1, -1, self.d_node))  # [B,top_k,d]
        h_dst_sel = h.gather(1, dst.unsqueeze(-1).expand(-1, -1, self.d_node))  # [B,top_k,d]
        selected_pair = torch.cat([h_src_sel, h_dst_sel], dim=-1)               # [B,top_k,2d]

        # Edge type classification
        edge_type_logits = self.edge_type_head(selected_pair)        # [B, top_k, n_types]
        edge_type_soft = F.softmax(edge_type_logits, dim=-1)

        # Edge feature regression (conditioned on predicted type)
        edge_feat_in = torch.cat([selected_pair, edge_type_soft], dim=-1)
        edge_features = self.edge_feat_head(edge_feat_in)            # [B, top_k, d_raw_edge]

        return {
            "node_logits": node_logits,
            "edge_scores": edge_scores,
            "edge_index_src": src,
            "edge_index_dst": dst,
            "edge_type_logits": edge_type_logits,
            "edge_features": edge_features,
        }


# ---------------------------------------------------------------------------
#  Transformer Transition Model — Parallel z_1..z_T → z_2..z_{T+1}
# ---------------------------------------------------------------------------

class TransformerTransitionModel(nn.Module):
    """
    Causal Transformer that predicts ALL next latent states in parallel.

    Replaces LatentTransitionModel (MLP applied T times sequentially):
      OLD: for t in range(T): z_{t+1} = MLP(z_t)  → T forward passes
      NEW: z_seq [B, T, d_z] → causal Transformer → predicted [B, T, d_z]
           where output[t] predicts z_{t+1} using context z_1..z_t

    During training (teacher-forcing):
      - Input:  z_1, z_2, ..., z_T  (ground truth from encoder)
      - Output: ẑ_2, ẑ_3, ..., ẑ_{T+1}  (predicted next states)
      - Loss:   MSE(output[:-1], target[1:]) — single forward pass for all T

    During inference (KV-cache dreaming):
      - Step-by-step with cached attention keys/values
      - O(T) total compute instead of O(T²)
    """

    def __init__(
        self,
        d_z: int = 256,
        n_layers: int = 4,
        n_heads: int = 8,
        d_ff: int = 1024,
        dropout: float = 0.1,
        max_seq_len: int = 512,
        n_actions: int = 64 * 64,
    ):
        super().__init__()
        self.d_z = d_z
        self.n_actions = n_actions
        self.null_action_id = n_actions

        # Import here to avoid circular dependency
        from .game_transformer import GameTransformer

        self.transformer = GameTransformer(
            d_model=d_z,
            n_layers=n_layers,
            n_heads=n_heads,
            d_ff=d_ff,
            dropout=dropout,
            max_seq_len=max_seq_len,
        )

        # Project transformer output to mu/logvar (stochastic transition)
        self.mu_head = nn.Linear(d_z, d_z)
        self.logvar_head = nn.Linear(d_z, d_z)
        # Action-conditioned dynamics.  The extra slot is the explicit
        # "unknown / no action supplied" token used by legacy callers and by
        # compatibility-only unconditioned dreaming paths.
        self.action_embedding = nn.Embedding(n_actions + 1, d_z)
        nn.init.normal_(self.action_embedding.weight, mean=0.0, std=0.02)
        self.logvar_min = -4.0
        self.logvar_max = 4.0

    def _prepare_actions(
        self,
        z_sequence: torch.Tensor,
        action_sequence: Optional[torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return a dense [B, T] action tensor with explicit null-action ids."""
        B, T, _ = z_sequence.shape
        device = z_sequence.device

        if action_sequence is None:
            actions = torch.full(
                (B, T),
                self.null_action_id,
                dtype=torch.long,
                device=device,
            )
        else:
            if action_sequence.shape != (B, T):
                raise ValueError(
                    "action_sequence must have shape "
                    f"{(B, T)}, got {tuple(action_sequence.shape)}"
                )
            actions = action_sequence.to(device=device, dtype=torch.long)
            invalid = (actions < 0) | (actions >= self.n_actions)
            if invalid.any():
                actions = actions.clone()
                actions[invalid] = self.null_action_id

        if attention_mask is not None:
            actions = actions.masked_fill(~attention_mask.bool(), self.null_action_id)

        return actions

    def _transition_tokens(
        self,
        z_sequence: torch.Tensor,
        action_sequence: Optional[torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Fuse latent states with action embeddings before temporal modeling."""
        actions = self._prepare_actions(z_sequence, action_sequence, attention_mask)
        return z_sequence + self.action_embedding(actions)

    def forward(
        self,
        z_sequence: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        action_sequence: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Parallel transition: predict all next states at once.

        Args:
            z_sequence:     [B, T, d_z] — sequence of latent states
            attention_mask: [B, T] bool — True for valid positions
            action_sequence:[B, T] long — action at each source position
        Returns:
            z_next:  [B, T, d_z] — sampled z_{t+1} for each position
            mu:      [B, T, d_z] — mean of predicted transitions
            logvar:  [B, T, d_z] — log-variance
        """
        # Causal transformer: each position sees itself and all past
        tokens = self._transition_tokens(z_sequence, action_sequence, attention_mask)
        h = self.transformer(tokens, attention_mask=attention_mask, is_causal=True)

        # Residual transition: z_{t+1} ≈ z_t + delta
        mu = z_sequence + self.mu_head(h)
        # Wider range allows near-deterministic (std≈0.007) to exploratory (std≈7.4)
        logvar = self.logvar_head(h).clamp(self.logvar_min, self.logvar_max)

        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z_next = mu + std * eps

        return z_next, mu, logvar

    def forward_single(
        self,
        z_t: torch.Tensor,
        action_t: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Single-step transition (backward compatible with LatentTransitionModel).
        z_t: [B, d_z] → z_{t+1}: [B, d_z]
        """
        z_seq = z_t.unsqueeze(1)           # [B, 1, d_z]
        a_seq = None if action_t is None else action_t.reshape(-1, 1)
        z_next, mu, logvar = self.forward(z_seq, action_sequence=a_seq)
        return z_next.squeeze(1), mu.squeeze(1), logvar.squeeze(1)

    def rollout_with_actions(
        self,
        z_start: torch.Tensor,
        action_sequence: torch.Tensor,
        deterministic: bool = True,
    ) -> torch.Tensor:
        """Differentiable open-loop rollout conditioned on a future action plan.

        Args:
            z_start: [B, d_z] initial latent state.
            action_sequence: [B, H] action ids for the H predicted transitions.
            deterministic: if True, feed back the predicted mean; otherwise sample.

        Returns:
            Tensor [B, H+1, d_z] containing the start state followed by rollout states.
        """
        if action_sequence.dim() != 2:
            raise ValueError("action_sequence must be [B, H]")
        if action_sequence.size(0) != z_start.size(0):
            raise ValueError("action_sequence batch size must match z_start")

        latents = [z_start]
        H = action_sequence.size(1)
        for step in range(H):
            z_prefix = torch.stack(latents, dim=1)  # [B, step+1, d_z]
            a_prefix = action_sequence[:, : step + 1]
            z_next, mu, _ = self.forward(
                z_prefix,
                action_sequence=a_prefix,
            )
            next_state = mu[:, -1] if deterministic else z_next[:, -1]
            latents.append(next_state)

        return torch.stack(latents, dim=1)

    @torch.no_grad()
    def dream(
        self,
        z_start: torch.Tensor,
        n_steps: int = 10,
        action_sequence: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Autoregressive dreaming with KV-cache for efficiency.
        Returns: trajectory [n_steps+1, B, d_z]
        """
        if n_steps < 0:
            raise ValueError("n_steps must be >= 0")
        if n_steps == 0:
            return z_start.unsqueeze(0)
        if action_sequence is not None:
            if action_sequence.shape != (z_start.size(0), n_steps):
                raise ValueError(
                    "action_sequence must have shape "
                    f"{(z_start.size(0), n_steps)}, got {tuple(action_sequence.shape)}"
                )

        trajectory = [z_start]
        z_seq = z_start.unsqueeze(1)  # [B, 1, d_z]
        action_seq_0 = None if action_sequence is None else action_sequence[:, :1]
        token_seq = self._transition_tokens(z_seq, action_seq_0)

        # Warm-up: first step through full forward
        h = self.transformer.forward_with_cache(token_seq)
        h_out, caches = h
        mu = z_start + self.mu_head(h_out.squeeze(1))
        logvar = self.logvar_head(h_out.squeeze(1)).clamp(self.logvar_min, self.logvar_max)
        std = torch.exp(0.5 * logvar)
        z_next = mu + std * torch.randn_like(std)
        trajectory.append(z_next)

        # Subsequent steps with KV-cache
        for step in range(1, n_steps):
            z_input = z_next.unsqueeze(1)   # [B, 1, d_z]
            action_input = None if action_sequence is None else action_sequence[:, step: step + 1]
            token_input = self._transition_tokens(z_input, action_input)
            h_out, caches = self.transformer.forward_with_cache(
                token_input, kv_caches=caches, rope_offset=step
            )
            mu = z_next + self.mu_head(h_out.squeeze(1))
            logvar = self.logvar_head(h_out.squeeze(1)).clamp(self.logvar_min, self.logvar_max)
            std = torch.exp(0.5 * logvar)
            z_next = mu + std * torch.randn_like(std)
            trajectory.append(z_next)

        return torch.stack(trajectory, dim=0)

    @torch.no_grad()
    def parallel_dream(
        self,
        z_start: torch.Tensor,
        n_steps: int = 10,
        n_refine: int = 3,
        is_causal: bool = True,
        action_sequence: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Parallel draft + refine dreaming (Jacobi-style iteration).

        This path is retained as an experimental compatibility hook.  The
        default inference path uses autoregressive ``dream`` because draft
        trajectories are not yet part of the training distribution.

        Instead of sequential autoregressive rollout:
          1. Initialize z_2..z_K by linear extrapolation from z_1
          2. Run refinement over the full draft trajectory
          3. Repeat n_refine times

        Args:
            z_start:   [B, d_z] initial latent state
            n_steps:   rollout horizon
            n_refine:  number of draft-refine iterations
            is_causal: whether refinement attention is causal.
                   Default True to match transition training behavior.

        Returns: trajectory [n_steps+1, B, d_z]
        """
        B, d_z = z_start.shape
        if action_sequence is not None and action_sequence.shape != (B, n_steps):
            raise ValueError(
                "action_sequence must have shape "
                f"{(B, n_steps)}, got {tuple(action_sequence.shape)}"
            )

        # Initialize: replicate z_start as draft trajectory
        trajectory = z_start.unsqueeze(1).expand(B, n_steps + 1, d_z).clone()

        # Add small learned perturbations for initial diversity
        noise_scale = 0.1
        for t in range(1, n_steps + 1):
            trajectory[:, t] += noise_scale * t * torch.randn(B, d_z, device=z_start.device)

        # Iterative refinement over the full trajectory draft.
        for _ in range(n_refine):
            if action_sequence is None:
                action_tokens = None
            else:
                final_null = torch.full(
                    (B, 1),
                    self.null_action_id,
                    dtype=torch.long,
                    device=z_start.device,
                )
                action_tokens = torch.cat([action_sequence, final_null], dim=1)
            h = self.transformer(
                self._transition_tokens(trajectory, action_tokens),
                is_causal=is_causal,
            )
            # Stochastic update (consistent with sequential dream path)
            mu = trajectory + self.mu_head(h)
            logvar = self.logvar_head(h).clamp(self.logvar_min, self.logvar_max)
            std = torch.exp(0.5 * logvar)
            z_sampled = mu + std * torch.randn_like(std)
            trajectory = trajectory.clone()
            trajectory[:, 0] = z_start  # keep rollout anchored at the observed state
            trajectory[:, 1:] = z_sampled[:, :-1]  # shift: output[t] predicts position t+1

        trajectory[:, 0] = z_start

        return trajectory.permute(1, 0, 2)  # [n_steps+1, B, d_z]


# ---------------------------------------------------------------------------
#  Value & Policy Heads
# ---------------------------------------------------------------------------

class ValueHead(nn.Module):
    """Predict game outcome from latent state. Output ∈ [-1, 1]."""

    def __init__(self, d_z: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_z, 128),
            nn.GELU(),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)  # [B, 1]


class PolicyHead(nn.Module):
    """
    Predict move distribution from latent state + node embeddings.
    Scores src→dst pairs, masked to legal moves only.
    """

    def __init__(self, d_z: int = 256, d_node: int = 128):
        super().__init__()
        self.src_proj = nn.Linear(d_node, 128, bias=False)
        self.dst_proj = nn.Linear(d_node, 128)
        self.z_proj   = nn.Linear(d_z, 128)

    def forward(
        self,
        z: torch.Tensor,
        h_node: torch.Tensor,
        legal_moves_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            z:                [B, d_z]
            h_node:           [B, 64, d_node]
            legal_moves_mask: [B, 64, 64] — 1 for legal src→dst, 0 otherwise
        Returns:
            masked_logits: [B, 64, 64]  (raw scores with illegal moves = -inf)
        """
        # Bilinear score(src,dst) = src_proj(h_i) · (dst_proj(h_j) + z_proj(z))
        # Peak memory is O(B*64*128) vs the previous O(B*64*64*(2d+d))
        src    = self.src_proj(h_node)                          # [B, 64, 128]
        dst    = self.dst_proj(h_node) + self.z_proj(z).unsqueeze(1)  # [B, 64, 128]
        scores = torch.bmm(src, dst.transpose(1, 2))            # [B, 64, 64]

        # Mask illegal moves — return logits, NOT probabilities
        scores = scores.masked_fill(~legal_moves_mask.bool(), float("-inf"))

        return scores


# ---------------------------------------------------------------------------
#  Loss Functions
# ---------------------------------------------------------------------------

def vae_kl_loss(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """KL(q(z|x) || p(z)) for Gaussian prior N(0,I). Returns scalar."""
    return -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=-1).mean()


def free_bits_kl_loss(
    mu: torch.Tensor, logvar: torch.Tensor, free_bits: float = 2.0,
) -> torch.Tensor:
    """KL loss with free bits: each dimension gets at least `free_bits` nats free.

    Prevents posterior collapse by ensuring the encoder uses each latent
    dimension for at least `free_bits` nats of information, while not
    penalizing dimensions that are already under the threshold.

    Args:
        mu:        [B, ..., d_z]
        logvar:    [B, ..., d_z]
        free_bits: minimum KL per dimension (default 2.0 nats)
    Returns:
        scalar KL loss
    """
    kl_per_dim = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())  # [..., d_z]
    # "Free nats" variant: only penalize dimensions exceeding free_bits.
    # Per-dimension: max(0, kl_per_dim - free_bits) means dimensions under
    # free_bits contribute zero loss (no gradient), avoiding a permanent loss floor.
    kl_above_threshold = torch.clamp(kl_per_dim - free_bits, min=0.0)
    return kl_above_threshold.sum(dim=-1).mean()


def reconstruction_loss(
    decoded: Dict[str, torch.Tensor],
    target_node_features: torch.Tensor,
    target_adj: torch.Tensor,
    target_edge_types: Optional[torch.Tensor] = None,
    target_edge_type_mask: Optional[torch.Tensor] = None,
    target_edge_features: Optional[torch.Tensor] = None,
    target_edge_feature_mask: Optional[torch.Tensor] = None,
    edge_pos_weight: float = 3.0,
    edge_feature_weight: float = 0.05,
) -> Dict[str, torch.Tensor]:
    """
    4-part reconstruction loss.

    Args:
        decoded:              output dict from GraphVAEDecoder.forward()
        target_node_features: [B, 64, d_raw_node] ground-truth node features
        target_adj:           [B, 64, 64]  binary adjacency matrix
        target_edge_types:    [B, top_k]   ground-truth edge type indices (optional)
        target_edge_type_mask:[B, top_k]   mask for valid edge type targets (optional)
        target_edge_features: [B, top_k, d_raw_edge] edge feature targets (optional)
        target_edge_feature_mask:[B, top_k] mask for valid edge feature targets (optional)
        edge_pos_weight:      positive class weight for edge BCE (edges are sparse)
        edge_feature_weight:  weight for edge feature regression term
    Returns:
        dict of {'node', 'edge_exist', 'edge_type', 'edge_feat', 'total'}
    """
    # 1. Node features — piece_type CE + regression for attributes
    #    Rich graph format (D_RAW_NODE=29):
    #      [0:7]   piece_type one-hot {empty, P, N, B, R, Q, K}
    #      [7]     color (-1=black, 0=empty, 1=white)
    #      [8:16]  sinusoidal PE (rank + file)
    #      [16:18] attack flags (attacked_by_white, attacked_by_black)
    #      [18]    is_pinned
    #      [19:23] attacker/defender count features (4 dims)
    #      [23]    mobility
    #      [24]    min_attacker_value
    #      [25]    min_defender_value
    #      [26:29] pawn-structure flags
    #    Decoder outputs D_RAW_NODE dims; first 7 treated as 7-class piece logits
    node_logits = decoded["node_logits"]
    dev = node_logits.device

    required_node_dims = 29
    d_pred = node_logits.size(-1)
    d_tgt = target_node_features.size(-1)
    if d_pred < required_node_dims or d_tgt < required_node_dims:
        raise ValueError(
            "reconstruction_loss expects at least "
            f"{required_node_dims} node dims (pred={d_pred}, target={d_tgt})"
        )

    # Piece class: target [0:7] is one-hot, find which dim is active
    raw_piece = target_node_features[:, :, :7]          # [B, 64, 7]
    piece_class = raw_piece.argmax(-1)                  # [B, 64] -> 0=empty, 1-6=piece
    occupied_mask = (piece_class != 0).float()          # [B, 64]
    pawn_mask = (piece_class == 1).float()              # [B, 64]

    def _masked_smooth_l1(pred: torch.Tensor, tgt: torch.Tensor, mask_2d: torch.Tensor) -> torch.Tensor:
        """SmoothL1 averaged only over masked positions (supports [B,64] or [B,64,C])."""
        loss_raw = F.smooth_l1_loss(pred, tgt, reduction="none")
        if loss_raw.dim() == 3:
            mask = mask_2d.unsqueeze(-1).expand_as(loss_raw)
        else:
            mask = mask_2d
        mask = mask.to(loss_raw.dtype)
        denom = mask.sum().clamp(min=1.0)
        return (loss_raw * mask).sum() / denom

    piece_logits = node_logits[:, :, :7].reshape(-1, 7)
    piece_loss = F.cross_entropy(piece_logits, piece_class.reshape(-1))

    # Color regression: decoder dim 7 vs target dim 7 (scaled -1/0/1)
    color_target = target_node_features[:, :, 7]        # [B, 64]
    color_loss = F.smooth_l1_loss(node_logits[:, :, 7], color_target)

    # Sinusoidal PE regression: decoder dims 8:16 vs target dims 8:16
    pe_loss = F.smooth_l1_loss(node_logits[:, :, 8:16], target_node_features[:, :, 8:16])

    # Attack flags regression: decoder dims 16:18 vs target dims 16:18
    attack_loss = F.smooth_l1_loss(node_logits[:, :, 16:18], target_node_features[:, :, 16:18])

    # Pinned flag is only meaningful on occupied squares.
    pinned_loss = _masked_smooth_l1(node_logits[:, :, 18], target_node_features[:, :, 18], occupied_mask)

    # [19:21] are global counts (valid on all squares), [21:23] are piece-centric counts (occupied only).
    attacker_global_loss = F.smooth_l1_loss(node_logits[:, :, 19:21], target_node_features[:, :, 19:21])
    attacker_piece_loss = _masked_smooth_l1(
        node_logits[:, :, 21:23],
        target_node_features[:, :, 21:23],
        occupied_mask,
    )
    attacker_loss = attacker_global_loss + attacker_piece_loss

    # Extra node channels in current graph format (D_RAW_NODE=29).
    # Keep guards so this remains backward-compatible with smaller legacy layouts.
    mobility_loss = torch.tensor(0.0, device=dev)
    min_attacker_loss = torch.tensor(0.0, device=dev)
    min_defender_loss = torch.tensor(0.0, device=dev)
    pawn_structure_loss = torch.tensor(0.0, device=dev)

    d_node = min(d_pred, d_tgt)

    if d_node > 23:
        mobility_loss = _masked_smooth_l1(node_logits[:, :, 23], target_node_features[:, :, 23], occupied_mask)
    if d_node > 24:
        min_attacker_loss = _masked_smooth_l1(node_logits[:, :, 24], target_node_features[:, :, 24], occupied_mask)
    if d_node > 25:
        min_defender_loss = _masked_smooth_l1(node_logits[:, :, 25], target_node_features[:, :, 25], occupied_mask)
    if d_node > 26:
        pawn_structure_loss = _masked_smooth_l1(
            node_logits[:, :, 26:d_node],
            target_node_features[:, :, 26:d_node],
            pawn_mask,
        )

    node_loss = (
        piece_loss
        + color_loss
        + 0.5 * pe_loss
        + 0.5 * attack_loss
        + 0.5 * pinned_loss
        + 0.5 * attacker_loss
        + 0.25 * mobility_loss
        + 0.25 * min_attacker_loss
        + 0.25 * min_defender_loss
        + 0.25 * pawn_structure_loss
    )

    # 2. Edge existence — BCE with pos_weight
    pw = torch.tensor([edge_pos_weight], device=dev)
    edge_exist_loss = F.binary_cross_entropy_with_logits(
        decoded["edge_scores"], target_adj, pos_weight=pw,
    )

    # 3. Edge type classification (if targets provided)
    edge_type_loss = torch.tensor(0.0, device=dev)
    if target_edge_types is not None:
        logits_flat = decoded["edge_type_logits"].reshape(-1, decoded["edge_type_logits"].size(-1))
        targets_flat = target_edge_types.reshape(-1)
        if target_edge_type_mask is not None:
            mask_flat = target_edge_type_mask.reshape(-1).bool()
            if mask_flat.any():
                edge_type_loss = F.cross_entropy(
                    logits_flat[mask_flat],
                    targets_flat[mask_flat],
                )
        else:
            edge_type_loss = F.cross_entropy(logits_flat, targets_flat)

    # 4. Edge feature regression (if targets provided)
    edge_feat_loss = torch.tensor(0.0, device=dev)
    if target_edge_features is not None and "edge_features" in decoded:
        pred_edge_features = decoded["edge_features"]
        if pred_edge_features.shape != target_edge_features.shape:
            raise ValueError(
                "Decoded edge_features shape mismatch: "
                f"pred={tuple(pred_edge_features.shape)} target={tuple(target_edge_features.shape)}"
            )

        if target_edge_feature_mask is None:
            if target_edge_type_mask is not None:
                target_edge_feature_mask = target_edge_type_mask

        if target_edge_feature_mask is not None:
            feat_mask = target_edge_feature_mask.bool()
            if feat_mask.any():
                feat_mask_exp = feat_mask.unsqueeze(-1).expand_as(pred_edge_features)
                feat_loss_raw = F.smooth_l1_loss(
                    pred_edge_features,
                    target_edge_features,
                    reduction="none",
                )
                denom = feat_mask_exp.sum().clamp(min=1.0)
                edge_feat_loss = (feat_loss_raw * feat_mask_exp).sum() / denom
        else:
            edge_feat_loss = F.smooth_l1_loss(pred_edge_features, target_edge_features)

    total = node_loss + 0.25 * edge_exist_loss + 0.25 * edge_type_loss + edge_feature_weight * edge_feat_loss

    return {
        "node": node_loss,
        "mobility": mobility_loss,
        "min_attacker": min_attacker_loss,
        "min_defender": min_defender_loss,
        "pawn_structure": pawn_structure_loss,
        "edge_exist": edge_exist_loss,
        "edge_type": edge_type_loss,
        "edge_feat": edge_feat_loss,
        "total": total,
    }


def transition_loss(
    z_pred_mu: torch.Tensor,
    z_pred_logvar: torch.Tensor,
    z_target: torch.Tensor,
) -> torch.Tensor:
    """
    NLL of z_target under predicted Gaussian N(z_pred_mu, diag(exp(z_pred_logvar))).
    Per-element clamp prevents single-dimension explosion from dominating the loss.
    """
    variance = torch.exp(z_pred_logvar).clamp(min=1e-4)
    nll = 0.5 * (z_pred_logvar + math.log(2 * math.pi) + (z_target - z_pred_mu).pow(2) / variance)
    nll = nll.clamp(max=50.0)  # prevent single-element explosion
    return nll.mean(dim=-1).mean()


def kl_weight_schedule(
    epoch: int, warmup_epochs: int = 50, start: float = 0.0, end: float = 1.0,
) -> float:
    """Cosine β-warmup — gentler ramp than linear at high beta values.
    
    Linear warmup caused recon explosion at beta≈0.58 because the decoder
    couldn't keep up with the rapidly increasing KL penalty.
    Cosine schedule: slow start, fast middle, slow end → more stable.
    """
    if epoch >= warmup_epochs:
        return end
    # Cosine schedule: 0.5 * (1 - cos(pi * t / T))
    t = epoch / warmup_epochs
    cosine_factor = 0.5 * (1 - math.cos(math.pi * t))
    return start + (end - start) * cosine_factor




