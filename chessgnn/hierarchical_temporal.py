"""
Module 8: Hierarchical Temporal Abstraction — Parallel Multi-Scale

Three-level hierarchy for multi-scale parallel processing:

  Level 0  — Tactical  (every move)      d_z   — full resolution
  Level 1  — Strategic (stride ~6)       d_s   — downsampled
  Level 2  — Phase     (stride ~6×4=24)  d_p   — highly compressed

Components:
  TemporalDownsample         — 1D conv with stride for temporal pooling
  CrossLevelAttention        — cross-attention between temporal levels
  HierarchicalGameTransformer — multi-scale parallel Transformer
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .game_transformer import GameTransformer


# ---------------------------------------------------------------------------
#  Temporal Downsampling — Learned stride pooling for multi-scale
# ---------------------------------------------------------------------------

class TemporalDownsample(nn.Module):
    """
    Downsample temporal sequence by a stride factor using 1D convolution.
    [B, T, D] → [B, T//stride, D_out]
    """

    def __init__(self, d_in: int, d_out: int, stride: int):
        super().__init__()
        self.stride = stride
        self.conv = nn.Conv1d(d_in, d_out, kernel_size=stride, stride=stride)
        self.norm = nn.LayerNorm(d_out)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            x:    [B, T, D]
            mask: [B, T] bool
        Returns:
            pooled: [B, ceil(T/stride), D_out]
            pooled_mask: [B, ceil(T/stride)] bool or None
        """
        B, T, _ = x.shape

        # Causal Conv1d: left-pad (stride-1) zeros so that
        # L_out[k] = conv(L_in[k*S-S+1 .. k*S]) — the window ends at k*S (past-only).
        # A standard Conv1d without padding would use L_in[k*S .. k*S+S-1], leaking
        # future positions into earlier tokens.
        x_padded = F.pad(x.transpose(1, 2), (self.stride - 1, 0))  # [B, D, T+stride-1]
        h = self.conv(x_padded).transpose(1, 2)                    # [B, ~ceil(T/stride), D_out]
        T_out = (T + self.stride - 1) // self.stride
        h = h[:, :T_out]   # trim to exact ceil(T/stride) — conv may produce ±1 extra
        h = self.norm(h)

        pooled_mask = None
        if mask is not None:
            # L_out[k] is valid iff its anchor position k*stride is within the
            # original sequence (i.e. k*stride < T).  Clamp to avoid out-of-bounds.
            k_idx = torch.arange(T_out, device=mask.device)       # [T_out]
            anchors = (k_idx * self.stride).clamp(max=T - 1)      # [T_out]
            pooled_mask = mask[:, anchors]                         # [B, T_out]

        return h, pooled_mask




# ---------------------------------------------------------------------------
#  Cross-Level Attention — Parallel cross-scale information flow
# ---------------------------------------------------------------------------

class CrossLevelAttention(nn.Module):
    """
    Cross-attention between two temporal levels **with strict causal masking**.

    query_level attends to context_level to aggregate cross-scale information.

    Causal constraint (prevents future leakage):
      When a lower level (e.g. L0) queries a coarser level (e.g. L1),
      L0[t] may only attend to L1[k] if all source positions used to
      build L1[k] are *strictly before* t.  Since Conv1d with stride S
      produces L1[k] from L0[k*S .. k*S+S-1], the constraint is:
          k*S + S - 1  <  t   ⟺   k  <  (t - S + 1) / S

      When a coarser level (L1) queries a finer level (L0), L1[k] was
      built from L0[k*S..k*S+S-1], so it may attend to L0[j] only if
      j <= k*S + S - 1 (i.e. the info it already has).

    Setting ``stride_q_to_c=None`` disables causal masking (not recommended
    for training but acceptable for teacher-forced consistency losses).
    """

    def __init__(self, d_query: int, d_context: int, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.d_query = d_query
        self.n_heads = n_heads
        self.d_k = d_query // n_heads

        self.q_proj = nn.Linear(d_query, d_query, bias=False)
        self.k_proj = nn.Linear(d_context, d_query, bias=False)
        self.v_proj = nn.Linear(d_context, d_query, bias=False)
        self.out_proj = nn.Linear(d_query, d_query, bias=False)
        self.gate = nn.Linear(d_query, d_query)

        self.norm = nn.LayerNorm(d_query)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,    # [B, T_q, d_query]
        context: torch.Tensor,  # [B, T_c, d_context]
        context_mask: Optional[torch.Tensor] = None,  # [B, T_c] bool
        causal_map: Optional[torch.Tensor] = None,    # [T_q, T_c] bool — True = allowed
    ) -> torch.Tensor:
        """
        Args:
            query:        [B, T_q, d_query]
            context:      [B, T_c, d_context]
            context_mask: [B, T_c] bool — padding mask (True = valid)
            causal_map:   [T_q, T_c] bool — causal allowance (True = may attend)
        Returns:
            [B, T_q, d_query] with cross-level info.
        """
        B, T_q, D = query.shape
        T_c = context.size(1)
        H, dk = self.n_heads, self.d_k

        x = self.norm(query)
        q = self.q_proj(x).reshape(B, T_q, H, dk).transpose(1, 2)   # [B, H, T_q, dk]
        k = self.k_proj(context).reshape(B, T_c, H, dk).transpose(1, 2)
        v = self.v_proj(context).reshape(B, T_c, H, dk).transpose(1, 2)

        # ── Build combined mask: padding + causal ──
        # Start with all-zeros (additive mask: 0 = attend, -inf = block)
        attn_mask = torch.zeros(B, H, T_q, T_c, device=query.device, dtype=query.dtype)

        if context_mask is not None:
            # Block padding positions in context
            pad_block = ~context_mask[:, None, None, :]  # [B, 1, 1, T_c]
            attn_mask = attn_mask.masked_fill(pad_block, float("-inf"))

        if causal_map is not None:
            # Block positions that violate causality
            causal_block = ~causal_map[None, None, :, :]  # [1, 1, T_q, T_c]
            attn_mask = attn_mask.masked_fill(causal_block, float("-inf"))

        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        attn_out = attn_out.transpose(1, 2).reshape(B, T_q, D)
        attn_out = self.out_proj(attn_out)

        # Learned gate: how much cross-level info to incorporate
        g = torch.sigmoid(self.gate(x))
        return query + g * self.dropout(attn_out)


# ---------------------------------------------------------------------------
#  Hierarchical Game Transformer — Multi-Scale Parallel
# ---------------------------------------------------------------------------

class HierarchicalGameTransformer(nn.Module):
    """
    Multi-scale parallel Transformer replacing the sequential 3-level hierarchy.

    Architecture (all computed in parallel on sequences):
      L0: [B, T, d_z]           — full resolution, causal Transformer
      L1: [B, T//stride_L1, d_s] — strategic, strided downsampling + Transformer
      L2: [B, T//stride_L2, d_p] — phase, further downsampling + Transformer

    Cross-level connections (parallel attention, not sequential gating):
      L0 ↔ L1: cross-attention in both directions
      L1 ↔ L2: cross-attention in both directions

    Replaces:
      - HierarchicalTransition (sequential MLP per level)
      - HierarchicalDreamingEngine (3 nested sequential loops)
      - hierarchical_loss (sequential for-loops over T)
    """

    def __init__(
        self,
        d_z: int = 256,
        d_s: int = 128,
        d_p: int = 64,
        stride_L1: int = 6,
        stride_L2: int = 4,  # relative to L1, so total = stride_L1 * stride_L2
        n_layers_L0: int = 2,
        n_layers_L1: int = 2,
        n_layers_L2: int = 1,
        n_heads: int = 8,
        dropout: float = 0.1,
        max_seq_len: int = 512,
    ):
        super().__init__()
        self.d_z = d_z
        self.d_s = d_s
        self.d_p = d_p
        self.stride_L1 = stride_L1
        self.stride_L2 = stride_L2

        from .game_transformer import GameTransformer

        # Level 0: Full resolution causal Transformer
        self.transformer_L0 = GameTransformer(
            d_model=d_z, n_layers=n_layers_L0, n_heads=n_heads,
            d_ff=d_z * 4, dropout=dropout, max_seq_len=max_seq_len,
        )

        # Temporal downsampling L0 → L1
        self.downsample_L1 = TemporalDownsample(d_z, d_s, stride_L1)

        # Level 1: Strategic Transformer
        self.transformer_L1 = GameTransformer(
            d_model=d_s, n_layers=n_layers_L1, n_heads=min(n_heads, d_s // 32),
            d_ff=d_s * 4, dropout=dropout, max_seq_len=max_seq_len // stride_L1 + 1,
        )

        # Temporal downsampling L1 → L2
        self.downsample_L2 = TemporalDownsample(d_s, d_p, stride_L2)

        # Level 2: Phase Transformer
        self.transformer_L2 = GameTransformer(
            d_model=d_p, n_layers=n_layers_L2, n_heads=min(n_heads, d_p // 16),
            d_ff=d_p * 4, dropout=dropout, max_seq_len=max_seq_len // (stride_L1 * stride_L2) + 1,
        )

        # Cross-level attention (parallel, replaces sequential gating)
        self.cross_L0_from_L1 = CrossLevelAttention(d_z, d_s, n_heads=4, dropout=dropout)
        self.cross_L1_from_L0 = CrossLevelAttention(d_s, d_z, n_heads=4, dropout=dropout)
        self.cross_L1_from_L2 = CrossLevelAttention(d_s, d_p, n_heads=4, dropout=dropout)
        self.cross_L2_from_L1 = CrossLevelAttention(d_p, d_s, n_heads=4, dropout=dropout)

        # Prediction heads (for training loss)
        self.pred_L0 = nn.Linear(d_z, d_z)   # predict z_{t+1}
        self.pred_L1 = nn.Linear(d_s, d_s)   # predict s_{t+stride_L1}
        self.pred_L2 = nn.Linear(d_p, d_p)   # predict p_{t+stride_L2}

    @staticmethod
    def _causal_map_fine_to_coarse(T_fine: int, T_coarse: int, stride: int,
                                    device: torch.device) -> torch.Tensor:
        """
        Build causal map for a finer level querying a coarser level.

        With causal Conv1d, coarse[k] = conv(fine[k*S-S+1 .. k*S]).  Its
        anchor (last contributing position) is k*S.  fine[t] may attend to
        coarse[k] only when the anchor is at or before t:
            allowed[t][k] = k*stride <= t

        Returns: [T_fine, T_coarse] bool (True = may attend).
        """
        t_idx = torch.arange(T_fine, device=device).unsqueeze(1)   # [T_fine, 1]
        k_idx = torch.arange(T_coarse, device=device).unsqueeze(0) # [1, T_coarse]
        return k_idx * stride <= t_idx

    @staticmethod
    def _causal_map_coarse_to_fine(T_coarse: int, T_fine: int, stride: int,
                                    device: torch.device) -> torch.Tensor:
        """
        Build causal map for a coarser level querying a finer level.

        With causal Conv1d, coarse[k]'s anchor is k*S (the last fine position
        it sees).  coarse[k] may attend to fine[t] only when t is at or before
        its anchor:
            allowed[k][t] = t <= k*stride

        Returns: [T_coarse, T_fine] bool (True = may attend).
        """
        k_idx = torch.arange(T_coarse, device=device).unsqueeze(1) # [T_coarse, 1]
        t_idx = torch.arange(T_fine, device=device).unsqueeze(0)   # [1, T_fine]
        return t_idx <= k_idx * stride

    def forward(
        self,
        z_sequence: torch.Tensor,           # [B, T, d_z]
        attention_mask: Optional[torch.Tensor] = None,  # [B, T] bool
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through all 3 levels + causal cross-attention.

        Returns dict:
            L0: [B, T, d_z]           — contextualized L0
            L1: [B, T_L1, d_s]        — contextualized L1
            L2: [B, T_L2, d_p]        — contextualized L2
            L0_mask, L1_mask, L2_mask  — attention masks per level
        """
        device = z_sequence.device

        # ── Level 0: full resolution ──
        L0 = self.transformer_L0(z_sequence, attention_mask=attention_mask, is_causal=True)

        # ── Downsample to L1 ──
        L1_raw, L1_mask = self.downsample_L1(L0, attention_mask)
        L1 = self.transformer_L1(L1_raw, attention_mask=L1_mask, is_causal=True)

        # ── Downsample to L2 ──
        L2_raw, L2_mask = self.downsample_L2(L1, L1_mask)
        L2 = self.transformer_L2(L2_raw, attention_mask=L2_mask, is_causal=True)

        T_L0, T_L1, T_L2 = L0.size(1), L1.size(1), L2.size(1)

        # ── Build causal cross-level maps ──
        # L0[t] → L1[k]: allowed iff (k+1)*stride_L1 <= t
        cm_L0_from_L1 = self._causal_map_fine_to_coarse(T_L0, T_L1, self.stride_L1, device)
        # L1[k] → L0[t]: allowed iff t < (k+1)*stride_L1
        cm_L1_from_L0 = self._causal_map_coarse_to_fine(T_L1, T_L0, self.stride_L1, device)
        # L1[j] → L2[m]: allowed iff (m+1)*stride_L2 <= j
        cm_L1_from_L2 = self._causal_map_fine_to_coarse(T_L1, T_L2, self.stride_L2, device)
        # L2[m] → L1[j]: allowed iff j < (m+1)*stride_L2
        cm_L2_from_L1 = self._causal_map_coarse_to_fine(T_L2, T_L1, self.stride_L2, device)

        # ── Cross-level attention with causal constraints ──
        L1 = self.cross_L1_from_L2(L1, L2, context_mask=L2_mask, causal_map=cm_L1_from_L2)
        L1 = self.cross_L1_from_L0(L1, L0, context_mask=attention_mask, causal_map=cm_L1_from_L0)
        L0 = self.cross_L0_from_L1(L0, L1, context_mask=L1_mask, causal_map=cm_L0_from_L1)
        L2 = self.cross_L2_from_L1(L2, L1, context_mask=L1_mask, causal_map=cm_L2_from_L1)

        return {
            "L0": L0, "L1": L1, "L2": L2,
            "L0_mask": attention_mask, "L1_mask": L1_mask, "L2_mask": L2_mask,
        }

    def compute_loss(
        self,
        z_sequence: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        w_L0: float = 1.0,
        w_L1: float = 0.5,
        w_L2: float = 0.3,
        w_consistency: float = 0.2,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Vectorized hierarchical loss — replaces loop-based hierarchical_loss.

        All T predictions computed in a SINGLE forward pass.
        """
        out = self.forward(z_sequence, attention_mask)
        losses = {}

        # ── L0 loss: predict z_{t+1} from contextualized L0[t] ──
        L0_pred = self.pred_L0(out["L0"])  # [B, T, d_z]
        # Shift: pred[t] should match target[t+1]
        if attention_mask is not None:
            # Only compute loss on valid positions where both t and t+1 are valid
            valid = attention_mask[:, :-1] & attention_mask[:, 1:]  # [B, T-1]
            pred_L0 = L0_pred[:, :-1][valid]   # [N_valid, d_z]
            target_L0 = z_sequence[:, 1:][valid]
            losses["L0"] = F.mse_loss(pred_L0, target_L0.detach()) if pred_L0.numel() > 0 else torch.tensor(0.0, device=z_sequence.device)
        else:
            losses["L0"] = F.mse_loss(L0_pred[:, :-1], z_sequence[:, 1:].detach())

        # ── L1 loss: predict next L1 token ──
        L1_pred = self.pred_L1(out["L1"])
        if L1_pred.size(1) > 1:
            if out["L1_mask"] is not None:
                valid_L1 = out["L1_mask"][:, :-1] & out["L1_mask"][:, 1:]
                pred_l1 = L1_pred[:, :-1][valid_L1]
                target_l1 = out["L1"][:, 1:][valid_L1]
                losses["L1"] = F.mse_loss(pred_l1, target_l1.detach()) if pred_l1.numel() > 0 else torch.tensor(0.0, device=z_sequence.device)
            else:
                losses["L1"] = F.mse_loss(L1_pred[:, :-1], out["L1"][:, 1:].detach())
        else:
            losses["L1"] = torch.tensor(0.0, device=z_sequence.device)

        # ── L2 loss: predict next L2 token ──
        L2_pred = self.pred_L2(out["L2"])
        if L2_pred.size(1) > 1:
            if out["L2_mask"] is not None:
                valid_L2 = out["L2_mask"][:, :-1] & out["L2_mask"][:, 1:]
                pred_l2 = L2_pred[:, :-1][valid_L2]
                target_l2 = out["L2"][:, 1:][valid_L2]
                losses["L2"] = F.mse_loss(pred_l2, target_l2.detach()) if pred_l2.numel() > 0 else torch.tensor(0.0, device=z_sequence.device)
            else:
                losses["L2"] = F.mse_loss(L2_pred[:, :-1], out["L2"][:, 1:].detach())
        else:
            losses["L2"] = torch.tensor(0.0, device=z_sequence.device)

        # ── Cross-level consistency: L0 downsampled ≈ L1 ──
        L0_downsampled, _ = self.downsample_L1(out["L0"].detach(), attention_mask)
        T_min = min(L0_downsampled.size(1), out["L1"].size(1))
        losses["consistency"] = F.mse_loss(
            L0_downsampled[:, :T_min], out["L1"][:, :T_min].detach()
        )

        total = (
            w_L0 * losses["L0"]
            + w_L1 * losses["L1"]
            + w_L2 * losses["L2"]
            + w_consistency * losses["consistency"]
        )
        return total, losses

    @torch.no_grad()
    def dream(
        self,
        z_start: torch.Tensor,     # [B, d_z]
        n_steps: int = 20,
        temperature: float = 0.1,
    ) -> Dict[str, torch.Tensor]:
        """
        Autoregressive hierarchical dreaming with KV-cache.

        Generates a coherent L0 trajectory step-by-step.  Every
        ``stride_L1`` steps a new L1 token is computed via downsampling
        and used to enrich subsequent L0 predictions through cross-level
        attention.  L2 is similarly updated every ``stride_L2`` L1 tokens.

        Args:
            z_start:     [B, d_z] — initial latent state.
            n_steps:     number of *new* future steps to generate.
            temperature: stochastic noise scale (0 → deterministic).

        Returns dict:
            trajectory: [B, n_steps+1, d_z] — predicted L0 sequence
                        (includes z_start at position 0).
            L1:         [B, T_L1, d_s] or None — generated L1 tokens.
            L2:         [B, T_L2, d_p] or None — generated L2 tokens.
        """
        B, device = z_start.size(0), z_start.device
        trajectory = [z_start]

        # ── Warm-up: first token through L0 transformer ──
        z_input = z_start.unsqueeze(1)                          # [B, 1, d_z]
        L0_out, caches_L0 = self.transformer_L0.forward_with_cache(z_input)
        h0 = L0_out[:, -1, :]                                  # [B, d_z]

        z_pred = self.pred_L0(h0)
        if temperature > 0:
            z_pred = z_pred + torch.randn_like(z_pred) * temperature
        trajectory.append(z_pred)

        # Buffers for periodic L1/L2 computation
        L0_hidden_buf: list[torch.Tensor] = [h0]               # L0 hidden states
        L1_tokens: list[torch.Tensor] = []
        L2_tokens: list[torch.Tensor] = []
        L1_context: Optional[torch.Tensor] = None              # [B, ?, d_s]
        L2_context: Optional[torch.Tensor] = None              # [B, ?, d_p]

        # ── Autoregressive loop ──
        for step in range(1, n_steps):
            z_input = z_pred.unsqueeze(1)                       # [B, 1, d_z]
            L0_out, caches_L0 = self.transformer_L0.forward_with_cache(
                z_input, kv_caches=caches_L0, rope_offset=step,
            )
            h0 = L0_out[:, -1, :]                              # [B, d_z]
            L0_hidden_buf.append(h0)

            # ── Every stride_L1 L0 tokens → new L1 token ──
            if len(L0_hidden_buf) % self.stride_L1 == 0:
                chunk = torch.stack(
                    L0_hidden_buf[-self.stride_L1:], dim=1,
                )                                               # [B, stride_L1, d_z]
                L1_new, _ = self.downsample_L1(chunk, None)     # [B, 1, d_s]

                # Run L1 token through its own transformer
                if L1_context is None:
                    L1_out, caches_L1 = self.transformer_L1.forward_with_cache(L1_new)
                else:
                    L1_out, caches_L1 = self.transformer_L1.forward_with_cache(
                        L1_new, kv_caches=caches_L1,
                        rope_offset=L1_context.size(1),
                    )
                L1_token = L1_out[:, -1:, :]                    # [B, 1, d_s]
                L1_tokens.append(L1_token[:, 0, :])
                L1_context = (
                    L1_token if L1_context is None
                    else torch.cat([L1_context, L1_token], dim=1)
                )

                # ── Every stride_L2 L1 tokens → new L2 token ──
                if len(L1_tokens) % self.stride_L2 == 0 and len(L1_tokens) >= self.stride_L2:
                    L1_chunk = torch.stack(
                        L1_tokens[-self.stride_L2:], dim=1,
                    )  # [B, stride_L2, d_s]
                    L2_new, _ = self.downsample_L2(L1_chunk, None)  # [B,1,d_p]

                    if L2_context is None:
                        L2_out, caches_L2 = self.transformer_L2.forward_with_cache(L2_new)
                    else:
                        L2_out, caches_L2 = self.transformer_L2.forward_with_cache(
                            L2_new, kv_caches=caches_L2,
                            rope_offset=L2_context.size(1),
                        )
                    L2_token = L2_out[:, -1:, :]
                    L2_tokens.append(L2_token[:, 0, :])
                    L2_context = (
                        L2_token if L2_context is None
                        else torch.cat([L2_context, L2_token], dim=1)
                    )

            # ── Enrich h0 with cross-level context (causally safe) ──
            # All L1/L2 tokens in context were built from *completed*
            # stride windows, so they only contain past info.
            h_enriched = h0
            if L1_context is not None:
                h_enriched = self.cross_L0_from_L1(
                    h_enriched.unsqueeze(1), L1_context,
                )[:, 0, :]

            z_pred = self.pred_L0(h_enriched)
            if temperature > 0:
                z_pred = z_pred + torch.randn_like(z_pred) * temperature
            trajectory.append(z_pred)

        return {
            "trajectory": torch.stack(trajectory, dim=1),       # [B, n_steps+1, d_z]
            "L1": L1_context,
            "L2": L2_context,
        }

