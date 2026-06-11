"""
Game-Level Transformer — Parallel processing of entire chess games.

Replaces the sequential RNN-like temporal processing with a Transformer
that sees ALL positions in a game simultaneously via causal self-attention.

Key innovation (RNN→Transformer analogy):
  OLD: encode T=8 window sequentially → TemporalTransformer on small window
  NEW: encode ALL N positions in parallel → GameTransformer with causal mask

Architecture:
  [B, T, d_model] position embeddings
  → N × GameTransformerBlock (causal self-attention + FFN)
  → [B, T, d_model] contextualized game embeddings

Features:
  - RoPE (Rotary Position Embedding): supports variable-length sequences
  - Causal mask: position t attends only to positions 1..t
  - Flash Attention via PyTorch 2.0+ scaled_dot_product_attention
  - Pre-LayerNorm for stable training
  - KV-cache for efficient autoregressive dreaming
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
#  Rotary Position Embedding (RoPE)
# ---------------------------------------------------------------------------

class RotaryPositionEmbedding(nn.Module):
    """
    Rotary Position Embedding (Su et al., 2021).

    Encodes position by rotating pairs of dimensions → relative position
    info is injected into attention without any learned parameters.
    Supports arbitrary sequence lengths without needing to retrain.
    """

    def __init__(self, d_model: int, max_seq_len: int = 2048, base: float = 10000.0):
        super().__init__()
        assert d_model % 2 == 0
        self.d_model = d_model

        # Precompute inverse frequencies: θ_i = base^(-2i/d)
        inv_freq = 1.0 / (base ** (torch.arange(0, d_model, 2).float() / d_model))
        self.register_buffer("inv_freq", inv_freq)

        # Precompute cos/sin cache (will be extended if needed)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int):
        """Build cos/sin cache for positions 0..seq_len-1."""
        t = torch.arange(seq_len, dtype=self.inv_freq.dtype, device=self.inv_freq.device)
        freqs = torch.outer(t, self.inv_freq)  # [seq_len, d_model//2]
        # Interleave: [cos, sin, cos, sin, ...] for each position
        cache = torch.stack([freqs.cos(), freqs.sin()], dim=-1)  # [seq_len, d_model//2, 2]
        self.register_buffer("_cos_cache", freqs.cos(), persistent=False)  # [seq_len, d_model//2]
        self.register_buffer("_sin_cache", freqs.sin(), persistent=False)
        self._cache_len = seq_len

    def _extend_cache(self, seq_len: int):
        if seq_len > self._cache_len:
            self._build_cache(seq_len)

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, offset: int = 0
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply RoPE to query and key tensors.

        Args:
            q: [B, H, T, d_k]  or [B, T, H, d_k]
            k: [B, H, T, d_k]  or [B, T, H, d_k]
            offset: position offset for KV-cache continuation
        Returns:
            rotated q, k with same shapes
        """
        T = q.size(-2)
        self._extend_cache(offset + T)

        cos = self._cos_cache[offset:offset + T]  # [T, d_k//2]
        sin = self._sin_cache[offset:offset + T]

        return self._apply_rope(q, cos, sin), self._apply_rope(k, cos, sin)

    @staticmethod
    def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """
        Rotate pairs of dimensions: (x_0, x_1) → (x_0·cos - x_1·sin, x_0·sin + x_1·cos)
        x: [..., T, d_k]
        cos, sin: [T, d_k//2]
        """
        d = x.shape[-1]
        x1, x2 = x[..., :d // 2], x[..., d // 2:]
        # Broadcast cos/sin to match x's batch/head dims
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


# ---------------------------------------------------------------------------
#  Game Transformer Block
# ---------------------------------------------------------------------------

class GameTransformerBlock(nn.Module):
    """
    Single Transformer block with:
      - Pre-LayerNorm (more stable training)
      - Multi-head causal self-attention with RoPE
      - Feed-forward network with GELU
      - Flash Attention support via scaled_dot_product_attention

    Memory optimization: supports gradient checkpointing via torch.utils.checkpoint
    to avoid storing attention and FFN intermediates for backward.
    """

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        d_ff: int = 1024,
        dropout: float = 0.1,
        rope: Optional[RotaryPositionEmbedding] = None,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.rope = rope

        # Attention projections
        self.W_qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

        # Feed-forward
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

        # Pre-LayerNorm
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.attn_dropout = dropout

    def _attn_block(self, x, attention_mask, is_causal, kv_cache, rope_offset):
        """Attention sub-block — separable for checkpointing."""
        B, T, D = x.shape
        H, dk = self.n_heads, self.d_k

        x_norm = self.norm1(x)
        qkv = self.W_qkv(x_norm).reshape(B, T, 3, H, dk)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if self.rope is not None:
            q, k = self.rope(q, k, offset=rope_offset)

        new_cache = None
        if kv_cache is not None:
            k_prev, v_prev = kv_cache
            k = torch.cat([k_prev, k], dim=2)
            v = torch.cat([v_prev, v], dim=2)
            new_cache = (k, v)
            is_causal = False

        attn_mask = None
        use_pt_causal = False
        T_kv = k.size(2)

        if attention_mask is not None and attention_mask.dim() == 2:
            has_padding = not attention_mask.all()
        else:
            has_padding = False

        if is_causal and has_padding:
            causal = torch.ones(T, T_kv, device=x.device, dtype=torch.bool).tril()
            pad_mask = attention_mask[:, None, None, :T_kv]
            combined = causal[None, None, :, :] & pad_mask
            row_has_valid = combined.any(dim=-1, keepdim=True)
            if not row_has_valid.all():
                first_causal = causal[None, None, :, :].float().argmax(dim=-1, keepdim=True)
                combined = combined | (
                    ~row_has_valid
                    & torch.zeros_like(combined).scatter_(-1, first_causal, True)
                )
            attn_mask = torch.zeros(B, 1, T, T_kv, device=x.device, dtype=x.dtype)
            attn_mask = attn_mask.masked_fill(~combined, float("-inf"))
            use_pt_causal = False
        elif is_causal and not has_padding:
            use_pt_causal = True
        elif not is_causal and attention_mask is not None and attention_mask.dim() == 2:
            pad_mask = attention_mask[:, None, None, :T_kv]
            attn_mask = pad_mask.expand(B, 1, T, T_kv).float()
            attn_mask = attn_mask.masked_fill(~attn_mask.bool(), float("-inf"))
            attn_mask = attn_mask.masked_fill(attn_mask.bool(), 0.0)

        dropout_p = self.attn_dropout if self.training else 0.0
        attn_out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=use_pt_causal,
        )

        attn_out = attn_out.transpose(1, 2).reshape(B, T, D)
        attn_out = self.W_o(attn_out)
        return x + attn_out, new_cache

    def _ffn_block(self, x):
        """FFN sub-block — separable for checkpointing."""
        return x + self.ffn(self.norm2(x))

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        is_causal: bool = True,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        rope_offset: int = 0,
        use_checkpoint: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Args:
            x:              [B, T, d_model]
            attention_mask: [B, T] bool — True for valid positions, False for padding
            is_causal:      if True, apply causal (autoregressive) mask
            kv_cache:       (k_cache, v_cache) from previous steps for incremental decoding
            rope_offset:    position offset for RoPE when using KV-cache
            use_checkpoint: if True, wrap attention+FFN in gradient checkpointing
        Returns:
            output:    [B, T, d_model]
            new_cache: (k, v) updated KV-cache, or None
        """
        if use_checkpoint and self.training and kv_cache is None:
            # Gradient checkpointing: recompute attention+FFN during backward
            # instead of storing intermediates.  Saves ~85% of block activation VRAM.
            x, new_cache = torch.utils.checkpoint.checkpoint(
                self._attn_block, x, attention_mask, is_causal, kv_cache, rope_offset,
                use_reentrant=False,
            )
            x = torch.utils.checkpoint.checkpoint(
                self._ffn_block, x,
                use_reentrant=False,
            )
            return x, new_cache

        # Standard forward (inference / non-checkpointed training)
        x, new_cache = self._attn_block(x, attention_mask, is_causal, kv_cache, rope_offset)
        x = self._ffn_block(x)
        return x, new_cache


# ---------------------------------------------------------------------------
#  Game Transformer (Full Stack)
# ---------------------------------------------------------------------------

class GameTransformer(nn.Module):
    """
    Full-game Transformer: processes ALL positions in a game simultaneously.

    Each position is a "token". The Transformer learns relationships between
    ALL positions via causal self-attention (each position sees all past positions).

    This replaces:
      - TemporalTransformerLayer (T=8 window attention)
      - TemporalFusion (attention-weighted pooling)
      - Sequential transition model (MLP applied T times)

    Input:  [B, T, d_model] — T position embeddings from batched GNN encoding
    Output: [B, T, d_model] — contextualized game-level embeddings

    Memory optimization: when use_checkpoint=True, each transformer block's
    forward is wrapped in gradient checkpointing, saving ~85% of block activation
    VRAM at the cost of ~30% extra compute during backward.
    """

    def __init__(
        self,
        d_model: int = 256,
        n_layers: int = 6,
        n_heads: int = 8,
        d_ff: int = 1024,
        dropout: float = 0.1,
        max_seq_len: int = 512,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.max_seq_len = max_seq_len
        self.use_checkpoint = use_checkpoint

        # Shared RoPE across all layers
        self.rope = RotaryPositionEmbedding(d_model // n_heads, max_seq_len)

        # Transformer blocks
        self.layers = nn.ModuleList([
            GameTransformerBlock(d_model, n_heads, d_ff, dropout, self.rope)
            for _ in range(n_layers)
        ])

        # Final layer norm
        self.final_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        is_causal: bool = True,
    ) -> torch.Tensor:
        """
        Args:
            x:              [B, T, d_model] — position embeddings
            attention_mask: [B, T] bool — True=valid, False=padding
            is_causal:      apply causal mask (default True for training)
        Returns:
            [B, T, d_model] — contextualized embeddings
        """
        for layer in self.layers:
            x, _ = layer(
                x, attention_mask=attention_mask, is_causal=is_causal,
                use_checkpoint=self.use_checkpoint,
            )
        return self.final_norm(x)

    def forward_with_cache(
        self,
        x: torch.Tensor,
        kv_caches: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        rope_offset: int = 0,
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Incremental forward with KV-cache for efficient autoregressive generation.

        Args:
            x:          [B, 1, d_model] — single new token
            kv_caches:  list of (k_cache, v_cache) per layer, or None for first step
            rope_offset: position index for the new token
        Returns:
            output:     [B, 1, d_model]
            new_caches: updated KV-caches
        """
        if kv_caches is None:
            kv_caches = [None] * self.n_layers

        new_caches = []
        for layer, cache in zip(self.layers, kv_caches):
            x, new_cache = layer(
                x, is_causal=False, kv_cache=cache, rope_offset=rope_offset
            )
            new_caches.append(new_cache)

        return self.final_norm(x), new_caches


# ---------------------------------------------------------------------------
#  Square-Level Cross-Attention (optional enrichment)
# ---------------------------------------------------------------------------

class SquareCrossAttention(nn.Module):
    """
    Cross-attention from game-level tokens [B, T, d_model] to
    square-level features [B, T, 64, d_node].

    Each game-level token queries the 64 squares at its own timestep
    to retrieve fine-grained spatial information.

    Useful for the policy head which needs per-square info for move scoring.
    """

    def __init__(self, d_model: int = 256, d_node: int = 128, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_node, d_model, bias=False)
        self.v_proj = nn.Linear(d_node, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        game_emb: torch.Tensor,     # [B, T, d_model]
        square_emb: torch.Tensor,   # [B, T, 64, d_node]
    ) -> torch.Tensor:
        """Returns: [B, T, d_model] enriched with per-square spatial info."""
        B, T, D = game_emb.shape
        N = square_emb.size(2)  # 64
        H, dk = self.n_heads, self.d_k

        x = self.norm(game_emb)

        q = self.q_proj(x).reshape(B * T, 1, H, dk).transpose(1, 2)     # [B*T, H, 1, dk]
        k = self.k_proj(square_emb.reshape(B * T, N, -1))                # [B*T, 64, d_model]
        k = k.reshape(B * T, N, H, dk).transpose(1, 2)                   # [B*T, H, 64, dk]
        v = self.v_proj(square_emb.reshape(B * T, N, -1))
        v = v.reshape(B * T, N, H, dk).transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        attn_out = attn_out.transpose(1, 2).reshape(B, T, D)
        attn_out = self.out_proj(attn_out)

        return game_emb + self.dropout(attn_out)
