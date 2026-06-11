"""
Module 3: Spatio-Temporal GNN — Game-Level Parallel Encoder

Encodes ALL positions in a game via a single batched GNN forward pass,
producing per-position and per-square embeddings for the full game.

Architecture:
  B*T × ChessGraph → batched GNN Encoder → [B, T, 64, d_node]
  → Attentive readout → [B, T, d_node] per-position global embeddings
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from .graph_representation import ChessGraph
from .gnn_encoder import ChessGNNEncoder


# ---------------------------------------------------------------------------
#  Game-Level Encoder — Parallel processing of ALL positions in a game
# ---------------------------------------------------------------------------

class GameLevelEncoder(nn.Module):
    """
    Encode ALL positions in a game via a single batched GNN forward pass,
    then produce per-position and per-square embeddings.

    Replaces the sequential loop in SpatioTemporalEncoder:
      OLD: for g in graph_sequence: gnn(g)  → T forward passes
      NEW: batch_all_graphs → gnn(mega_batch) → reshape  → 1 forward pass

    Output:
        h_node_seq:  [B, T, 64, d_node] — per-square embeddings for all positions
        graph_emb:   [B, T, d_node]      — per-position global embeddings
    """

    def __init__(
        self,
        gnn_encoder: ChessGNNEncoder,
        d_node: int = 128,
    ):
        super().__init__()
        self.gnn = gnn_encoder
        self.d_node = d_node

        # Attentive graph readout (per-position)
        self.readout_attn = nn.Linear(d_node, 1)

    def forward(
        self,
        graphs_flat: "ChessGraph",
        batch_size: int,
        max_seq_len: int,
        attention_mask: Optional[torch.Tensor] = None,
    ):
        """
        Args:
            graphs_flat:    ChessGraph batched [B*T, 64, ...] from full_game_collate_fn
            batch_size:     B
            max_seq_len:    T (padded length)
            attention_mask: [B, T] bool — True for valid positions
        Returns:
            h_node_seq: [B, T, 64, d_node] — per-square embeddings
            graph_emb:  [B, T, d_node]      — per-position global embedding
            h_edge:     [E_total, d_edge]    — GNN edge embeddings (flat)
            edge_index: [2, E_total]         — edge indices (flat)
        """
        B, T = batch_size, max_seq_len

        # Single GNN forward pass — use encode() to skip GNN's own readout
        # (GameLevelEncoder has its own readout; the GNN readout would be wasted)
        h_node, h_edge = self.gnn.encode(
            graphs_flat.node_features,
            graphs_flat.edge_features,
            graphs_flat.edge_index,
            graphs_flat.edge_types,
        )
        # h_node: [B*T*64, d_node] → reshape to [B, T, 64, d_node]
        h_node_seq = h_node.view(B, T, 64, self.d_node)

        # Per-position global embedding via attentive readout
        attn_w = torch.sigmoid(self.readout_attn(h_node_seq))  # [B, T, 64, 1]
        graph_emb = (attn_w * h_node_seq).sum(dim=2)           # [B, T, d_node]

        # Zero out padding positions
        if attention_mask is not None:
            pad_mask = ~attention_mask                          # [B, T] True for padding
            graph_emb  = graph_emb.masked_fill(pad_mask.unsqueeze(-1), 0.0)
            h_node_seq = h_node_seq.masked_fill(pad_mask.unsqueeze(-1).unsqueeze(-1), 0.0)

        return h_node_seq, graph_emb, h_edge, graphs_flat.edge_index
