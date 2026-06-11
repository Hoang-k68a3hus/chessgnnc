"""
Module 2: GNN Encoder — Edge-Conditioned GATv2 with Multi-Head Attention

Transforms raw ChessGraph into high-dimensional node/edge/graph embeddings.
Architecture: InputProjection → EdgeTypeEmbedding → 6 × EdgeCondGATv2Layer → Attentive Readout
"""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import softmax

from .graph_representation import D_RAW_NODE, D_RAW_EDGE, NUM_EDGE_TYPES


def scatter_sum(src: torch.Tensor, index: torch.Tensor, dim: int = 0, dim_size: int = None) -> torch.Tensor:
    """Scatter-add src into output at positions given by index along dim."""
    if dim_size is None:
        dim_size = int(index.max()) + 1 if index.numel() > 0 else 0
    shape = list(src.shape)
    shape[dim] = dim_size
    out = torch.zeros(shape, dtype=src.dtype, device=src.device)
    if index.numel() == 0:
        return out
    idx = index
    for _ in range(src.dim() - dim - 1):
        idx = idx.unsqueeze(-1)
    idx = idx.expand_as(src)
    return out.scatter_add_(dim, idx, src)


class InputProjection(nn.Module):
    """Project raw node and edge features into embedding space."""

    def __init__(self, d_raw_node=D_RAW_NODE, d_raw_edge=D_RAW_EDGE, d_node=128, d_edge=64):
        super().__init__()
        self.node_proj = nn.Sequential(
            nn.Linear(d_raw_node, d_node),
            nn.LayerNorm(d_node),
            nn.GELU(),
        )
        self.edge_proj = nn.Sequential(
            nn.Linear(d_raw_edge, d_edge),
            nn.LayerNorm(d_edge),
            nn.GELU(),
        )

    def forward(self, x_node: torch.Tensor, x_edge: torch.Tensor):
        return self.node_proj(x_node), self.edge_proj(x_edge)


class EdgeTypeEmbedding(nn.Module):
    """Learned type-token embeddings added to edge features (like BERT token-type)."""

    def __init__(self, n_edge_types=NUM_EDGE_TYPES, d_edge=64):
        super().__init__()
        self.type_embed = nn.Embedding(n_edge_types, d_edge)

    def forward(self, h_edge: torch.Tensor, edge_types: torch.Tensor) -> torch.Tensor:
        return h_edge + self.type_embed(edge_types)


class EdgeCondGATv2Layer(nn.Module):
    """
    GATv2 with edge conditioning and edge updates.

    - Edge features participate in attention computation
    - Edge features directly contribute to message content
    - Edges are updated after node aggregation
    - Both node and edge embeddings get residual connections + LayerNorm

    Memory optimization: edge updates use factorized src/dst/edge projections
    into a d_edge bottleneck instead of materializing [E, 2*d_node+d_edge].
    """

    def __init__(self, d_node: int = 128, d_edge: int = 64, n_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        assert d_node % n_heads == 0
        self.d_k = d_node // n_heads
        self.n_heads = n_heads

        # Attention projections
        self.W_Q = nn.Linear(d_node, d_node, bias=False)
        self.W_K = nn.Linear(d_node, d_node, bias=False)
        self.W_V = nn.Linear(d_node, d_node, bias=False)
        self.W_E = nn.Linear(d_edge, d_node, bias=False)  # edge → node space
        self.W_E_msg = nn.Linear(d_edge, d_node, bias=False)

        # Attention vector (per-head)
        self.attn = nn.Parameter(torch.empty(n_heads, self.d_k))
        nn.init.xavier_uniform_(self.attn.unsqueeze(0))

        # Output projection
        self.W_O = nn.Linear(d_node, d_node)

        # Edge update MLP — factorized bottleneck for VRAM efficiency.
        # Avoids torch.cat([h_src, h_dst, h_edge]) with shape [E, 2*d_node+d_edge].
        self.edge_mlp_src = nn.Linear(d_node, d_edge, bias=False)
        self.edge_mlp_dst = nn.Linear(d_node, d_edge, bias=False)
        self.edge_mlp_edge = nn.Linear(d_edge, d_edge)
        self.edge_mlp_act = nn.GELU()
        self.edge_mlp_out = nn.Linear(d_edge, d_edge)

        # Normalization
        self.norm_node = nn.LayerNorm(d_node)
        self.norm_edge = nn.LayerNorm(d_edge)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        h_node: torch.Tensor,
        h_edge: torch.Tensor,
        edge_index: torch.Tensor,
    ):
        """
        Args:
            h_node:     [N, d_node]
            h_edge:     [E, d_edge]
            edge_index: [2, E]
        Returns:
            h_node_new: [N, d_node]
            h_edge_new: [E, d_edge]
        """
        src, dst = edge_index[0], edge_index[1]
        N = h_node.size(0)
        E = edge_index.size(1)

        if E == 0:
            return h_node, h_edge

        # --- Multi-Head Attention ---
        Q = self.W_Q(h_node).view(N, self.n_heads, self.d_k)   # [N, H, d_k]
        K = self.W_K(h_node).view(N, self.n_heads, self.d_k)
        V = self.W_V(h_node).view(N, self.n_heads, self.d_k)
        E_proj = self.W_E(h_edge).view(E, self.n_heads, self.d_k)  # [E, H, d_k]
        E_msg = self.W_E_msg(h_edge).view(E, self.n_heads, self.d_k)

        # GATv2: attention AFTER concatenation (dynamic)
        # score = a^T · LeakyReLU(Q_src + K_dst + E_proj)
        attn_input = Q[src] + K[dst] + E_proj  # [E, H, d_k]
        attn_input = F.leaky_relu(attn_input, 0.2)
        attn_scores = (attn_input * self.attn.unsqueeze(0)).sum(dim=-1)  # [E, H]

        # Softmax over neighbors (for each destination node)
        attn_weights = softmax(attn_scores, index=dst, num_nodes=N)  # [E, H]
        attn_weights = self.dropout(attn_weights)

        # Aggregate: weighted sum of values
        msg = attn_weights.unsqueeze(-1) * (V[src] + E_msg)  # [E, H, d_k]
        msg_flat = msg.view(E, -1)  # [E, d_node]
        h_agg = scatter_sum(msg_flat, dst, dim=0, dim_size=N)  # [N, d_node]

        # Output + Residual + LayerNorm
        h_node_new = self.norm_node(h_node + self.W_O(h_agg))

        # --- Edge Update ---
        edge_hidden = self.edge_mlp_edge(h_edge)
        edge_hidden = edge_hidden + self.edge_mlp_src(h_node_new[src])
        edge_hidden = edge_hidden + self.edge_mlp_dst(h_node_new[dst])
        h_edge_new = self.norm_edge(h_edge + self.edge_mlp_out(self.edge_mlp_act(edge_hidden)))

        return h_node_new, h_edge_new


class ChessGNNEncoder(nn.Module):
    """
    Full GNN encoder: raw graph → embeddings.

    Architecture: InputProjection → EdgeTypeEmbedding → L × EdgeCondGATv2Layer

    Output:
        - node_emb:  [N, d_node]  — per-square embeddings
        - edge_emb:  [E, d_edge]  — per-relation embeddings
        - graph_emb: [B, d_node]  — global graph embedding via attentive readout

    Memory optimization: when use_checkpoint=True, each GNN layer's forward is
    wrapped in torch.utils.checkpoint.checkpoint, trading ~30% extra compute for
    ~6× less activation memory (the #1 VRAM savings in the entire pipeline).
    """

    def __init__(
        self,
        d_raw_node: int = D_RAW_NODE,
        d_raw_edge: int = D_RAW_EDGE,
        d_node: int = 128,
        d_edge: int = 64,
        n_heads: int = 8,
        n_layers: int = 6,
        dropout: float = 0.1,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        self.input_proj = InputProjection(d_raw_node, d_raw_edge, d_node, d_edge)
        self.edge_type_emb = EdgeTypeEmbedding(NUM_EDGE_TYPES, d_edge)

        self.layers = nn.ModuleList([
            EdgeCondGATv2Layer(d_node, d_edge, n_heads, dropout)
            for _ in range(n_layers)
        ])

        # Global readout: attention-weighted mean
        self.readout_attn = nn.Linear(d_node, 1)
        self.use_checkpoint = use_checkpoint

    def _layer_forward(self, layer: EdgeCondGATv2Layer, h_node, h_edge, edge_index):
        """Thin wrapper so torch.utils.checkpoint can re-run the layer forward."""
        return layer(h_node, h_edge, edge_index)

    def encode(
        self,
        x_node: torch.Tensor,
        x_edge: torch.Tensor,
        edge_index: torch.Tensor,
        edge_types: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """GNN layers only — no readout. Used by GameLevelEncoder which
        has its own readout, avoiding a redundant scatter_sum."""
        h_node, h_edge = self.input_proj(x_node, x_edge)
        h_edge = self.edge_type_emb(h_edge, edge_types)

        for layer in self.layers:
            if self.use_checkpoint and self.training:
                h_node, h_edge = torch.utils.checkpoint.checkpoint(
                    self._layer_forward, layer, h_node, h_edge, edge_index,
                    use_reentrant=False,
                )
            else:
                h_node, h_edge = layer(h_node, h_edge, edge_index)
        return h_node, h_edge

    def forward(
        self,
        x_node: torch.Tensor,
        x_edge: torch.Tensor,
        edge_index: torch.Tensor,
        edge_types: torch.Tensor,
        batch: torch.Tensor = None,
    ):
        """
        Args:
            x_node:     [total_nodes, d_raw_node]
            x_edge:     [total_edges, d_raw_edge]
            edge_index: [2, total_edges]
            edge_types: [total_edges] (long)
            batch:      [total_nodes] — batch assignment for PyG batching
        Returns:
            node_emb:  [total_nodes, d_node]
            edge_emb:  [total_edges, d_edge]
            graph_emb: [B, d_node]
        """
        h_node, h_edge = self.encode(x_node, x_edge, edge_index, edge_types)

        # Global graph embedding via attentive readout
        attn_weights = torch.sigmoid(self.readout_attn(h_node))  # [N, 1]
        if batch is not None:
            graph_emb = scatter_sum(attn_weights * h_node, batch, dim=0)
        else:
            graph_emb = (attn_weights * h_node).sum(dim=0, keepdim=True)

        return h_node, h_edge, graph_emb
