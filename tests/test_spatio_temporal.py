"""Tests for Module 3: Spatio-Temporal GNN."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chess
import torch
from chessgnn.graph_representation import board_to_graph, ChessGraph, D_RAW_NODE, D_RAW_EDGE
from chessgnn.gnn_encoder import ChessGNNEncoder
from chessgnn.spatio_temporal import (
    TemporalGraphBuffer,
    TemporalTransformerLayer,
    TemporalFusion,
    SpatioTemporalEncoder,
)


def make_game_sequence(moves_uci, T=8):
    """Play a sequence of UCI moves and return T most recent graphs."""
    board = chess.Board()
    graphs = []
    for uci in moves_uci:
        board.push_uci(uci)
        graphs.append(board_to_graph(board.copy()))
    # Pad or truncate to T
    while len(graphs) < T:
        graphs.insert(0, ChessGraph(
            node_features=torch.zeros(64, D_RAW_NODE),
            edge_index=torch.zeros(2, 0, dtype=torch.long),
            edge_features=torch.zeros(0, D_RAW_EDGE),
            edge_types=torch.zeros(0, dtype=torch.long),
        ))
    return graphs[-T:]


def test_temporal_buffer():
    buffer = TemporalGraphBuffer(temporal_window=4)
    assert len(buffer) == 0

    board = chess.Board()
    for uci in ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"]:
        board.push_uci(uci)
        buffer.push(board_to_graph(board.copy()))

    assert len(buffer) == 4  # maxlen=4, pushed 6 → kept last 4
    stack = buffer.get_temporal_stack()
    assert len(stack) == 4
    for g in stack:
        assert g.node_features.shape == (64, D_RAW_NODE)
    print("[TemporalGraphBuffer] OK — push/evict/get_stack work correctly")

    # Test padding when buffer has fewer than T items
    buffer2 = TemporalGraphBuffer(temporal_window=8)
    buffer2.push(board_to_graph(chess.Board()))
    stack2 = buffer2.get_temporal_stack()
    assert len(stack2) == 8
    # First 7 should be empty (zero features)
    assert stack2[0].edge_index.shape[1] == 0
    print("  Padding for short sequences ✓")


def test_temporal_transformer_layer():
    B, T, N, D = 2, 8, 64, 128
    layer = TemporalTransformerLayer(d_node=D, n_heads=4, T=T, dropout=0.0)
    layer.eval()

    x = torch.randn(B, T, N, D)
    with torch.no_grad():
        out = layer(x)
    assert out.shape == (B, T, N, D), f"Expected {(B, T, N, D)}, got {out.shape}"
    assert torch.isfinite(out).all()
    print(f"[TemporalTransformerLayer] OK — output shape {out.shape}, no NaN/Inf")


def test_temporal_fusion():
    B, T, N, D = 2, 8, 64, 128
    fusion = TemporalFusion(d_node=D, T=T)
    fusion.eval()

    x = torch.randn(B, T, N, D)
    with torch.no_grad():
        out = fusion(x)
    assert out.shape == (B, N, D), f"Expected {(B, N, D)}, got {out.shape}"
    assert torch.isfinite(out).all()
    print(f"[TemporalFusion] OK — output shape {out.shape}")


def test_spatio_temporal_encoder_forward():
    # Create small encoder for speed
    gnn = ChessGNNEncoder(
        d_raw_node=D_RAW_NODE,
        d_raw_edge=D_RAW_EDGE,
        d_node=64,
        d_edge=32,
        n_heads=4,
        n_layers=2,
        dropout=0.0,
    )

    T = 4
    encoder = SpatioTemporalEncoder(
        gnn_encoder=gnn,
        T=T,
        d_node=64,
        n_temporal_layers=2,
        n_temporal_heads=4,
        dropout=0.0,
    )
    encoder.eval()

    # Italian Game opening
    graphs = make_game_sequence(
        ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5"], T=T
    )

    with torch.no_grad():
        h_final, graph_emb = encoder(graphs)

    assert h_final.shape == (1, 64, 64), f"h_final shape: {h_final.shape}"
    assert graph_emb.shape == (1, 64), f"graph_emb shape: {graph_emb.shape}"
    assert torch.isfinite(h_final).all(), "NaN/Inf in h_final"
    assert torch.isfinite(graph_emb).all(), "NaN/Inf in graph_emb"

    print(f"\n[SpatioTemporalEncoder] Forward pass OK")
    print(f"  h_final:   {h_final.shape}")
    print(f"  graph_emb: {graph_emb.shape}")

    total_params = sum(p.numel() for p in encoder.parameters())
    gnn_params = sum(p.numel() for p in gnn.parameters())
    temporal_params = total_params - gnn_params
    print(f"  Total params:    {total_params:,}")
    print(f"  GNN params:      {gnn_params:,}")
    print(f"  Temporal params:  {temporal_params:,}")


def test_spatio_temporal_encoder_gradient():
    gnn = ChessGNNEncoder(d_node=32, d_edge=16, n_heads=4, n_layers=1, dropout=0.0)
    encoder = SpatioTemporalEncoder(
        gnn_encoder=gnn, T=4, d_node=32,
        n_temporal_layers=1, n_temporal_heads=4, dropout=0.0,
    )
    encoder.train()

    graphs = make_game_sequence(["e2e4", "e7e5", "g1f3", "b8c6"], T=4)

    h_final, graph_emb = encoder(graphs)
    # Include both outputs so temporal, merge, readout, and GNN-node paths all get grads.
    loss = graph_emb.sum() + h_final.sum()
    loss.backward()

    # GNN edge_mlp and norm_edge only update edge embeddings, which are intentionally
    # discarded inside SpatioTemporalEncoder (only h_node flows through). Same for
    # gnn.readout_attn which produces the GNN-level graph_emb that is also discarded.
    # These will receive gradients when the full end-to-end model is trained.
    dead_params = {
        n for n in dict(encoder.named_parameters())
        if "edge_mlp" in n or "norm_edge" in n or n.endswith("gnn.readout_attn.weight") or n.endswith("gnn.readout_attn.bias")
    }
    grads = [(n, p.grad is not None) for n, p in encoder.named_parameters()
             if p.requires_grad and n not in dead_params]
    no_grad = [n for n, has in grads if not has]
    assert not no_grad, f"Parameters missing gradients: {no_grad}"
    print(f"\n[Gradient check] {len(grads)} active parameters all have gradients ✓")
    print(f"  (Skipped {len(dead_params)} edge-path params not in this forward graph)")


def test_buffer_with_encoder():
    """End-to-end: play moves into buffer, encode from buffer."""
    gnn = ChessGNNEncoder(d_node=32, d_edge=16, n_heads=4, n_layers=1, dropout=0.0)
    T = 4
    encoder = SpatioTemporalEncoder(
        gnn_encoder=gnn, T=T, d_node=32,
        n_temporal_layers=1, n_temporal_heads=4, dropout=0.0,
    )
    encoder.eval()

    buffer = TemporalGraphBuffer(temporal_window=T)
    board = chess.Board()

    moves = ["e2e4", "e7e5", "d2d4", "e5d4", "d1d4", "b8c6"]
    for uci in moves:
        board.push_uci(uci)
        buffer.push(board_to_graph(board.copy()))

        with torch.no_grad():
            h_final, graph_emb = encoder.encode_from_buffer(buffer)

        assert h_final.shape == (1, 64, 32)
        assert graph_emb.shape == (1, 32)

    print(f"\n[Buffer+Encoder] End-to-end OK — processed {len(moves)} moves incrementally")


if __name__ == "__main__":
    print("=" * 60)
    print("Testing Module 3: Spatio-Temporal GNN")
    print("=" * 60)
    test_temporal_buffer()
    test_temporal_transformer_layer()
    test_temporal_fusion()
    test_spatio_temporal_encoder_forward()
    test_spatio_temporal_encoder_gradient()
    test_buffer_with_encoder()

    print("\n" + "=" * 60)
    print("ALL TESTS PASSED ✓")
    print("=" * 60)
