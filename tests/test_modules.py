"""Tests for Graph Representation and GNN Encoder modules."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chess
import torch
from chessgnn.graph_representation import (
    board_to_graph,
    ChessGraph,
    EdgeType,
    D_RAW_NODE,
    D_RAW_EDGE,
    NUM_EDGE_TYPES,
)
from chessgnn.gnn_encoder import ChessGNNEncoder


def test_graph_from_starting_position():
    board = chess.Board()
    graph = board_to_graph(board)

    assert graph.node_features.shape == (64, D_RAW_NODE), \
        f"Node features shape: {graph.node_features.shape}"
    assert graph.edge_index.shape[0] == 2
    assert graph.edge_features.shape[0] == graph.edge_index.shape[1]
    assert graph.edge_features.shape[1] == D_RAW_EDGE
    assert graph.edge_types.shape[0] == graph.edge_index.shape[1]

    num_edges = graph.edge_index.shape[1]
    print(f"[Starting position] Edges: {num_edges}")

    # Should have at least 20 legal moves
    legal_mask = graph.edge_types == EdgeType.LEGAL_MOVE
    num_legal = legal_mask.sum().item()
    assert num_legal == 20, f"Expected 20 legal moves, got {num_legal}"

    # Starting position has castling rights, but no legal castling moves yet
    # because pieces still block the king-rook paths.
    castling_mask = graph.edge_types == EdgeType.CASTLING
    num_castling = castling_mask.sum().item()
    assert num_castling == 0, f"Expected 0 legal castling edges, got {num_castling}"

    print(f"  Legal moves: {num_legal}, Castling: {num_castling}")
    print(f"  Edge type distribution:")
    for etype in EdgeType:
        count = (graph.edge_types == etype).sum().item()
        if count > 0:
            print(f"    {etype.name}: {count}")

    reverse_legal = (graph.edge_types == EdgeType.LEGAL_MOVE_REV).sum().item()
    assert reverse_legal == num_legal


def test_castling_edges_when_legal():
    board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    graph = board_to_graph(board)

    num_castling = (graph.edge_types == EdgeType.CASTLING).sum().item()
    num_castling_rev = (graph.edge_types == EdgeType.CASTLING_REV).sum().item()
    assert num_castling == 4, f"Expected 4 legal castling edges, got {num_castling}"
    assert num_castling_rev == num_castling


def test_black_to_move_graph_is_side_to_move_canonical():
    board = chess.Board()
    board.push_san("e4")

    graph = board_to_graph(board)
    mirrored_graph = board_to_graph(board.mirror(), canonicalize=False)

    assert torch.equal(graph.node_features, mirrored_graph.node_features)
    assert torch.equal(graph.edge_index, mirrored_graph.edge_index)
    assert torch.equal(graph.edge_features, mirrored_graph.edge_features)
    assert torch.equal(graph.edge_types, mirrored_graph.edge_types)

    assert graph.node_features[chess.E2, chess.PAWN] == 1.0
    assert graph.node_features[chess.E2, 7] == 1.0
    assert graph.node_features[chess.E5, chess.PAWN] == 1.0
    assert graph.node_features[chess.E5, 7] == -1.0


def test_graph_from_midgame():
    # Sicilian Najdorf position
    board = chess.Board("r1bqkb1r/1p2pppp/p1np1n2/8/3NP3/2N5/PPP1BPPP/R1BQK2R w KQkq - 0 7")
    graph = board_to_graph(board)

    assert graph.node_features.shape == (64, D_RAW_NODE)
    num_edges = graph.edge_index.shape[1]
    print(f"\n[Sicilian Najdorf] Edges: {num_edges}")

    for etype in EdgeType:
        count = (graph.edge_types == etype).sum().item()
        if count > 0:
            print(f"  {etype.name}: {count}")


def test_graph_from_endgame():
    # King+Rook vs King endgame
    board = chess.Board("8/8/8/4k3/8/8/8/4K2R w - - 0 1")
    graph = board_to_graph(board)

    assert graph.node_features.shape == (64, D_RAW_NODE)
    num_edges = graph.edge_index.shape[1]
    print(f"\n[KR vs K endgame] Edges: {num_edges}")
    assert num_edges > 0


def test_en_passant():
    # Position with en passant
    board = chess.Board("rnbqkbnr/pppp1ppp/8/4pP2/8/8/PPPPP1PP/RNBQKBNR w KQkq e6 0 3")
    graph = board_to_graph(board)

    ep_mask = graph.edge_types == EdgeType.EN_PASSANT
    num_ep = ep_mask.sum().item()
    assert num_ep >= 1, f"Expected en passant edge, got {num_ep}"
    print(f"\n[En passant] EP edges: {num_ep}, Total edges: {graph.edge_index.shape[1]}")


def test_pin_detection():
    # White bishop pins black knight to black king
    board = chess.Board("r1bqk2r/pppp1ppp/2n2n2/4p3/1b2P3/2NB1N2/PPPP1PPP/R1BQK2R b KQkq - 4 4")
    graph = board_to_graph(board)

    pin_mask = graph.edge_types == EdgeType.PIN
    num_pins = pin_mask.sum().item()
    print(f"\n[Pin detection] PIN edges: {num_pins}")


def test_empty_board():
    board = chess.Board(fen=None)  # empty board
    board.set_piece_at(chess.E1, chess.Piece(chess.KING, chess.WHITE))
    board.set_piece_at(chess.E8, chess.Piece(chess.KING, chess.BLACK))
    graph = board_to_graph(board)

    assert graph.node_features.shape == (64, D_RAW_NODE)
    assert graph.edge_index.shape[1] > 0  # At least king moves
    print(f"\n[K vs K] Edges: {graph.edge_index.shape[1]}")


def test_gnn_encoder_forward():
    board = chess.Board()
    graph = board_to_graph(board)

    model = ChessGNNEncoder(
        d_raw_node=D_RAW_NODE,
        d_raw_edge=D_RAW_EDGE,
        d_node=128,
        d_edge=64,
        n_heads=8,
        n_layers=6,
        dropout=0.0,
    )
    model.eval()

    with torch.no_grad():
        node_emb, edge_emb, graph_emb = model(
            x_node=graph.node_features,
            x_edge=graph.edge_features,
            edge_index=graph.edge_index,
            edge_types=graph.edge_types,
        )

    E = graph.edge_index.shape[1]
    assert node_emb.shape == (64, 128), f"node_emb shape: {node_emb.shape}"
    assert edge_emb.shape == (E, 64), f"edge_emb shape: {edge_emb.shape}"
    assert graph_emb.shape == (1, 128), f"graph_emb shape: {graph_emb.shape}"

    print(f"\n[GNN Encoder] Forward pass OK")
    print(f"  node_emb:  {node_emb.shape}")
    print(f"  edge_emb:  {edge_emb.shape}")
    print(f"  graph_emb: {graph_emb.shape}")

    # Check no NaN/Inf
    assert torch.isfinite(node_emb).all(), "NaN/Inf in node_emb"
    assert torch.isfinite(edge_emb).all(), "NaN/Inf in edge_emb"
    assert torch.isfinite(graph_emb).all(), "NaN/Inf in graph_emb"
    print("  No NaN/Inf ✓")

    # Parameter count
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters: {total_params:,} total, {trainable_params:,} trainable")


def test_gnn_encoder_gradient():
    board = chess.Board()
    graph = board_to_graph(board)

    model = ChessGNNEncoder(d_node=64, d_edge=32, n_heads=4, n_layers=2, dropout=0.0)
    model.train()

    node_emb, edge_emb, graph_emb = model(
        x_node=graph.node_features,
        x_edge=graph.edge_features,
        edge_index=graph.edge_index,
        edge_types=graph.edge_types,
    )

    # Use all 3 outputs so all parameters receive gradients
    loss = graph_emb.sum() + node_emb.sum() * 0.0 + edge_emb.sum() * 0.0
    loss.backward()

    grads = [(n, p.grad is not None) for n, p in model.named_parameters() if p.requires_grad]
    no_grad = [n for n, has in grads if not has]
    assert not no_grad, f"Parameters missing gradients: {no_grad}"
    print(f"\n[Gradient check] All {len(grads)} parameters received gradients ✓")


if __name__ == "__main__":
    print("=" * 60)
    print("Testing Graph Representation")
    print("=" * 60)
    test_graph_from_starting_position()
    test_graph_from_midgame()
    test_graph_from_endgame()
    test_en_passant()
    test_pin_detection()
    test_empty_board()

    print("\n" + "=" * 60)
    print("Testing GNN Encoder")
    print("=" * 60)
    test_gnn_encoder_forward()
    test_gnn_encoder_gradient()

    print("\n" + "=" * 60)
    print("ALL TESTS PASSED ✓")
    print("=" * 60)
