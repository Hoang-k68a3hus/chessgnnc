"""
Tests for Module 8: Hierarchical Temporal Abstraction
"""
import sys
sys.path.insert(0, 'd:\\app\\chess')

import torch
import chess

from chessgnn import (
    board_to_graph, ChessGNNEncoder,
    ChessDiffPool, GraphUnpool,
    HierarchicalTransition, HierarchicalDreamingEngine,
    PoolToLevel1, PoolToLevel2,
    hierarchical_loss,
    LatentValueNetwork,
)
from chessgnn.graph_representation import D_RAW_NODE, D_RAW_EDGE

# Architecture dims
D_Z, D_S, D_P = 256, 128, 64
D_NODE, D_EDGE = 128, 64
N_NODES = 64          # chess board squares


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_dense_adj(edge_index: torch.Tensor, n: int) -> torch.Tensor:
    """Build a dense [1, n, n] adjacency from edge_index [2, E]."""
    adj = torch.zeros(1, n, n)
    if edge_index.shape[1] > 0:
        adj[0, edge_index[0], edge_index[1]] = 1.0
    return adj


def _encode_board(board: chess.Board | None = None):
    """
    Encode a chess board → projected node/edge embeddings using the GNN encoder.
    Returns h_node [1, 64, D_NODE], h_edge [E, D_EDGE], edge_index [2, E], adj [1, 64, 64].
    """
    if board is None:
        board = chess.Board()
    g = board_to_graph(board)
    encoder = ChessGNNEncoder()
    with torch.no_grad():
        h_node_flat, h_edge, graph_emb = encoder(
            g.node_features,
            g.edge_features,
            g.edge_index,
            g.edge_types,
        )
    h_node = h_node_flat.view(1, 64, D_NODE)
    adj = _make_dense_adj(g.edge_index, N_NODES)
    return h_node, h_edge, g.edge_index, adj, graph_emb  # graph_emb: [1, D_NODE]


def _make_z_sequence(T: int = 10):
    """Fake latent sequence [1, T, D_Z]."""
    return torch.randn(1, T, D_Z)


# ---------------------------------------------------------------------------
# ChessDiffPool
# ---------------------------------------------------------------------------

def test_diffpool_forward():
    """DiffPool 64→16 nodes."""
    pool = ChessDiffPool(d_node=D_NODE, n_input_nodes=64, n_output_nodes=16,
                         n_heads=4, d_edge=D_EDGE)
    h_node, h_edge, edge_index, adj, _ = _encode_board()

    h_coarse, adj_coarse, S, pool_loss = pool(h_node, h_edge, edge_index, adj)

    assert h_coarse.shape == (1, 16, D_NODE), f"Expected [1,16,{D_NODE}], got {h_coarse.shape}"
    assert adj_coarse.shape == (1, 16, 16), f"Expected [1,16,16], got {adj_coarse.shape}"
    assert S.shape == (1, 64, 16),      f"Expected [1,64,16], got {S.shape}"
    assert torch.isfinite(h_coarse).all(), "h_coarse has NaN/Inf"
    assert torch.isfinite(pool_loss), f"pool_loss is {pool_loss}"

    # Assignment sums to 1 per node (softmax)
    assert torch.allclose(S.sum(dim=-1), torch.ones(1, 64), atol=1e-5)

    print(f"[ChessDiffPool 64→16] OK — h_coarse {h_coarse.shape}, "
          f"pool_loss={pool_loss.item():.4f}")


def test_diffpool_gradient():
    """All DiffPool params should receive gradients."""
    pool = ChessDiffPool(d_node=D_NODE, n_input_nodes=64, n_output_nodes=16,
                         n_heads=4, d_edge=D_EDGE)
    h_node, h_edge, edge_index, adj, _ = _encode_board()

    h_coarse, _, _, pool_loss = pool(h_node, h_edge, edge_index, adj)
    (h_coarse.sum() + pool_loss).backward()

    no_grad = [n for n, p in pool.named_parameters() if p.grad is None]
    assert len(no_grad) == 0, f"Params without grad: {no_grad}"
    total = sum(p.numel() for p in pool.parameters())
    print(f"[ChessDiffPool gradient] OK — {total} params, all have grads")


# ---------------------------------------------------------------------------
# GraphUnpool
# ---------------------------------------------------------------------------

def test_unpool_forward():
    """Unpool 16→64 using saved assignment matrix."""
    pool = ChessDiffPool(d_node=D_NODE, n_input_nodes=64, n_output_nodes=16,
                         n_heads=4, d_edge=D_EDGE)
    unpool = GraphUnpool(d_coarse=D_NODE, d_fine=D_NODE)
    h_node, h_edge, edge_index, adj, _ = _encode_board()

    with torch.no_grad():
        h_coarse, _, S, _ = pool(h_node, h_edge, edge_index, adj)
        h_fine = unpool(h_coarse, S)

    assert h_fine.shape == (1, 64, D_NODE), f"Expected [1,64,{D_NODE}], got {h_fine.shape}"
    assert torch.isfinite(h_fine).all()
    print(f"[GraphUnpool 16→64] OK — h_fine {h_fine.shape}")


# ---------------------------------------------------------------------------
# Pool helpers
# ---------------------------------------------------------------------------

def test_pool_level1():
    _, _, _, _, graph_emb = _encode_board()   # [1, D_NODE]
    z = graph_emb
    pool_L1 = PoolToLevel1(d_z=D_NODE, d_s=D_S)
    s = pool_L1(z)
    assert s.shape == (1, D_S)
    assert torch.isfinite(s).all()
    print(f"[PoolToLevel1] OK — z{z.shape} → s{s.shape}")


def test_pool_level2():
    s = torch.randn(2, D_S)
    pool_L2 = PoolToLevel2(d_s=D_S, d_p=D_P)
    p = pool_L2(s)
    assert p.shape == (2, D_P)
    assert torch.isfinite(p).all()
    print(f"[PoolToLevel2] OK — s{s.shape} → p{p.shape}")


# ---------------------------------------------------------------------------
# HierarchicalTransition
# ---------------------------------------------------------------------------

def test_transition_L0():
    """L0 without context."""
    trans = HierarchicalTransition(d_z=D_Z, d_s=D_S, d_p=D_P)
    z = torch.randn(2, D_Z)
    z_next, mu, logvar = trans.forward_L0(z)
    assert z_next.shape == (2, D_Z)
    assert torch.isfinite(z_next).all()
    print(f"[HierarchicalTransition L0] OK")


def test_transition_L0_with_context():
    """L0 with strategic context."""
    trans = HierarchicalTransition(d_z=D_Z, d_s=D_S, d_p=D_P)
    z = torch.randn(2, D_Z)
    s = torch.randn(2, D_S)
    z_next, _, _ = trans.forward_L0(z, s_context=s)
    assert z_next.shape == (2, D_Z)
    assert torch.isfinite(z_next).all()
    print(f"[HierarchicalTransition L0+context] OK")


def test_transition_L1():
    """L1 with and without context."""
    trans = HierarchicalTransition(d_z=D_Z, d_s=D_S, d_p=D_P)
    s = torch.randn(2, D_S)
    p = torch.randn(2, D_P)
    z = torch.randn(2, D_Z)

    s1 = trans.forward_L1(s)
    s2 = trans.forward_L1(s, p_context=p, z_summary=z)

    assert s1.shape == (2, D_S)
    assert s2.shape == (2, D_S)
    assert not torch.allclose(s1, s2, atol=1e-4), "Context should change output"
    print(f"[HierarchicalTransition L1] OK")


def test_transition_L2():
    """L2 with and without summary."""
    trans = HierarchicalTransition(d_z=D_Z, d_s=D_S, d_p=D_P)
    p = torch.randn(2, D_P)
    s = torch.randn(2, D_S)

    p1 = trans.forward_L2(p)
    p2 = trans.forward_L2(p, s_summary=s)

    assert p1.shape == (2, D_P)
    assert p2.shape == (2, D_P)
    assert not torch.allclose(p1, p2, atol=1e-4), "Summary should change output"
    print(f"[HierarchicalTransition L2] OK")


def test_transition_gradient():
    """All three levels should pass gradients."""
    trans = HierarchicalTransition(d_z=D_Z, d_s=D_S, d_p=D_P)
    z = torch.randn(1, D_Z)
    s = torch.randn(1, D_S)
    p = torch.randn(1, D_P)

    z_next, mu, logvar = trans.forward_L0(z, s_context=s)
    s_next = trans.forward_L1(s, p_context=p, z_summary=z)   # exercise bu_L0_to_L1
    p_next = trans.forward_L2(p, s_summary=s)

    (z_next.sum() + s_next.sum() + p_next.sum() + mu.sum() + logvar.sum()).backward()

    no_grad = [n for n, p in trans.named_parameters() if p.grad is None]
    assert len(no_grad) == 0, f"Params without grad: {no_grad}"
    total = sum(p.numel() for p in trans.parameters())
    print(f"[HierarchicalTransition gradient] OK — {total} params, all have grads")


# ---------------------------------------------------------------------------
# HierarchicalDreamingEngine
# ---------------------------------------------------------------------------

def test_dreaming_engine():
    """Dream engine should return correct structure."""
    transitions = HierarchicalTransition(d_z=D_Z, d_s=D_S, d_p=D_P)
    pool_L1 = PoolToLevel1(d_z=D_Z, d_s=D_S)
    pool_L2 = PoolToLevel2(d_s=D_S, d_p=D_P)
    unpool  = GraphUnpool(d_coarse=D_S, d_fine=D_Z)
    # Value net expects [B, D_S] at L1 level
    value_net = LatentValueNetwork(d_z=D_S)

    engine = HierarchicalDreamingEngine(
        transitions=transitions,
        pool_L1=pool_L1,
        pool_L2=pool_L2,
        unpool=unpool,
        value_net=value_net,
    )

    z_start = torch.randn(1, D_Z)
    result = engine.dream(z_start, n_L2_steps=3, n_L1_steps=5,
                          detail_depth=3, critical_threshold=0.0)  # threshold=0 forces critical

    assert 'phase_plan' in result
    assert 'strategic_plan' in result
    assert 'strategic_values' in result
    assert 'critical_moments' in result
    assert 'tactical_details' in result

    # Shapes
    assert len(result['phase_plan']) == 4       # initial + 3 steps
    assert len(result['strategic_plan']) == 6   # initial + 5 steps

    # All tensors finite
    for p in result['phase_plan']:
        assert torch.isfinite(p).all()
    for s in result['strategic_plan']:
        assert torch.isfinite(s).all()

    # Tactical details
    for idx, detail in result['tactical_details'].items():
        for z in detail['z_trajectory']:
            assert torch.isfinite(z).all(), f"NaN in tactical traj at step {idx}"

    print(f"[HierarchicalDreamingEngine] OK — "
          f"{len(result['phase_plan'])} L2 steps, "
          f"{len(result['strategic_plan'])} L1 steps, "
          f"critical={result['critical_moments']}, "
          f"tactical keys={list(result['tactical_details'].keys())}")


# ---------------------------------------------------------------------------
# hierarchical_loss
# ---------------------------------------------------------------------------

def test_hierarchical_loss_shapes():
    """hierarchical_loss returns finite losses for all levels."""
    transitions = HierarchicalTransition(d_z=D_Z, d_s=D_S, d_p=D_P)
    pool_L1 = PoolToLevel1(d_z=D_Z, d_s=D_S)
    pool_L2 = PoolToLevel2(d_s=D_S, d_p=D_P)

    # T=22 allows stride_L1=6 and stride_L2=20
    z_seq = torch.randn(2, 22, D_Z)

    total, losses = hierarchical_loss(
        transitions, pool_L1, pool_L2, z_seq,
        stride_L1=6, stride_L2=20,
    )

    assert torch.isfinite(total), f"Total loss: {total}"
    for k, v in losses.items():
        assert torch.isfinite(v), f"Loss '{k}' is {v}"
        print(f"  {k} = {v.item():.4f}")

    print(f"[hierarchical_loss shapes] OK — total={total.item():.4f}")


def test_hierarchical_loss_gradient():
    """All transition + pool params receive gradients from hierarchical_loss."""
    transitions = HierarchicalTransition(d_z=D_Z, d_s=D_S, d_p=D_P)
    pool_L1 = PoolToLevel1(d_z=D_Z, d_s=D_S)
    pool_L2 = PoolToLevel2(d_s=D_S, d_p=D_P)

    z_seq = torch.randn(2, 22, D_Z)
    total, _ = hierarchical_loss(transitions, pool_L1, pool_L2, z_seq)
    total.backward()

    for module_name, module in [('transitions', transitions),
                                 ('pool_L1', pool_L1),
                                 ('pool_L2', pool_L2)]:
        no_grad = []
        for n, p in module.named_parameters():
            if p.grad is None:
                no_grad.append(n)
        assert len(no_grad) == 0, f"{module_name}: params without grad: {no_grad}"
        total_p = sum(p.numel() for p in module.parameters())
        print(f"  {module_name}: all {total_p} params have grads ✓")

    print(f"[hierarchical_loss gradient] OK — all params trained ✓")


def test_hierarchical_loss_short_sequence():
    """With T < stride sizes, L1/L2 losses fall back to default (no crash)."""
    transitions = HierarchicalTransition(d_z=D_Z, d_s=D_S, d_p=D_P)
    pool_L1 = PoolToLevel1(d_z=D_Z, d_s=D_S)
    pool_L2 = PoolToLevel2(d_s=D_S, d_p=D_P)

    z_seq = torch.randn(1, 5, D_Z)   # T=5 < stride_L2=20, so L2/consistency get 0 steps
    total, losses = hierarchical_loss(transitions, pool_L1, pool_L2, z_seq)
    assert torch.isfinite(total)
    print(f"[hierarchical_loss short seq] OK — losses: "
          f"{ {k: f'{v.item():.4f}' for k, v in losses.items()} }")


# ---------------------------------------------------------------------------
# Run all
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    tests = [
        test_diffpool_forward,
        test_diffpool_gradient,
        test_unpool_forward,
        test_pool_level1,
        test_pool_level2,
        test_transition_L0,
        test_transition_L0_with_context,
        test_transition_L1,
        test_transition_L2,
        test_transition_gradient,
        test_dreaming_engine,
        test_hierarchical_loss_shapes,
        test_hierarchical_loss_gradient,
        test_hierarchical_loss_short_sequence,
    ]

    failed = []
    for t in tests:
        try:
            t()
        except Exception as e:
            import traceback
            print(f"[FAIL] {t.__name__}: {e}")
            traceback.print_exc()
            failed.append(t.__name__)

    print()
    if failed:
        print(f"FAILED: {failed}")
    else:
        print("ALL TESTS PASSED ✓")
