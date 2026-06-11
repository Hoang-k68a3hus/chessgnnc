"""
Tests for Module 6: EBM Legality Correction
"""
import sys
sys.path.insert(0, 'd:\\app\\chess')

import torch
import chess

from chessgnn import (
    board_to_graph, ChessGNNEncoder, InputProjection, EdgeTypeEmbedding,
    ChessEBM, ComposableEBM, ChessRuleValidator,
    LegalityPipeline, EBMBatch,
    langevin_correction, contrastive_divergence_loss,
)
from chessgnn.graph_representation import D_RAW_NODE, D_RAW_EDGE, NUM_EDGE_TYPES

D_NODE, D_EDGE = 128, 64


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_embeddings(board: chess.Board | None = None):
    """Return projected node/edge embeddings + edge_index for a chess position."""
    if board is None:
        board = chess.Board()

    g = board_to_graph(board)
    node_feat = g.node_features.unsqueeze(0)        # [1, 64, 23]
    edge_feat  = g.edge_features                    # [E, 24]
    edge_index = g.edge_index                       # [2, E]
    edge_types = g.edge_types                       # [E]

    proj = InputProjection(D_RAW_NODE, D_RAW_EDGE, D_NODE, D_EDGE)
    type_emb = EdgeTypeEmbedding(NUM_EDGE_TYPES, D_EDGE)

    with torch.no_grad():
        h_node, h_edge = proj(node_feat, edge_feat)
        h_edge = type_emb(h_edge, edge_types)

    return h_node, h_edge, edge_index


def _make_neg_embeddings():
    """Slightly perturb embeddings to simulate an illegal position."""
    h_node, h_edge, edge_index = _make_embeddings()
    h_node_neg = h_node + 2.0 * torch.randn_like(h_node)
    h_edge_neg = h_edge + 2.0 * torch.randn_like(h_edge)
    return h_node_neg, h_edge_neg, edge_index


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_chess_ebm_forward():
    """EBM should produce a scalar energy [B, 1] for a chess graph."""
    ebm = ChessEBM(d_node=D_NODE, d_edge=D_EDGE, n_layers=3, n_heads=4)
    h_node, h_edge, edge_index = _make_embeddings()

    energy = ebm(h_node, h_edge, edge_index)
    assert energy.shape == (1, 1), f"Expected [1,1], got {energy.shape}"
    assert torch.isfinite(energy).all(), "Energy contains NaN/Inf"
    print(f"[ChessEBM forward] OK — energy={energy.item():.4f}")


def test_chess_ebm_batch():
    """EBM must handle batch size > 1."""
    ebm = ChessEBM(d_node=D_NODE, d_edge=D_EDGE)
    h_node, h_edge, edge_index = _make_embeddings()

    # Batch of 3
    B = 3
    h_node_b = h_node.expand(B, -1, -1)            # [3, 64, 128]

    E = h_edge.shape[0]
    h_edge_b = h_edge.unsqueeze(0).expand(B, E, D_EDGE).reshape(B * E, D_EDGE)
    # Build batched edge_index for B graphs (each E edges)
    offsets = torch.arange(B).repeat_interleave(E) * 64
    src = edge_index[0].repeat(B) + offsets
    dst = edge_index[1].repeat(B) + offsets
    ei_b = torch.stack([src, dst])

    energy = ebm(h_node_b, h_edge_b, ei_b)
    assert energy.shape == (B, 1), f"Expected [{B},1], got {energy.shape}"
    assert torch.isfinite(energy).all()
    print(f"[ChessEBM batch] OK — energies {energy.squeeze().tolist()}")


def test_ebm_gradient_flow():
    """All EBM parameters must receive gradients."""
    ebm = ChessEBM(d_node=D_NODE, d_edge=D_EDGE, n_layers=3, n_heads=4)
    h_node, h_edge, edge_index = _make_embeddings()

    energy = ebm(h_node, h_edge, edge_index)
    energy.sum().backward()

    no_grad = [n for n, p in ebm.named_parameters() if p.grad is None]
    assert len(no_grad) == 0, f"Params without grad: {no_grad}"
    total = sum(p.numel() for p in ebm.parameters())
    print(f"[EBM gradient] OK — all {sum(1 for _ in ebm.parameters())} params have grads, total {total} params")


def test_composable_ebm():
    """ComposableEBM sums multiple energy functions with learnable weights."""
    ebm1 = ChessEBM(d_node=D_NODE, d_edge=D_EDGE, n_layers=2)
    ebm2 = ChessEBM(d_node=D_NODE, d_edge=D_EDGE, n_layers=2)
    comp = ComposableEBM([ebm1, ebm2], weights=[1.0, 0.5])

    h_node, h_edge, edge_index = _make_embeddings()
    energy = comp(h_node, h_edge, edge_index)
    assert energy.shape == (1, 1)
    assert torch.isfinite(energy).all()
    print(f"[ComposableEBM] OK — combined energy={energy.item():.4f}")


def test_langevin_correction():
    """Langevin dynamics must return finite embeddings without modifying originals."""
    ebm = ChessEBM(d_node=D_NODE, d_edge=D_EDGE)
    h_node, h_edge, edge_index = _make_embeddings()
    h_node_orig = h_node.clone()

    h_node_c, h_edge_c = langevin_correction(
        ebm, h_node, h_edge, edge_index,
        n_steps=5, step_size=0.005, noise_scale=0.002,
    )

    assert h_node_c.shape == h_node.shape
    assert h_edge_c.shape == h_edge.shape
    assert torch.isfinite(h_node_c).all(), "h_node_c has NaN/Inf"
    assert torch.isfinite(h_edge_c).all(), "h_edge_c has NaN/Inf"

    # Originals must be unchanged (detach + clone inside)
    assert torch.allclose(h_node, h_node_orig), "Input h_node was modified in-place"

    # Corrected output should differ from input
    diff = (h_node_c - h_node).abs().mean().item()
    assert diff > 0, "Langevin made no change"
    print(f"[Langevin correction] OK — mean delta={diff:.5f}")


def test_contrastive_divergence_loss():
    """CD loss: E(illegal) > E(legal) after proper gradient."""
    ebm = ChessEBM(d_node=D_NODE, d_edge=D_EDGE)
    h_node_p, h_edge_p, edge_index = _make_embeddings()
    h_node_n, h_edge_n, _ = _make_neg_embeddings()

    pos = EBMBatch(h_node_p, h_edge_p, edge_index)
    neg = EBMBatch(h_node_n, h_edge_n, edge_index)

    loss, info = contrastive_divergence_loss(ebm, pos, neg, margin=1.0, reg_weight=0.01)

    assert torch.isfinite(loss), f"Loss is {loss}"
    assert loss.item() >= 0
    loss.backward()

    n_with_grad = sum(1 for p in ebm.parameters() if p.grad is not None)
    total_params = sum(1 for _ in ebm.parameters())
    assert n_with_grad == total_params, f"Only {n_with_grad}/{total_params} params got grad"

    print(f"[CD Loss] OK — loss={info['loss']:.4f}, "
          f"E_pos={info['E_pos_mean']:.3f}, E_neg={info['E_neg_mean']:.3f}, "
          f"gap={info['energy_gap']:.3f}")


def test_rule_validator_legal():
    """Validator must accept the starting position."""
    validator = ChessRuleValidator()
    board = chess.Board()
    g = board_to_graph(board)

    # Build node_logits from raw features (piece-type one-hot + color)
    node_logits = g.node_features  # [64, 23] — first 8 dims = type+color
    is_valid, violations = validator.validate(node_logits)
    assert is_valid, f"Starting position flagged as illegal: {violations}"
    print(f"[RuleValidator legal] OK — starting pos is valid")


def test_rule_validator_illegal_pawn_rank1():
    """Validator must catch a pawn on rank 1."""
    validator = ChessRuleValidator()
    board = chess.Board()
    g = board_to_graph(board)
    node_logits = g.node_features.clone()  # [64, 23]

    # Place a white pawn on a1 (square 0, rank 0)
    # node_features: [empty(1), P(1), N(1), B(1), R(1), Q(1), K(1), color(1), ...]
    # White pawn: type_idx=1, color>0
    node_logits[0, :7] = torch.tensor([0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0])  # P
    node_logits[0, 7]  = 1.0   # white

    is_valid, violations = validator.validate(node_logits)
    assert not is_valid, "Should have caught pawn on rank 1"
    assert any("Pawn" in v and "rank 1" in v for v in violations), violations
    print(f"[RuleValidator illegal pawn] OK — caught: {violations[0]}")


def test_rule_validator_missing_king():
    """Validator must catch missing white king."""
    validator = ChessRuleValidator()
    board = chess.Board()
    g = board_to_graph(board)
    node_logits = g.node_features.clone()  # [64, 23]

    # Find white king square (e1 = square 4) and set it to empty
    node_logits[4, :7] = torch.tensor([10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])  # empty

    is_valid, violations = validator.validate(node_logits)
    assert not is_valid
    assert any("king" in v.lower() for v in violations), violations
    print(f"[RuleValidator missing king] OK — caught: {violations[0]}")


def test_legality_pipeline():
    """Full pipeline must return finite corrected embeddings."""
    ebm = ChessEBM(d_node=D_NODE, d_edge=D_EDGE)
    validator = ChessRuleValidator()
    pipeline = LegalityPipeline(ebm, validator, max_retries=2)

    h_node, h_edge, edge_index = _make_embeddings()
    g = board_to_graph(chess.Board())

    h_node_c, h_edge_c, is_valid, n_retries = pipeline.correct(
        h_node, h_edge, edge_index,
        node_logits=g.node_features,
    )

    assert h_node_c.shape == h_node.shape
    assert h_edge_c.shape == h_edge.shape
    assert torch.isfinite(h_node_c).all()
    assert torch.isfinite(h_edge_c).all()
    print(f"[LegalityPipeline] OK — valid={is_valid}, retries={n_retries}")


def test_energy_gap_direction():
    """After some training steps, E(negative) should start exceeding E(positive)."""
    ebm = ChessEBM(d_node=D_NODE, d_edge=D_EDGE)
    opt = torch.optim.Adam(ebm.parameters(), lr=1e-3)

    h_node_p, h_edge_p, edge_index = _make_embeddings()
    h_node_n, h_edge_n, _ = _make_neg_embeddings()

    pos = EBMBatch(h_node_p, h_edge_p, edge_index)
    neg = EBMBatch(h_node_n, h_edge_n, edge_index)

    gaps = []
    for _ in range(30):
        opt.zero_grad()
        loss, info = contrastive_divergence_loss(ebm, pos, neg)
        loss.backward()
        opt.step()
        gaps.append(info['energy_gap'])  # E_neg - E_pos

    # The gap (E_neg - E_pos) should stay clearly positive — energy is separating classes
    first_gap = sum(gaps[:5]) / 5
    last_gap  = sum(gaps[-5:]) / 5
    mean_gap  = sum(gaps) / len(gaps)
    assert mean_gap > 0, f"Mean energy gap not positive: {mean_gap:.3f}"
    print(f"[Energy gap training] OK — gap {first_gap:.3f} → {last_gap:.3f} (mean {mean_gap:.3f})")


# ---------------------------------------------------------------------------
# Run all
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    tests = [
        test_chess_ebm_forward,
        test_chess_ebm_batch,
        test_ebm_gradient_flow,
        test_composable_ebm,
        test_langevin_correction,
        test_contrastive_divergence_loss,
        test_rule_validator_legal,
        test_rule_validator_illegal_pawn_rank1,
        test_rule_validator_missing_king,
        test_legality_pipeline,
        test_energy_gap_direction,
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
