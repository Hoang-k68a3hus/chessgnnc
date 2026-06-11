"""Tests for Module 4: World Model — Graph VAE."""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chess
import torch
import torch.nn.functional as F
from chessgnn.graph_representation import board_to_graph, ChessGraph, D_RAW_NODE, D_RAW_EDGE, NUM_EDGE_TYPES
from chessgnn.gnn_encoder import ChessGNNEncoder
from chessgnn.spatio_temporal import SpatioTemporalEncoder
from chessgnn.world_model_vae import (
    GraphVAEEncoder, GraphVAEDecoder, LatentTransitionModel,
    ValueHead, PolicyHead, GraphVAE,
    vae_kl_loss, reconstruction_loss, transition_loss, kl_weight_schedule,
)


# ── Helpers ──────────────────────────────────────────────────────────────────

D_NODE = 32          # small for tests
D_EDGE = 16
D_Z = 64
T = 4


def _make_st_encoder():
    gnn = ChessGNNEncoder(d_node=D_NODE, d_edge=D_EDGE, n_heads=4, n_layers=1, dropout=0.0)
    return SpatioTemporalEncoder(
        gnn_encoder=gnn, T=T, d_node=D_NODE,
        n_temporal_layers=1, n_temporal_heads=4, dropout=0.0,
    )


def _make_game_sequence(moves, T=T):
    board = chess.Board()
    graphs = []
    for uci in moves:
        board.push_uci(uci)
        graphs.append(board_to_graph(board))
    while len(graphs) < T:
        graphs.insert(0, board_to_graph(chess.Board()))
    return graphs[-T:]


def _make_two_sequences():
    """Return (current_sequence, next_sequence) for transition training."""
    moves = ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4"]
    # Both sequences are built by replaying from the start
    seq1 = _make_game_sequence(moves[:4], T)   # after 4 moves
    seq2 = _make_game_sequence(moves[:5], T)   # after 5 moves (one step ahead)
    return seq1, seq2


# ── Encoder Tests ────────────────────────────────────────────────────────────

def test_vae_encoder():
    st_enc = _make_st_encoder()
    encoder = GraphVAEEncoder(st_enc, d_graph=D_NODE, d_z=D_Z)
    encoder.eval()

    graphs = _make_game_sequence(["e2e4", "e7e5", "g1f3", "b8c6"])

    with torch.no_grad():
        mu, logvar, h_node = encoder(graphs)

    assert mu.shape == (1, D_Z), f"mu shape: {mu.shape}"
    assert logvar.shape == (1, D_Z), f"logvar shape: {logvar.shape}"
    assert h_node.shape == (1, 64, D_NODE), f"h_node shape: {h_node.shape}"
    assert torch.isfinite(mu).all() and torch.isfinite(logvar).all()

    z = GraphVAEEncoder.reparameterize(mu, logvar)
    assert z.shape == (1, D_Z)
    print(f"[VAE Encoder] OK — mu {mu.shape}, logvar {logvar.shape}, z {z.shape}")


# ── Decoder Tests ────────────────────────────────────────────────────────────

def test_vae_decoder():
    decoder = GraphVAEDecoder(d_z=D_Z, d_node=D_NODE, n_refine_layers=1)
    decoder.eval()

    z = torch.randn(2, D_Z)
    top_k = 100

    with torch.no_grad():
        out = decoder(z, top_k_edges=top_k)

    assert out["node_logits"].shape == (2, 64, D_RAW_NODE)
    assert out["edge_scores"].shape == (2, 64, 64)
    assert out["edge_index_src"].shape == (2, top_k)
    assert out["edge_index_dst"].shape == (2, top_k)
    assert out["edge_type_logits"].shape == (2, top_k, NUM_EDGE_TYPES)
    assert out["edge_features"].shape == (2, top_k, D_RAW_EDGE)

    for k, v in out.items():
        assert torch.isfinite(v).all(), f"NaN/Inf in {k}"

    print(f"[VAE Decoder] OK — node {out['node_logits'].shape}, "
          f"edges {out['edge_type_logits'].shape}")


# ── Transition Model Tests ───────────────────────────────────────────────────

def test_transition_model():
    model = LatentTransitionModel(d_z=D_Z, d_hidden=128)
    model.eval()

    z = torch.randn(3, D_Z)

    with torch.no_grad():
        z_next, mu, logvar = model(z)

    assert z_next.shape == (3, D_Z)
    assert mu.shape == (3, D_Z)
    assert logvar.shape == (3, D_Z)
    assert torch.isfinite(z_next).all()
    print(f"[Transition Model] OK — z_next {z_next.shape}")


def test_transition_dream():
    model = LatentTransitionModel(d_z=D_Z, d_hidden=128)
    model.eval()

    z = torch.randn(2, D_Z)

    trajectory = model.dream(z, n_steps=5)
    assert trajectory.shape == (6, 2, D_Z)  # n_steps+1
    assert torch.isfinite(trajectory).all()
    print(f"[Dream Trajectory] OK — {trajectory.shape} (6 steps × 2 batch × {D_Z}d)")


# ── Value & Policy Head Tests ────────────────────────────────────────────────

def test_value_head():
    head = ValueHead(d_z=D_Z)
    head.eval()

    z = torch.randn(4, D_Z)
    with torch.no_grad():
        v = head(z)

    assert v.shape == (4, 1)
    assert (v >= -1).all() and (v <= 1).all(), "Value out of [-1,1]"
    print(f"[Value Head] OK — values: {v.squeeze().tolist()}")


def test_policy_head():
    head = PolicyHead(d_z=D_Z, d_node=D_NODE)
    head.eval()

    z = torch.randn(2, D_Z)
    h_node = torch.randn(2, 64, D_NODE)
    mask = torch.zeros(2, 64, 64)
    # Fake some legal moves
    mask[0, 12, 28] = 1  # e2→e4
    mask[0, 6, 21] = 1   # g1→f3
    mask[1, 52, 36] = 1  # e7→e5

    with torch.no_grad():
        logits = head(z, h_node, mask)

    assert logits.shape == (2, 64, 64)
    # Convert logits to probabilities and check they sum to ~1
    probs = F.softmax(logits.view(2, -1), dim=-1).view(2, 64, 64)
    for b in range(2):
        total = probs[b].sum().item()
        assert abs(total - 1.0) < 1e-5, f"Batch {b}: probs sum to {total}"

    print(f"[Policy Head] OK — logits masked, softmax sums to 1.0 per batch ✓")


# ── Loss Functions ───────────────────────────────────────────────────────────

def test_kl_loss():
    mu = torch.randn(4, D_Z)
    logvar = torch.randn(4, D_Z)

    kl = vae_kl_loss(mu, logvar)
    assert kl.shape == ()
    assert kl.item() >= 0, f"KL should be non-negative, got {kl.item()}"

    # KL(N(0,I) || N(0,I)) ≈ 0
    kl_zero = vae_kl_loss(torch.zeros(4, D_Z), torch.zeros(4, D_Z))
    assert kl_zero.item() < 0.01, f"KL(0,0) should be ~0, got {kl_zero.item()}"
    print(f"[KL Loss] OK — KL={kl.item():.4f}, KL(0,0)={kl_zero.item():.6f}")


def test_reconstruction_loss():
    decoder = GraphVAEDecoder(d_z=D_Z, d_node=D_NODE, n_refine_layers=1)
    z = torch.randn(1, D_Z)
    decoded = decoder(z, top_k_edges=50)

    target_nodes = torch.randn(1, 64, D_RAW_NODE)
    # Make piece_type one-hot for valid CE target
    target_nodes[:, :, :7] = 0
    piece_idx = torch.randint(0, 7, (1, 64))
    for i in range(64):
        target_nodes[0, i, piece_idx[0, i]] = 1.0

    target_adj = (torch.rand(1, 64, 64) > 0.9).float()

    losses = reconstruction_loss(decoded, target_nodes, target_adj)
    assert "total" in losses
    assert losses["total"].item() > 0
    assert torch.isfinite(losses["total"])
    print(f"[Reconstruction Loss] OK — total={losses['total'].item():.4f}, "
          f"node={losses['node'].item():.4f}, edge={losses['edge_exist'].item():.4f}")


def test_transition_loss():
    mu = torch.randn(4, D_Z)
    logvar = torch.zeros(4, D_Z)  # unit variance
    target = mu + torch.randn(4, D_Z) * 0.1

    loss = transition_loss(mu, logvar, target)
    assert loss.shape == ()
    assert torch.isfinite(loss)
    print(f"[Transition Loss] OK — loss={loss.item():.4f}")


def test_kl_schedule():
    assert kl_weight_schedule(0, 50) == 0.0
    assert kl_weight_schedule(25, 50) == 0.5
    assert kl_weight_schedule(50, 50) == 1.0
    assert kl_weight_schedule(100, 50) == 1.0
    print(f"[KL Schedule] OK — warmup ramp verified")


# ── Full GraphVAE Tests ─────────────────────────────────────────────────────

def test_graph_vae_forward():
    st_enc = _make_st_encoder()
    vae = GraphVAE(
        st_encoder=st_enc, d_graph=D_NODE, d_z=D_Z,
        d_node=D_NODE, d_hidden_transition=128, top_k_edges=50,
    )
    vae.eval()

    seq = _make_game_sequence(["e2e4", "e7e5", "g1f3", "b8c6"])

    with torch.no_grad():
        out = vae(seq)

    assert out["mu"].shape == (1, D_Z)
    assert out["z"].shape == (1, D_Z)
    assert out["value"].shape == (1, 1)
    assert out["decoded"]["node_logits"].shape == (1, 64, D_RAW_NODE)
    assert "z_next" not in out  # no next_graph_sequence provided
    print(f"[GraphVAE Forward] OK — z {out['z'].shape}, value {out['value'].item():.4f}")


def test_graph_vae_with_transition():
    st_enc = _make_st_encoder()
    vae = GraphVAE(
        st_encoder=st_enc, d_graph=D_NODE, d_z=D_Z,
        d_node=D_NODE, d_hidden_transition=128, top_k_edges=50,
    )
    vae.eval()

    seq1, seq2 = _make_two_sequences()

    with torch.no_grad():
        out = vae(seq1, next_graph_sequence=seq2)

    assert "z_next" in out
    assert out["z_next_mu"].shape == (1, D_Z)
    assert out["z_target"].shape == (1, D_Z)
    print(f"[GraphVAE + Transition] OK — z_next {out['z_next'].shape}, "
          f"z_target {out['z_target'].shape}")


def test_graph_vae_dream():
    st_enc = _make_st_encoder()
    vae = GraphVAE(
        st_encoder=st_enc, d_graph=D_NODE, d_z=D_Z,
        d_node=D_NODE, d_hidden_transition=128, top_k_edges=50,
    )
    vae.eval()

    seq = _make_game_sequence(["e2e4", "e7e5", "g1f3", "b8c6"])

    mean_v, std_v = vae.dream_and_evaluate(seq, n_futures=4, depth=5)
    assert mean_v.shape == (1, 1)
    assert std_v.shape == (1, 1)
    assert torch.isfinite(mean_v).all()
    print(f"[Dreaming] OK — mean_value={mean_v.item():.4f}, std={std_v.item():.4f}")


def test_graph_vae_gradient():
    st_enc = _make_st_encoder()
    vae = GraphVAE(
        st_encoder=st_enc, d_graph=D_NODE, d_z=D_Z,
        d_node=D_NODE, d_hidden_transition=128, top_k_edges=50,
    )
    vae.train()

    seq1, seq2 = _make_two_sequences()
    out = vae(seq1, next_graph_sequence=seq2)

    # Multi-component loss covering all sub-modules
    kl = vae_kl_loss(out["mu"], out["logvar"])
    tl = transition_loss(out["z_next_mu"], out["z_next_logvar"], out["z_target"])
    val_loss = out["value"].pow(2).mean()

    # Decoder: node head + edge-existence + edge-type + edge-feat
    dec = out["decoded"]
    node_loss = dec["node_logits"].sum()
    edge_exist_loss = dec["edge_scores"].sum()
    edge_type_loss = dec["edge_type_logits"].sum()
    edge_feat_loss = dec["edge_features"].sum()

    # Policy head
    z, h_node = out["z"], out["h_node"]
    mask = torch.ones(h_node.size(0), 64, 64)
    pol_logits = vae.policy_head(z, h_node, mask)
    pol_loss = F.cross_entropy(
        pol_logits.view(pol_logits.size(0), -1),
        torch.zeros(pol_logits.size(0), dtype=torch.long),
    )

    loss = (kl + tl + val_loss
            + node_loss * 1e-4 + edge_exist_loss * 1e-4
            + edge_type_loss * 1e-4 + edge_feat_loss * 1e-4
            + pol_loss * 1e-4)
    loss.backward()

    # Check gradients — exclude dead edge-path params from SpatioTemporal (as per Module 3 test)
    dead_params = {
        n for n in dict(vae.named_parameters())
        if any(sub in n for sub in [
            "edge_mlp", "norm_edge",
            "encoder.st_encoder.gnn.readout_attn",
        ])
    }
    grads = [(n, p.grad is not None) for n, p in vae.named_parameters()
             if p.requires_grad and n not in dead_params]
    no_grad = [n for n, has in grads if not has]

    assert not no_grad, f"Parameters missing gradients: {no_grad}"
    total_params = sum(p.numel() for p in vae.parameters())
    print(f"\n[Gradient Check] {len(grads)} active parameters have gradients ✓")
    print(f"  Total params: {total_params:,}")
    print(f"  (Skipped {len(dead_params)} dead edge-path params)")


# ── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("Testing Module 4: World Model — Graph VAE")
    print("=" * 60)

    test_vae_encoder()
    test_vae_decoder()
    test_transition_model()
    test_transition_dream()
    test_value_head()
    test_policy_head()

    print()
    test_kl_loss()
    test_reconstruction_loss()
    test_transition_loss()
    test_kl_schedule()

    print()
    test_graph_vae_forward()
    test_graph_vae_with_transition()
    test_graph_vae_dream()
    test_graph_vae_gradient()

    print("\n" + "=" * 60)
    print("ALL TESTS PASSED ✓")
    print("=" * 60)
