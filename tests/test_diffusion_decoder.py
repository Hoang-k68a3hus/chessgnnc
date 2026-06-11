"""Tests for Module 5: Conditional Graph Diffusion Decoder."""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chess
import torch
from chessgnn.graph_representation import board_to_graph, D_RAW_NODE, D_RAW_EDGE
from chessgnn.gnn_encoder import ChessGNNEncoder
from chessgnn.diffusion_decoder import (
    GraphDiffusionSchedule,
    SinusoidalTimestepEmb,
    FiLMLayer,
    GraphDenoiser,
    ConditionalGraphDiffusion,
)

# ── Config ───────────────────────────────────────────────────────────────────
D_NODE = 32
D_EDGE = 16
D_Z = 64
K = 10  # fewer steps for fast tests
N_LAYERS = 2
N_HEADS = 4


# ── Schedule Tests ───────────────────────────────────────────────────────────

def test_schedule_shapes():
    sched = GraphDiffusionSchedule(K=K)

    assert sched.alphas_cumprod.shape == (K + 1,)
    assert sched.betas.shape == (K,)

    # alphas_cumprod should decrease monotonically
    diffs = sched.alphas_cumprod[1:] - sched.alphas_cumprod[:-1]
    assert (diffs <= 0).all(), "alphas_cumprod should be non-increasing"

    # Boundaries
    assert sched.alphas_cumprod[0].item() > 0.99, "ᾱ_0 should be ~1"
    assert sched.alphas_cumprod[-1].item() < 0.1, "ᾱ_K should be small"

    print(f"[Schedule] OK — K={K}, ᾱ_0={sched.alphas_cumprod[0]:.4f}, "
          f"ᾱ_K={sched.alphas_cumprod[-1]:.4f}")


def test_q_sample():
    sched = GraphDiffusionSchedule(K=K)
    x_0 = torch.randn(2, 64, D_NODE)

    # At k=0, noised ≈ original
    k_0 = torch.zeros(2, dtype=torch.long)
    noise = torch.randn_like(x_0)
    x_noised_0 = sched.q_sample(x_0, k_0, noise)
    diff_0 = (x_noised_0 - x_0).abs().mean().item()

    # At k=K-1, noised ≈ pure noise
    k_last = torch.full((2,), K - 1, dtype=torch.long)
    x_noised_last = sched.q_sample(x_0, k_last, noise)
    # Should be closer to noise than to x_0
    dist_to_noise = (x_noised_last - noise).abs().mean().item()
    dist_to_clean = (x_noised_last - x_0).abs().mean().item()

    assert diff_0 < 0.15, f"At k=0, noise level should be small, got {diff_0:.4f}"
    assert dist_to_noise < dist_to_clean, "At k=K-1, should be closer to noise than clean"

    print(f"[q_sample] OK — k=0 diff={diff_0:.4f}, "
          f"k={K-1} dist_noise={dist_to_noise:.4f} < dist_clean={dist_to_clean:.4f}")


# ── Building Block Tests ─────────────────────────────────────────────────────

def test_sinusoidal_emb():
    emb = SinusoidalTimestepEmb(D_NODE)
    k = torch.tensor([0, 5, 9])
    out = emb(k)
    assert out.shape == (3, D_NODE)
    assert torch.isfinite(out).all()
    # Different timesteps should produce different embeddings
    assert not torch.allclose(out[0], out[1])
    print(f"[SinusoidalTimestepEmb] OK — shape {out.shape}")


def test_film_layer():
    film = FiLMLayer(D_NODE)
    x = torch.randn(2, 64, D_NODE)
    condition = torch.randn(2, D_NODE)
    out = film(x, condition)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()
    print(f"[FiLMLayer] OK — shape {out.shape}")


# ── Denoiser Tests ───────────────────────────────────────────────────────────

def _make_test_graph():
    """Build a graph and its GNN embeddings for testing."""
    board = chess.Board()
    graph = board_to_graph(board)
    return graph


def test_denoiser_forward():
    graph = _make_test_graph()
    E = graph.edge_index.shape[1]

    denoiser = GraphDenoiser(
        d_node=D_NODE, d_edge=D_EDGE, d_z=D_Z,
        n_layers=N_LAYERS, n_heads=N_HEADS, dropout=0.0,
    )
    denoiser.eval()

    noisy_nodes = torch.randn(1, 64, D_NODE)
    noisy_edges = torch.randn(E, D_EDGE)
    z = torch.randn(1, D_Z)
    k = torch.tensor([5])

    with torch.no_grad():
        eps_node, eps_edge = denoiser(noisy_nodes, noisy_edges, graph.edge_index, z, k)

    assert eps_node.shape == (1, 64, D_NODE), f"eps_node shape: {eps_node.shape}"
    assert eps_edge.shape == (E, D_EDGE), f"eps_edge shape: {eps_edge.shape}"
    assert torch.isfinite(eps_node).all()
    assert torch.isfinite(eps_edge).all()

    print(f"[GraphDenoiser] OK — eps_node {eps_node.shape}, eps_edge {eps_edge.shape}")


def test_denoiser_gradient():
    graph = _make_test_graph()
    E = graph.edge_index.shape[1]

    denoiser = GraphDenoiser(
        d_node=D_NODE, d_edge=D_EDGE, d_z=D_Z,
        n_layers=N_LAYERS, n_heads=N_HEADS, dropout=0.0,
    )
    denoiser.train()

    noisy_nodes = torch.randn(1, 64, D_NODE)
    noisy_edges = torch.randn(E, D_EDGE)
    z = torch.randn(1, D_Z)
    k = torch.tensor([3])

    eps_node, eps_edge = denoiser(noisy_nodes, noisy_edges, graph.edge_index, z, k)
    loss = eps_node.sum() + eps_edge.sum()
    loss.backward()

    grads = [(n, p.grad is not None) for n, p in denoiser.named_parameters() if p.requires_grad]
    no_grad = [n for n, has in grads if not has]
    assert not no_grad, f"Missing gradients: {no_grad}"

    total_params = sum(p.numel() for p in denoiser.parameters())
    print(f"[Denoiser Gradient] OK — all {len(grads)} params have gradients, total {total_params:,}")


# ── Full Diffusion Model Tests ───────────────────────────────────────────────

def test_training_loss():
    graph = _make_test_graph()
    E = graph.edge_index.shape[1]

    model = ConditionalGraphDiffusion(
        d_node=D_NODE, d_edge=D_EDGE, d_z=D_Z,
        K=K, n_layers=N_LAYERS, n_heads=N_HEADS, dropout=0.0,
    )
    model.train()

    h_node_clean = torch.randn(1, 64, D_NODE)
    h_edge_clean = torch.randn(E, D_EDGE)
    z = torch.randn(1, D_Z)

    total_loss, node_loss, edge_loss = model.training_loss(
        h_node_clean, h_edge_clean, graph.edge_index, z,
    )

    assert total_loss.shape == ()
    assert total_loss.item() > 0
    assert torch.isfinite(total_loss)

    total_loss.backward()
    has_any_grad = any(p.grad is not None for p in model.parameters() if p.requires_grad)
    assert has_any_grad, "No gradients after backward"

    print(f"[Training Loss] OK — total={total_loss.item():.4f}, "
          f"node={node_loss.item():.4f}, edge={edge_loss.item():.4f}")


def test_sample_ddpm():
    graph = _make_test_graph()
    E = graph.edge_index.shape[1]

    model = ConditionalGraphDiffusion(
        d_node=D_NODE, d_edge=D_EDGE, d_z=D_Z,
        K=K, n_layers=N_LAYERS, n_heads=N_HEADS, dropout=0.0,
    )
    model.eval()

    z = torch.randn(1, D_Z)
    h_node, h_edge = model.sample_ddpm(z, graph.edge_index, E)

    assert h_node.shape == (1, 64, D_NODE)
    assert h_edge.shape == (E, D_EDGE)
    assert torch.isfinite(h_node).all()
    assert torch.isfinite(h_edge).all()

    print(f"[DDPM Sampling] OK — {K} steps, h_node {h_node.shape}, h_edge {h_edge.shape}")


def test_sample_ddim():
    graph = _make_test_graph()
    E = graph.edge_index.shape[1]

    model = ConditionalGraphDiffusion(
        d_node=D_NODE, d_edge=D_EDGE, d_z=D_Z,
        K=K, n_layers=N_LAYERS, n_heads=N_HEADS, dropout=0.0,
    )
    model.eval()

    z = torch.randn(1, D_Z)
    ddim_steps = 3
    h_node, h_edge = model.sample_ddim(z, graph.edge_index, E, n_steps=ddim_steps)

    assert h_node.shape == (1, 64, D_NODE)
    assert h_edge.shape == (E, D_EDGE)
    assert torch.isfinite(h_node).all()
    assert torch.isfinite(h_edge).all()

    print(f"[DDIM Sampling] OK — {ddim_steps} steps, h_node {h_node.shape}, h_edge {h_edge.shape}")


def test_ddpm_vs_ddim_consistency():
    """Both samplers start from noise and produce finite results of same shape."""
    graph = _make_test_graph()
    E = graph.edge_index.shape[1]

    model = ConditionalGraphDiffusion(
        d_node=D_NODE, d_edge=D_EDGE, d_z=D_Z,
        K=K, n_layers=N_LAYERS, n_heads=N_HEADS, dropout=0.0,
    )
    model.eval()

    z = torch.randn(1, D_Z)

    h_ddpm_n, h_ddpm_e = model.sample_ddpm(z, graph.edge_index, E)
    h_ddim_n, h_ddim_e = model.sample_ddim(z, graph.edge_index, E, n_steps=3)

    assert h_ddpm_n.shape == h_ddim_n.shape
    assert h_ddpm_e.shape == h_ddim_e.shape
    # They won't be identical (different noise / process), just check shapes and finiteness
    assert torch.isfinite(h_ddpm_n).all() and torch.isfinite(h_ddim_n).all()

    print(f"[DDPM vs DDIM] Shapes match, both finite ✓")


# ── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("Testing Module 5: Conditional Graph Diffusion Decoder")
    print("=" * 60)

    test_schedule_shapes()
    test_q_sample()

    print()
    test_sinusoidal_emb()
    test_film_layer()

    print()
    test_denoiser_forward()
    test_denoiser_gradient()

    print()
    test_training_loss()
    test_sample_ddpm()
    test_sample_ddim()
    test_ddpm_vs_ddim_consistency()

    print("\n" + "=" * 60)
    print("ALL TESTS PASSED ✓")
    print("=" * 60)
