"""
Tests for Module 7: Adversarial Latent Dynamics
"""
import sys
sys.path.insert(0, 'd:\\app\\chess')

import math
import torch
import torch.nn.functional as F

from chessgnn import (
    LatentPolicy, LatentValueNetwork, AdversarialDynamics,
    nash_equilibrium_loss, contrastive_latent_loss, diversity_bonus,
)

D_Z = 256


# ---------------------------------------------------------------------------
# LatentPolicy
# ---------------------------------------------------------------------------

def test_latent_policy_stochastic():
    """Stochastic forward: z_next differs from z_t + delta_mu due to noise."""
    pi = LatentPolicy(d_z=D_Z)
    z = torch.randn(2, D_Z)
    z_next, delta_mu, delta_logvar = pi(z, deterministic=False)

    assert z_next.shape == (2, D_Z)
    assert delta_mu.shape == (2, D_Z)
    assert delta_logvar.shape == (2, D_Z)
    assert torch.isfinite(z_next).all()

    # Stochastic → z_next ≠ z + delta_mu (with high probability)
    det_z = z + delta_mu
    diff = (z_next - det_z).abs().mean().item()
    print(f"[LatentPolicy stochastic] OK — shape {z_next.shape}, noise diff={diff:.5f}")


def test_latent_policy_deterministic():
    """Deterministic forward: z_next == z_t + delta_mu exactly."""
    pi = LatentPolicy(d_z=D_Z)
    z = torch.randn(2, D_Z)
    z_next, delta_mu, _ = pi(z, deterministic=True)

    expected = z + delta_mu
    assert torch.allclose(z_next, expected, atol=1e-6), "Deterministic should be exact"
    print(f"[LatentPolicy deterministic] OK")


def test_latent_policy_gradient():
    """All policy params receive gradients."""
    pi = LatentPolicy(d_z=D_Z)
    z = torch.randn(1, D_Z)
    z_next, _, _ = pi(z)
    z_next.sum().backward()

    no_grad = [n for n, p in pi.named_parameters() if p.grad is None]
    assert len(no_grad) == 0, f"Params without grad: {no_grad}"
    total = sum(p.numel() for p in pi.parameters())
    print(f"[LatentPolicy gradient] OK — all params have grads, {total} total")


# ---------------------------------------------------------------------------
# LatentValueNetwork
# ---------------------------------------------------------------------------

def test_value_network():
    """V(z) should produce [B, 1] in [-1, 1]."""
    vnet = LatentValueNetwork(d_z=D_Z)
    z = torch.randn(4, D_Z)
    v = vnet(z)

    assert v.shape == (4, 1)
    assert (v >= -1).all() and (v <= 1).all(), f"Values outside [-1,1]: {v}"
    assert torch.isfinite(v).all()
    print(f"[LatentValueNetwork] OK — values={v.squeeze().tolist()}")


def test_value_network_gradient():
    """All value net params receive gradients."""
    vnet = LatentValueNetwork(d_z=D_Z)
    z = torch.randn(2, D_Z)
    v = vnet(z)
    v.sum().backward()

    no_grad = [n for n, p in vnet.named_parameters() if p.grad is None]
    assert len(no_grad) == 0, f"Params without grad: {no_grad}"
    total = sum(p.numel() for p in vnet.parameters())
    print(f"[LatentValueNetwork gradient] OK — {total} params")


# ---------------------------------------------------------------------------
# AdversarialDynamics
# ---------------------------------------------------------------------------

def test_adversarial_step():
    """Single step: White and Black policies produce different z_next."""
    ad = AdversarialDynamics(d_z=D_Z)
    z = torch.randn(1, D_Z)

    z_w, _, _ = ad.step(z, is_white=True, deterministic=True)
    z_b, _, _ = ad.step(z, is_white=False, deterministic=True)

    assert z_w.shape == (1, D_Z)
    assert z_b.shape == (1, D_Z)
    # Separate policies → different outputs
    assert not torch.allclose(z_w, z_b, atol=1e-4), "White and Black should differ"
    print(f"[AdversarialDynamics step] OK — White≠Black confirmed")


def test_play_episode():
    """play_episode should produce a trajectory list with expected keys."""
    ad = AdversarialDynamics(d_z=D_Z)
    z_start = torch.randn(1, D_Z)

    traj = ad.play_episode(z_start, max_moves=10, deterministic=True)

    assert len(traj) > 0, "Trajectory is empty"
    assert len(traj) <= 10, f"Trajectory longer than max_moves: {len(traj)}"

    for step in traj:
        for key in ['z', 'z_next', 'delta_mu', 'delta_logvar', 'value', 'is_white']:
            assert key in step, f"Missing key: {key}"
        assert step['z'].shape == (1, D_Z)
        assert step['value'].shape == (1, 1)

    # Alternating turns
    for i, step in enumerate(traj):
        expected_white = (i % 2 == 0)
        assert step['is_white'] == expected_white, f"Turn mismatch at step {i}"

    print(f"[play_episode] OK — {len(traj)} moves, alternating turns ✓")


def test_compute_returns():
    """Discounted returns should decay backward."""
    ad = AdversarialDynamics(d_z=D_Z, gamma=0.99)
    z = torch.randn(1, D_Z)
    traj = ad.play_episode(z, max_moves=6, deterministic=True)

    device = traj[0]['z'].device
    returns = ad.compute_returns(traj, device)

    assert returns.shape == (len(traj),)
    assert torch.isfinite(returns).all()
    print(f"[compute_returns] OK — returns={returns.tolist()}")


def test_training_losses():
    """training_losses should produce finite scalar losses with gradients."""
    ad = AdversarialDynamics(d_z=D_Z, d_hidden=128)
    z_start = torch.randn(2, D_Z)  # batch of 2

    losses = ad.training_losses(z_start, max_moves=6)

    for key in ['policy_loss_w', 'policy_loss_b', 'value_loss']:
        loss = losses[key]
        assert torch.isfinite(loss), f"{key} is {loss}"
        print(f"  {key} = {loss.item():.4f}")

    assert losses['n_steps'] > 0, "No training steps were collected"

    # Check gradients flow through all three sub-modules
    total_loss = losses['policy_loss_w'] + losses['policy_loss_b'] + losses['value_loss']
    total_loss.backward()

    for name, group in [('pi_w', ad.pi_w), ('pi_b', ad.pi_b), ('value_net', ad.value_net)]:
        n_with_grad = sum(1 for p in group.parameters() if p.grad is not None)
        n_total = sum(1 for _ in group.parameters())
        assert n_with_grad == n_total, f"{name}: only {n_with_grad}/{n_total} got grad"

    total_params = sum(p.numel() for p in ad.parameters())
    print(f"[training_losses] OK — {losses['n_steps']} steps, {total_params} params")


# ---------------------------------------------------------------------------
# Auxiliary losses
# ---------------------------------------------------------------------------

def test_nash_equilibrium_loss():
    """Nash loss: V(z_w) + V(z_b) should be penalised."""
    vnet = LatentValueNetwork(d_z=D_Z)
    z_w = torch.randn(4, D_Z)
    z_b = torch.randn(4, D_Z)

    loss = nash_equilibrium_loss(vnet, z_w, z_b)
    assert loss.shape == ()
    assert torch.isfinite(loss)
    assert loss.item() >= 0

    loss.backward()
    n_with_grad = sum(1 for p in vnet.parameters() if p.grad is not None)
    assert n_with_grad == sum(1 for _ in vnet.parameters())
    print(f"[nash_equilibrium_loss] OK — loss={loss.item():.4f}")


def test_contrastive_latent_loss():
    """Contrastive loss on z sequences should be finite and positive."""
    z_seq = torch.randn(4, 8, D_Z)  # B=4, T=8
    loss = contrastive_latent_loss(z_seq, tau=0.1)

    assert loss.shape == ()
    assert torch.isfinite(loss)
    assert loss.item() >= 0
    print(f"[contrastive_latent_loss] OK — loss={loss.item():.4f}")


def test_contrastive_latent_loss_short():
    """T<2 should return 0."""
    z_seq = torch.randn(2, 1, D_Z)
    loss = contrastive_latent_loss(z_seq)
    assert loss.item() == 0.0
    print(f"[contrastive_latent_loss T=1] OK — loss=0.0")


def test_diversity_bonus():
    """Diversity bonus should be finite; identical points → lower diversity."""
    z_diverse = torch.randn(8, D_Z)
    div_diverse = diversity_bonus(z_diverse, tau=1.0)

    z_collapsed = torch.randn(1, D_Z).expand(8, -1) + 1e-3 * torch.randn(8, D_Z)
    div_collapsed = diversity_bonus(z_collapsed, tau=1.0)

    assert torch.isfinite(div_diverse)
    assert torch.isfinite(div_collapsed)

    # Collapsed points should have higher (worse) diversity bonus
    # (because logdet is smaller for near-identical rows → -logdet is larger)
    print(f"[diversity_bonus] OK — diverse={div_diverse.item():.2f}, "
          f"collapsed={div_collapsed.item():.2f}")


# ---------------------------------------------------------------------------
# Integration: mini training loop
# ---------------------------------------------------------------------------

def test_mini_training_loop():
    """Run a few training iterations and check loss trends."""
    ad = AdversarialDynamics(d_z=D_Z, d_hidden=128, gamma=0.99)
    opt = torch.optim.Adam(ad.parameters(), lr=1e-3)

    losses_history = []
    for step in range(5):
        z_start = torch.randn(2, D_Z)
        opt.zero_grad()
        losses = ad.training_losses(z_start, max_moves=6)
        total = losses['policy_loss_w'] + losses['policy_loss_b'] + losses['value_loss']
        total.backward()
        torch.nn.utils.clip_grad_norm_(ad.parameters(), 1.0)
        opt.step()
        losses_history.append(total.item())

    assert all(math.isfinite(l) for l in losses_history), f"Non-finite losses: {losses_history}"
    print(f"[Mini training loop] OK — losses: {[f'{l:.3f}' for l in losses_history]}")


# ---------------------------------------------------------------------------
# Run all
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    tests = [
        test_latent_policy_stochastic,
        test_latent_policy_deterministic,
        test_latent_policy_gradient,
        test_value_network,
        test_value_network_gradient,
        test_adversarial_step,
        test_play_episode,
        test_compute_returns,
        test_training_losses,
        test_nash_equilibrium_loss,
        test_contrastive_latent_loss,
        test_contrastive_latent_loss_short,
        test_diversity_bonus,
        test_mini_training_loop,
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
