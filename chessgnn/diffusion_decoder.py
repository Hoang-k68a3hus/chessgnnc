"""
Module 5: Conditional Graph Diffusion Decoder

Replaces the VAE decoder with an iterative denoising process conditioned on
latent z, producing sharper, more discrete-like chess graph reconstructions.

Pipeline:
    z ─────────────────────────────────────────┐ (conditioning)
                                                │
    Pure Noise Ĝ^(K) → Denoise → ... → Denoise → Clean Ĝ^(0)
                         (K steps, default 20)

Each denoise step uses a GNN backbone with FiLM conditioning from z + timestep k.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple

from .gnn_encoder import EdgeCondGATv2Layer


# ---------------------------------------------------------------------------
#  Noise Schedule
# ---------------------------------------------------------------------------

class GraphDiffusionSchedule(nn.Module):
    """
    Cosine noise schedule (Nichol & Dhariwal, 2021).
    Better than linear for discrete-like data.
    """

    def __init__(self, K: int = 20, s: float = 0.008):
        super().__init__()
        self.K = K
        steps = torch.arange(K + 1, dtype=torch.float64)
        f = torch.cos((steps / K + s) / (1 + s) * math.pi / 2) ** 2
        alphas_cumprod = f / f[0]

        betas = 1.0 - alphas_cumprod[1:] / alphas_cumprod[:-1]
        betas = betas.clamp(min=1e-6, max=0.999)

        # Clamp away from 0 to avoid division-by-zero in reverse steps
        alphas_cumprod = alphas_cumprod.clamp(min=1e-5)

        self.register_buffer("alphas_cumprod", alphas_cumprod.float())
        self.register_buffer("betas", betas.float())

    def q_sample(
        self,
        x_0: torch.Tensor,
        k: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward diffusion: add noise to clean data x_0 at timestep k.

        Args:
            x_0:   [B, ...]  clean signal
            k:     [B]       integer timesteps
            noise: same shape as x_0, or None to sample fresh
        Returns:
            x_k:   [B, ...] noised signal
        """
        if noise is None:
            noise = torch.randn_like(x_0)

        alpha_bar = self.alphas_cumprod[k]  # [B]
        # Broadcast to all dims of x_0
        shape = [-1] + [1] * (x_0.dim() - 1)
        alpha_bar = alpha_bar.view(*shape)

        return torch.sqrt(alpha_bar) * x_0 + torch.sqrt(1.0 - alpha_bar) * noise


# ---------------------------------------------------------------------------
#  Building blocks
# ---------------------------------------------------------------------------

class SinusoidalTimestepEmb(nn.Module):
    """Sinusoidal embedding for diffusion timestep k → [B, d]."""

    def __init__(self, d: int):
        super().__init__()
        self.d = d

    def forward(self, k: torch.Tensor) -> torch.Tensor:
        half_d = self.d // 2
        emb = math.log(10000.0) / (half_d - 1)
        emb = torch.exp(torch.arange(half_d, device=k.device, dtype=torch.float32) * -emb)
        emb = k.float().unsqueeze(1) * emb.unsqueeze(0)
        return torch.cat([emb.sin(), emb.cos()], dim=-1)


class FiLMLayer(nn.Module):
    """Feature-wise Linear Modulation: scale & shift features with a condition vector."""

    def __init__(self, d: int):
        super().__init__()
        self.scale = nn.Linear(d, d)
        self.shift = nn.Linear(d, d)

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """
        x:         [B, N, d]  or  [*, d]
        condition: [B, d]
        """
        gamma = self.scale(condition)
        beta = self.shift(condition)
        # Broadcast condition across spatial dimensions
        if x.dim() == 3 and condition.dim() == 2:
            gamma = gamma.unsqueeze(1)
            beta = beta.unsqueeze(1)
        return gamma * x + beta


# ---------------------------------------------------------------------------
#  Graph Denoiser (ε_θ)
# ---------------------------------------------------------------------------

class GraphDenoiser(nn.Module):
    """
    Predict noise ε given noisy graph embeddings + conditioning latent z + timestep k.

    - Conditioning via FiLM (z + timestep merged)
    - Backbone: EdgeCondGATv2Layer (shared with Module 2 architecture)
    - Outputs predicted noise for both nodes and edges
    """

    def __init__(
        self,
        d_node: int = 128,
        d_edge: int = 64,
        d_z: int = 256,
        n_layers: int = 4,
        n_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_node = d_node
        self.d_edge = d_edge
        self.n_layers = n_layers

        # Timestep embedding
        self.time_embed = nn.Sequential(
            SinusoidalTimestepEmb(d_node),
            nn.Linear(d_node, d_node * 2),
            nn.GELU(),
            nn.Linear(d_node * 2, d_node),
        )

        # Condition embedding (from VAE latent z)
        self.cond_embed = nn.Sequential(
            nn.Linear(d_z, d_node * 2),
            nn.GELU(),
            nn.Linear(d_node * 2, d_node),
        )

        # Per-layer FiLM modulation for nodes
        self.film_layers = nn.ModuleList([FiLMLayer(d_node) for _ in range(n_layers)])

        # GNN backbone layers
        self.gnn_layers = nn.ModuleList([
            EdgeCondGATv2Layer(d_node, d_edge, n_heads, dropout)
            for _ in range(n_layers)
        ])

        # Output heads: predict noise
        self.node_noise_head = nn.Sequential(
            nn.Linear(d_node, d_node),
            nn.GELU(),
            nn.Linear(d_node, d_node),
        )
        self.edge_noise_head = nn.Sequential(
            nn.Linear(d_edge, d_edge),
            nn.GELU(),
            nn.Linear(d_edge, d_edge),
        )

    def forward(
        self,
        noisy_nodes: torch.Tensor,
        noisy_edges: torch.Tensor,
        edge_index: torch.Tensor,
        z: torch.Tensor,
        k: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            noisy_nodes: [B, 64, d_node]  noised node embeddings
            noisy_edges: [E_total, d_edge] noised edge embeddings (flat, PyG-style)
            edge_index:  [2, E_total]      edge indices
            z:           [B, d_z]          conditioning from VAE encoder
            k:           [B]              diffusion timestep
        Returns:
            eps_node: [B, 64, d_node]  predicted node noise
            eps_edge: [E_total, d_edge] predicted edge noise
        """
        B = z.size(0)

        # Combined conditioning: timestep + latent z
        t_emb = self.time_embed(k)       # [B, d_node]
        c_emb = self.cond_embed(z)       # [B, d_node]
        combined = t_emb + c_emb         # [B, d_node]

        # Flatten nodes for GNN: [B, 64, d] → [B*64, d]
        h_node = noisy_nodes.reshape(B * 64, self.d_node)
        h_edge = noisy_edges

        for film, gnn in zip(self.film_layers, self.gnn_layers):
            # Un-flatten for FiLM, then re-flatten
            h_node_3d = h_node.view(B, 64, self.d_node)
            h_node_3d = film(h_node_3d, combined)
            h_node = h_node_3d.reshape(B * 64, self.d_node)

            # GNN message passing (flat format)
            h_node, h_edge = gnn(h_node, h_edge, edge_index)

        # Predict noise
        eps_node = self.node_noise_head(h_node.view(B, 64, self.d_node))  # [B, 64, d_node]
        eps_edge = self.edge_noise_head(h_edge)                            # [E, d_edge]

        return eps_node, eps_edge


# ---------------------------------------------------------------------------
#  Full Conditional Diffusion Model
# ---------------------------------------------------------------------------

class ConditionalGraphDiffusion(nn.Module):
    """
    Complete diffusion decoder: schedule + denoiser + training/sampling logic.

    Training:
        - Receives clean node/edge embeddings from the GNN encoder
        - Adds noise at random timestep k
        - Predicts the added noise → MSE loss

    Sampling:
        - Starts from pure noise
        - Iteratively denoises conditioned on z
        - Supports DDPM (stochastic) and DDIM (deterministic, fewer steps)
    """

    def __init__(
        self,
        d_node: int = 128,
        d_edge: int = 64,
        d_z: int = 256,
        K: int = 20,
        n_layers: int = 4,
        n_heads: int = 8,
        dropout: float = 0.1,
        cfg_dropout: float = 0.1,
    ):
        super().__init__()
        self.K = K
        self.d_node = d_node
        self.d_edge = d_edge
        self.cfg_dropout = cfg_dropout  # probability of dropping conditioning z during training

        self.schedule = GraphDiffusionSchedule(K)
        self.denoiser = GraphDenoiser(d_node, d_edge, d_z, n_layers, n_heads, dropout)

    def training_loss(
        self,
        h_node_clean: torch.Tensor,
        h_edge_clean: torch.Tensor,
        edge_index: torch.Tensor,
        z: torch.Tensor,
        edge_batch: Optional[torch.Tensor] = None,
        return_pred_x0: bool = False,
    ):
        """
        Compute ε-prediction MSE loss for one training step.

        Args:
            h_node_clean: [B, 64, d_node]  clean node embeddings (from GNN encoder)
            h_edge_clean: [E, d_edge]       clean edge embeddings
            edge_index:   [2, E]
            z:            [B, d_z]          conditioning latent (detached from VAE)
            edge_batch:   [E] optional explicit edge->graph assignment for flat edge tensors
        Returns:
            By default: ``(total_loss, node_loss, edge_loss)``.
            If ``return_pred_x0=True``: also returns the differentiable
            predicted clean node/edge embeddings
            ``(pred_x0_node, pred_x0_edge)``.
        """
        B = z.size(0)
        device = z.device

        # Random timestep per sample in [1, K].
        # k=0 corresponds to the clean signal (no noise), which is not used for epsilon prediction.
        k = torch.randint(1, self.K + 1, (B,), device=device)

        # Classifier-Free Guidance: randomly drop conditioning z → zeros
        if self.training and self.cfg_dropout > 0:
            drop_mask = torch.rand(B, device=device) < self.cfg_dropout
            z = z.clone()
            z[drop_mask] = 0.0

        # Add noise to nodes
        noise_node = torch.randn_like(h_node_clean)
        noisy_nodes = self.schedule.q_sample(h_node_clean, k, noise_node)

        # Add noise to edges with correct per-sample timestep.
        # h_edge_clean can be:
        #   2D [E, d_edge]      — flat edges from multiple graphs
        #   3D [B, E, d_edge]   — per-graph edges
        noise_edge = torch.randn_like(h_edge_clean)
        if h_edge_clean.dim() == 2:
            if h_edge_clean.size(0) > 0:
                if edge_batch is None:
                    max_node_idx = int(edge_index.max().item())
                    if max_node_idx >= B * 64:
                        raise ValueError(
                            "ConditionalGraphDiffusion.training_loss expects rebased edge_index "
                            "in [0, B*64) for flat edge tensors. Pass explicit edge_batch or "
                            "rebase edge_index before calling training_loss."
                        )
                    edge_batch_local = edge_index[0] // 64
                else:
                    if edge_batch.numel() != h_edge_clean.size(0):
                        raise ValueError(
                            f"edge_batch must have length {h_edge_clean.size(0)}, got {edge_batch.numel()}"
                        )
                    edge_batch_local = edge_batch.to(device=device, dtype=torch.long)

                edge_batch_local = edge_batch_local.clamp(min=0, max=B - 1)
                k_edge = k[edge_batch_local]                            # [E]
            else:
                k_edge = k[:0]
        elif h_edge_clean.dim() == 3:
            if h_edge_clean.size(0) != B:
                raise ValueError(
                    f"Expected h_edge_clean first dim to match batch ({B}), got {h_edge_clean.size(0)}"
                )
            k_edge = k  # [B]
        else:
            raise ValueError(
                f"Unsupported h_edge_clean rank {h_edge_clean.dim()}; expected 2 or 3"
            )
        noisy_edges = self.schedule.q_sample(h_edge_clean, k_edge, noise_edge)

        # Predict noise
        eps_node_pred, eps_edge_pred = self.denoiser(
            noisy_nodes, noisy_edges, edge_index, z, k
        )

        # MSE loss
        node_loss = F.mse_loss(eps_node_pred, noise_node)
        if noise_edge.numel() > 0:
            edge_loss = F.mse_loss(eps_edge_pred, noise_edge)
        else:
            edge_loss = torch.zeros(1, device=device).squeeze()
        total_loss = node_loss + edge_loss

        if not return_pred_x0:
            return total_loss, node_loss, edge_loss

        alpha_bar_node = self.schedule.alphas_cumprod[k].view(B, 1, 1)
        pred_x0_node = (
            noisy_nodes - torch.sqrt(1.0 - alpha_bar_node) * eps_node_pred
        ) / (torch.sqrt(alpha_bar_node) + 1e-8)

        if h_edge_clean.dim() == 2:
            if h_edge_clean.size(0) > 0:
                alpha_bar_edge = self.schedule.alphas_cumprod[k_edge].view(-1, 1)
                pred_x0_edge = (
                    noisy_edges - torch.sqrt(1.0 - alpha_bar_edge) * eps_edge_pred
                ) / (torch.sqrt(alpha_bar_edge) + 1e-8)
            else:
                pred_x0_edge = noisy_edges
        else:
            alpha_bar_edge = self.schedule.alphas_cumprod[k_edge].view(B, 1, 1)
            pred_x0_edge = (
                noisy_edges - torch.sqrt(1.0 - alpha_bar_edge) * eps_edge_pred
            ) / (torch.sqrt(alpha_bar_edge) + 1e-8)

        return total_loss, node_loss, edge_loss, pred_x0_node, pred_x0_edge

    @torch.no_grad()
    def sample_ddpm(
        self,
        z: torch.Tensor,
        edge_index: torch.Tensor,
        n_edges: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        DDPM stochastic sampling: K denoising steps.

        Args:
            z:           [B, d_z]
            edge_index:  [2, E]    template edge structure
            n_edges:     number of edges (E)
        Returns:
            h_node: [B, 64, d_node]  denoised node embeddings
            h_edge: [E, d_edge]      denoised edge embeddings
        """
        B = z.size(0)
        device = z.device

        h_node = torch.randn(B, 64, self.d_node, device=device)
        h_edge = torch.randn(n_edges, self.d_edge, device=device)

        for k_cur in range(self.K, 0, -1):
            k_tensor = torch.full((B,), k_cur, device=device, dtype=torch.long)

            eps_node, eps_edge = self.denoiser(h_node, h_edge, edge_index, z, k_tensor)

            beta_t = self.schedule.betas[k_cur - 1]
            alpha = 1.0 - beta_t
            alpha_bar = self.schedule.alphas_cumprod[k_cur]

            coef1 = 1.0 / (torch.sqrt(alpha) + 1e-8)
            coef2 = beta_t / (torch.sqrt(1.0 - alpha_bar) + 1e-8)

            h_node = coef1 * (h_node - coef2 * eps_node)
            h_edge = coef1 * (h_edge - coef2 * eps_edge)

            # Clamp to prevent runaway values
            h_node = h_node.clamp(-10, 10)
            h_edge = h_edge.clamp(-10, 10)

            if k_cur > 1:
                sigma = torch.sqrt(beta_t)
                h_node = h_node + sigma * torch.randn_like(h_node)
                h_edge = h_edge + sigma * torch.randn_like(h_edge)

        return h_node, h_edge

    @torch.no_grad()
    def sample_ddim(
        self,
        z: torch.Tensor,
        edge_index: torch.Tensor,
        n_edges: int,
        n_steps: int = 5,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        DDIM deterministic sampling: reduced steps (e.g. 20 → 5).

        Args:
            z:           [B, d_z]
            edge_index:  [2, E]
            n_edges:     number of edges
            n_steps:     number of DDIM steps (< K)
        Returns:
            h_node: [B, 64, d_node]
            h_edge: [E, d_edge]
        """
        B = z.size(0)
        device = z.device
        n_steps = max(1, min(int(n_steps), self.K))

        # Sub-sequence of timesteps in [0, K], where 0 is the clean endpoint.
        step_indices = torch.linspace(0, self.K, n_steps + 1, device=device).long()

        h_node = torch.randn(B, 64, self.d_node, device=device)
        h_edge = torch.randn(n_edges, self.d_edge, device=device)

        for i in range(n_steps, 0, -1):
            k_cur = step_indices[i]
            k_prev = step_indices[i - 1]
            k_tensor = k_cur.expand(B)

            eps_node, eps_edge = self.denoiser(h_node, h_edge, edge_index, z, k_tensor)

            alpha_cur = self.schedule.alphas_cumprod[k_cur]
            alpha_prev = self.schedule.alphas_cumprod[k_prev]

            # DDIM update (deterministic)
            sqrt_alpha_cur = torch.sqrt(alpha_cur) + 1e-8
            sqrt_one_minus_alpha_cur = torch.sqrt(1 - alpha_cur) + 1e-8

            pred_x0_node = (h_node - sqrt_one_minus_alpha_cur * eps_node) / sqrt_alpha_cur
            pred_x0_node = pred_x0_node.clamp(-10, 10)
            h_node = torch.sqrt(alpha_prev) * pred_x0_node + torch.sqrt(1 - alpha_prev) * eps_node

            pred_x0_edge = (h_edge - sqrt_one_minus_alpha_cur * eps_edge) / sqrt_alpha_cur
            pred_x0_edge = pred_x0_edge.clamp(-10, 10)
            h_edge = torch.sqrt(alpha_prev) * pred_x0_edge + torch.sqrt(1 - alpha_prev) * eps_edge

        return h_node, h_edge

    @torch.no_grad()
    def sample_cfg(
        self,
        z: torch.Tensor,
        edge_index: torch.Tensor,
        n_edges: int,
        guidance_scale: float = 2.0,
        n_steps: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Classifier-Free Guidance sampling: sharper conditional generation.

        ε_guided = (1+w) · ε(x_k, z, k) - w · ε(x_k, ∅, k)

        Args:
            z:              [B, d_z]
            edge_index:     [2, E]
            n_edges:        number of edges
            guidance_scale: w (0 = unconditional, higher = more faithful to z)
            n_steps:        if provided (<K), run CFG-DDIM with this many steps;
                            if None, run full-step CFG-DDPM
        Returns:
            h_node: [B, 64, d_node]
            h_edge: [E, d_edge]
        """
        B = z.size(0)
        device = z.device
        w = guidance_scale
        z_null = torch.zeros_like(z)  # unconditional ∅

        h_node = torch.randn(B, 64, self.d_node, device=device)
        h_edge = torch.randn(n_edges, self.d_edge, device=device)

        if n_steps is not None:
            n_steps = max(1, min(int(n_steps), self.K))
            step_indices = torch.linspace(0, self.K, n_steps + 1, device=device).long()

            for i in range(n_steps, 0, -1):
                k_cur = step_indices[i]
                k_prev = step_indices[i - 1]
                k_tensor = k_cur.expand(B)

                eps_node_cond, eps_edge_cond = self.denoiser(
                    h_node, h_edge, edge_index, z, k_tensor,
                )
                eps_node_uncond, eps_edge_uncond = self.denoiser(
                    h_node, h_edge, edge_index, z_null, k_tensor,
                )

                eps_node = (1 + w) * eps_node_cond - w * eps_node_uncond
                eps_edge = (1 + w) * eps_edge_cond - w * eps_edge_uncond

                alpha_cur = self.schedule.alphas_cumprod[k_cur]
                alpha_prev = self.schedule.alphas_cumprod[k_prev]

                sqrt_alpha_cur = torch.sqrt(alpha_cur) + 1e-8
                sqrt_one_minus_alpha_cur = torch.sqrt(1 - alpha_cur) + 1e-8

                pred_x0_node = (h_node - sqrt_one_minus_alpha_cur * eps_node) / sqrt_alpha_cur
                pred_x0_node = pred_x0_node.clamp(-10, 10)
                h_node = torch.sqrt(alpha_prev) * pred_x0_node + torch.sqrt(1 - alpha_prev) * eps_node

                pred_x0_edge = (h_edge - sqrt_one_minus_alpha_cur * eps_edge) / sqrt_alpha_cur
                pred_x0_edge = pred_x0_edge.clamp(-10, 10)
                h_edge = torch.sqrt(alpha_prev) * pred_x0_edge + torch.sqrt(1 - alpha_prev) * eps_edge

            return h_node, h_edge

        for k_cur in range(self.K, 0, -1):
            k_tensor = torch.full((B,), k_cur, device=device, dtype=torch.long)

            # Conditional + unconditional predictions
            eps_node_cond, eps_edge_cond = self.denoiser(
                h_node, h_edge, edge_index, z, k_tensor,
            )
            eps_node_uncond, eps_edge_uncond = self.denoiser(
                h_node, h_edge, edge_index, z_null, k_tensor,
            )

            # Guided noise prediction
            eps_node = (1 + w) * eps_node_cond - w * eps_node_uncond
            eps_edge = (1 + w) * eps_edge_cond - w * eps_edge_uncond

            beta_t = self.schedule.betas[k_cur - 1]
            alpha = 1.0 - beta_t
            alpha_bar = self.schedule.alphas_cumprod[k_cur]

            coef1 = 1.0 / (torch.sqrt(alpha) + 1e-8)
            coef2 = beta_t / (torch.sqrt(1.0 - alpha_bar) + 1e-8)

            h_node = coef1 * (h_node - coef2 * eps_node)
            h_edge = coef1 * (h_edge - coef2 * eps_edge)
            h_node = h_node.clamp(-10, 10)
            h_edge = h_edge.clamp(-10, 10)

            if k_cur > 1:
                sigma = torch.sqrt(beta_t)
                h_node = h_node + sigma * torch.randn_like(h_node)
                h_edge = h_edge + sigma * torch.randn_like(h_edge)

        return h_node, h_edge
