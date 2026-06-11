"""
Module 9a: Integrated ChessGNN Model

Wraps all sub-modules into a single nn.Module with clear interfaces
for each training phase and for inference.

Architecture (Full-Game Parallel):
  Phase 1: GameLevelEncoder (batched GNN) → GameTransformer → Value/Policy
  Phase 2: + VAE + TransformerTransitionModel + Diffusion + EBM
  Phase 3: + Adversarial + HierarchicalGameTransformer
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .graph_representation import (
    ChessGraph, board_to_graph, NUM_EDGE_TYPES,
)
from .gnn_encoder import ChessGNNEncoder, D_RAW_NODE, D_RAW_EDGE
from .spatio_temporal import GameLevelEncoder
from .world_model_vae import (
    VAEPosteriorNetwork,
    GraphVAEDecoder,
    TransformerTransitionModel,
    ValueHead, PolicyHead,
    vae_kl_loss, free_bits_kl_loss,
    reconstruction_loss, transition_loss, kl_weight_schedule,
)
from .game_transformer import GameTransformer, SquareCrossAttention
from .diffusion_decoder import ConditionalGraphDiffusion
from .ebm_correction import (
    ChessEBM, LegalityPipeline, ChessRuleValidator,
    langevin_correction, contrastive_divergence_loss, EBMBatch,
)
from .adversarial_latent import (
    LatentPolicy, LatentValueNetwork, AdversarialDynamics,
    nash_equilibrium_loss, contrastive_latent_loss, diversity_bonus,
)
from .hierarchical_temporal import HierarchicalGameTransformer


class _ModuleGroupView:
    """Lightweight non-registered view over a fixed list of modules."""

    def __init__(self, modules: List[nn.Module]):
        self._modules = tuple(modules)

    def parameters(self, recurse: bool = True):
        for module in self._modules:
            yield from module.parameters(recurse=recurse)

    def __iter__(self):
        return iter(self._modules)

    def __len__(self):
        return len(self._modules)


class ChessGNNModel(nn.Module):
    """
    Complete ChessGNN Model — Game-Level Parallel Architecture.

    RNN→Transformer paradigm shift: instead of processing a sliding window
    of T=8 positions sequentially, processes ALL positions in a game
    simultaneously through causal self-attention.

    Architecture:
      Phase 1: GameLevelEncoder (batched GNN) → GameTransformer → Value/Policy per position
      Phase 2: + VAE latent space + TransformerTransitionModel + Diffusion + EBM
      Phase 3: + HierarchicalGameTransformer (multi-scale parallel)

    Key features:
      - Input: full game [B, T_max, ...] with variable-length padding
      - GNN: single batched forward pass for all B*T positions
      - Temporal: GameTransformer (causal self-attention with RoPE)
      - Transition: TransformerTransitionModel (parallel predictions)
      - Hierarchy: HierarchicalGameTransformer (multi-scale parallel)
      - Dreaming: KV-cache autoregressive + parallel draft/refine
    """

    def __init__(
        self,
        # Core dimensions
        d_node: int = 128,
        d_edge: int = 64,
        d_z: int = 256,
        d_s: int = 128,
        d_p: int = 64,
        # GNN
        n_heads: int = 8,
        n_gnn_layers: int = 6,
        # Game Transformer
        n_game_transformer_layers: int = 6,
        d_ff: int = 1024,
        max_seq_len: int = 256,
        # Backward-compatible aliases (legacy API)
        temporal_window: Optional[int] = None,
        n_temporal_layers: Optional[int] = None,
        n_temporal_heads: Optional[int] = None,
        # Transition Transformer
        n_transition_layers: int = 4,
        # Hierarchical
        stride_L1: int = 6,
        stride_L2: int = 4,
        # Diffusion
        diffusion_steps: int = 20,
        n_diffusion_layers: int = 4,
        # EBM
        n_ebm_layers: int = 3,
        n_ebm_heads: int = 4,
        # Adversarial
        d_hidden_policy: int = 640,
        gamma: float = 0.99,
        # General
        dropout: float = 0.1,
        # ── Memory optimization ──
        use_gradient_checkpointing: bool = False,
        # Phase 2 split-pipeline module selection. "full" preserves the
        # pre-existing monolithic Phase 2 model layout.
        phase2_stage: str = "full",
        # ── Phase 3 modules (skip to save VRAM during Phase 1/2) ──
        include_phase3_modules: bool = True,
    ):
        super().__init__()

        # Legacy argument compatibility: temporal heads configure only the
        # GameTransformer. They must not rewrite the GNN attention head count.
        if temporal_window is not None and max_seq_len == 256:
            max_seq_len = temporal_window
        if n_temporal_layers is not None and n_game_transformer_layers == 6:
            n_game_transformer_layers = n_temporal_layers
        n_game_transformer_heads = n_heads
        if n_temporal_heads is not None and n_heads == 8:
            n_game_transformer_heads = n_temporal_heads

        # Save config
        self.d_node = d_node
        self.d_edge = d_edge
        self.d_z = d_z
        self.d_s = d_s
        self.d_p = d_p
        self.max_seq_len = max_seq_len
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.phase2_stage = self._normalize_phase2_stage(phase2_stage)
        self._init_kwargs: Dict[str, Any] = {
            "d_node": d_node,
            "d_edge": d_edge,
            "d_z": d_z,
            "d_s": d_s,
            "d_p": d_p,
            "n_heads": n_heads,
            "n_temporal_heads": n_game_transformer_heads,
            "n_gnn_layers": n_gnn_layers,
            "n_game_transformer_layers": n_game_transformer_layers,
            "d_ff": d_ff,
            "max_seq_len": max_seq_len,
            "n_transition_layers": n_transition_layers,
            "stride_L1": stride_L1,
            "stride_L2": stride_L2,
            "diffusion_steps": diffusion_steps,
            "n_diffusion_layers": n_diffusion_layers,
            "n_ebm_layers": n_ebm_layers,
            "n_ebm_heads": n_ebm_heads,
            "d_hidden_policy": d_hidden_policy,
            "gamma": gamma,
            "dropout": dropout,
            "use_gradient_checkpointing": use_gradient_checkpointing,
            "phase2_stage": self.phase2_stage,
            "include_phase3_modules": include_phase3_modules,
        }

        # ── Phase 1: Foundation (Parallel) ──────────────────────────────
        # GNN Encoder (same architecture, but will be called with bigger batches)
        self.gnn_encoder = ChessGNNEncoder(
            d_raw_node=D_RAW_NODE,
            d_raw_edge=D_RAW_EDGE,
            d_node=d_node,
            d_edge=d_edge,
            n_heads=n_heads,
            n_layers=n_gnn_layers,
            dropout=dropout,
            use_checkpoint=use_gradient_checkpointing,
        )

        # Game-Level Encoder: batched GNN → [B, T, 64, d_node]
        self.game_encoder = GameLevelEncoder(
            gnn_encoder=self.gnn_encoder,
            d_node=d_node,
        )

        # Project d_node → d_z for the Game Transformer
        self.pos_to_z = nn.Sequential(
            nn.Linear(d_node, d_z),
            nn.LayerNorm(d_z),
            nn.GELU(),
        )

        # Game Transformer: [B, T, d_z] → [B, T, d_z]
        self.game_transformer = GameTransformer(
            d_model=d_z,
            n_layers=n_game_transformer_layers,
            n_heads=n_game_transformer_heads,
            d_ff=d_ff,
            dropout=dropout,
            max_seq_len=max_seq_len,
            use_checkpoint=use_gradient_checkpointing,
        )

        # Square-level cross-attention (enriches game embeddings with spatial info)
        self.square_cross_attn = SquareCrossAttention(
            d_model=d_z, d_node=d_node, n_heads=4, dropout=dropout,
        )

        # Value and Policy heads (per-position)
        self.value_head = ValueHead(d_z=d_z)
        self.policy_head = PolicyHead(d_z=d_z, d_node=d_node)

        # ── Phase 2: World Model ────────────────────────────────────────
        load_vae_decoder = self.phase2_stage in {"full", "2a", "2d"}
        load_h_node_to_z = self.phase2_stage in {"full", "2a", "2d"}
        load_transition = self.phase2_stage in {"full", "2b", "2d"}
        load_value_head_z = self.phase2_stage in {"full", "2a", "2d"}
        load_policy_head_z = self.phase2_stage in {"full", "2a", "2c", "2d"}
        load_diffusion = self.phase2_stage in {"full", "2c", "2d"}
        load_ebm = self.phase2_stage in {"full", "2d"}

        self.vae_decoder = (
            GraphVAEDecoder(d_z=d_z, d_node=d_node)
            if load_vae_decoder else None
        )

        # Projection bridge: h_node (diffusion-refined) → z (VAE decoder input)
        # Allows feeding diffusion output back through VAE decoder for raw feature decoding,
        # closing the space mismatch between 128-dim GNN embeddings and 256-dim latent z.
        self.h_node_to_z = (
            nn.Sequential(
                nn.Linear(d_node, d_node),
                nn.GELU(),
                nn.Linear(d_node, d_z),
            )
            if load_h_node_to_z else None
        )

        # Parallel transition model
        self.transition = (
            TransformerTransitionModel(
                d_z=d_z,
                n_layers=n_transition_layers,
                n_heads=n_heads,
                d_ff=d_ff,
                dropout=dropout,
                max_seq_len=max_seq_len,
            )
            if load_transition else None
        )

        # VAE Posterior Network (MLP bottleneck — own gradient path)
        self.vae_posterior = VAEPosteriorNetwork(d_z=d_z, d_hidden=d_z * 2)

        # Phase-2 value/policy heads
        self.value_head_z = ValueHead(d_z=d_z) if load_value_head_z else None
        self.policy_head_z = (
            PolicyHead(d_z=d_z, d_node=d_node) if load_policy_head_z else None
        )

        # Diffusion Decoder
        self.diffusion = (
            ConditionalGraphDiffusion(
                d_node=d_node, d_edge=d_edge, d_z=d_z,
                K=diffusion_steps, n_layers=n_diffusion_layers,
                n_heads=n_heads, dropout=dropout,
            )
            if load_diffusion else None
        )

        # EBM Correction
        self.ebm = (
            ChessEBM(
                d_node=d_node, d_edge=d_edge,
                n_layers=n_ebm_layers, n_heads=n_ebm_heads, dropout=0.0,
            )
            if load_ebm else None
        )
        self.rule_validator = ChessRuleValidator()

        # ── Phase 3: Adversarial + Hierarchical (Parallel) ─────────────
        # Skip these modules during Phase 1/2 to save VRAM (~8-10M params).
        # Set include_phase3_modules=True when running Phase 3 training.
        if include_phase3_modules:
            self.adversarial = AdversarialDynamics(
                d_z=d_z, d_hidden=d_hidden_policy, gamma=gamma,
            )

            # Hierarchical Game Transformer (multi-scale parallel)
            self.hierarchical = HierarchicalGameTransformer(
                d_z=d_z, d_s=d_s, d_p=d_p,
                stride_L1=stride_L1, stride_L2=stride_L2,
                n_heads=n_heads, dropout=dropout, max_seq_len=max_seq_len,
            )
        else:
            self.adversarial = None   # type: ignore[assignment]
            self.hierarchical = None  # type: ignore[assignment]

        # Legacy alias view for old freeze logic/tests without registering duplicate submodules.
        self._st_encoder_view = _ModuleGroupView([
            self.gnn_encoder,
            self.game_encoder.readout_attn,
            self.pos_to_z,
            self.game_transformer,
            self.square_cross_attn,
        ])

    @staticmethod
    def _normalize_phase2_stage(phase2_stage: str) -> str:
        """Normalize and validate the requested Phase 2 module layout.

        Args:
            phase2_stage: One of "full", "2a", "2b", "2c", or "2d".

        Returns:
            Lowercase normalized stage name.

        Raises:
            ValueError: If the stage name is unknown.
        """
        stage = str(phase2_stage or "full").lower()
        valid = {"full", "2a", "2b", "2c", "2d"}
        if stage not in valid:
            raise ValueError(
                f"Unknown phase2_stage={phase2_stage!r}; expected one of {sorted(valid)}"
            )
        return stage

    def init_kwargs(self) -> Dict[str, Any]:
        """Return constructor kwargs for rebuilding the same architecture."""
        return dict(self._init_kwargs)

    def clone_for_phase2_stage(
        self,
        phase2_stage: str,
        *,
        include_phase3_modules: bool = False,
    ) -> "ChessGNNModel":
        """Create a fresh model with the same dimensions and selected stage.

        Args:
            phase2_stage: Phase 2 module layout to instantiate.
            include_phase3_modules: Whether to include Phase 3-only modules.

        Returns:
            A new ``ChessGNNModel`` instance with matching architecture knobs.
        """
        kwargs = self.init_kwargs()
        kwargs["phase2_stage"] = phase2_stage
        kwargs["include_phase3_modules"] = include_phase3_modules
        return type(self)(**kwargs)

    @staticmethod
    def _params_or_empty(module: Optional[nn.Module]) -> List[nn.Parameter]:
        """Return module parameters, or an empty list when the module is absent."""
        if module is None:
            return []
        return list(module.parameters())

    def require_phase2_modules(self, *module_names: str) -> None:
        """Raise a clear error if a Phase 2 submodule was not constructed.

        Args:
            *module_names: Attribute names to check on this model.

        Raises:
            RuntimeError: If any requested module is missing for this stage.
        """
        missing = [name for name in module_names if getattr(self, name, None) is None]
        if missing:
            raise RuntimeError(
                "Missing Phase 2 module(s) for "
                f"phase2_stage={self.phase2_stage!r}: {', '.join(missing)}. "
                "Create ChessGNNModel with phase2_stage='full' or the matching split stage."
            )

    @property
    def st_encoder(self):
        """Legacy alias for the spatio-temporal encoder stack."""
        return self._st_encoder_view

    @property
    def vae_encoder(self):
        """Legacy alias for the VAE encoder module."""
        return self.vae_posterior

    @property
    def dreaming_engine(self):
        """Legacy alias for the latent dreaming transition module."""
        return self.transition


    # ──────────────────────────────────────────────────────────────────
    #  Phase 1: Full-game supervised forward
    # ──────────────────────────────────────────────────────────────────

    def encode_game(
        self,
        graphs_flat: ChessGraph,
        batch_size: int,
        max_seq_len: int,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Encode ALL positions in a game batch via parallel GNN + Transformer.

        Args:
            graphs_flat:    pre-batched ChessGraph [B*T, 64, ...]
            batch_size:     B
            max_seq_len:    T
            attention_mask: [B, T] bool
        Returns:
            dict with h_node_seq [B,T,64,d_node], game_emb [B,T,d_z],
                      h_edge_flat [E,d_edge], edge_index [2,E]
        """
        # 1. Batched GNN: single pass over ALL B*T*64 nodes
        h_node_seq, graph_emb_raw, h_edge_flat, edge_index = self.game_encoder(
            graphs_flat, batch_size, max_seq_len, attention_mask
        )
        # h_node_seq: [B, T, 64, d_node]
        # graph_emb_raw: [B, T, d_node]

        # 2. Project to d_z and run GameTransformer
        z_input = self.pos_to_z(graph_emb_raw)  # [B, T, d_z]
        del graph_emb_raw  # free [B, T, d_node] early
        game_emb = self.game_transformer(z_input, attention_mask=attention_mask, is_causal=True)
        del z_input  # free [B, T, d_z] input (game_emb has same shape)

        # 3. Enrich with square-level spatial info
        game_emb = self.square_cross_attn(game_emb, h_node_seq)

        return {
            "h_node_seq": h_node_seq,
            "game_emb": game_emb,             # [B, T, d_z]
            "h_edge_flat": h_edge_flat,       # [E_total, d_edge]
            "edge_index": edge_index,         # [2, E_total]
        }

    def forward_full_game(
        self,
        graphs_flat: ChessGraph,
        batch_size: int,
        max_seq_len: int,
        attention_mask: Optional[torch.Tensor] = None,
        legal_masks: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Full-game Phase 1 forward: encode all positions → value + policy for each.

        Args:
            graphs_flat:    pre-batched ChessGraph [B*T, 64, ...]
            batch_size:     B
            max_seq_len:    T
            attention_mask: [B, T] bool
            legal_masks:    [B, T, 64, 64] legal moves per position
        Returns:
            dict with 'game_emb', 'values', 'policies', 'h_node_seq'
        """
        enc = self.encode_game(graphs_flat, batch_size, max_seq_len, attention_mask)
        game_emb = enc["game_emb"]       # [B, T, d_z]
        h_node_seq = enc["h_node_seq"]   # [B, T, 64, d_node]

        B, T = batch_size, max_seq_len

        # Value per position: [B, T, 1]
        values = self.value_head(game_emb.view(B * T, -1)).view(B, T)

        # Policy per position: need to call per-position
        if legal_masks is not None:
            policies = self._compute_policies(game_emb, h_node_seq, legal_masks, B, T)
        else:
            policies = None

        return {
            "game_emb": game_emb,
            "values": values,
            "policies": policies,
            "h_node_seq": h_node_seq,
        }

    def _compute_policies(
        self,
        game_emb: torch.Tensor,     # [B, T, d_z]
        h_node_seq: torch.Tensor,   # [B, T, 64, d_node]
        legal_masks: torch.Tensor,  # [B, T, 64, 64]
        B: int, T: int,
    ) -> torch.Tensor:
        """Compute policy distributions for all positions in parallel."""
        # Flatten B*T for PolicyHead
        z_flat = game_emb.reshape(B * T, -1)
        h_node_flat = h_node_seq.reshape(B * T, 64, -1)
        masks_flat = legal_masks.reshape(B * T, 64, 64)

        policy_flat = self.policy_head(z_flat, h_node_flat, masks_flat)  # [B*T, 64, 64]
        return policy_flat.view(B, T, 64, 64)

    # ──────────────────────────────────────────────────────────────────
    #  Helper: flatten [T × batched_graph] → single graph with [B,T,64] order
    # ──────────────────────────────────────────────────────────────────

    def _flatten_graph_seq_BT(
        self,
        graph_sequence: List[ChessGraph],
        B: int,
    ) -> ChessGraph:
        """
        Flatten a list of T batched ChessGraphs into a single mega-graph
        with [B, T, 64] node ordering (B-major), suitable for
        ``h_node.view(B, T, 64, d_node)`` inside GameLevelEncoder.

        Input layout per timestep:
            graph_sequence[t].node_features: [B*64, d]
            — nodes ordered as (b=0,sq=0..63), (b=1,sq=0..63), ...

        Output layout (B-major):
            (b=0,t=0,sq=0..63), (b=0,t=1,sq=0..63), ..., (b=0,t=T-1,sq=0..63),
            (b=1,t=0,sq=0..63), ...

        This ensures .view(B, T, 64, d) correctly groups all timesteps
        of the same batch item together.
        """
        T = len(graph_sequence)
        device = graph_sequence[0].node_features.device
        d_feat = graph_sequence[0].node_features.shape[-1]

        # ── Node features: reorder from [T, B, 64, d] to [B, T, 64, d] ──
        node_per_t = [g.node_features.view(B, 64, d_feat) for g in graph_sequence]
        # Stack along new dim → [T, B, 64, d], then permute → [B, T, 64, d]
        all_node_feats = (
            torch.stack(node_per_t, dim=0)      # [T, B, 64, d]
            .permute(1, 0, 2, 3)                # [B, T, 64, d]
            .contiguous()
            .view(-1, d_feat)                    # [B*T*64, d]
        )

        # ── Edges: remap indices from T-major to B-major ordering ──
        # In graph_sequence[t], node index n belongs to batch b = n // 64,
        # square sq = n % 64.  In B-major layout that node sits at
        # index (b*T + t)*64 + sq.
        all_edge_indices = []
        all_edge_feats = []
        all_edge_types = []

        for t, g in enumerate(graph_sequence):
            if g.edge_index.shape[1] > 0:
                ei = g.edge_index                   # [2, E_t]
                # Guard: edge indices must be within [0, B*64)
                if ei.max() >= B * 64:
                    raise ValueError(
                        f"edge_index max {ei.max().item()} >= B*64={B*64} "
                        f"in graph_sequence[{t}]. Check data pipeline."
                    )
                b_idx = ei // 64                    # batch item
                sq_idx = ei % 64                    # square
                new_ei = (b_idx * T + t) * 64 + sq_idx
                all_edge_indices.append(new_ei)
                all_edge_feats.append(g.edge_features)
                all_edge_types.append(g.edge_types)

        if all_edge_indices:
            edge_index = torch.cat(all_edge_indices, dim=1)
            edge_feat = torch.cat(all_edge_feats, dim=0)
            edge_types = torch.cat(all_edge_types, dim=0)
        else:
            edge_index = torch.zeros(2, 0, dtype=torch.long, device=device)
            edge_feat = torch.zeros(0, D_RAW_EDGE, device=device)
            edge_types = torch.zeros(0, dtype=torch.long, device=device)

        return ChessGraph(
            node_features=all_node_feats,
            edge_index=edge_index,
            edge_features=edge_feat,
            edge_types=edge_types,
        )

    # ──────────────────────────────────────────────────────────────────
    #  Phase 1 backward compat: window-based forward (delegates to V1 style)
    # ──────────────────────────────────────────────────────────────────

    def forward_phase1(
        self,
        graph_sequence: List[ChessGraph],
        legal_mask: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Backward-compatible window-based forward.
        Wraps the new architecture to accept the old-style [T] graph list.
        """
        T = len(graph_sequence)
        B = graph_sequence[0].node_features.shape[0] // 64
        device = graph_sequence[0].node_features.device

        # Flatten with correct [B, T, 64] node ordering
        graphs_flat = self._flatten_graph_seq_BT(graph_sequence, B)
        if attention_mask is None:
            attention_mask = torch.ones(B, T, dtype=torch.bool, device=device)
        else:
            attention_mask = attention_mask.to(device=device, dtype=torch.bool)

        # Skip policy computation inside forward_full_game — we only need
        # the last position's policy, which we compute separately below.
        out = self.forward_full_game(
            graphs_flat, B, T, attention_mask, legal_masks=None,
        )

        # Return last-position outputs for backward compat
        game_emb_last = out["game_emb"][:, -1]          # [B, d_z]
        h_node_last = out["h_node_seq"][:, -1]          # [B, 64, d_node]
        policy_logits = self.policy_head(
            game_emb_last, h_node_last,
            legal_mask if legal_mask is not None else torch.ones(B, 64, 64, device=device),
        )

        # Legacy behavior: in eval mode return normalized policy.
        # In train mode keep logits for CE-based losses.
        if self.training:
            policy_out = policy_logits
        else:
            policy_out = F.softmax(policy_logits.view(B, -1), dim=-1).view(B, 64, 64)

        return {
            "h_node": h_node_last,
            "graph_emb": h_node_last.mean(dim=1),  # [B, d_node] (legacy compatibility)
            "graph_emb_z": game_emb_last,
            "value": self.value_head(game_emb_last),
            "policy": policy_out,
            "policy_logits": policy_logits,
        }

    # ──────────────────────────────────────────────────────────────────
    #  Phase 2: World Model (Parallel)
    # ──────────────────────────────────────────────────────────────────

    def encode_to_z(
        self,
        graphs_flat: ChessGraph,
        batch_size: int,
        max_seq_len: int,
        attention_mask: Optional[torch.Tensor] = None,
        detach_encoder: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Encode full game to VAE latent space.
        Returns: z [B,T,d_z], mu [B,T,d_z], logvar [B,T,d_z]

        Args:
            detach_encoder: If True (default), detach game_emb before VAE posterior
                           to isolate encoder from VAE gradients. Set False when
                           Phase2Trainer wants encoder to receive VAE gradient.

        NOTE: Phase2Trainer does NOT use this method directly — it calls
        encode_game() then vae_posterior() separately, with its own centralized
        _encoder_grad_policy() controlling detach behavior per component
        (VAE vs Diffusion/EBM).  This method is used by dream(), encode(),
        and legacy/testing code paths.
        """
        enc = self.encode_game(graphs_flat, batch_size, max_seq_len, attention_mask)
        game_emb = enc["game_emb"]

        # VAE posterior network has its own MLP bottleneck.
        # Detach isolates encoder from VAE gradients by default;
        # set detach_encoder=False to allow end-to-end VAE gradient into encoder.
        if detach_encoder:
            mu, logvar = self.vae_posterior(game_emb.detach())
        else:
            mu, logvar = self.vae_posterior(game_emb)

        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + std * eps

        return z, mu, logvar

    def forward_phase2_parallel(
        self,
        graphs_flat: ChessGraph,
        batch_size: int,
        max_seq_len: int,
        attention_mask: Optional[torch.Tensor] = None,
        action_sequence: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Phase 2 world model: encode entire game, predict all transitions in parallel.
        """
        self.require_phase2_modules("transition", "vae_decoder", "value_head_z")
        z_seq, mu, logvar = self.encode_to_z(
            graphs_flat, batch_size, max_seq_len, attention_mask
        )

        # Parallel transition: predict z_{t+1} for ALL t at once
        z_next, z_next_mu, z_next_logvar = self.transition(
            z_seq,
            attention_mask,
            action_sequence=action_sequence,
        )

        # Decode last position as example
        z_last = z_seq[:, -1]
        decoded = self.vae_decoder(z_last)
        value_z = self.value_head_z(z_last)

        return {
            "z_seq": z_seq,           # [B, T, d_z]
            "mu": mu,
            "logvar": logvar,
            "z_next": z_next,         # [B, T, d_z]
            "z_next_mu": z_next_mu,
            "z_next_logvar": z_next_logvar,
            "decoded": decoded,
            "value_z": value_z,
            "attention_mask": attention_mask,
        }

    # ── Backward compat: window-based Phase 2 forward ──
    def forward_phase2(
        self,
        graph_seq_t: List[ChessGraph],
        graph_seq_t1: Optional[List[ChessGraph]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Backward-compatible Phase 2 forward using [T] graph lists."""
        self.require_phase2_modules("vae_decoder", "value_head_z")
        T = len(graph_seq_t)
        B = graph_seq_t[0].node_features.shape[0] // 64
        device = graph_seq_t[0].node_features.device

        graphs_flat_t = self._flatten_graph_seq_BT(graph_seq_t, B)
        attention_mask_t = torch.ones(B, T, dtype=torch.bool, device=device)
        z_seq_t, mu_t, logvar_t = self.encode_to_z(
            graphs_flat_t, B, T, attention_mask_t,
        )

        z_t = z_seq_t[:, -1]
        out = {
            "z": z_t,
            "mu": mu_t[:, -1],
            "logvar": logvar_t[:, -1],
            "decoded": self.vae_decoder(z_t),
            "value_z": self.value_head_z(z_t),
        }

        if graph_seq_t1 is not None:
            self.require_phase2_modules("transition")
            graphs_flat_t1 = self._flatten_graph_seq_BT(graph_seq_t1, B)
            attention_mask_t1 = torch.ones(B, len(graph_seq_t1), dtype=torch.bool, device=device)
            z_target_seq, _, _ = self.encode_to_z(
                graphs_flat_t1, B, len(graph_seq_t1), attention_mask_t1,
            )
            z_next_seq, _, _ = self.transition(z_seq_t, attention_mask_t)
            out["z_next"] = z_next_seq[:, -1]
            out["z_target"] = z_target_seq[:, -1]

        return out

    # ── Backward compat: single-step encode ──
    def encode(
        self, graph_sequence: List[ChessGraph],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Backward-compatible encode that returns (z, mu, logvar) for last position."""
        T = len(graph_sequence)
        B = graph_sequence[0].node_features.shape[0] // 64
        device = graph_sequence[0].node_features.device

        # Flatten with correct [B, T, 64] node ordering
        graphs_flat = self._flatten_graph_seq_BT(graph_sequence, B)
        attention_mask = torch.ones(B, T, dtype=torch.bool, device=device)
        z_seq, mu_seq, logvar_seq = self.encode_to_z(graphs_flat, B, T, attention_mask)

        # Return last position
        return z_seq[:, -1], mu_seq[:, -1], logvar_seq[:, -1]

    # ──────────────────────────────────────────────────────────────────
    #  Phase 3: Hierarchical + Adversarial (Parallel)
    # ──────────────────────────────────────────────────────────────────

    def forward_phase3_adversarial(
        self,
        z_start: torch.Tensor,
        max_moves: int = 40,
    ) -> Dict[str, torch.Tensor]:
        """Adversarial self-play (same as V1, operates on z-vectors)."""
        if self.adversarial is None:
            raise RuntimeError(
                "AdversarialDynamics not created. Set include_phase3_modules=True "
                "in ChessGNNModel constructor."
            )
        return self.adversarial.training_losses(z_start, max_moves=max_moves)

    def forward_phase3_hierarchical(
        self,
        z_sequence: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Parallel hierarchical loss on a z-sequence.
        ALL levels computed in single forward pass (no loops).
        """
        if self.hierarchical is None:
            raise RuntimeError(
                "HierarchicalGameTransformer not created. Set include_phase3_modules=True "
                "in ChessGNNModel constructor."
            )
        return self.hierarchical.compute_loss(z_sequence, attention_mask)

    # ──────────────────────────────────────────────────────────────────
    #  Incremental encoding (for self-play)
    # ──────────────────────────────────────────────────────────────────

    @torch.no_grad()
    def encode_incremental(
        self,
        graph: ChessGraph,
        kv_caches: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        rope_offset: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Encode a single position incrementally using KV-cache.

        Used during self-play for efficient sequential encoding.
        Each call processes one new position in O(1) via cached attention.

        Args:
            graph: ChessGraph for the current position (64 nodes)
            kv_caches: KV-caches from previous call (None for first position)
            rope_offset: Position index (move number) for RoPE
        Returns:
            game_emb: [1, d_z] — contextualized position embedding
            h_node: [1, 64, d_node] — per-square node embeddings
            new_kv_caches: Updated KV-caches for next call
        """
        # GNN encode single position
        h_node, h_edge = self.gnn_encoder.encode(
            graph.node_features, graph.edge_features,
            graph.edge_index, graph.edge_types,
        )
        h_node = h_node.view(1, 64, self.d_node)  # [1, 64, d_node]

        # Attentive readout → graph embedding (match GameLevelEncoder: [B, T, 64, d] → sum over 64)
        h_node_rd = h_node.unsqueeze(1)  # [1, 1, 64, d_node]
        attn_w = torch.sigmoid(self.game_encoder.readout_attn(h_node_rd))  # [1, 1, 64, 1]
        graph_emb = (attn_w * h_node_rd).sum(dim=2).squeeze(1)  # [1, d_node]

        # Project to z-space
        z_input = self.pos_to_z(graph_emb).unsqueeze(1)  # [1, 1, d_z]

        # GameTransformer with KV-cache
        if kv_caches is None:
            game_emb, new_caches = self.game_transformer.forward_with_cache(z_input)
        else:
            game_emb, new_caches = self.game_transformer.forward_with_cache(
                z_input, kv_caches=kv_caches, rope_offset=rope_offset,
            )

        # SquareCrossAttention (enrich with spatial info)
        h_node_4d = h_node.unsqueeze(1)  # [1, 1, 64, d_node]
        game_emb = self.square_cross_attn(game_emb, h_node_4d)
        game_emb = game_emb.squeeze(1)  # [1, d_z]

        return game_emb, h_node, new_caches

    # ──────────────────────────────────────────────────────────────────
    #  Inference
    # ──────────────────────────────────────────────────────────────────

    @torch.no_grad()
    def diffusion_refine(
        self,
        z: torch.Tensor,
        edge_index: Optional[torch.Tensor] = None,
        n_edges: int = 400,
        n_steps: int = 10,
        use_ddim: bool = True,
        decode_to_raw: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Refine latent z into denoised GNN embeddings via diffusion.

        Closes the gap between diffusion training and inference by using
        the trained ConditionalGraphDiffusion to generate clean node/edge
        embeddings from a latent vector z.

        Args:
            z:            [B, d_z] latent vector (from encoder or transition)
            edge_index:   [2, E] template edge structure (uses random if None)
            n_edges:      number of edges when no edge_index given
            n_steps:      DDIM steps (fewer = faster, default 10)
            use_ddim:     if True, DDIM deterministic; if False, DDPM stochastic
            decode_to_raw:if True, also run VAE decoder to get raw features
        Returns dict:
            h_node:       [B, 64, d_node] denoised node embeddings
            h_edge:       [E, d_edge] denoised edge embeddings
            node_raw:     [B, 64, D_RAW_NODE] decoded raw features (if decode_to_raw)
        """
        self.require_phase2_modules("diffusion")
        if decode_to_raw:
            self.require_phase2_modules("h_node_to_z", "vae_decoder")

        B = z.size(0)
        device = z.device

        if edge_index is None:
            # Create a placeholder fully-connected template, rebased for B > 1
            src = torch.arange(64, device=device).repeat_interleave(64)[:n_edges]
            dst = torch.arange(64, device=device).repeat(64)[:n_edges]
            # Rebase for each graph in the batch so all B graphs get message passing
            if B > 1:
                src_all = torch.cat([src + b * 64 for b in range(B)], dim=0)
                dst_all = torch.cat([dst + b * 64 for b in range(B)], dim=0)
            else:
                src_all, dst_all = src, dst
            edge_index = torch.stack([src_all, dst_all], dim=0)

        if use_ddim:
            h_node, h_edge = self.diffusion.sample_ddim(
                z, edge_index, edge_index.size(1), n_steps=n_steps,
            )
        else:
            h_node, h_edge = self.diffusion.sample_ddpm(
                z, edge_index, edge_index.size(1),
            )

        result = {"h_node": h_node, "h_edge": h_edge}

        if decode_to_raw:
            # Bridge: pool h_node over squares → project to d_z → VAE decoder
            h_node_pooled = h_node.mean(dim=1)  # [B, d_node]
            z_bridge = self.h_node_to_z(h_node_pooled)  # [B, d_z]
            decoded = self.vae_decoder(z_bridge)
            result["node_raw"] = decoded["node_logits"]

        return result

    @torch.no_grad()
    def correct_legality(
        self,
        h_node: torch.Tensor,
        h_edge: torch.Tensor,
        edge_index: torch.Tensor,
        node_logits: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, bool]:
        """Post-process decoded graph through EBM Langevin correction.

        Closes the gap between EBM training (contrastive divergence) and
        inference by applying the trained ChessEBM to refine decoded graph
        embeddings toward legality.

        Args:
            h_node:      [B, 64, d_node] or [64, d_node] node embeddings
            h_edge:      [E, d_edge] edge embeddings
            edge_index:  [2, E]
            node_logits: [B, 64, d_raw_node] optional decoded logits for validation
        Returns:
            h_node_c: corrected node embeddings
            h_edge_c: corrected edge embeddings
            is_valid:  whether final output passed rule-based check
        """
        self.require_phase2_modules("ebm", "h_node_to_z", "vae_decoder")
        pipeline = LegalityPipeline(
            self.ebm, self.rule_validator, max_retries=2,
        )

        # Always decode fresh logits from corrected embeddings for validation.
        # This avoids "always valid" behavior when node_logits is not supplied.
        def _decode_logits_for_validation(
            h_node_cur: torch.Tensor,
            _h_edge_cur: torch.Tensor,
        ) -> torch.Tensor:
            h_node_in = h_node_cur
            if h_node_in.dim() == 2:
                h_node_in = h_node_in.unsqueeze(0)
            z_bridge = self.h_node_to_z(h_node_in.mean(dim=1))
            return self.vae_decoder(z_bridge)["node_logits"]

        # LegalityPipeline uses Langevin dynamics (autograd on h_node/h_edge),
        # so temporarily re-enable gradients even though this method is no_grad.
        with torch.enable_grad():
            h_node_c, h_edge_c, is_valid, _ = pipeline.correct(
                h_node,
                h_edge,
                edge_index,
                node_logits=node_logits,
                decode_fn=_decode_logits_for_validation,
            )
        return h_node_c, h_edge_c, is_valid

    @torch.no_grad()
    def dream(
        self,
        graph_input,
        batch_size: Optional[int] = None,
        max_seq_len: Optional[int] = None,
        attention_mask: Optional[torch.Tensor] = None,
        n_steps: int = 20,
        use_parallel: bool = False,
        action_sequence: Optional[torch.Tensor] = None,
        n_futures: Optional[int] = None,
        depth: Optional[int] = None,
        refine_with_diffusion: bool = False,
        correct_legality: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Dream future positions.

        Supports both current API (graph_input=graphs_flat, batch_size, max_seq_len)
        and legacy API (graph_input=graph_sequence, n_futures, depth).

        Args:
            action_sequence: Optional [B, n_steps] future move ids for
                             action-conditioned latent dreaming.  When omitted,
                             the transition uses its explicit null-action token.
            refine_with_diffusion: If True, run diffusion refinement on the
                                   final dreamed z to produce denoised GNN embeddings.
            correct_legality:      If True, apply EBM Langevin correction to the
                                   diffusion-refined or VAE-decoded outputs.
        """
        self.require_phase2_modules("transition", "value_head_z")
        if refine_with_diffusion:
            self.require_phase2_modules("diffusion")
        if n_futures is not None:
            n_steps = n_futures

        if isinstance(graph_input, list):
            graph_sequence = graph_input
            T = len(graph_sequence)
            B = graph_sequence[0].node_features.shape[0] // 64
            device = graph_sequence[0].node_features.device
            graphs_flat = self._flatten_graph_seq_BT(graph_sequence, B)
            attention_mask = torch.ones(B, T, dtype=torch.bool, device=device)
            z_seq, _, _ = self.encode_to_z(graphs_flat, B, T, attention_mask)
        else:
            if batch_size is None or max_seq_len is None:
                raise ValueError("batch_size and max_seq_len are required when passing graphs_flat")
            graphs_flat = graph_input
            B = batch_size
            T = max_seq_len
            z_seq, _, _ = self.encode_to_z(graphs_flat, B, T, attention_mask)

        if depth is not None and depth <= 1:
            use_parallel = False

        z_last = z_seq[:, -1]

        if use_parallel:
            traj = self.transition.parallel_dream(
                z_last,
                n_steps=n_steps,
                action_sequence=action_sequence,
            )
        else:
            traj = self.transition.dream(
                z_last,
                n_steps=n_steps,
                action_sequence=action_sequence,
            )

        # Evaluate trajectory
        values = self.value_head_z(traj.reshape(-1, self.d_z)).view(traj.size(0), -1)

        result = {
            "trajectory": traj,
            "values": values,
            "z_current": z_last,
            # Legacy keys expected by older tests/scripts.
            "mean_value": values.mean(dim=0),   # [B] — average over time steps per batch element
            "std_value": values.std(dim=0, unbiased=False),
            "plan": traj,
        }

        # ── Optional: diffusion refinement on final dreamed state ──
        if refine_with_diffusion:
            z_final = traj[-1]  # [B, d_z]
            diff_out = self.diffusion_refine(z_final, n_steps=10, use_ddim=True)
            result["diffusion_h_node"] = diff_out["h_node"]
            result["diffusion_h_edge"] = diff_out["h_edge"]

            # Optional: EBM legality correction on diffusion output
            if correct_legality:
                e_idx = torch.zeros(2, 0, dtype=torch.long, device=z_final.device)
                if diff_out["h_edge"].size(0) > 0:
                    e_idx = torch.stack([
                        torch.arange(64, device=z_final.device).repeat_interleave(
                            min(diff_out["h_edge"].size(0) // 64, 64)
                        )[:diff_out["h_edge"].size(0)],
                        torch.arange(64, device=z_final.device).repeat(64)[:diff_out["h_edge"].size(0)],
                    ], dim=0)
                h_node_c, h_edge_c, is_valid = self.correct_legality(
                    diff_out["h_node"], diff_out["h_edge"], e_idx,
                )
                result["corrected_h_node"] = h_node_c
                result["corrected_h_edge"] = h_edge_c
                result["is_legal"] = is_valid

        return result

    @torch.no_grad()
    def select_move(
        self,
        graph_sequence: List[ChessGraph],
        legal_mask: torch.Tensor,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """Select a move from the last position in a graph sequence."""
        out = self.forward_phase1(graph_sequence, legal_mask)
        logits = out.get("policy_logits", out["policy"])  # masked logits [B, 64, 64]

        if temperature == 0:
            return logits.view(logits.size(0), -1).argmax(dim=-1)
        else:
            scaled = logits.view(logits.size(0), -1) / temperature
            return torch.multinomial(F.softmax(scaled, dim=-1), 1).squeeze(-1)

    # ──────────────────────────────────────────────────────────────────
    #  Parameter groups
    # ──────────────────────────────────────────────────────────────────

    def phase1_parameters(self):
        """Parameters trained in Phase 1 (full-game encoding + value/policy)."""
        return (
            list(self.gnn_encoder.parameters())
            + list(self.game_encoder.readout_attn.parameters())
            + list(self.pos_to_z.parameters())
            + list(self.game_transformer.parameters())
            + list(self.square_cross_attn.parameters())
            + list(self.value_head.parameters())
            + list(self.policy_head.parameters())
        )

    def phase2_parameters(self):
        """Parameters trained in Phase 2 (includes encoder for freeze/unfreeze)."""
        vae_params = list(self.vae_posterior.parameters())
        vae_params += self._params_or_empty(self.vae_decoder)
        vae_params += self._params_or_empty(self.h_node_to_z)
        return {
            "vae": vae_params,
            "transition": self._params_or_empty(self.transition),
            "diffusion": self._params_or_empty(self.diffusion),
            "ebm": self._params_or_empty(self.ebm),
            "value_z": self._params_or_empty(self.value_head_z),
            "policy_z": self._params_or_empty(self.policy_head_z),
            "encoder": (
                list(self.gnn_encoder.parameters())
                + list(self.game_encoder.readout_attn.parameters())
                + list(self.pos_to_z.parameters())
                + list(self.game_transformer.parameters())
                + list(self.square_cross_attn.parameters())
            ),
        }

    def phase3_parameters(self):
        """Parameters trained in Phase 3 (legacy)."""
        params: Dict[str, list] = {
            "dreaming_value": self._params_or_empty(self.value_head_z),
        }
        if self.adversarial is not None:
            params["adversarial"] = list(self.adversarial.parameters())
        if self.hierarchical is not None:
            params["hierarchical"] = list(self.hierarchical.parameters())
        return params

    def phase3_selfplay_parameters(self, config) -> List[Dict]:
        """Parameter groups for Phase 3 self-play with per-component learning rates."""
        groups = []

        # Encoder (frozen by default, or very slow LR)
        encoder_lr = getattr(config, "phase3_encoder_lr", 0.0)
        if encoder_lr > 0:
            groups.append({
                "params": (
                    list(self.gnn_encoder.parameters())
                    + list(self.game_encoder.readout_attn.parameters())
                    + list(self.pos_to_z.parameters())
                    + list(self.game_transformer.parameters())
                    + list(self.square_cross_attn.parameters())
                ),
                "lr": encoder_lr,
            })

        # Value heads
        value_params = list(self.value_head.parameters()) + self._params_or_empty(self.value_head_z)
        if value_params:
            groups.append({
                "params": value_params,
                "lr": getattr(config, "phase3_value_lr", 1e-4),
            })

        # Policy heads
        policy_params = list(self.policy_head.parameters()) + self._params_or_empty(self.policy_head_z)
        if policy_params:
            groups.append({
                "params": policy_params,
                "lr": getattr(config, "phase3_policy_lr", 1e-4),
            })

        # Transition model (fine-tune)
        transition_params = self._params_or_empty(self.transition)
        if transition_params:
            groups.append({
                "params": transition_params,
                "lr": getattr(config, "phase3_transition_lr", 3e-5),
            })

        # Hierarchical
        if self.hierarchical is not None:
            groups.append({
                "params": list(self.hierarchical.parameters()),
                "lr": getattr(config, "phase3_hierarchical_lr", 1e-4),
            })

        # Adversarial
        if self.adversarial is not None:
            groups.append({
                "params": list(self.adversarial.parameters()),
                "lr": getattr(config, "phase3_adversarial_lr", 3e-4),
            })

        # VAE posterior network (slow fine-tune)
        groups.append({
            "params": list(self.vae_posterior.parameters()),
            "lr": getattr(config, "phase3_vae_lr", 1e-5),
        })

        return groups

    def param_count(self) -> Dict[str, int]:
        """Return parameter counts per component."""
        components: Dict[str, Optional[nn.Module]] = {
            "gnn_encoder": self.gnn_encoder,
            "game_encoder_readout": self.game_encoder.readout_attn,
            "pos_to_z": self.pos_to_z,
            "game_transformer": self.game_transformer,
            "square_cross_attn": self.square_cross_attn,
            "value_head": self.value_head,
            "policy_head": self.policy_head,
            "vae_posterior": self.vae_posterior,
            "vae_decoder": self.vae_decoder,
            "transition": self.transition,
            "value_head_z": self.value_head_z,
            "policy_head_z": self.policy_head_z,
            "diffusion": self.diffusion,
            "ebm": self.ebm,
            "adversarial": self.adversarial,
            "hierarchical": self.hierarchical,
        }
        counts = {}
        for name, module in components.items():
            if module is not None:
                counts[name] = sum(p.numel() for p in module.parameters())
            else:
                counts[name] = 0
        counts["total"] = sum(p.numel() for p in self.parameters())
        return counts
