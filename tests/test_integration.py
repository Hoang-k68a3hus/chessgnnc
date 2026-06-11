"""
Integration tests for the unified ChessGNN model, data pipeline, and training.

Tests cover:
  - ChessGNNModel construction and parameter counting
  - Phase 1 forward (supervised)
  - Phase 2 forward (world model / VAE / transition / diffusion / EBM)
  - Phase 3 forward (adversarial + hierarchical)
  - Inference methods (dream, select_move)
  - Data pipeline (collate, batch)
  - Checkpoint save/load roundtrip
  - Gradient flow through all phases
  - Trainer step functions
"""

from __future__ import annotations

import math
import os
import tempfile
from typing import Dict, List

import chess
import pytest
import torch
import torch.nn as nn

from chessgnn.graph_representation import (
    ChessGraph, board_to_graph, D_RAW_NODE, D_RAW_EDGE,
    _BoardCache, _compute_fork_bitboard,
)
from chessgnn.model import ChessGNNModel
from chessgnn.data_pipeline import (
    ChessGraphDataset, FENDataset,
    chess_collate_fn, _batch_graphs,
    move_to_index, index_to_move, legal_moves_mask,
)
from chessgnn.training import (
    TrainConfig, TrainingOrchestrator,
    Phase1Trainer, Phase2Trainer, Phase3Trainer,
    save_checkpoint, load_checkpoint,
)


# ---------------------------------------------------------------------------
#  Test fixtures
# ---------------------------------------------------------------------------

D_NODE = 128
D_EDGE = 64
D_Z = 256
D_S = 128
D_P = 64
T = 8
B = 2  # batch size


def _make_graph(board: chess.Board = None) -> ChessGraph:
    """Create a ChessGraph from a board (default: starting position)."""
    if board is None:
        board = chess.Board()
    return board_to_graph(board)


def _make_graph_seq(T: int = 8, board: chess.Board = None) -> List[ChessGraph]:
    """Create a sequence of T identical graphs for testing."""
    g = _make_graph(board)
    return [g] * T


def _make_batched_graph_seq(T: int = 8, B: int = 2) -> List[ChessGraph]:
    """Create a batched graph sequence: T batched ChessGraphs, each with B copies."""
    g = _make_graph()
    batched_seq = []
    for _ in range(T):
        batched_seq.append(_batch_graphs([g] * B))
    return batched_seq


def _small_model(**kwargs) -> ChessGNNModel:
    """Create a small ChessGNNModel for testing."""
    defaults = dict(
        d_node=D_NODE, d_edge=D_EDGE, d_z=D_Z,
        d_s=D_S, d_p=D_P,
        n_heads=4, n_gnn_layers=2,
        temporal_window=T,
        n_temporal_layers=1, n_temporal_heads=2,
        diffusion_steps=5, n_diffusion_layers=2,
        n_ebm_layers=2, n_ebm_heads=2,
        d_hidden_policy=128,
        dropout=0.0,
    )
    defaults.update(kwargs)
    return ChessGNNModel(**defaults)


# ---------------------------------------------------------------------------
#  Model construction
# ---------------------------------------------------------------------------

class TestModelConstruction:
    """Tests for ChessGNNModel instantiation and parameter counts."""

    def test_model_creates_all_components(self):
        model = _small_model()
        assert hasattr(model, "gnn_encoder")
        assert hasattr(model, "st_encoder")
        assert hasattr(model, "value_head")
        assert hasattr(model, "policy_head")
        assert hasattr(model, "vae_encoder")
        assert hasattr(model, "vae_decoder")
        assert hasattr(model, "transition")
        assert hasattr(model, "diffusion")
        assert hasattr(model, "ebm")
        assert hasattr(model, "adversarial")
        assert hasattr(model, "hierarchical")
        assert hasattr(model, "dreaming_engine")

    def test_param_count_positive(self):
        model = _small_model()
        counts = model.param_count()
        assert counts["total"] > 0
        for name, count in counts.items():
            assert count >= 0, f"{name} has negative param count"

    def test_param_count_total_matches_module(self):
        model = _small_model()
        counts = model.param_count()
        real_total = sum(p.numel() for p in model.parameters())
        assert counts["total"] == real_total

    def test_phase_parameter_groups_nonempty(self):
        model = _small_model()

        p1 = model.phase1_parameters()
        assert len(p1) > 0

        p2 = model.phase2_parameters()
        for key in ("vae", "transition", "diffusion", "ebm", "value_z", "policy_z"):
            assert key in p2
            assert len(p2[key]) > 0, f"Phase 2 '{key}' is empty"

        p3 = model.phase3_parameters()
        for key in ("adversarial", "hierarchical", "dreaming_value"):
            assert key in p3
            assert len(p3[key]) > 0, f"Phase 3 '{key}' is empty"


# ---------------------------------------------------------------------------
#  Phase 1: Supervised forward
# ---------------------------------------------------------------------------

class TestPhase1:
    """Tests for forward_phase1."""

    def test_forward_shapes(self):
        model = _small_model()
        seq = _make_batched_graph_seq(T, B)
        legal = torch.ones(B, 64, 64)

        out = model.forward_phase1(seq, legal)

        assert out["h_node"].shape == (B, 64, D_NODE)
        assert out["graph_emb"].shape == (B, D_NODE)
        assert out["value"].shape == (B, 1)
        assert out["policy"].shape == (B, 64, 64)

    def test_policy_sums_to_one(self):
        model = _small_model()
        model.eval()
        seq = _make_batched_graph_seq(T, B)
        legal = torch.ones(B, 64, 64)

        with torch.no_grad():
            out = model.forward_phase1(seq, legal)
        policy_sum = out["policy"].view(B, -1).sum(dim=-1)
        assert torch.allclose(policy_sum, torch.ones(B), atol=1e-4)

    def test_value_in_range(self):
        model = _small_model()
        model.eval()
        seq = _make_batched_graph_seq(T, B)

        with torch.no_grad():
            out = model.forward_phase1(seq)
        assert (out["value"] >= -1).all() and (out["value"] <= 1).all()

    def test_gradient_flow_phase1(self):
        model = _small_model()
        seq = _make_batched_graph_seq(T, B)
        legal = torch.ones(B, 64, 64)

        out = model.forward_phase1(seq, legal)
        loss = out["value"].mean() + out["policy"].sum()
        loss.backward()

        # Check GNN encoder has gradients
        has_grad = any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in model.gnn_encoder.parameters()
        )
        assert has_grad, "GNN encoder should have gradients in Phase 1"


# ---------------------------------------------------------------------------
#  Phase 2: World Model forward
# ---------------------------------------------------------------------------

class TestPhase2:
    """Tests for encode and forward_phase2."""

    def test_encode_shapes(self):
        model = _small_model()
        seq = _make_batched_graph_seq(T, B)

        z, mu, logvar = model.encode(seq)

        assert z.shape == (B, D_Z)
        assert mu.shape == (B, D_Z)
        assert logvar.shape == (B, D_Z)

    def test_forward_phase2_without_next(self):
        model = _small_model()
        seq = _make_batched_graph_seq(T, B)

        out = model.forward_phase2(seq)

        assert "z" in out
        assert "decoded" in out
        assert "value_z" in out
        assert "z_next" not in out  # no next seq provided

    def test_forward_phase2_with_next(self):
        model = _small_model()
        seq_t = _make_batched_graph_seq(T, B)
        seq_t1 = _make_batched_graph_seq(T, B)

        out = model.forward_phase2(seq_t, seq_t1)

        assert "z_next" in out
        assert "z_target" in out
        assert out["z_next"].shape == (B, D_Z)
        assert out["z_target"].shape == (B, D_Z)

    def test_gradient_flow_vae(self):
        model = _small_model()
        seq = _make_batched_graph_seq(T, B)

        out = model.forward_phase2(seq)
        loss = out["z"].mean() + out["decoded"]["node_logits"].mean()
        loss.backward()

        has_grad = any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in model.vae_decoder.parameters()
        )
        assert has_grad, "VAE decoder should have gradients"


# ---------------------------------------------------------------------------
#  Phase 3: Adversarial + Hierarchical
# ---------------------------------------------------------------------------

class TestPhase3:
    """Tests for Phase 3 forward methods."""

    def test_adversarial_forward(self):
        model = _small_model()
        z = torch.randn(B, D_Z)

        out = model.forward_phase3_adversarial(z, max_moves=5)

        assert "policy_loss_w" in out
        assert "policy_loss_b" in out
        assert "value_loss" in out
        assert "n_steps" in out

    def test_hierarchical_forward(self):
        model = _small_model()
        z_seq = torch.randn(B, 22, D_Z)

        total_loss, loss_dict = model.forward_phase3_hierarchical(z_seq)

        assert total_loss.dim() == 0  # scalar
        assert isinstance(loss_dict, dict)

    def test_gradient_flow_adversarial(self):
        model = _small_model()
        z = torch.randn(B, D_Z)

        out = model.forward_phase3_adversarial(z, max_moves=5)
        loss = out["policy_loss_w"] + out["policy_loss_b"] + out["value_loss"]
        loss.backward()

        has_grad = any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in model.adversarial.parameters()
        )
        assert has_grad, "Adversarial module should have gradients"


# ---------------------------------------------------------------------------
#  Inference methods
# ---------------------------------------------------------------------------

class TestInference:
    """Tests for dream and select_move."""

    def test_dream(self):
        model = _small_model()
        model.eval()
        seq = _make_batched_graph_seq(T, B)

        result = model.dream(seq, n_futures=3, depth=3)

        assert "mean_value" in result
        assert "std_value" in result
        assert "plan" in result

    def test_select_move(self):
        model = _small_model()
        model.eval()
        seq = _make_batched_graph_seq(T, B)
        legal = torch.ones(B, 64, 64)

        move_idx = model.select_move(seq, legal, temperature=1.0)

        assert move_idx.shape == (B,)
        assert (move_idx >= 0).all()
        assert (move_idx < 64 * 64).all()

    def test_select_move_deterministic(self):
        model = _small_model()
        model.eval()
        seq = _make_batched_graph_seq(T, B)
        legal = torch.ones(B, 64, 64)

        # With VAE sampling, z varies between calls even at temperature=0.
        # Fix the random seed to verify argmax is deterministic given same z.
        torch.manual_seed(42)
        move1 = model.select_move(seq, legal, temperature=0.0)
        torch.manual_seed(42)
        move2 = model.select_move(seq, legal, temperature=0.0)

        assert torch.equal(move1, move2), "Same seed + temperature=0 should be deterministic"


# ---------------------------------------------------------------------------
#  Data pipeline
# ---------------------------------------------------------------------------

class TestDataPipeline:
    """Tests for move encoding, legal mask, collation."""

    def test_move_to_index_roundtrip(self):
        move = chess.Move.from_uci("e2e4")
        idx = move_to_index(move)
        recovered = index_to_move(idx)
        assert recovered.from_square == move.from_square
        assert recovered.to_square == move.to_square

    def test_move_to_index_roundtrip_black_canonical(self):
        board = chess.Board()
        board.push_san("e4")
        move = chess.Move.from_uci("e7e5")

        idx = move_to_index(move, board.turn)
        assert idx == move_to_index(chess.Move.from_uci("e2e4"))

        recovered = index_to_move(idx, board.turn)
        assert recovered.from_square == move.from_square
        assert recovered.to_square == move.to_square

        mask = legal_moves_mask(board)
        assert mask[chess.E2, chess.E4]
        assert not mask[chess.E7, chess.E5]

    def test_legal_moves_mask_shape(self):
        board = chess.Board()
        mask = legal_moves_mask(board)
        assert mask.shape == (64, 64)

    def test_legal_moves_mask_nonzero(self):
        board = chess.Board()
        mask = legal_moves_mask(board)
        assert mask.sum() == len(list(board.legal_moves))

    def test_batch_graphs(self):
        g1 = _make_graph()
        g2 = _make_graph(chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"))
        batched = _batch_graphs([g1, g2])

        assert batched.node_features.shape[0] == 128  # 64 + 64
        assert batched.node_features.shape[1] == D_RAW_NODE

    def test_collate_supervised(self):
        board = chess.Board()
        g = board_to_graph(board)
        seq = [g] * T

        sample = {
            "graph_seq": seq,
            "legal_mask": legal_moves_mask(board),
            "policy_target": move_to_index(chess.Move.from_uci("e2e4")),
            "value_target": 0.5,
        }
        batch = chess_collate_fn([sample, sample])

        assert len(batch["graph_seq"]) == T
        assert batch["graph_seq"][0].node_features.shape[0] == 128  # B=2 * 64
        assert batch["legal_mask"].shape == (2, 64, 64)
        assert batch["policy_target"].shape == (2,)
        assert batch["value_target"].shape == (2,)

    def test_collate_world_model(self):
        g = _make_graph()
        sample = {
            "graph_seq_t": [g] * T,
            "graph_seq_t1": [g] * T,
        }
        batch = chess_collate_fn([sample, sample])

        assert len(batch["graph_seq_t"]) == T
        assert len(batch["graph_seq_t1"]) == T

    def test_collate_world_model_keeps_t1_masks(self):
        board = chess.Board()
        g = board_to_graph(board)
        legal_t1 = [legal_moves_mask(board)] * T
        attn_t1 = torch.ones(T, dtype=torch.bool)
        sample = {
            "graph_seq_t": [g] * T,
            "graph_seq_t1": [g] * T,
            "legal_masks_t1": legal_t1,
            "attention_mask_t1": attn_t1,
        }

        batch = chess_collate_fn([sample, sample])

        assert "legal_masks_t1" in batch
        assert "legal_mask_t1" in batch
        assert "attention_mask_t1" in batch
        assert batch["legal_masks_t1"].shape == (2, T, 64, 64)
        assert batch["legal_mask_t1"].shape == (2, 64, 64)
        assert batch["attention_mask_t1"].shape == (2, T)

    def test_collate_rejects_inconsistent_key_presence(self):
        board = chess.Board()
        g = board_to_graph(board)
        base_sample = {
            "graph_seq": [g] * T,
            "policy_target": move_to_index(chess.Move.from_uci("e2e4")),
            "value_target": 0.0,
        }
        with_legal = {**base_sample, "legal_mask": legal_moves_mask(board)}

        with pytest.raises(ValueError, match="Inconsistent batch: key 'legal_mask'"):
            chess_collate_fn([with_legal, base_sample])

    def test_collate_rejects_inconsistent_sequence_lengths(self):
        g = _make_graph()
        sample_a = {"graph_seq": [g] * T}
        sample_b = {"graph_seq": [g] * (T - 1)}

        with pytest.raises(ValueError, match="Inconsistent sequence length for 'graph_seq'"):
            chess_collate_fn([sample_a, sample_b])

    def test_fen_dataset(self):
        fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
        ]
        dataset = FENDataset(fens, temporal_window=T, shuffle=False)
        samples = list(dataset)

        assert len(samples) == 2
        assert len(samples[0]["graph_seq"]) == T
        assert samples[0]["legal_mask"].shape == (64, 64)


# ---------------------------------------------------------------------------
#  Checkpoint roundtrip
# ---------------------------------------------------------------------------

class TestCheckpoint:
    """Tests for save/load checkpoint."""

    def test_save_load_roundtrip(self):
        model = _small_model()
        # Set some known weights
        with torch.no_grad():
            for p in model.parameters():
                p.fill_(0.42)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test_ckpt.pt")
            save_checkpoint(model, path, epoch=5, phase=1, metrics={"loss": 0.1})

            model2 = _small_model()
            meta = load_checkpoint(model2, path)

            assert meta["epoch"] == 5
            assert meta["phase"] == 1
            assert meta["metrics"]["loss"] == 0.1

            # Verify weights match
            for p1, p2 in zip(model.parameters(), model2.parameters()):
                assert torch.equal(p1, p2), "Loaded weights should match saved weights"

    def test_save_creates_directory(self):
        model = _small_model()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "subdir", "ckpt.pt")
            save_checkpoint(model, path, epoch=1, phase=1)
            assert os.path.isfile(path)


class TestGraphRepresentationInternals:
    """Regression tests for internal graph feature helpers."""

    def test_fork_detection_uses_mover_color_not_turn(self):
        board = chess.Board("4k3/8/8/4n3/8/8/8/4K1Q1 w - - 0 1")
        cache = _BoardCache(board)

        move = chess.Move.from_uci("e5f3")
        is_fork = _compute_fork_bitboard(
            src=chess.E5,
            dst=chess.F3,
            piece_type=chess.KNIGHT,
            cache=cache,
            move=move,
        )

        assert is_fork


# ---------------------------------------------------------------------------
#  Trainer step functions (unit-test scale)
# ---------------------------------------------------------------------------

class TestTrainerSteps:
    """Test each trainer's train_step with synthetic data."""

    def test_phase1_train_step(self):
        model = _small_model()
        config = TrainConfig(device="cpu")
        trainer = Phase1Trainer(model, config)

        seq = _make_batched_graph_seq(T, B)
        legal = torch.ones(B, 64, 64)
        policy_target = torch.randint(0, 64 * 64, (B,))
        value_target = torch.randn(B)

        batch = {
            "graph_seq": seq,
            "legal_mask": legal,
            "policy_target": policy_target,
            "value_target": value_target,
        }

        metrics = trainer.train_step(batch)

        assert "loss" in metrics
        assert "policy_loss" in metrics
        assert "value_loss" in metrics
        assert "policy_acc_top1" in metrics
        assert metrics["loss"] > 0

    def test_phase2_train_step(self):
        model = _small_model()
        config = TrainConfig(device="cpu")
        trainer = Phase2Trainer(model, config)

        seq_t = _make_batched_graph_seq(T, B)
        seq_t1 = _make_batched_graph_seq(T, B)

        batch = {
            "graph_seq_t": seq_t,
            "graph_seq_t1": seq_t1,
        }

        metrics = trainer.train_step(batch, epoch=0)

        assert "vae" in metrics
        assert "transition" in metrics
        assert "diffusion" in metrics
        assert "ebm" in metrics

    def test_phase2_train_step_skips_nonfinite_batch(self):
        model = _small_model()
        config = TrainConfig(device="cpu")
        trainer = Phase2Trainer(model, config)

        g = _make_graph()
        sample = {
            "graph_seq_t": [g] * T,
            "graph_seq_t1": [g] * T,
            "attention_mask": torch.ones(T, dtype=torch.bool),
            "attention_mask_t1": torch.ones(T, dtype=torch.bool),
            "legal_masks": [legal_moves_mask(chess.Board())] * T,
            "policy_targets": [move_to_index(chess.Move.from_uci("e2e4"))] * T,
            "value_targets": [0.0] * T,
        }
        batch = chess_collate_fn([sample, sample])
        batch["graphs_flat"].node_features[0, 0] = float("nan")

        metrics = trainer.train_step(batch, epoch=1)
        assert math.isnan(metrics["weighted_loss"])

    def test_phase3_train_step(self):
        model = _small_model()
        config = TrainConfig(device="cpu", phase3_max_moves=5)
        trainer = Phase3Trainer(model, config)

        z_start = torch.randn(B, D_Z)

        metrics = trainer.train_step(z_start)

        assert "adv_value" in metrics
        assert "nash" in metrics
        assert "diversity" in metrics

    def test_phase1_weights_update(self):
        model = _small_model()
        config = TrainConfig(device="cpu")
        trainer = Phase1Trainer(model, config)

        # Snapshot initial weights
        w_before = model.gnn_encoder.layers[0].W_Q.weight.clone()

        seq = _make_batched_graph_seq(T, B)
        batch = {
            "graph_seq": seq,
            "legal_mask": torch.ones(B, 64, 64),
            "policy_target": torch.randint(0, 64 * 64, (B,)),
            "value_target": torch.randn(B),
        }
        trainer.train_step(batch)

        w_after = model.gnn_encoder.layers[0].W_Q.weight
        assert not torch.equal(w_before, w_after), "GNN weights should change after training step"

    def test_phase2_encoder_frozen_early(self):
        """Ensure Phase2 freezes st_encoder for first N epochs."""
        model = _small_model()
        config = TrainConfig(device="cpu", phase2_freeze_encoder_epochs=5)
        trainer = Phase2Trainer(model, config)

        seq_t = _make_batched_graph_seq(T, B)
        batch = {"graph_seq_t": seq_t, "graph_seq_t1": _make_batched_graph_seq(T, B)}

        # epoch=0 < 5 → encoder should be frozen
        trainer.train_step(batch, epoch=0)

        # After the step, encoder params should still be frozen
        for p in model.st_encoder.parameters():
            assert not p.requires_grad, "ST encoder should be frozen in early Phase 2"


# ---------------------------------------------------------------------------
#  End-to-end: collate → model forward
# ---------------------------------------------------------------------------

class TestEndToEnd:
    """Test that collated batches flow through the model correctly."""

    def test_collated_supervised_through_phase1(self):
        """Collated supervised batch → forward_phase1 → valid output."""
        board = chess.Board()
        g = board_to_graph(board)
        sample = {
            "graph_seq": [g] * T,
            "legal_mask": legal_moves_mask(board),
            "policy_target": move_to_index(chess.Move.from_uci("e2e4")),
            "value_target": 0.5,
        }
        batch = chess_collate_fn([sample, sample, sample])  # B=3

        model = _small_model()
        out = model.forward_phase1(batch["graph_seq"], batch["legal_mask"])

        assert out["value"].shape == (3, 1)
        assert out["policy"].shape == (3, 64, 64)

    def test_collated_world_model_through_phase2(self):
        """Collated world-model batch → forward_phase2 → valid output."""
        g = board_to_graph(chess.Board())
        sample = {
            "graph_seq_t": [g] * T,
            "graph_seq_t1": [g] * T,
        }
        batch = chess_collate_fn([sample, sample])  # B=2

        model = _small_model()
        out = model.forward_phase2(batch["graph_seq_t"], batch["graph_seq_t1"])

        assert out["z"].shape == (2, D_Z)
        assert "z_next" in out

    def test_orchestrator_creates(self):
        """TrainingOrchestrator creates without error."""
        model = _small_model()
        config = TrainConfig(device="cpu")
        orch = TrainingOrchestrator(model, config)
        assert orch.model is model
