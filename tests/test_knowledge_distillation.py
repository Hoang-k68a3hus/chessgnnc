"""Tests for knowledge distillation module."""

import math
import pytest
import chess
import torch
import torch.nn.functional as F

from chessgnn.knowledge_distillation import (
    StockfishTeacher,
    LeelaTeacher,
    DistillationLoss,
    DistillationDataset,
    RawFENDistillationDataset,
    RawFENStreamingDataset,
    DistillationConfig,
    DistillationTrainer,
    distillation_collate_fn,
    _move_to_lc0_index,
)
from chessgnn.data_pipeline import move_to_index, legal_moves_mask, _empty_graph
from chessgnn.graph_representation import board_to_graph
from chessgnn.model import ChessGNNModel


# ═══════════════════════════════════════════════════════════════════
#  StockfishTeacher unit tests (mocked — no engine needed)
# ═══════════════════════════════════════════════════════════════════

class TestCPToValue:
    """Test centipawn → value conversion."""

    def test_zero_cp(self):
        assert StockfishTeacher._cp_to_value(0) == 0.0

    def test_positive_cp(self):
        v = StockfishTeacher._cp_to_value(250)
        assert 0.5 < v < 1.0  # Should be positive

    def test_negative_cp(self):
        v = StockfishTeacher._cp_to_value(-250)
        assert -1.0 < v < -0.5

    def test_large_cp(self):
        v = StockfishTeacher._cp_to_value(5000)
        assert v > 0.99

    def test_symmetry(self):
        v_pos = StockfishTeacher._cp_to_value(300)
        v_neg = StockfishTeacher._cp_to_value(-300)
        assert abs(v_pos + v_neg) < 1e-6


class TestSoftPolicyBuild:
    """Test soft policy construction."""

    def test_empty_top_moves(self):
        board = chess.Board()
        policy = StockfishTeacher._build_soft_policy(board, [])
        assert policy.shape == (4096,)
        assert abs(policy.sum().item() - 1.0) < 1e-5

    def test_with_top_moves(self):
        board = chess.Board()
        moves = list(board.legal_moves)[:3]
        top_moves = [(m, 100 - i * 30) for i, m in enumerate(moves)]
        policy = StockfishTeacher._build_soft_policy(board, top_moves)

        assert policy.shape == (4096,)
        assert abs(policy.sum().item() - 1.0) < 1e-5

        # Best move should have highest probability
        best_idx = move_to_index(moves[0])
        assert policy[best_idx] > policy[move_to_index(moves[2])]

    def test_policy_is_probability(self):
        board = chess.Board()
        moves = list(board.legal_moves)[:5]
        top_moves = [(m, 200 - i * 50) for i, m in enumerate(moves)]
        policy = StockfishTeacher._build_soft_policy(board, top_moves)

        assert (policy >= 0).all()
        assert abs(policy.sum().item() - 1.0) < 1e-5


# ═══════════════════════════════════════════════════════════════════
#  Lc0 move encoding
# ═══════════════════════════════════════════════════════════════════

class TestLc0MoveEncoding:
    def test_knight_move(self):
        move = chess.Move.from_uci("b1c3")
        idx = _move_to_lc0_index(move, chess.WHITE)
        assert idx is not None
        assert idx >= 0

    def test_rook_move(self):
        move = chess.Move.from_uci("a1a5")
        idx = _move_to_lc0_index(move, chess.WHITE)
        assert idx is not None

    def test_bishop_move(self):
        move = chess.Move.from_uci("c1f4")
        idx = _move_to_lc0_index(move, chess.WHITE)
        assert idx is not None


# ═══════════════════════════════════════════════════════════════════
#  DistillationLoss
# ═══════════════════════════════════════════════════════════════════

class TestDistillationLoss:
    @pytest.fixture
    def setup(self):
        B = 4
        student_policy = F.softmax(torch.randn(B, 4096), dim=-1)
        student_value = torch.tanh(torch.randn(B))
        hard_policy_target = torch.randint(0, 4096, (B,))
        hard_value_target = torch.tanh(torch.randn(B))
        has_teacher = torch.tensor([True, True, False, False])
        teacher_policy = F.softmax(torch.randn(B, 4096), dim=-1)
        teacher_value = torch.tanh(torch.randn(B))

        return {
            "student_policy": student_policy,
            "student_value": student_value,
            "hard_policy_target": hard_policy_target,
            "hard_value_target": hard_value_target,
            "has_teacher": has_teacher,
            "teacher_policy": teacher_policy,
            "teacher_value": teacher_value,
        }

    def test_hard_only(self, setup):
        """Test with no teacher signals."""
        loss_fn = DistillationLoss(alpha=1.0, beta=0.0, gamma=0.0, delta=0.0)
        losses = loss_fn(
            student_policy=setup["student_policy"],
            student_value=setup["student_value"],
            hard_policy_target=setup["hard_policy_target"],
            hard_value_target=setup["hard_value_target"],
            has_teacher=torch.tensor([False] * 4),
        )
        assert "total" in losses
        assert "hard_policy" in losses
        assert losses["total"].item() > 0

    def test_with_teacher(self, setup):
        """Test with Stockfish teacher."""
        loss_fn = DistillationLoss()
        losses = loss_fn(**setup)

        assert "total" in losses
        assert "soft_policy_sf" in losses
        assert "soft_value_sf" in losses
        assert losses["total"].item() > 0

    def test_with_leela(self, setup):
        """Test with both teachers."""
        loss_fn = DistillationLoss()
        leela_policy = F.softmax(torch.randn(4, 4096), dim=-1)
        losses = loss_fn(
            **setup,
            leela_policy=leela_policy,
        )

        assert "soft_policy_lc0" in losses
        assert losses["total"].item() > 0

    def test_backward(self, setup):
        """Ensure gradients flow."""
        setup["student_policy"].requires_grad_(True)
        setup["student_value"].requires_grad_(True)

        loss_fn = DistillationLoss()
        losses = loss_fn(**setup)
        losses["total"].backward()

        assert setup["student_policy"].grad is not None
        assert setup["student_value"].grad is not None

    def test_teacher_mask(self, setup):
        """Soft losses should only consider teacher-annotated samples."""
        loss_fn = DistillationLoss(alpha=0.0, beta=1.0, gamma=0.0, delta=0.0)

        # All teacher
        setup["has_teacher"] = torch.tensor([True] * 4)
        losses_all = loss_fn(**setup)

        # No teacher
        setup["has_teacher"] = torch.tensor([False] * 4)
        losses_none = loss_fn(**setup)

        # With no teacher, soft policy loss should not appear
        assert "soft_policy_sf" not in losses_none


# ═══════════════════════════════════════════════════════════════════
#  Integration with ChessGNNModel
# ═══════════════════════════════════════════════════════════════════

class TestDistillationIntegration:
    def test_model_forward_and_loss(self):
        """Test full pipeline: model forward + distillation loss."""
        model = ChessGNNModel(
            d_node=32, d_edge=16, d_z=32,
            n_gnn_layers=2, n_heads=2,
            n_temporal_layers=1, n_temporal_heads=2,
        )

        board = chess.Board()
        graph = board_to_graph(board)
        T = 8
        graph_seq = [_empty_graph()] * (T - 1) + [graph]
        legal = legal_moves_mask(board).unsqueeze(0)

        out = model.forward_phase1(graph_seq, legal)

        B = 1
        student_policy = out["policy"].view(B, -1)
        student_value = out["value"].squeeze(-1)

        moves = list(board.legal_moves)
        policy_target = torch.tensor([move_to_index(moves[0])], dtype=torch.long)
        value_target = torch.tensor([0.1])

        teacher_policy = torch.zeros(1, 4096)
        for i, m in enumerate(moves[:5]):
            teacher_policy[0, move_to_index(m)] = 1.0 / (i + 1)
        teacher_policy = teacher_policy / teacher_policy.sum()

        criterion = DistillationLoss()
        losses = criterion(
            student_policy=student_policy,
            student_value=student_value,
            hard_policy_target=policy_target,
            hard_value_target=value_target,
            has_teacher=torch.tensor([True]),
            teacher_policy=teacher_policy,
            teacher_value=torch.tensor([0.15]),
        )

        losses["total"].backward()
        n_grad = sum(1 for p in model.parameters() if p.grad is not None)
        assert n_grad > 0, "No gradients computed"

    def test_collate_fn(self):
        """Test distillation collate function."""
        board = chess.Board()
        graph = board_to_graph(board)
        T = 8
        moves = list(board.legal_moves)

        sample1 = {
            "graph_seq": [_empty_graph()] * (T - 1) + [graph],
            "legal_mask": legal_moves_mask(board),
            "policy_target": move_to_index(moves[0]),
            "value_target": 0.5,
            "has_teacher": True,
            "teacher_value": 0.3,
            "teacher_policy": torch.zeros(4096),
        }
        sample2 = {
            "graph_seq": [_empty_graph()] * (T - 1) + [graph],
            "legal_mask": legal_moves_mask(board),
            "policy_target": move_to_index(moves[1]),
            "value_target": -0.2,
            "has_teacher": False,
        }

        batch = distillation_collate_fn([sample1, sample2])

        assert len(batch["graph_seq"]) == T
        assert batch["legal_mask"].shape == (2, 64, 64)
        assert batch["policy_target"].shape == (2,)
        assert batch["has_teacher"].shape == (2,)
        assert batch["has_teacher"][0] == True
        assert batch["has_teacher"][1] == False

    def test_collate_fn_inconsistent_seq_raises(self):
        board = chess.Board()
        graph = board_to_graph(board)
        moves = list(board.legal_moves)

        sample1 = {
            "graph_seq": [_empty_graph()] * 7 + [graph],
            "legal_mask": legal_moves_mask(board),
            "policy_target": move_to_index(moves[0]),
            "value_target": 0.3,
            "has_teacher": False,
        }
        sample2 = {
            "graph_seq": [_empty_graph()] * 6 + [graph],
            "legal_mask": legal_moves_mask(board),
            "policy_target": move_to_index(moves[1]),
            "value_target": -0.1,
            "has_teacher": False,
        }

        with pytest.raises(ValueError, match="Inconsistent graph_seq lengths"):
            distillation_collate_fn([sample1, sample2])

    def test_distillation_dataset_alias_loads_cache(self, tmp_path):
        board = chess.Board()
        graph = board_to_graph(board)
        moves = list(board.legal_moves)

        sample = {
            "graph_seq": [_empty_graph(), graph],
            "legal_mask": legal_moves_mask(board),
            "policy_target": move_to_index(moves[0]),
            "value_target": 0.25,
            "has_teacher": False,
        }

        cache_path = tmp_path / "distill_alias_cache.pt"
        torch.save([sample], cache_path)

        dataset = DistillationDataset(str(cache_path))
        assert len(dataset) == 1
        loaded = dataset[0]
        assert "graph_seq" in loaded
        assert len(loaded["graph_seq"]) == 2
        assert loaded["policy_target"] == sample["policy_target"]

    def test_trainer_wires_annotation_config(self, monkeypatch, tmp_path):
        captured = {}

        def _fake_parallel_annotate_pgn(**kwargs):
            captured.update(kwargs)
            return 0

        monkeypatch.setattr(
            "chessgnn.knowledge_distillation.parallel_annotate_pgn",
            _fake_parallel_annotate_pgn,
        )

        model = ChessGNNModel(
            d_node=32,
            d_edge=16,
            d_z=32,
            n_gnn_layers=1,
            n_heads=2,
            n_temporal_layers=1,
            n_temporal_heads=2,
        )
        config = DistillationConfig(
            checkpoint_dir=str(tmp_path),
            annotation_cache="",
            sample_rate=0.25,
            sf_threads=3,
            sf_hash_mb=96,
            sf_depth=8,
            sf_top_k=4,
            n_annotation_workers=2,
            max_positions=123,
            min_elo=1800,
            temporal_window=6,
            epochs=1,
            batch_size=2,
            device="cpu",
        )

        trainer = DistillationTrainer(model, config)
        cache_path = trainer._annotate_or_load_cache(["dummy.pgn"])

        assert cache_path.endswith("distill_annotations.pt")
        assert captured["sample_rate"] == pytest.approx(0.25)
        assert captured["sf_threads_per_worker"] == 3
        assert captured["sf_hash_per_worker"] == 96
        assert captured["max_positions"] == 123

    def test_raw_fen_dataset_reconstructs_on_the_fly(self, tmp_path):
        board = chess.Board()
        history_fens = [board.fen()]

        first_move = list(board.legal_moves)[0]
        board.push(first_move)
        history_fens.append(board.fen())

        second_move = list(board.legal_moves)[0]
        board.push(second_move)
        history_fens.append(board.fen())

        cur_board = chess.Board(history_fens[-1])
        target_move = list(cur_board.legal_moves)[0]
        target_idx = move_to_index(target_move)

        raw_sample = {
            "fen": history_fens[-1],
            "history_fens": history_fens,
            "policy_target": target_idx,
            "value_target": 0.2,
            "has_teacher": True,
            "teacher_value": 0.25,
            "teacher_moves": [(target_idx, 1.0)],
        }

        raw_path = tmp_path / "raw_annotations.pt"
        torch.save([raw_sample], raw_path)

        ds = RawFENDistillationDataset(str(raw_path), temporal_window=4)
        item = ds[0]

        assert len(item["graph_seq"]) == 4
        assert item["legal_mask"].shape == (64, 64)
        assert item["policy_target"] == target_idx
        assert item["has_teacher"] is True
        assert item["teacher_policy"].shape == (4096,)
        assert torch.isclose(item["teacher_policy"].sum(), torch.tensor(1.0))

    def test_raw_fen_dataset_teacher_payload_validation(self, tmp_path):
        board = chess.Board()
        raw_sample = {
            "fen": board.fen(),
            "history_fens": [board.fen()],
            "policy_target": move_to_index(list(board.legal_moves)[0]),
            "value_target": 0.0,
            "has_teacher": True,
        }

        raw_path = tmp_path / "raw_annotations_bad.pt"
        torch.save([raw_sample], raw_path)

        ds = RawFENDistillationDataset(str(raw_path), temporal_window=2)
        with pytest.raises(ValueError, match="missing teacher_policy/teacher_moves"):
            _ = ds[0]

    def test_raw_fen_streaming_dataset_iterates(self, tmp_path):
        board = chess.Board()
        moves = list(board.legal_moves)

        sample_a = {
            "fen": board.fen(),
            "history_fens": [board.fen()],
            "policy_target": move_to_index(moves[0]),
            "value_target": 0.1,
            "has_teacher": False,
        }

        board.push(moves[0])
        sample_b = {
            "fen": board.fen(),
            "history_fens": [board.fen()],
            "policy_target": move_to_index(list(board.legal_moves)[0]),
            "value_target": -0.2,
            "has_teacher": False,
        }

        raw_path = tmp_path / "raw_stream_annotations.pt"
        torch.save([sample_a, sample_b], raw_path)

        ds = RawFENStreamingDataset(
            str(raw_path),
            temporal_window=3,
            chunk_size=1,
            shuffle_chunks=False,
        )
        rows = list(ds)

        assert len(rows) == 2
        assert all(len(r["graph_seq"]) == 3 for r in rows)
        assert rows[0]["legal_mask"].shape == (64, 64)

    def test_raw_fen_streaming_dataset_skips_malformed(self, tmp_path):
        board = chess.Board()
        valid = {
            "fen": board.fen(),
            "history_fens": [board.fen()],
            "policy_target": move_to_index(list(board.legal_moves)[0]),
            "value_target": 0.0,
            "has_teacher": False,
        }
        malformed = {
            "fen": board.fen(),
            "history_fens": [board.fen()],
            "policy_target": move_to_index(list(board.legal_moves)[0]),
            "value_target": 0.0,
            "has_teacher": True,
            # Missing teacher_policy/teacher_moves on purpose.
        }

        raw_path = tmp_path / "raw_stream_bad.pt"
        torch.save([valid, malformed], raw_path)

        ds = RawFENStreamingDataset(
            str(raw_path),
            temporal_window=2,
            chunk_size=2,
            shuffle_chunks=False,
        )
        rows = list(ds)

        assert len(rows) == 1
        assert rows[0]["has_teacher"] is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
