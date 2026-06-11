"""
Data pipeline helpers for ChessGNN.

This module provides the compatibility layer that the package and tests
expect: move indexing, legal move masks, graph batching, simple datasets, and
DataLoader construction.
"""

from __future__ import annotations

import contextlib
import logging
import math
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence

import chess
import chess.pgn
import torch
from torch.utils.data import DataLoader, Dataset, IterableDataset, get_worker_info

from .graph_representation import (
    ChessGraph,
    D_RAW_EDGE,
    D_RAW_NODE,
    board_to_graph,
    move_from_mover_perspective,
    move_to_mover_perspective,
)


@contextlib.contextmanager
def _suppress_chess_pgn_error_logs():
    """Temporarily silence noisy parser error logs from python-chess."""
    pgn_logger = logging.getLogger("chess.pgn")
    previous_level = pgn_logger.level
    pgn_logger.setLevel(logging.CRITICAL)
    try:
        yield
    finally:
        pgn_logger.setLevel(previous_level)


def _game_has_parse_errors(game: chess.pgn.Game) -> bool:
    """Return True when python-chess reported recoverable parse errors for a game."""
    errors = getattr(game, "errors", None)
    return bool(errors)


def move_to_index(move: chess.Move, turn: Optional[chess.Color] = None) -> int:
    """Map a move to the 64x64 policy index used by the model.

    Args:
        move: Move in absolute python-chess coordinates.
        turn: Side to move for side-to-move canonical indexing. When omitted,
            the legacy absolute coordinate index is returned.

    Returns:
        Flat ``from * 64 + to`` policy index.
    """
    indexed_move = move if turn is None else move_to_mover_perspective(move, turn)
    return indexed_move.from_square * 64 + indexed_move.to_square


def index_to_move(index: int, turn: Optional[chess.Color] = None) -> chess.Move:
    """Inverse of move_to_index for the 4096-way policy head.

    Args:
        index: Flat ``from * 64 + to`` policy index.
        turn: Side to move for converting a canonical index back to absolute
            board coordinates. When omitted, the legacy absolute move is
            returned.

    Returns:
        Move in absolute python-chess coordinates when ``turn`` is provided.
    """
    index = int(index)
    move = chess.Move(index // 64, index % 64)
    return move if turn is None else move_from_mover_perspective(move, turn)


def legal_moves_mask(board: chess.Board, canonicalize: bool = True) -> torch.Tensor:
    """Return a [64, 64] bool mask with True for legal from->to pairs.

    Memory-optimized: returns bool instead of float32 — saves 75% VRAM
    on the [B, T, 64, 64] legal_masks tensor (~50 MB at B=16,T=256).
    """
    mask = torch.zeros((64, 64), dtype=torch.bool)
    for move in board.legal_moves:
        idx = move_to_index(move, board.turn if canonicalize else None)
        mask[idx // 64, idx % 64] = True
    return mask


def _empty_graph() -> ChessGraph:
    """Return a zero-filled placeholder graph."""
    return ChessGraph(
        node_features=torch.zeros((64, D_RAW_NODE), dtype=torch.float32),
        edge_index=torch.zeros((2, 0), dtype=torch.long),
        edge_features=torch.zeros((0, D_RAW_EDGE), dtype=torch.float32),
        edge_types=torch.zeros((0,), dtype=torch.long),
    )


def _game_result_value(result: str, turn: chess.Color) -> float:
    """Convert a PGN result string into a value target for the side to move."""
    if result == "1-0":
        return 1.0 if turn == chess.WHITE else -1.0
    if result == "0-1":
        return -1.0 if turn == chess.WHITE else 1.0
    return 0.0


def _batch_graphs(graphs: Sequence[ChessGraph]) -> ChessGraph:
    """Batch a list of ChessGraph objects into a single disconnected graph."""
    if not graphs:
        return _empty_graph()

    node_features: List[torch.Tensor] = []
    edge_features: List[torch.Tensor] = []
    edge_types: List[torch.Tensor] = []
    edge_index_parts: List[torch.Tensor] = []

    node_offset = 0
    for graph in graphs:
        node_features.append(graph.node_features)
        edge_features.append(graph.edge_features)
        edge_types.append(graph.edge_types)
        if graph.edge_index.numel() > 0:
            edge_index_parts.append(graph.edge_index + node_offset)
        node_offset += graph.node_features.shape[0]

    batched_node_features = torch.cat(node_features, dim=0)

    if edge_index_parts:
        batched_edge_index = torch.cat(edge_index_parts, dim=1)
        batched_edge_features = torch.cat(edge_features, dim=0)
        batched_edge_types = torch.cat(edge_types, dim=0)
    else:
        batched_edge_index = torch.zeros((2, 0), dtype=torch.long)
        batched_edge_features = torch.zeros((0, D_RAW_EDGE), dtype=torch.float32)
        batched_edge_types = torch.zeros((0,), dtype=torch.long)

    return ChessGraph(
        node_features=batched_node_features,
        edge_index=batched_edge_index,
        edge_features=batched_edge_features,
        edge_types=batched_edge_types,
    )


def _pad_left(items: Sequence, size: int, pad_value_factory):
    """Trim to the last `size` items and left-pad if needed."""
    trimmed = list(items[-size:])
    pad_len = max(0, size - len(trimmed))
    if pad_len > 0:
        trimmed = [pad_value_factory() for _ in range(pad_len)] + trimmed
    return trimmed, pad_len


def _require_consistent_key_presence(batch: List[Dict], key: str) -> bool:
    """Return whether `key` is present in all samples; raise on mixed presence."""
    present_count = sum(1 for sample in batch if key in sample)
    if present_count == 0:
        return False
    if present_count != len(batch):
        missing_count = len(batch) - present_count
        raise ValueError(
            f"Inconsistent batch: key '{key}' present in {present_count}/{len(batch)} samples "
            f"(missing in {missing_count})."
        )
    return True


def _validate_sequence_lengths(batch: List[Dict], key: str) -> int:
    """Ensure sequence-like fields have identical length across the batch."""
    lengths: List[int] = []
    for index, sample in enumerate(batch):
        value = sample[key]
        if not isinstance(value, (list, tuple)):
            raise TypeError(
                f"Expected '{key}' to be a list/tuple at sample index {index}, "
                f"got {type(value).__name__}."
            )
        lengths.append(len(value))

    expected = lengths[0]
    if any(length != expected for length in lengths[1:]):
        raise ValueError(
            f"Inconsistent sequence length for '{key}': expected {expected}, "
            f"got {sorted(set(lengths))}."
        )
    return expected


def _stack_field(batch: List[Dict], key: str) -> Optional[torch.Tensor]:
    if any(key not in sample for sample in batch):
        raise ValueError(f"Cannot stack '{key}': key missing in at least one sample.")

    values = [sample[key] for sample in batch]

    first = values[0]
    if isinstance(first, torch.Tensor):
        if first.dim() == 0:
            return torch.stack([value.reshape(()) for value in values])
        # Preserve bool dtype (used for legal_masks to save VRAM)
        return torch.stack(values)
    if isinstance(first, (list, tuple)) and first and isinstance(first[0], torch.Tensor):
        return torch.stack([torch.stack(list(value)) for value in values])
    return torch.tensor(values)


def _build_sequence_batch(batch: List[Dict], key: str, sequence_len: int) -> List[ChessGraph]:
    batched_sequence: List[ChessGraph] = []
    for timestep in range(sequence_len):
        graphs_at_timestep = [sample[key][timestep] for sample in batch]
        batched_sequence.append(_batch_graphs(graphs_at_timestep))
    return batched_sequence


def chess_collate_fn(batch: List[Dict]) -> Dict:
    """Collate graph-sequence samples into a batched training dictionary."""
    if not batch:
        return {}

    result: Dict[str, object] = {}
    batch_size = len(batch)

    key_presence = {
        key: _require_consistent_key_presence(batch, key)
        for key in (
            "graph_seq",
            "graph_seq_t",
            "graph_seq_t1",
            "attention_mask",
            "attention_mask_t1",
            "legal_masks",
            "legal_mask",
            "legal_masks_t1",
            "legal_mask_t1",
            "policy_targets",
            "policy_target",
            "value_targets",
            "value_target",
            "fen",
            "move",
            "result",
        )
    }

    sequence_lengths: Dict[str, int] = {}
    for candidate in ("graph_seq", "graph_seq_t", "graph_seq_t1"):
        if key_presence[candidate]:
            sequence_lengths[candidate] = _validate_sequence_lengths(batch, candidate)

    sequence_key: Optional[str] = None
    if "graph_seq_t" in sequence_lengths:
        sequence_key = "graph_seq_t"
    elif "graph_seq" in sequence_lengths:
        sequence_key = "graph_seq"
    elif "graph_seq_t1" in sequence_lengths:
        sequence_key = "graph_seq_t1"

    if sequence_key is not None:
        # Build only the active sequence to avoid redundant batched graph copies.
        seq_len = sequence_lengths[sequence_key]
        seq_batch = _build_sequence_batch(batch, sequence_key, seq_len)
        result[sequence_key] = seq_batch

        # Keep lightweight aliases for backward compatibility when both keys exist.
        if sequence_key == "graph_seq_t" and key_presence["graph_seq"]:
            result["graph_seq"] = seq_batch
        if sequence_key == "graph_seq" and key_presence["graph_seq_t"]:
            result["graph_seq_t"] = seq_batch

        flat_graphs: List[ChessGraph] = []
        for sample in batch:
            flat_graphs.extend(sample[sequence_key])
        result["graphs_flat"] = _batch_graphs(flat_graphs)
        result["batch_size"] = batch_size
        result["max_seq_len"] = seq_len

        if key_presence["attention_mask"]:
            attention_mask = _stack_field(batch, "attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.bool()
                expected_shape = (batch_size, sequence_lengths[sequence_key])
                if attention_mask.shape != expected_shape:
                    raise ValueError(
                        f"Invalid attention_mask shape {tuple(attention_mask.shape)}, "
                        f"expected {expected_shape}."
                    )
                result["attention_mask"] = attention_mask
        else:
            result["attention_mask"] = torch.ones(
                (batch_size, sequence_lengths[sequence_key]), dtype=torch.bool
            )

    if "graph_seq_t1" in sequence_lengths:
        if "graph_seq_t1" not in result:
            result["graph_seq_t1"] = _build_sequence_batch(
                batch, "graph_seq_t1", sequence_lengths["graph_seq_t1"],
            )

        flat_graphs_t1: List[ChessGraph] = []
        for sample in batch:
            flat_graphs_t1.extend(sample["graph_seq_t1"])
        result["graphs_flat_t1"] = _batch_graphs(flat_graphs_t1)
        result["max_seq_len_t1"] = sequence_lengths["graph_seq_t1"]

        if key_presence["attention_mask_t1"]:
            attention_mask_t1 = _stack_field(batch, "attention_mask_t1")
            if attention_mask_t1 is not None:
                attention_mask_t1 = attention_mask_t1.bool()
                expected_t1_shape = (batch_size, sequence_lengths["graph_seq_t1"])
                if attention_mask_t1.shape != expected_t1_shape:
                    raise ValueError(
                        f"Invalid attention_mask_t1 shape {tuple(attention_mask_t1.shape)}, "
                        f"expected {expected_t1_shape}."
                    )
                result["attention_mask_t1"] = attention_mask_t1
        else:
            result["attention_mask_t1"] = torch.ones(
                (batch_size, sequence_lengths["graph_seq_t1"]), dtype=torch.bool
            )

    sequence_len = sequence_lengths[sequence_key] if sequence_key is not None else 0

    if key_presence["legal_masks"]:
        legal_masks = _stack_field(batch, "legal_masks")
        if legal_masks is not None:
            result["legal_masks"] = legal_masks  # keep bool dtype
            result["legal_mask"] = legal_masks[:, -1]  # keep bool
    elif key_presence["legal_mask"]:
        legal_mask = _stack_field(batch, "legal_mask")
        if legal_mask is not None:
            result["legal_mask"] = legal_mask  # keep bool
            if sequence_key is not None:
                result["legal_masks"] = legal_mask.unsqueeze(1).expand(
                    batch_size, sequence_len, 64, 64
                ).clone()

    if key_presence["legal_masks_t1"]:
        legal_masks_t1 = _stack_field(batch, "legal_masks_t1")
        if legal_masks_t1 is not None:
            result["legal_masks_t1"] = legal_masks_t1  # keep bool
            result["legal_mask_t1"] = legal_masks_t1[:, -1]  # keep bool
    elif key_presence["legal_mask_t1"]:
        legal_mask_t1 = _stack_field(batch, "legal_mask_t1")
        if legal_mask_t1 is not None:
            result["legal_mask_t1"] = legal_mask_t1  # keep bool
            if "graph_seq_t1" in sequence_lengths:
                result["legal_masks_t1"] = legal_mask_t1.unsqueeze(1).expand(
                    batch_size, sequence_lengths["graph_seq_t1"], 64, 64
                ).clone()

    if key_presence["policy_targets"]:
        policy_targets = _stack_field(batch, "policy_targets")
        if policy_targets is not None:
            result["policy_targets"] = policy_targets.long()
            if policy_targets.dim() == 1:
                result["policy_target"] = policy_targets.clone()
            elif "policy_target" not in result:
                result["policy_target"] = policy_targets[:, -1].long()
    elif key_presence["policy_target"]:
        policy_target = _stack_field(batch, "policy_target")
        if policy_target is not None:
            result["policy_target"] = policy_target.long()
            if sequence_key is not None:
                result["policy_targets"] = policy_target.long().unsqueeze(1).expand(
                    batch_size, sequence_len
                ).clone()

    if key_presence["value_targets"]:
        value_targets = _stack_field(batch, "value_targets")
        if value_targets is not None:
            result["value_targets"] = value_targets.float()
            if value_targets.dim() == 1:
                result["value_target"] = value_targets.clone()
            elif "value_target" not in result:
                result["value_target"] = value_targets[:, -1].float()
    elif key_presence["value_target"]:
        value_target = _stack_field(batch, "value_target")
        if value_target is not None:
            result["value_target"] = value_target.float()
            if sequence_key is not None:
                result["value_targets"] = value_target.float().unsqueeze(1).expand(
                    batch_size, sequence_len
                ).clone()

    for key in ("fen", "move", "result"):
        if key_presence[key]:
            result[key] = [sample.get(key) for sample in batch]

    return result


full_game_collate_fn = chess_collate_fn


class ChessGraphDataset(Dataset):
    """Simple dataset wrapper around precomputed ChessGraph objects."""

    def __init__(self, graphs: Sequence[ChessGraph]):
        self.graphs = list(graphs)

    def __len__(self) -> int:
        return len(self.graphs)

    def __getitem__(self, index: int) -> ChessGraph:
        return self.graphs[index]


class FENDataset(Dataset):
    """Dataset that turns FEN strings into padded graph sequences."""

    def __init__(self, fens: Sequence[str], temporal_window: int = 8, shuffle: bool = False):
        self.temporal_window = max(1, int(temporal_window))
        self.samples: List[Dict] = []

        fen_list = list(fens)
        if shuffle:
            import random

            random.shuffle(fen_list)

        for fen in fen_list:
            board = chess.Board(fen)
            graph = board_to_graph(board)
            legal_mask = legal_moves_mask(board)

            graph_seq = [_empty_graph() for _ in range(self.temporal_window - 1)] + [graph]
            attention_mask = torch.zeros(self.temporal_window, dtype=torch.bool)
            attention_mask[-1] = True

            self.samples.append({
                "fen": fen,
                "graph_seq": graph_seq,
                "legal_mask": legal_mask,
                "legal_masks": [torch.zeros((64, 64), dtype=torch.bool) for _ in range(self.temporal_window - 1)] + [legal_mask],
                "attention_mask": attention_mask,
            })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict:
        return self.samples[index]


class FullGameDataset(Dataset):
    """PGN-backed dataset that emits full temporal windows for training."""

    def __init__(
        self,
        pgn_paths: Sequence[str],
        temporal_window: int = 8,
        phase: str = "supervised",
        min_elo: Optional[int] = None,
        max_games: int = 0,
        shuffle: bool = False,
        skip_parse_errors: bool = True,
    ):
        self.temporal_window = max(1, int(temporal_window))
        self.phase = phase
        self.min_elo = min_elo
        self.max_games = max_games
        self.skip_parse_errors = bool(skip_parse_errors)
        self.samples: List[Dict] = []

        games_seen = 0
        for pgn_path in pgn_paths:
            path = Path(pgn_path)
            if not path.is_file():
                continue
            with path.open("r", encoding="utf-8", errors="ignore") as handle:
                with _suppress_chess_pgn_error_logs():
                    while True:
                        if self.max_games and games_seen >= self.max_games:
                            break
                        game = chess.pgn.read_game(handle)
                        if game is None:
                            break
                        if self.skip_parse_errors and _game_has_parse_errors(game):
                            continue
                        if not self._game_passes_elo_filter(game):
                            continue
                        self.samples.extend(self._game_to_samples(game))
                        games_seen += 1

        if shuffle:
            import random

            random.shuffle(self.samples)

    def _game_passes_elo_filter(self, game: chess.pgn.Game) -> bool:
        if self.min_elo is None:
            return True

        def _parse(header_key: str) -> Optional[int]:
            value = game.headers.get(header_key)
            if not value or value == "?":
                return None
            try:
                return int(value)
            except ValueError:
                return None

        white_elo = _parse("WhiteElo")
        black_elo = _parse("BlackElo")
        candidates = [elo for elo in (white_elo, black_elo) if elo is not None]
        if not candidates:
            return True
        return min(candidates) >= int(self.min_elo)

    def _game_to_samples(self, game: chess.pgn.Game) -> Iterator[Dict]:
        result = game.headers.get("Result", "*")
        board = game.board()

        graph_history: List[ChessGraph] = []
        mask_history: List[torch.Tensor] = []
        policy_history: List[int] = []
        value_history: List[float] = []

        moves = list(game.mainline_moves())

        for move in moves:
            current_graph = board_to_graph(board)
            current_mask = legal_moves_mask(board)
            policy_idx = move_to_index(move, board.turn)
            value_target = _game_result_value(result, board.turn)

            graph_history.append(current_graph)
            mask_history.append(current_mask)
            policy_history.append(policy_idx)
            value_history.append(value_target)

            current_graph_seq, pad_len = _pad_left(graph_history, self.temporal_window, _empty_graph)
            current_mask_seq, _ = _pad_left(
                mask_history,
                self.temporal_window,
                lambda: torch.zeros((64, 64), dtype=torch.bool),
            )
            current_policy_seq, _ = _pad_left(policy_history, self.temporal_window, lambda: 0)
            current_value_seq, _ = _pad_left(value_history, self.temporal_window, lambda: 0.0)

            attention_mask = torch.tensor(
                [False] * pad_len + [True] * (self.temporal_window - pad_len),
                dtype=torch.bool,
            )

            sample: Dict[str, object] = {
                "fen": board.fen(),
                "graph_seq": current_graph_seq,
                "legal_mask": current_mask,
                "legal_masks": current_mask_seq,
                "policy_target": policy_idx,
                "policy_targets": current_policy_seq,
                "policy_is_canonical": True,
                "value_target": value_target,
                "value_targets": current_value_seq,
                "attention_mask": attention_mask,
            }

            if self.phase == "world_model":
                next_board = board.copy(stack=False)
                next_board.push(move)
                next_graph = board_to_graph(next_board)

                next_graph_history = graph_history + [next_graph]
                next_mask_history = mask_history + [legal_moves_mask(next_board)]
                next_graph_seq, next_pad_len = _pad_left(
                    next_graph_history,
                    self.temporal_window,
                    _empty_graph,
                )
                next_mask_seq, _ = _pad_left(
                    next_mask_history,
                    self.temporal_window,
                    lambda: torch.zeros((64, 64), dtype=torch.bool),
                )
                next_attention_mask = torch.tensor(
                    [False] * next_pad_len + [True] * (self.temporal_window - next_pad_len),
                    dtype=torch.bool,
                )
                sample["graph_seq_t"] = current_graph_seq
                sample["graph_seq_t1"] = next_graph_seq
                sample["legal_masks_t1"] = next_mask_seq
                sample["attention_mask_t1"] = next_attention_mask

            yield sample
            board.push(move)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict:
        return self.samples[index]


class FullGameStreamingDataset(IterableDataset):
    """Stream PGN-backed full-game samples without preloading the entire corpus."""

    def __init__(
        self,
        pgn_paths: Sequence[str],
        temporal_window: int = 8,
        phase: str = "supervised",
        min_elo: Optional[int] = None,
        max_games: int = 0,
        shuffle: bool = False,
        seed: int = 42,
        skip_parse_errors: bool = True,
    ):
        super().__init__()
        self.pgn_paths = [str(path) for path in pgn_paths]
        self.temporal_window = max(1, int(temporal_window))
        self.phase = phase
        self.min_elo = min_elo
        self.max_games = max_games
        self.shuffle = shuffle
        self.seed = int(seed)
        self.skip_parse_errors = bool(skip_parse_errors)
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch used to reseed streaming shuffles."""
        self._epoch = max(0, int(epoch))

    def _game_passes_elo_filter(self, game: chess.pgn.Game) -> bool:
        if self.min_elo is None:
            return True

        def _parse(header_key: str) -> Optional[int]:
            value = game.headers.get(header_key)
            if not value or value == "?":
                return None
            try:
                return int(value)
            except ValueError:
                return None

        white_elo = _parse("WhiteElo")
        black_elo = _parse("BlackElo")
        candidates = [elo for elo in (white_elo, black_elo) if elo is not None]
        if not candidates:
            return True
        return min(candidates) >= int(self.min_elo)

    def _game_to_samples(self, game: chess.pgn.Game) -> List[Dict]:
        result = game.headers.get("Result", "*")
        board = game.board()

        graph_history: List[ChessGraph] = []
        mask_history: List[torch.Tensor] = []
        policy_history: List[int] = []
        value_history: List[float] = []

        samples: List[Dict] = []
        moves = list(game.mainline_moves())

        for move in moves:
            current_graph = board_to_graph(board)
            current_mask = legal_moves_mask(board)
            policy_idx = move_to_index(move, board.turn)
            value_target = _game_result_value(result, board.turn)

            graph_history.append(current_graph)
            mask_history.append(current_mask)
            policy_history.append(policy_idx)
            value_history.append(value_target)

            current_graph_seq, pad_len = _pad_left(graph_history, self.temporal_window, _empty_graph)
            current_mask_seq, _ = _pad_left(
                mask_history,
                self.temporal_window,
                lambda: torch.zeros((64, 64), dtype=torch.bool),
            )
            current_policy_seq, _ = _pad_left(policy_history, self.temporal_window, lambda: 0)
            current_value_seq, _ = _pad_left(value_history, self.temporal_window, lambda: 0.0)

            attention_mask = torch.tensor(
                [False] * pad_len + [True] * (self.temporal_window - pad_len),
                dtype=torch.bool,
            )

            sample: Dict[str, object] = {
                "fen": board.fen(),
                "graph_seq": current_graph_seq,
                "legal_mask": current_mask,
                "legal_masks": current_mask_seq,
                "policy_target": policy_idx,
                "policy_targets": current_policy_seq,
                "policy_is_canonical": True,
                "value_target": value_target,
                "value_targets": current_value_seq,
                "attention_mask": attention_mask,
            }

            if self.phase == "world_model":
                next_board = board.copy(stack=False)
                next_board.push(move)
                next_graph = board_to_graph(next_board)

                next_graph_history = graph_history + [next_graph]
                next_mask_history = mask_history + [legal_moves_mask(next_board)]
                next_graph_seq, next_pad_len = _pad_left(
                    next_graph_history,
                    self.temporal_window,
                    _empty_graph,
                )
                next_mask_seq, _ = _pad_left(
                    next_mask_history,
                    self.temporal_window,
                    lambda: torch.zeros((64, 64), dtype=torch.bool),
                )
                next_attention_mask = torch.tensor(
                    [False] * next_pad_len + [True] * (self.temporal_window - next_pad_len),
                    dtype=torch.bool,
                )
                sample["graph_seq_t"] = current_graph_seq
                sample["graph_seq_t1"] = next_graph_seq
                sample["legal_masks_t1"] = next_mask_seq
                sample["attention_mask_t1"] = next_attention_mask

            samples.append(sample)
            board.push(move)

        return samples

    def __iter__(self):
        import random

        worker = get_worker_info()
        paths = list(self.pgn_paths)
        worker_id = worker.id if worker is not None else 0
        epoch_seed = self.seed + self._epoch * 100_003 + worker_id
        rng = random.Random(epoch_seed)
        if self.shuffle:
            rng.shuffle(paths)

        if worker is not None and worker.num_workers > 1:
            per_worker = max(1, math.ceil(len(paths) / worker.num_workers))
            start = worker.id * per_worker
            paths = paths[start:start + per_worker]

        games_limit = self.max_games
        if worker is not None and worker.num_workers > 0 and self.max_games > 0:
            games_limit = max(1, math.ceil(self.max_games / worker.num_workers))

        games_seen = 0
        for pgn_path in paths:
            path = Path(pgn_path)
            if not path.is_file():
                continue
            with path.open("r", encoding="utf-8", errors="ignore") as handle:
                with _suppress_chess_pgn_error_logs():
                    while True:
                        if games_limit and games_seen >= games_limit:
                            return
                        game = chess.pgn.read_game(handle)
                        if game is None:
                            break
                        if self.skip_parse_errors and _game_has_parse_errors(game):
                            continue
                        if not self._game_passes_elo_filter(game):
                            continue
                        samples = self._game_to_samples(game)
                        if self.shuffle:
                            rng.shuffle(samples)
                        for sample in samples:
                            yield sample
                        games_seen += 1


def create_dataloader(
    pgn_paths: Sequence[str],
    batch_size: int = 64,
    num_workers: int = 0,
    temporal_window: int = 8,
    phase: str = "supervised",
    min_elo: Optional[int] = None,
    max_games: int = 0,
    shuffle: bool = True,
    pin_memory: bool = False,
    drop_last: bool = False,
    persistent_workers: Optional[bool] = None,
    prefetch_factor: Optional[int] = None,
    streaming: bool = False,
    skip_parse_errors: bool = True,
    **extra_kwargs: object,
) -> DataLoader:
    """Build a DataLoader for the compatibility dataset implementation."""
    if "max_seq_len" in extra_kwargs:
        temporal_window = max(1, int(extra_kwargs.pop("max_seq_len")))

    if extra_kwargs:
        unknown = ", ".join(sorted(extra_kwargs.keys()))
        raise TypeError(f"Unexpected create_dataloader kwargs: {unknown}")

    if streaming:
        dataset = FullGameStreamingDataset(
            pgn_paths=pgn_paths,
            temporal_window=temporal_window,
            phase=phase,
            min_elo=min_elo,
            max_games=max_games,
            shuffle=shuffle,
            skip_parse_errors=skip_parse_errors,
        )
    else:
        dataset = FullGameDataset(
            pgn_paths=pgn_paths,
            temporal_window=temporal_window,
            phase=phase,
            min_elo=min_elo,
            max_games=max_games,
            shuffle=shuffle,
            skip_parse_errors=skip_parse_errors,
        )

    if persistent_workers is None:
        persistent_workers = num_workers > 0
    if streaming and shuffle:
        # Workers hold their own IterableDataset copy. Recreate them each epoch
        # so set_epoch() reseeding in the main process takes effect.
        persistent_workers = False

    loader_kwargs = dict(
        batch_size=batch_size,
        shuffle=False if streaming else shuffle,
        num_workers=num_workers,
        collate_fn=chess_collate_fn,
        pin_memory=pin_memory,
        drop_last=drop_last,
        persistent_workers=persistent_workers if num_workers > 0 else False,
    )
    if num_workers > 0:
        if prefetch_factor is None:
            prefetch_factor = 4 if streaming else 2
        loader_kwargs["prefetch_factor"] = max(1, int(prefetch_factor))

    return DataLoader(dataset, **loader_kwargs)
