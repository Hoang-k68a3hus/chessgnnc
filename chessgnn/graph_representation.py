"""
Module 1: Graph Representation — Chess Board -> Heterogeneous Directed Graph

Converts a python-chess Board into a ChessGraph with:
- 64 fixed nodes (squares) with 29-dim features
- Dynamic directed edges with rich features and forward/reverse semantic types
"""

import chess
import torch
import numpy as np
from dataclasses import dataclass
from enum import IntEnum
from typing import Optional, Dict, List


class EdgeType(IntEnum):
    LEGAL_MOVE = 0
    ATTACK = 1
    DEFEND = 2
    XRAY_ATTACK = 3
    PIN = 4
    KING_ZONE = 5
    PAWN_STRUCTURE = 6
    CONTROL = 7
    CASTLING = 8
    EN_PASSANT = 9
    LEGAL_MOVE_REV = 10
    ATTACKED_BY = 11
    DEFENDED_BY = 12
    XRAY_ATTACKED_BY = 13
    PINNED_BY = 14
    KING_ZONE_REV = 15
    PAWN_STRUCTURE_REV = 16
    CONTROLLED_BY = 17
    CASTLING_REV = 18
    EN_PASSANT_REV = 19


NUM_EDGE_TYPES = len(EdgeType)

REVERSE_EDGE_TYPES = {
    EdgeType.LEGAL_MOVE: EdgeType.LEGAL_MOVE_REV,
    EdgeType.ATTACK: EdgeType.ATTACKED_BY,
    EdgeType.DEFEND: EdgeType.DEFENDED_BY,
    EdgeType.XRAY_ATTACK: EdgeType.XRAY_ATTACKED_BY,
    EdgeType.PIN: EdgeType.PINNED_BY,
    EdgeType.KING_ZONE: EdgeType.KING_ZONE_REV,
    EdgeType.PAWN_STRUCTURE: EdgeType.PAWN_STRUCTURE_REV,
    EdgeType.CONTROL: EdgeType.CONTROLLED_BY,
    EdgeType.CASTLING: EdgeType.CASTLING_REV,
    EdgeType.EN_PASSANT: EdgeType.EN_PASSANT_REV,
}

# Material values (normalized by queen value = 9)
PIECE_VALUES = {
    chess.PAWN: 1.0 / 9.0,
    chess.KNIGHT: 3.0 / 9.0,
    chess.BISHOP: 3.0 / 9.0,
    chess.ROOK: 5.0 / 9.0,
    chess.QUEEN: 1.0,
    chess.KING: 0.0,
}

# Fast lookup array for piece values (index by piece_type 1-6)
_PIECE_VALUE_ARRAY = np.array([0.0, 1/9, 3/9, 3/9, 5/9, 1.0, 0.0], dtype=np.float32)

# 8 compass directions for edge direction feature
DIRECTIONS = {
    (1, 0): 0,   # N
    (1, 1): 1,   # NE
    (0, 1): 2,   # E
    (-1, 1): 3,  # SE
    (-1, 0): 4,  # S
    (-1, -1): 5, # SW
    (0, -1): 6,  # W
    (1, -1): 7,  # NW
}

D_RAW_NODE = 29

# Edge feature layout:
# [0:NUM_EDGE_TYPES] semantic edge-type one-hot
# then 17 scalar/vector features:
# src value, dst value, Chebyshev distance, capture, SEE, direction[8],
# is_check, see_defend, is_hanging, move_gives_fork.
EDGE_SRC_VALUE = NUM_EDGE_TYPES
EDGE_DST_VALUE = EDGE_SRC_VALUE + 1
EDGE_DISTANCE = EDGE_SRC_VALUE + 2
EDGE_IS_CAPTURE = EDGE_SRC_VALUE + 3
EDGE_SEE_VALUE = EDGE_SRC_VALUE + 4
EDGE_DIRECTION_START = EDGE_SRC_VALUE + 5
EDGE_DIRECTION_END = EDGE_DIRECTION_START + 8
EDGE_IS_CHECK = EDGE_DIRECTION_END
EDGE_SEE_DEFEND = EDGE_IS_CHECK + 1
EDGE_IS_HANGING = EDGE_IS_CHECK + 2
EDGE_GIVES_FORK = EDGE_IS_CHECK + 3
D_RAW_EDGE = EDGE_GIVES_FORK + 1

# Sentinel value for "Not Applicable" features (distinguishes from true 0.0 values)
# e.g., King attacked by King (value=0) vs empty square (no piece to attack)
SENTINEL_NA = -1.0


def square_to_mover_perspective(square: int, turn: chess.Color) -> int:
    """Map an absolute square to side-to-move canonical coordinates.

    Args:
        square: Absolute python-chess square index.
        turn: Side to move in the source position.

    Returns:
        Square index from the side-to-move perspective.
    """
    return square if turn == chess.WHITE else chess.square_mirror(square)


def square_from_mover_perspective(square: int, turn: chess.Color) -> int:
    """Map a canonical side-to-move square back to absolute coordinates.

    Args:
        square: Canonical square index.
        turn: Side to move in the original position.

    Returns:
        Absolute python-chess square index.
    """
    return square_to_mover_perspective(square, turn)


def move_to_mover_perspective(move: chess.Move, turn: chess.Color) -> chess.Move:
    """Map an absolute move to side-to-move canonical coordinates.

    Args:
        move: Move in absolute python-chess coordinates.
        turn: Side to move in the source position.

    Returns:
        Move in canonical side-to-move coordinates.
    """
    if turn == chess.WHITE or move.from_square is None or move.to_square is None:
        return move
    return chess.Move(
        chess.square_mirror(move.from_square),
        chess.square_mirror(move.to_square),
        promotion=move.promotion,
        drop=move.drop,
    )


def move_from_mover_perspective(move: chess.Move, turn: chess.Color) -> chess.Move:
    """Map a canonical side-to-move move back to absolute coordinates.

    Args:
        move: Move in canonical side-to-move coordinates.
        turn: Side to move in the original position.

    Returns:
        Move in absolute python-chess coordinates.
    """
    return move_to_mover_perspective(move, turn)


def canonicalize_board(board: chess.Board) -> chess.Board:
    """Return a board encoded from the side-to-move perspective.

    White-to-move positions are already canonical. Black-to-move positions are
    vertically mirrored with colors swapped, so the mover is always represented
    as white and viewed from rank 1.

    Args:
        board: Source board in absolute coordinates.

    Returns:
        Canonical board for feature and edge extraction.
    """
    return board if board.turn == chess.WHITE else board.mirror()

# Base edge feature templates [NUM_EDGE_TYPES, D_RAW_EDGE].
# Each template already contains edge-type one-hot + sentinel defaults.
_EDGE_BASE_FEATURES: np.ndarray = np.zeros((NUM_EDGE_TYPES, D_RAW_EDGE), dtype=np.float32)
for _etype in EdgeType:
    _base = _EDGE_BASE_FEATURES[int(_etype)]
    _base[int(_etype)] = 1.0
    _base[EDGE_IS_CAPTURE] = SENTINEL_NA
    _base[EDGE_SEE_VALUE] = SENTINEL_NA
    _base[EDGE_IS_CHECK] = SENTINEL_NA
    _base[EDGE_SEE_DEFEND] = SENTINEL_NA
    _base[EDGE_GIVES_FORK] = SENTINEL_NA


# ============================================================================
# STATIC LOOKUP TABLES (pre-computed at module load)
# ============================================================================

# Pre-compute sinusoidal PE for all 64 squares [64, 8]
_STATIC_PE: np.ndarray = np.zeros((64, 8), dtype=np.float32)
for _sq in range(64):
    _r, _f = _sq // 8, _sq % 8
    for _i in range(2):
        _freq = 1.0 / (10000 ** (2 * _i / 8))
        _STATIC_PE[_sq, 4 * _i] = np.sin(_r * _freq)
        _STATIC_PE[_sq, 4 * _i + 1] = np.cos(_r * _freq)
        _STATIC_PE[_sq, 4 * _i + 2] = np.sin(_f * _freq)
        _STATIC_PE[_sq, 4 * _i + 3] = np.cos(_f * _freq)

# Pre-compute direction one-hot for all src->dst pairs [64, 64, 8]
_STATIC_DIRECTION: np.ndarray = np.zeros((64, 64, 8), dtype=np.float32)
for _src in range(64):
    _sr, _sf = _src // 8, _src % 8
    for _dst in range(64):
        _dr, _df = _dst // 8, _dst % 8
        _delta_r = np.sign(_dr - _sr)
        _delta_f = np.sign(_df - _sf)
        _idx = DIRECTIONS.get((_delta_r, _delta_f))
        if _idx is not None:
            _STATIC_DIRECTION[_src, _dst, _idx] = 1.0

# Pre-compute Chebyshev distance for all src->dst pairs [64, 64]
_STATIC_CHEBYSHEV: np.ndarray = np.zeros((64, 64), dtype=np.float32)
for _src in range(64):
    _sr, _sf = _src // 8, _src % 8
    for _dst in range(64):
        _dr, _df = _dst // 8, _dst % 8
        _STATIC_CHEBYSHEV[_src, _dst] = max(abs(_dr - _sr), abs(_df - _sf)) / 7.0


# ============================================================================
# BOARD CACHE - pre-compute expensive data once per position
# ============================================================================

class _BoardCache:
    """Cache expensive computations for a single board position."""

    __slots__ = (
        'piece_map', 'piece_values', 'attackers_white', 'attackers_black',
        'attacker_count_white', 'attacker_count_black', 'mobility',
        'white_pawns_by_file', 'black_pawns_by_file',
        'is_hanging', 'min_attacker_val', 'min_defender_val',
        # Bitboard fields for zero-push fork detection
        'valuable_white', 'valuable_black', 'occupied', 'turn',
        # Cached pinned-piece bitboards
        'pinned_white', 'pinned_black',
    )

    def __init__(self, board: chess.Board):
        # Piece map: sq -> piece (None if empty)
        self.piece_map: Dict[int, Optional[chess.Piece]] = {}
        self.piece_values: np.ndarray = np.zeros(64, dtype=np.float32)

        # Bitboards for zero-push fork detection
        self.valuable_white: int = 0  # Bitmask of white R/Q/K
        self.valuable_black: int = 0  # Bitmask of black R/Q/K
        self.occupied: int = board.occupied
        self.turn: chess.Color = board.turn
        self.pinned_white: int = 0
        self.pinned_black: int = 0

        for sq in range(64):
            p = board.piece_at(sq)
            self.piece_map[sq] = p
            if p is not None:
                self.piece_values[sq] = _PIECE_VALUE_ARRAY[p.piece_type]
                # Build valuable piece bitboards (R, Q, K)
                if p.piece_type in (chess.ROOK, chess.QUEEN, chess.KING):
                    if p.color == chess.WHITE:
                        self.valuable_white |= chess.BB_SQUARES[sq]
                    else:
                        self.valuable_black |= chess.BB_SQUARES[sq]

        # Cache pinned pieces once; used by both node features and PIN edges.
        for sq, piece in self.piece_map.items():
            if piece is not None and board.is_pinned(piece.color, sq):
                if piece.color == chess.WHITE:
                    self.pinned_white |= chess.BB_SQUARES[sq]
                else:
                    self.pinned_black |= chess.BB_SQUARES[sq]

        # Pre-compute attackers for all squares
        self.attackers_white: List[chess.SquareSet] = []
        self.attackers_black: List[chess.SquareSet] = []
        self.attacker_count_white: np.ndarray = np.zeros(64, dtype=np.float32)
        self.attacker_count_black: np.ndarray = np.zeros(64, dtype=np.float32)

        for sq in range(64):
            att_w = board.attackers(chess.WHITE, sq)
            att_b = board.attackers(chess.BLACK, sq)
            self.attackers_white.append(att_w)
            self.attackers_black.append(att_b)
            self.attacker_count_white[sq] = len(att_w)
            self.attacker_count_black[sq] = len(att_b)

        # Pre-compute mobility (count moves from each square)
        # Sentinel value -1.0 for N/A (empty squares have no mobility)
        self.mobility: np.ndarray = np.full(64, SENTINEL_NA, dtype=np.float32)
        for sq, piece in self.piece_map.items():
            if piece is not None:
                self.mobility[sq] = 0.0  # Occupied squares start at 0.0

        for move in board.legal_moves:
            self.mobility[move.from_square] += 1

        # Normalize only occupied squares (leave sentinel for empty)
        occupied_mask = self.mobility >= 0
        self.mobility[occupied_mask] /= 27.0

        # Pre-compute pawn positions by file for structure analysis
        self.white_pawns_by_file: List[List[int]] = [[] for _ in range(8)]
        self.black_pawns_by_file: List[List[int]] = [[] for _ in range(8)]

        for sq, piece in self.piece_map.items():
            if piece is not None and piece.piece_type == chess.PAWN:
                f = sq % 8
                if piece.color == chess.WHITE:
                    self.white_pawns_by_file[f].append(sq)
                else:
                    self.black_pawns_by_file[f].append(sq)

        # Pre-compute is_hanging for all squares
        # Sentinel value -1.0 for N/A (empty squares can't be hanging)
        self.is_hanging: np.ndarray = np.full(64, SENTINEL_NA, dtype=np.float32)
        for sq, piece in self.piece_map.items():
            if piece is not None:
                if piece.color == chess.WHITE:
                    n_att = self.attacker_count_black[sq]
                    n_def = self.attacker_count_white[sq]
                else:
                    n_att = self.attacker_count_white[sq]
                    n_def = self.attacker_count_black[sq]
                # Piece exists: 0.0 = not hanging, 1.0 = hanging
                self.is_hanging[sq] = 1.0 if (n_att > 0 and n_def == 0) else 0.0

        # Pre-compute min attacker/defender values
        # Sentinel value -1.0 for N/A (empty squares or no attackers/defenders)
        self.min_attacker_val: np.ndarray = np.full(64, SENTINEL_NA, dtype=np.float32)
        self.min_defender_val: np.ndarray = np.full(64, SENTINEL_NA, dtype=np.float32)

        for sq, piece in self.piece_map.items():
            if piece is None:
                continue
            # Min attacker value (sentinel -1.0 means no attackers)
            attackers = self.attackers_black[sq] if piece.color == chess.WHITE else self.attackers_white[sq]
            if attackers:
                min_val = min(self.piece_values[a] for a in attackers)
                self.min_attacker_val[sq] = min_val
            # Min defender value (sentinel -1.0 means no defenders)
            defenders = self.attackers_white[sq] if piece.color == chess.WHITE else self.attackers_black[sq]
            if defenders:
                min_val = min(self.piece_values[d] for d in defenders)
                self.min_defender_val[sq] = min_val


# ============================================================================
# OPTIMIZED HELPER FUNCTIONS
# ============================================================================

def _is_passed_pawn_cached(sq: int, color: chess.Color, cache: _BoardCache) -> bool:
    """Passed pawn check using cached pawn positions."""
    r, f = sq // 8, sq % 8
    opp_pawns = cache.black_pawns_by_file if color == chess.WHITE else cache.white_pawns_by_file
    direction = 1 if color == chess.WHITE else -1

    for df in [-1, 0, 1]:
        nf = f + df
        if not (0 <= nf < 8):
            continue
        for opp_sq in opp_pawns[nf]:
            opp_r = opp_sq // 8
            # Check if opponent pawn is ahead
            if color == chess.WHITE and opp_r > r:
                return False
            if color == chess.BLACK and opp_r < r:
                return False
    return True


def _is_isolated_pawn_cached(sq: int, color: chess.Color, cache: _BoardCache) -> bool:
    """Isolated pawn check using cached pawn positions."""
    f = sq % 8
    friendly_pawns = cache.white_pawns_by_file if color == chess.WHITE else cache.black_pawns_by_file

    for df in [-1, 1]:
        nf = f + df
        if 0 <= nf < 8 and friendly_pawns[nf]:
            return False
    return True


def _is_doubled_pawn_cached(sq: int, color: chess.Color, cache: _BoardCache) -> bool:
    """Doubled pawn check using cached pawn positions."""
    f = sq % 8
    friendly_pawns = cache.white_pawns_by_file if color == chess.WHITE else cache.black_pawns_by_file
    return len(friendly_pawns[f]) > 1


def _legal_castling_targets(board: chess.Board, color: chess.Color) -> int:
    """Return a bitboard of legal castling destination squares for a color."""
    if not board.has_castling_rights(color):
        return 0

    king_sq = board.king(color)
    if king_sq is None:
        return 0

    if board.turn == color:
        probe = board
    else:
        probe = board.copy(stack=False)
        probe.turn = color

    targets = 0

    for move in probe.legal_moves:
        if move.from_square == king_sq and probe.is_castling(move):
            targets |= chess.BB_SQUARES[move.to_square]
    return targets


# ============================================================================
# ZERO-PUSH BITBOARD FORK DETECTION
# ============================================================================

def _bitboard_attacks_after_move(
    piece_type: int,
    dst: int,
    occupied_after: int,
    piece_color: Optional[chess.Color] = None,
) -> int:
    """Compute attack bitboard for a piece at dst WITHOUT push/pop.

    Uses python-chess internal bitboard functions for O(1) attack computation.

    Args:
        piece_type: chess.PAWN through chess.KING
        dst: destination square (0-63)
        occupied_after: occupancy bitboard after the move

    Returns:
        Attack bitboard (int) for the piece at dst
    """
    if piece_type == chess.KNIGHT:
        return chess.BB_KNIGHT_ATTACKS[dst]
    elif piece_type == chess.KING:
        return chess.BB_KING_ATTACKS[dst]
    elif piece_type == chess.ROOK:
        return chess.BB_RANK_ATTACKS[dst][chess.BB_RANK_MASKS[dst] & occupied_after] | \
               chess.BB_FILE_ATTACKS[dst][chess.BB_FILE_MASKS[dst] & occupied_after]
    elif piece_type == chess.BISHOP:
        return chess.BB_DIAG_ATTACKS[dst][chess.BB_DIAG_MASKS[dst] & occupied_after]
    elif piece_type == chess.QUEEN:
        # Queen = Rook + Bishop attacks combined
        return (chess.BB_RANK_ATTACKS[dst][chess.BB_RANK_MASKS[dst] & occupied_after] |
                chess.BB_FILE_ATTACKS[dst][chess.BB_FILE_MASKS[dst] & occupied_after] |
                chess.BB_DIAG_ATTACKS[dst][chess.BB_DIAG_MASKS[dst] & occupied_after])
    elif piece_type == chess.PAWN:
        if piece_color is None:
            return 0
        return chess.BB_PAWN_ATTACKS[piece_color][dst]
    return 0


def _compute_fork_bitboard(
    src: int,
    dst: int,
    piece_type: int,
    cache: _BoardCache,
    move: Optional[chess.Move] = None,
) -> bool:
    """Check if move creates a fork (attacks 2+ valuable pieces) using bitboards only.

    Zero-push implementation: no board.push()/pop() needed!

    Args:
        src: source square
        dst: destination square
        piece_type: type of moving piece
        cache: board cache with valuable piece bitboards

    Returns:
        True if the move creates a fork (attacks 2+ R/Q/K)
    """
    source_piece = cache.piece_map[src]

    # Simulate occupancy after move: remove src, remove ep-captured pawn if any, add dst
    occupied_after = (cache.occupied ^ chess.BB_SQUARES[src]) | chess.BB_SQUARES[dst]
    if move is not None and source_piece is not None:
        if move.promotion is not None:
            piece_type = move.promotion
        # En passant is a pawn capture on an empty destination square.
        if (
            source_piece.piece_type == chess.PAWN
            and move.promotion is None
            and (cache.occupied & chess.BB_SQUARES[dst]) == 0
            and move.to_square % 8 != move.from_square % 8
        ):
            captured_sq = dst - 8 if source_piece.color == chess.WHITE else dst + 8
            occupied_after &= ~chess.BB_SQUARES[captured_sq]

    # Get attacks from destination square
    attacks = _bitboard_attacks_after_move(
        piece_type,
        dst,
        occupied_after,
        source_piece.color if source_piece is not None else None,
    )

    # Get enemy valuable pieces (opponent's R, Q, K)
    mover_color = source_piece.color if source_piece is not None else cache.turn
    enemy_valuable = cache.valuable_black if mover_color == chess.WHITE else cache.valuable_white

    # Count how many valuable pieces are attacked
    fork_targets = attacks & enemy_valuable
    return fork_targets.bit_count() >= 2


# ============================================================================
# OPTIMIZED FEATURE BUILDERS
# ============================================================================

def _build_node_features_cached(board: chess.Board, cache: _BoardCache) -> np.ndarray:
    """Build node feature matrix [64, 29] using pre-computed cache.

    Uses SENTINEL_NA (-1.0) for N/A features to distinguish from true 0.0 values.
    """
    features = np.zeros((64, D_RAW_NODE), dtype=np.float32)

    # Vectorized: copy static PE for all squares
    features[:, 8:16] = _STATIC_PE

    # Initialize sentinel values for features that may be N/A
    # [18] is_pinned: sentinel for empty squares
    # [21:23] own defenders/attackers: sentinel for empty squares
    # [23:26] mobility, min_attacker, min_defender: already sentinel in cache
    # [26:29] pawn structure: sentinel for empty squares and non-pawns
    features[:, 18] = SENTINEL_NA  # is_pinned: -1.0 for empty squares
    features[:, 21:23] = SENTINEL_NA  # own defenders/attackers: -1.0 for empty
    features[:, 26:29] = SENTINEL_NA  # pawn structure: -1.0 for non-pawns

    for sq in range(64):
        piece = cache.piece_map[sq]

        # [0:7] piece_type one-hot: {empty, P, N, B, R, Q, K}
        if piece is None:
            features[sq, 0] = 1.0
            # Sentinel value -1.0 already set for: [18], [21:23], [26:29]
        else:
            features[sq, piece.piece_type] = 1.0
            # [7] piece_color
            features[sq, 7] = 1.0 if piece.color == chess.WHITE else -1.0

            # [18] is pinned (only for occupied squares)
            if piece.color == chess.WHITE:
                features[sq, 18] = float(bool(cache.pinned_white & chess.BB_SQUARES[sq]))
            else:
                features[sq, 18] = float(bool(cache.pinned_black & chess.BB_SQUARES[sq]))

            # [21:23] attacker/defender counts for the piece's perspective
            if piece.color == chess.WHITE:
                features[sq, 21] = cache.attacker_count_white[sq]  # defenders
                features[sq, 22] = cache.attacker_count_black[sq]  # attackers
            else:
                features[sq, 21] = cache.attacker_count_black[sq]  # defenders
                features[sq, 22] = cache.attacker_count_white[sq]  # attackers

        # [16] attacked by white (from cache) - always valid for any square
        features[sq, 16] = float(cache.attacker_count_white[sq] > 0)
        # [17] attacked by black (from cache) - always valid for any square
        features[sq, 17] = float(cache.attacker_count_black[sq] > 0)

        # [19:21] global attacker counts (valid for all squares)
        features[sq, 19] = cache.attacker_count_white[sq]
        features[sq, 20] = cache.attacker_count_black[sq]

        # [23] mobility (from cache, sentinel -1.0 for empty squares)
        features[sq, 23] = cache.mobility[sq]

        # [24] min_attacker_value (from cache, sentinel -1.0 for N/A)
        features[sq, 24] = cache.min_attacker_val[sq]

        # [25] min_defender_value (from cache, sentinel -1.0 for N/A)
        features[sq, 25] = cache.min_defender_val[sq]

        # [26:29] Pawn structure flags (using cached pawn positions)
        # Sentinel value -1.0 for N/A (non-pawn pieces or empty squares)
        if piece is not None and piece.piece_type == chess.PAWN:
            features[sq, 26] = float(_is_passed_pawn_cached(sq, piece.color, cache))
            features[sq, 27] = float(_is_isolated_pawn_cached(sq, piece.color, cache))
            features[sq, 28] = float(_is_doubled_pawn_cached(sq, piece.color, cache))

    return features


def _edge_features_cached(
    board: chess.Board,
    src: int,
    dst: int,
    etype: EdgeType,
    cache: _BoardCache,
    move: Optional[chess.Move] = None,
    gives_check: bool = False,  # Passed from caller to avoid redundant computation
    out: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Build a raw edge feature vector using pre-computed cache.

    Uses SENTINEL_NA (-1.0) for N/A features to distinguish from true 0.0 values.
    Uses zero-push bitboard operations for fork detection (no board.push/pop!).
    """
    if out is None:
        feats = _EDGE_BASE_FEATURES[int(etype)].copy()
    else:
        feats = out
        feats[:] = _EDGE_BASE_FEATURES[int(etype)]

    # Source/destination piece values in this directed relation.
    feats[EDGE_SRC_VALUE] = cache.piece_values[src]

    feats[EDGE_DST_VALUE] = cache.piece_values[dst]

    feats[EDGE_DISTANCE] = _STATIC_CHEBYSHEV[src, dst]

    src_piece = cache.piece_map[src]
    dst_piece = cache.piece_map[dst]
    is_attack_edge = etype in (EdgeType.ATTACK, EdgeType.ATTACKED_BY)
    if move is not None or is_attack_edge:
        feats[EDGE_IS_CAPTURE] = 0.0  # Clear sentinel
        if move is not None and board.is_capture(move):
            feats[EDGE_IS_CAPTURE] = 1.0
        elif is_attack_edge:
            victim_sq = src if etype == EdgeType.ATTACKED_BY else dst
            if cache.piece_map[victim_sq] is not None:
                feats[EDGE_IS_CAPTURE] = 1.0

    if move is not None or is_attack_edge:
        feats[EDGE_SEE_VALUE] = 0.0  # Clear sentinel
        if move is not None and board.is_capture(move):
            move_dst_piece = cache.piece_map[move.to_square]
            if move_dst_piece is not None:
                feats[EDGE_SEE_VALUE] = cache.piece_values[move.to_square]
            elif board.ep_square == move.to_square:
                feats[EDGE_SEE_VALUE] = _PIECE_VALUE_ARRAY[chess.PAWN]
        elif is_attack_edge:
            victim_sq = src if etype == EdgeType.ATTACKED_BY else dst
            if cache.piece_map[victim_sq] is not None:
                feats[EDGE_SEE_VALUE] = cache.piece_values[victim_sq]

    feats[EDGE_DIRECTION_START:EDGE_DIRECTION_END] = _STATIC_DIRECTION[src, dst]

    if move is not None:
        feats[EDGE_IS_CHECK] = float(gives_check)

    # Sentinel value -1.0 for N/A (non-DEFEND edges)
    if etype in (EdgeType.DEFEND, EdgeType.DEFENDED_BY) and src_piece and dst_piece:
        feats[EDGE_SEE_DEFEND] = cache.piece_values[src] - cache.piece_values[dst]

    feats[EDGE_IS_HANGING] = cache.is_hanging[dst]

    # Sentinel value -1.0 for N/A (non-LEGAL_MOVE/ATTACK edges)
    if move is not None and etype in (
        EdgeType.LEGAL_MOVE,
        EdgeType.LEGAL_MOVE_REV,
        EdgeType.ATTACK,
        EdgeType.ATTACKED_BY,
    ):
        moving_piece = cache.piece_map[move.from_square]
        if moving_piece is not None:
            moving_piece_type = move.promotion if move.promotion is not None else moving_piece.piece_type
            is_fork = _compute_fork_bitboard(
                move.from_square, move.to_square, moving_piece_type, cache, move,
            )
            feats[EDGE_GIVES_FORK] = 1.0 if is_fork else 0.0

    return feats


def _append_directed_edge(
    board: chess.Board,
    src: int,
    dst: int,
    etype: EdgeType,
    cache: _BoardCache,
    sources: List[int],
    targets: List[int],
    edge_types_list: List[int],
    edge_feats_list: List[np.ndarray],
    move: Optional[chess.Move] = None,
    gives_check: bool = False,
    include_reverse: bool = True,
) -> None:
    """Append a semantic edge and, by default, its typed reverse relation."""
    sources.append(src)
    targets.append(dst)
    edge_types_list.append(etype)
    edge_feats_list.append(_edge_features_cached(
        board, src, dst, etype, cache, move, gives_check,
    ))

    if include_reverse:
        reverse_type = REVERSE_EDGE_TYPES.get(etype)
        if reverse_type is not None:
            sources.append(dst)
            targets.append(src)
            edge_types_list.append(reverse_type)
            edge_feats_list.append(_edge_features_cached(
                board, dst, src, reverse_type, cache, move, gives_check,
            ))


def _build_edges_cached(board: chess.Board, cache: _BoardCache):
    """Build all edge types using pre-computed cache."""
    sources, targets = [], []
    edge_feats_list = []
    edge_types_list = []

    # 1. LEGAL_MOVE edges (compute gives_check inline to avoid dict overhead)
    for move in board.legal_moves:
        src, dst = move.from_square, move.to_square
        # Compute gives_check inline (single call, no dict lookup)
        gives_check = board.gives_check(move)
        _append_directed_edge(
            board, src, dst, EdgeType.LEGAL_MOVE, cache,
            sources, targets, edge_types_list, edge_feats_list,
            move=move, gives_check=gives_check,
        )

        # Add EN_PASSANT edges only when the move is truly legal.
        if board.is_en_passant(move):
            _append_directed_edge(
                board, src, dst, EdgeType.EN_PASSANT, cache,
                sources, targets, edge_types_list, edge_feats_list,
                move=move, gives_check=gives_check,
            )

    # 2. ATTACK / DEFEND / CONTROL edges
    for sq in range(64):
        piece = cache.piece_map[sq]
        if piece is None:
            continue
        attacks = board.attacks(sq)
        for target_sq in attacks:
            target_piece = cache.piece_map[target_sq]
            if target_piece is None:
                etype = EdgeType.CONTROL
            elif target_piece.color != piece.color:
                etype = EdgeType.ATTACK
            else:
                etype = EdgeType.DEFEND
            _append_directed_edge(
                board, sq, target_sq, etype, cache,
                sources, targets, edge_types_list, edge_feats_list,
            )

    # 3. KING_ZONE edges (3x3 area around each king)
    for color in [chess.WHITE, chess.BLACK]:
        king_sq = board.king(color)
        if king_sq is None:
            continue
        kr, kf = king_sq // 8, king_sq % 8
        for dr in [-1, 0, 1]:
            for df in [-1, 0, 1]:
                r, f = kr + dr, kf + df
                if 0 <= r < 8 and 0 <= f < 8:
                    sq = r * 8 + f
                    if sq != king_sq:
                        _append_directed_edge(
                            board, king_sq, sq, EdgeType.KING_ZONE, cache,
                            sources, targets, edge_types_list, edge_feats_list,
                        )

    # 4. PAWN_STRUCTURE edges (adjacent or same file pawns of same color)
    for sq in range(64):
        piece = cache.piece_map[sq]
        if piece is None or piece.piece_type != chess.PAWN:
            continue
        f = sq % 8
        friendly_pawns = cache.white_pawns_by_file if piece.color == chess.WHITE else cache.black_pawns_by_file
        for df in [-1, 0, 1]:
            nf = f + df
            if 0 <= nf < 8:
                for neighbor in friendly_pawns[nf]:
                    if neighbor != sq:
                        _append_directed_edge(
                            board, sq, neighbor, EdgeType.PAWN_STRUCTURE, cache,
                            sources, targets, edge_types_list, edge_feats_list,
                        )

    # 5. CASTLING edges (king -> rook if castling is possible)
    for color in [chess.WHITE, chess.BLACK]:
        king_sq = board.king(color)
        if king_sq is None:
            continue
        castling_targets = _legal_castling_targets(board, color)
        if color == chess.WHITE:
            if castling_targets & chess.BB_SQUARES[chess.G1]:
                _append_directed_edge(
                    board, king_sq, chess.H1, EdgeType.CASTLING, cache,
                    sources, targets, edge_types_list, edge_feats_list,
                )
            if castling_targets & chess.BB_SQUARES[chess.C1]:
                _append_directed_edge(
                    board, king_sq, chess.A1, EdgeType.CASTLING, cache,
                    sources, targets, edge_types_list, edge_feats_list,
                )
        else:
            if castling_targets & chess.BB_SQUARES[chess.G8]:
                _append_directed_edge(
                    board, king_sq, chess.H8, EdgeType.CASTLING, cache,
                    sources, targets, edge_types_list, edge_feats_list,
                )
            if castling_targets & chess.BB_SQUARES[chess.C8]:
                _append_directed_edge(
                    board, king_sq, chess.A8, EdgeType.CASTLING, cache,
                    sources, targets, edge_types_list, edge_feats_list,
                )

    # 6. PIN edges (via xray detection)
    for color, pinned_bb in ((chess.WHITE, cache.pinned_white), (chess.BLACK, cache.pinned_black)):
        if pinned_bb == 0:
            continue
        king_sq = board.king(color)
        if king_sq is None:
            continue
        enemy_sliders = (board.rooks | board.bishops | board.queens) & board.occupied_co[not color]

        pinned_scan = pinned_bb
        while pinned_scan:
            sq_bb = pinned_scan & -pinned_scan
            sq = sq_bb.bit_length() - 1
            pinned_scan ^= sq_bb

            pin_mask = int(board.pin(color, sq))
            attackers_on_ray = pin_mask & enemy_sliders

            while attackers_on_ray:
                attacker_bb = attackers_on_ray & -attackers_on_ray
                attacker_sq = attacker_bb.bit_length() - 1
                attackers_on_ray ^= attacker_bb

                if attacker_sq != sq and attacker_sq != king_sq:
                    _append_directed_edge(
                        board, attacker_sq, sq, EdgeType.PIN, cache,
                        sources, targets, edge_types_list, edge_feats_list,
                    )

    # 7. XRAY_ATTACK edges (sliding pieces attacking through blockers)
    for sq in range(64):
        piece = cache.piece_map[sq]
        if piece is None:
            continue
        if piece.piece_type not in (chess.BISHOP, chess.ROOK, chess.QUEEN):
            continue
        _add_xray_edges_cached(board, sq, piece, sources, targets, edge_types_list, edge_feats_list, cache)

    # Build final tensors
    if len(sources) == 0:
        edge_index = np.zeros((2, 0), dtype=np.int64)
        edge_features = np.zeros((0, D_RAW_EDGE), dtype=np.float32)
        edge_types = np.zeros(0, dtype=np.int64)
    else:
        edge_index = np.array([sources, targets], dtype=np.int64)
        edge_features = np.stack(edge_feats_list)
        edge_types = np.array(edge_types_list, dtype=np.int64)

    return edge_index, edge_features, edge_types


def _add_xray_edges_cached(board, sq, piece, sources, targets, edge_types_list, edge_feats_list, cache: _BoardCache):
    """Add XRAY_ATTACK edges for sliding pieces attacking through exactly one blocker."""
    rank, file = sq // 8, sq % 8

    directions = []
    if piece.piece_type in (chess.ROOK, chess.QUEEN):
        directions += [(1, 0), (-1, 0), (0, 1), (0, -1)]
    if piece.piece_type in (chess.BISHOP, chess.QUEEN):
        directions += [(1, 1), (1, -1), (-1, 1), (-1, -1)]

    for dr, df in directions:
        blocker_found = False
        r, f = rank + dr, file + df
        while 0 <= r < 8 and 0 <= f < 8:
            target_sq = r * 8 + f
            target_piece = cache.piece_map[target_sq]
            if target_piece is not None:
                if not blocker_found:
                    blocker_found = True
                else:
                    if target_piece.color != piece.color:
                        _append_directed_edge(
                            board, sq, target_sq, EdgeType.XRAY_ATTACK, cache,
                            sources, targets, edge_types_list, edge_feats_list,
                        )
                    break
            r += dr
            f += df


# ============================================================================
# PUBLIC API
# ============================================================================

@dataclass
class ChessGraph:
    """PyG-compatible chess position graph."""
    node_features: torch.Tensor   # [64, D_RAW_NODE]
    edge_index: torch.Tensor      # [2, num_edges]
    edge_features: torch.Tensor   # [num_edges, D_RAW_EDGE]
    edge_types: torch.Tensor      # [num_edges] (long)

    def to(self, device: torch.device, non_blocking: bool = False) -> "ChessGraph":
        return ChessGraph(
            node_features=self.node_features.to(device, non_blocking=non_blocking),
            edge_index=self.edge_index.to(device, non_blocking=non_blocking),
            edge_features=self.edge_features.to(device, non_blocking=non_blocking),
            edge_types=self.edge_types.to(device, non_blocking=non_blocking),
        )

    def pin_memory(self) -> "ChessGraph":
        return ChessGraph(
            node_features=self.node_features.pin_memory(),
            edge_index=self.edge_index.pin_memory(),
            edge_features=self.edge_features.pin_memory(),
            edge_types=self.edge_types.pin_memory(),
        )


def board_to_graph(board: chess.Board, canonicalize: bool = True) -> ChessGraph:
    """
    Convert python-chess Board to ChessGraph.

    By default the position is canonicalized to the side-to-move perspective:
    black-to-move boards are mirrored and colors are swapped, so feature [7]
    (+1/-1 color) means mover/opponent rather than absolute white/black.

    Args:
        board: Source board in absolute python-chess coordinates.
        canonicalize: Whether to normalize black-to-move positions to the
            side-to-move perspective.

    Returns:
        ChessGraph in canonical coordinates unless ``canonicalize=False``.

    Uses internal caching for optimal performance.
    Complexity: O(N + E) where N=64 nodes, E=~200-400 edges typical.
    """
    encoded_board = canonicalize_board(board) if canonicalize else board

    # Build cache once for this position
    cache = _BoardCache(encoded_board)

    # Build features using cache
    node_feats = _build_node_features_cached(encoded_board, cache)
    edges, edge_feats, edge_types = _build_edges_cached(encoded_board, cache)

    return ChessGraph(
        node_features=torch.from_numpy(node_feats),
        edge_index=torch.from_numpy(edges),
        edge_features=torch.from_numpy(edge_feats),
        edge_types=torch.from_numpy(edge_types),
    )


# ============================================================================
# SIMPLIFIED GRAPH (for backward compatibility with Phase 0 annotations)
# ============================================================================

# Simplified dims used by annotation scripts — must match gnn_encoder.D_RAW_NODE/D_RAW_EDGE
_D_NODE_SIMPLE = 13
_D_EDGE_SIMPLE = 8

# Piece-type index and normalized value for the simple format
_PIECE_IDX_SIMPLE = {
    chess.PAWN: 0, chess.KNIGHT: 1, chess.BISHOP: 2,
    chess.ROOK: 3, chess.QUEEN: 4, chess.KING: 5,
}
_PIECE_VAL_SIMPLE = {
    chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
    chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0,
}

# Precompute static positional features [64, 4]: rank, file, rank_centrality, file_centrality
_STATIC_NF_SIMPLE: np.ndarray = np.zeros((64, 4), dtype=np.float32)
for _sq in range(64):
    _r, _f = _sq // 8, _sq % 8
    _STATIC_NF_SIMPLE[_sq, 0] = _r / 7.0
    _STATIC_NF_SIMPLE[_sq, 1] = _f / 7.0
    _STATIC_NF_SIMPLE[_sq, 2] = (3.5 - abs(_r - 3.5)) / 3.5
    _STATIC_NF_SIMPLE[_sq, 3] = (3.5 - abs(_f - 3.5)) / 3.5


def board_to_simple_graph(board: chess.Board, canonicalize: bool = True) -> ChessGraph:
    """
    Build a 13-dim node / 8-dim edge ChessGraph matching the annotation format
    produced by run_annotate_vastai.py / convert_fen_to_graph.py.

    Use this for Phase 0 annotation compatibility, or for models explicitly
    configured to consume the 13/8 simple graph format.
    By default, coordinates are side-to-move canonicalized like board_to_graph().

    Node features (13-dim):
        [0:6]  piece-type one-hot (P, N, B, R, Q, K)
        [6]    is_white
        [7]    is_black
        [8]    is_empty
        [9]    rank / 7.0
        [10]   file / 7.0
        [11]   rank centrality
        [12]   file centrality

    Edges: legal moves only (type 0 = LEGAL_MOVE).
    Edge features (8-dim):
        [0]    is_legal (always 1.0)
        [1]    is_capture
        [2]    captured piece value / 9.0
        [3]    in_check (current position)
        [4]    moving piece value / 9.0
        [5]    abs(delta_rank) / 7.0
        [6]    abs(delta_file) / 7.0
        [7]    manhattan distance / 14.0
    """
    encoded_board = canonicalize_board(board) if canonicalize else board

    # ── Node features ──
    node_feats = np.zeros((64, _D_NODE_SIMPLE), dtype=np.float32)
    node_feats[:, 9:13] = _STATIC_NF_SIMPLE          # rank, file, centralities
    node_feats[:, 8] = 1.0                            # default: all squares empty

    for sq in chess.SQUARES:
        piece = encoded_board.piece_at(sq)
        if piece is not None:
            node_feats[sq, _PIECE_IDX_SIMPLE[piece.piece_type]] = 1.0
            node_feats[sq, 6] = 1.0 if piece.color == chess.WHITE else 0.0
            node_feats[sq, 7] = 1.0 if piece.color == chess.BLACK else 0.0
            node_feats[sq, 8] = 0.0

    # ── Edges: legal moves only ──
    legal_moves = list(encoded_board.legal_moves)
    n = len(legal_moves)

    if n == 0:
        return ChessGraph(
            node_features=torch.from_numpy(node_feats),
            edge_index=torch.zeros(2, 0, dtype=torch.long),
            edge_features=torch.zeros(0, _D_EDGE_SIMPLE),
            edge_types=torch.zeros(0, dtype=torch.long),
        )

    edge_index = np.zeros((2, n), dtype=np.int64)
    edge_feats = np.zeros((n, _D_EDGE_SIMPLE), dtype=np.float32)
    edge_feats[:, 0] = 1.0                            # is_legal always 1
    in_check = float(encoded_board.is_check())

    for i, move in enumerate(legal_moves):
        src, dst = move.from_square, move.to_square
        edge_index[0, i] = src
        edge_index[1, i] = dst

        dst_piece = encoded_board.piece_at(dst)
        src_piece = encoded_board.piece_at(src)
        is_ep = (dst == encoded_board.ep_square and src_piece is not None
                 and src_piece.piece_type == chess.PAWN)
        is_capture = dst_piece is not None or is_ep

        src_r, src_f = src // 8, src % 8
        dst_r, dst_f = dst // 8, dst % 8
        dr = abs(dst_r - src_r)
        df = abs(dst_f - src_f)

        edge_feats[i, 1] = float(is_capture)
        edge_feats[i, 2] = (_PIECE_VAL_SIMPLE.get(dst_piece.piece_type, 0) if dst_piece else (1 if is_ep else 0)) / 9.0
        edge_feats[i, 3] = in_check
        edge_feats[i, 4] = _PIECE_VAL_SIMPLE.get(src_piece.piece_type, 0) / 9.0 if src_piece else 0.0
        edge_feats[i, 5] = dr / 7.0
        edge_feats[i, 6] = df / 7.0
        edge_feats[i, 7] = (dr + df) / 14.0

    return ChessGraph(
        node_features=torch.from_numpy(node_feats),
        edge_index=torch.from_numpy(edge_index),
        edge_features=torch.from_numpy(edge_feats),
        edge_types=torch.zeros(n, dtype=torch.long),  # all LEGAL_MOVE = 0
    )


# ============================================================================
# GAME-LEVEL PRE-ALLOCATION (Optimized sequence extraction for Phase 1)
# ============================================================================

@dataclass
class GameSequence:
    """Pre-batched game sequence for efficient training.

    Contains all positions from a single game, pre-batched into flat tensors
    with edge index offsets applied. This avoids per-position Python object
    overhead and memory fragmentation.

    Attributes:
        graph: ChessGraph with all positions concatenated (seq_len * 64 nodes)
        legal_masks: Optional[Tensor [seq_len, 64, 64]] - legal move masks
            per position; None if include_legal_masks=False
        seq_len: int - actual number of positions in the game
        position_batch: Tensor [seq_len * 64] - position index for each node
    """
    graph: ChessGraph
    legal_masks: Optional[torch.Tensor]
    seq_len: int
    position_batch: torch.Tensor


def extract_game_sequence(
    game,  # chess.pgn.Game
    max_seq_len: int = 256,
    include_legal_masks: bool = True,
    canonicalize: bool = True,
) -> Optional[GameSequence]:
    """
    Extract pre-move positions from a game as a single pre-batched GameSequence.

    This is highly optimized for Phase 1 training:
    - Pre-allocates NumPy arrays for entire sequence
    - Re-uses _BoardCache per position (no redundant computation)
    - Batches all positions into a single flat ChessGraph
    - Returns edge indices with proper offsets applied
    - Sequence contains board states BEFORE each move is applied

    Args:
        game: chess.pgn.Game object
        max_seq_len: Maximum positions to extract (truncates longer games)
        include_legal_masks: Whether to compute legal move masks
        canonicalize: Whether to normalize each position to the side-to-move
            perspective before feature, edge, and mask extraction.

    Returns:
        GameSequence with pre-batched graph data, or None if game is empty
    """
    board = game.board()
    moves = list(game.mainline_moves())

    if len(moves) < 1:
        return None

    seq_len = min(len(moves), max_seq_len)

    # ═══════════════════════════════════════════════════════════════════════
    # PRE-ALLOCATE: Node features for entire sequence [seq_len * 64, D_RAW_NODE]
    # ═══════════════════════════════════════════════════════════════════════
    all_node_feats = np.zeros((seq_len * 64, D_RAW_NODE), dtype=np.float32)

    # ═══════════════════════════════════════════════════════════════════════
    # DYNAMIC LISTS: Edge data (variable size per position)
    # ═══════════════════════════════════════════════════════════════════════
    all_edge_sources: List[int] = []
    all_edge_targets: List[int] = []
    all_edge_feats: List[np.ndarray] = []
    all_edge_types: List[int] = []

    # Legal masks: pre-allocate if needed
    if include_legal_masks:
        legal_masks = np.zeros((seq_len, 64, 64), dtype=np.float32)
    else:
        legal_masks = None

    # Position batch indices for scatter operations
    position_batch = np.repeat(np.arange(seq_len, dtype=np.int64), 64)

    # ═══════════════════════════════════════════════════════════════════════
    # PROCESS EACH POSITION
    # ═══════════════════════════════════════════════════════════════════════
    node_offset = 0

    for pos_idx, move in enumerate(moves[:seq_len]):
        encoded_board = canonicalize_board(board) if canonicalize else board

        # Build cache once per position (efficient)
        cache = _BoardCache(encoded_board)

        # ─── Node features: write directly to pre-allocated array ───
        node_feats = _build_node_features_cached(encoded_board, cache)
        all_node_feats[node_offset:node_offset + 64] = node_feats

        # ─── Edge data: collect with offset applied ───
        edge_index, edge_feats, edge_types = _build_edges_cached(encoded_board, cache)
        n_edges = edge_index.shape[1]

        if n_edges > 0:
            # Apply node offset to edge indices
            all_edge_sources.extend((edge_index[0] + node_offset).tolist())
            all_edge_targets.extend((edge_index[1] + node_offset).tolist())
            all_edge_feats.append(edge_feats)
            all_edge_types.extend(edge_types.tolist())

        # ─── Legal masks: extract from LEGAL_MOVE edges ───
        if include_legal_masks:
            legal_edge_mask = edge_types == EdgeType.LEGAL_MOVE
            if legal_edge_mask.any():
                src_legal = edge_index[0, legal_edge_mask]
                dst_legal = edge_index[1, legal_edge_mask]
                legal_masks[pos_idx, src_legal, dst_legal] = 1.0

        # Advance to next position
        board.push(move)
        node_offset += 64

    # ═══════════════════════════════════════════════════════════════════════
    # BUILD FINAL TENSORS
    # ═══════════════════════════════════════════════════════════════════════
    total_edges = len(all_edge_sources)

    if total_edges > 0:
        edge_index = np.array([all_edge_sources, all_edge_targets], dtype=np.int64)
        edge_features = np.concatenate(all_edge_feats, axis=0)
        edge_types_arr = np.array(all_edge_types, dtype=np.int64)
    else:
        edge_index = np.zeros((2, 0), dtype=np.int64)
        edge_features = np.zeros((0, D_RAW_EDGE), dtype=np.float32)
        edge_types_arr = np.zeros(0, dtype=np.int64)

    # Convert to tensors
    graph = ChessGraph(
        node_features=torch.from_numpy(all_node_feats),
        edge_index=torch.from_numpy(edge_index),
        edge_features=torch.from_numpy(edge_features),
        edge_types=torch.from_numpy(edge_types_arr),
    )

    legal_masks_tensor = torch.from_numpy(legal_masks) if legal_masks is not None else None

    return GameSequence(
        graph=graph,
        legal_masks=legal_masks_tensor,
        seq_len=seq_len,
        position_batch=torch.from_numpy(position_batch),
    )
 
