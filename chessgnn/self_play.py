"""
Module 10: Self-Play Infrastructure for Phase 3

True AlphaZero-style self-play: the model plays complete chess games
against itself on a real python-chess board, uses MCTS with latent-space
evaluation (GNN encode + ValueHead + dream rollout) as search, and stores
trajectories in a CPU-resident replay buffer for training.

Components:
    PositionRecord        — single position from a self-play game
    GameTrajectory        — complete self-play game
    ReplayBuffer          — CPU ring buffer for positions and trajectories
    LatentSearch          — simple latent look-ahead (legacy, fast)
    LatentMCTS            — AlphaZero-style MCTS with latent evaluation
    SelfPlayGameGenerator — plays one full game with incremental encoding
"""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import chess
import torch
import torch.nn.functional as F

from .graph_representation import ChessGraph, board_to_graph
from .data_pipeline import index_to_move, move_to_index, legal_moves_mask, _batch_graphs


# ---------------------------------------------------------------------------
#  Data structures
# ---------------------------------------------------------------------------

@dataclass
class PositionRecord:
    """Single position from a self-play game."""

    fen: str
    # Sparse search policy: (indices, values) for legal moves only
    policy_indices: torch.Tensor   # [N_legal] int16, CPU
    policy_values: torch.Tensor    # [N_legal] float16, CPU
    move_played: int               # canonical flat index src*64 + dst
    game_outcome: float            # from side-to-move perspective
    move_number: int
    value_bootstrap: float = 0.0    # value estimate when this position was generated
    outcome_discount: float = 1.0   # gamma^plies_to_end for terminal outcome target

    def dense_policy(self) -> torch.Tensor:
        """Reconstruct full [4096] policy vector."""
        p = torch.zeros(4096)
        p.scatter_(0, self.policy_indices.long(), self.policy_values.float())
        return p


@dataclass
class GameTrajectory:
    """Complete self-play game."""

    positions: List[PositionRecord]
    result: str        # "1-0", "0-1", "1/2-1/2"
    total_moves: int
    termination: str = "unknown"  # checkmate/draw/resignation/cutoff/unknown


# ---------------------------------------------------------------------------
#  Replay Buffer
# ---------------------------------------------------------------------------

class ReplayBuffer:
    """CPU-resident ring buffer for self-play data."""

    def __init__(
        self,
        max_positions: int = 500_000,
        max_trajectories: int = 5_000,
    ):
        self.positions: deque[PositionRecord] = deque(maxlen=max_positions)
        self.trajectories: deque[GameTrajectory] = deque(maxlen=max_trajectories)

    def add_game(self, trajectory: GameTrajectory) -> None:
        self.trajectories.append(trajectory)
        for pos in trajectory.positions:
            self.positions.append(pos)

    def sample_positions(self, n: int) -> List[PositionRecord]:
        n = min(n, len(self.positions))
        return random.sample(list(self.positions), n)

    def sample_trajectories(
        self, n: int, min_len: int = 10,
    ) -> List[GameTrajectory]:
        eligible = [t for t in self.trajectories if t.total_moves >= min_len]
        if not eligible:
            return []
        n = min(n, len(eligible))
        return random.sample(eligible, n)

    def __len__(self) -> int:
        return len(self.positions)

    def state_dict(self) -> Dict:
        """Serialize for checkpoint. Only stores recent data to limit size."""
        # Limit checkpoint to last 50K positions and 500 games
        max_ckpt_pos = 50_000
        max_ckpt_traj = 500

        positions_list = []
        for pos in list(self.positions)[-max_ckpt_pos:]:
            positions_list.append({
                "fen": pos.fen,
                "pi": pos.policy_indices,
                "pv": pos.policy_values,
                "move": pos.move_played,
                "outcome": pos.game_outcome,
                "move_num": pos.move_number,
                "v_boot": pos.value_bootstrap,
                "discount": pos.outcome_discount,
            })

        trajectories_list = []
        for traj in list(self.trajectories)[-max_ckpt_traj:]:
            t_positions = []
            for pos in traj.positions:
                t_positions.append({
                    "fen": pos.fen,
                    "pi": pos.policy_indices,
                    "pv": pos.policy_values,
                    "move": pos.move_played,
                    "outcome": pos.game_outcome,
                    "move_num": pos.move_number,
                    "v_boot": pos.value_bootstrap,
                    "discount": pos.outcome_discount,
                })
            trajectories_list.append({
                "positions": t_positions,
                "result": traj.result,
                "total_moves": traj.total_moves,
                "termination": traj.termination,
            })

        return {
            "positions": positions_list,
            "trajectories": trajectories_list,
        }

    def load_state_dict(self, state: Dict) -> None:
        for p in state.get("positions", []):
            self.positions.append(PositionRecord(
                fen=p["fen"],
                policy_indices=p["pi"],
                policy_values=p["pv"],
                move_played=p["move"],
                game_outcome=p["outcome"],
                move_number=p["move_num"],
                value_bootstrap=p.get("v_boot", 0.0),
                outcome_discount=p.get("discount", 1.0),
            ))
        for t in state.get("trajectories", []):
            positions = []
            for p in t["positions"]:
                positions.append(PositionRecord(
                    fen=p["fen"],
                    policy_indices=p["pi"],
                    policy_values=p["pv"],
                    move_played=p["move"],
                    game_outcome=p["outcome"],
                    move_number=p["move_num"],
                    value_bootstrap=p.get("v_boot", 0.0),
                    outcome_discount=p.get("discount", 1.0),
                ))
            self.trajectories.append(GameTrajectory(
                positions=positions,
                result=t["result"],
                total_moves=t["total_moves"],
                termination=t.get("termination", "unknown"),
            ))


# ---------------------------------------------------------------------------
#  Latent Search (replaces MCTS)
# ---------------------------------------------------------------------------

class LatentSearch:
    """
    Latent-space look-ahead search.

    At each position, evaluates top-K candidate moves by:
    1. Encoding the successor position after each move
    2. Dreaming D steps forward via TransformerTransitionModel
    3. Evaluating dream trajectories with ValueHead_z
    4. Combining prior policy with dream values
    """

    def __init__(
        self,
        model: "ChessGNNModel",  # noqa: F821
        top_k: int = 8,
        dream_steps: int = 0,
        value_weight: float = 2.0,
        gamma: float = 0.95,
        temperature: float = 1.0,
        use_vae_posterior: bool = True,  # Match Phase 2 latent space
    ):
        self.model = model
        self.top_k = top_k
        self.dream_steps = dream_steps
        self.value_weight = value_weight
        self.gamma = gamma
        self.temperature = temperature
        self.use_vae_posterior = use_vae_posterior

    @torch.no_grad()
    def search(
        self,
        board: chess.Board,
        game_emb: torch.Tensor,    # [1, d_z]
        h_node: torch.Tensor,      # [1, 64, d_node]
        legal_mask: torch.Tensor,  # [1, 64, 64]
        device: torch.device = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Run latent search on current position.

        Returns:
            search_policy: [4096] improved policy distribution (CPU)
            move_values:   [K] value estimates for top-K moves (CPU)
        """
        if device is None:
            device = game_emb.device

        # 1. Prior policy from PolicyHead
        prior_logits = self.model.policy_head(
            game_emb, h_node, legal_mask,
        )  # [1, 64, 64]
        prior_flat = prior_logits.view(-1)  # [4096]

        # Find legal moves
        legal_indices = (legal_mask.view(-1) > 0).nonzero(as_tuple=True)[0]
        n_legal = legal_indices.shape[0]

        if n_legal == 0:
            return torch.zeros(4096), torch.zeros(0)

        # 2. Select top-K from legal moves
        legal_logits = prior_flat[legal_indices]
        k = min(self.top_k, n_legal)
        topk_vals, topk_local = legal_logits.topk(k)
        topk_flat_indices = legal_indices[topk_local]  # [K] flat indices

        # 3. For each candidate: push move, build graph, encode
        candidate_graphs = []
        valid_candidates = []

        for i in range(k):
            flat_idx = topk_flat_indices[i].item()
            move = _idx_to_move(flat_idx, board)

            if move not in board.legal_moves:
                continue

            board.push(move)
            graph = board_to_graph(board)
            candidate_graphs.append(graph)
            valid_candidates.append(i)
            board.pop()

        if not candidate_graphs:
            # Fallback: return prior as search policy
            probs = F.softmax(prior_flat, dim=0)
            return probs.cpu(), torch.zeros(0)

        K = len(candidate_graphs)

        # 4. Batch-encode all candidates through full pipeline
        #    (GNN → readout → pos_to_z → GameTransformer → SquareCrossAttention → VAE posterior)
        #    to match the root node's feature distribution from encode_incremental.
        batched = _batch_graphs(candidate_graphs).to(device)
        h_cand, _ = self.model.gnn_encoder.encode(
            batched.node_features, batched.edge_features,
            batched.edge_index, batched.edge_types,
        )
        h_cand = h_cand.view(K, 64, -1)  # [K, 64, d_node]

        # Attentive readout
        h_cand_4d = h_cand.unsqueeze(1)  # [K, 1, 64, d_node]
        attn_w = torch.sigmoid(self.model.game_encoder.readout_attn(h_cand_4d))
        graph_emb = (attn_w * h_cand_4d).sum(dim=2).squeeze(1)  # [K, d_node]

        # Project to z + GameTransformer + SquareCrossAttention (T=1, no KV-cache).
        z_pre = self.model.pos_to_z(graph_emb)  # [K, d_z]
        z_seq = z_pre.unsqueeze(1)  # [K, 1, d_z]
        game_emb_seq = self.model.game_transformer(
            z_seq, attention_mask=None, is_causal=True,
        )
        game_emb_seq = self.model.square_cross_attn(game_emb_seq, h_cand_4d)
        game_emb_cand = game_emb_seq.squeeze(1)  # [K, d_z]

        # Use VAE posterior for consistency with Phase 2 training
        if self.use_vae_posterior:
            mu, _ = self.model.vae_posterior(game_emb_cand)
            z_cand = mu  # Use deterministic mu
        else:
            z_cand = game_emb_cand  # GameTransformer output (matches Phase 1 head training)

        # 5. Dream forward
        dream_traj = self.model.transition.dream(
            z_cand, n_steps=self.dream_steps,
        )  # [dream_steps+1, K, d_z]

        # 6. Evaluate with discounted averaging
        n_t = dream_traj.size(0)
        all_z = dream_traj.reshape(-1, self.model.d_z)
        all_v = self.model.value_head_z(all_z).view(n_t, K)  # [D+1, K]

        discounts = torch.tensor(
            [self.gamma ** t for t in range(n_t)],
            device=device,
        ).unsqueeze(1)  # [D+1, 1]
        avg_values = (all_v * discounts).sum(0) / discounts.sum()  # [K]

        # 7. Build improved policy. Candidate values are from the child
        # side-to-move perspective, so negate them for the current player.
        improved_logits = prior_flat.clone()
        for j, cand_i in enumerate(valid_candidates):
            flat_idx = topk_flat_indices[cand_i]
            improved_logits[flat_idx] -= self.value_weight * avg_values[j]

        search_policy = F.softmax(
            improved_logits / max(self.temperature, 0.01), dim=0,
        )

        return search_policy.cpu(), avg_values.cpu()


# ---------------------------------------------------------------------------
#  Helper: flat index -> chess.Move with promotion
# ---------------------------------------------------------------------------

def _idx_to_move(flat_idx: int, board: chess.Board) -> chess.Move:
    """Convert canonical flat src*64+dst index to a legal move."""
    move = index_to_move(flat_idx, board.turn)
    piece = board.piece_at(move.from_square)
    if piece and piece.piece_type == chess.PAWN:
        if (board.turn == chess.WHITE and move.to_square // 8 == 7) or \
           (board.turn == chess.BLACK and move.to_square // 8 == 0):
            move = chess.Move(move.from_square, move.to_square, promotion=chess.QUEEN)
    return move


# ---------------------------------------------------------------------------
#  AlphaZero-style MCTS with latent-space evaluation
# ---------------------------------------------------------------------------

class MCTSNode:
    """Single node in the MCTS tree."""

    __slots__ = (
        "parent", "move_idx", "prior", "visit_count", "value_sum",
        "children", "is_expanded", "is_terminal", "terminal_value",
    )

    def __init__(
        self,
        parent: Optional["MCTSNode"] = None,
        move_idx: int = -1,
        prior: float = 0.0,
    ):
        self.parent = parent
        self.move_idx = move_idx       # action that led here (-1 = root)
        self.prior = prior             # P(s,a) from policy network
        self.visit_count: int = 0      # N(s,a)
        self.value_sum: float = 0.0    # W(s,a)
        self.children: Dict[int, MCTSNode] = {}
        self.is_expanded: bool = False
        self.is_terminal: bool = False
        self.terminal_value: float = 0.0

    @property
    def q_value(self) -> float:
        """Q(s,a) = W(s,a) / N(s,a). Side-to-move perspective."""
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count


class LatentMCTS:
    """
    AlphaZero-style MCTS with GNN + ValueHead evaluation.

    Each simulation:
      SELECT  - follow PUCT from root to an unexpanded leaf
      EXPAND  - GNN-encode the leaf position, get prior P(a) from PolicyHead
      EVALUATE - ValueHead(z) for the leaf, optionally dream D steps deeper
      BACKUP  - propagate value up the path, negating at each level

    The output policy is proportional to root child visit counts,
    providing a much richer training signal than single-pass LatentSearch.
    """

    def __init__(
        self,
        model: "ChessGNNModel",  # noqa: F821
        n_simulations: int = 200,
        c_puct: float = 2.5,
        dirichlet_alpha: float = 0.3,
        dirichlet_frac: float = 0.25,
        dream_steps: int = 0,
        dream_gamma: float = 0.95,
        use_vae_posterior: bool = True,  # Match Phase 2 latent space
    ):
        self.model = model
        self.n_simulations = n_simulations
        self.c_puct = c_puct
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_frac = dirichlet_frac
        self.dream_steps = dream_steps
        self.dream_gamma = dream_gamma
        self.use_vae_posterior = use_vae_posterior

    # ------------------------------------------------------------------
    #  Core: encode a board position with GNN -> (z, h_node)
    # ------------------------------------------------------------------

    def _encode_board(
        self, board: chess.Board, device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode a single board position through the full Phase 1 pipeline:
        GNN → readout → pos_to_z → GameTransformer → SquareCrossAttention → VAE posterior.

        Returns z [1, d_z] (VAE mu) and h_node [1, 64, d_node], both on device.
        Matches encode_incremental path so root and child evaluations are consistent.
        """
        graph = board_to_graph(board).to(device)
        h_node, _ = self.model.gnn_encoder.encode(
            graph.node_features, graph.edge_features,
            graph.edge_index, graph.edge_types,
        )
        h_node = h_node.view(1, 64, self.model.d_node)

        # Attentive readout (same as GameLevelEncoder)
        h_4d = h_node.unsqueeze(1)  # [1, 1, 64, d_node]
        attn_w = torch.sigmoid(self.model.game_encoder.readout_attn(h_4d))
        graph_emb = (attn_w * h_4d).sum(dim=2).squeeze(1)  # [1, d_node]

        z_pre = self.model.pos_to_z(graph_emb)  # [1, d_z]

        # GameTransformer + SquareCrossAttention (T=1, no KV-cache needed).
        # Matches encode_incremental / _encode_positions distribution so that
        # child-node evaluations use the same feature space as the root node.
        z_seq = z_pre.unsqueeze(1)  # [1, 1, d_z]
        game_emb_seq = self.model.game_transformer(
            z_seq, attention_mask=None, is_causal=True,
        )
        game_emb_seq = self.model.square_cross_attn(game_emb_seq, h_4d)
        game_emb = game_emb_seq.squeeze(1)  # [1, d_z]

        # Use VAE posterior for consistency with Phase 2 training
        if self.use_vae_posterior:
            mu, _ = self.model.vae_posterior(game_emb)
            z = mu  # Use deterministic mu
        else:
            z = game_emb  # Original behavior (game_emb without posterior)
        return z, h_node

    # ------------------------------------------------------------------
    #  EVALUATE leaf: ValueHead + optional dream rollout
    # ------------------------------------------------------------------

    def _evaluate_leaf(
        self, z: torch.Tensor, device: torch.device,
    ) -> float:
        """
        Evaluate a leaf node. Returns value in [-1, 1] from side-to-move perspective.

        z is VAE mu from _encode_board. Use value_head_z (trained on this
        distribution) rather than value_head (trained on game_emb).

        If dream_steps > 0, dream forward and average discounted values
        for a more accurate evaluation.
        """
        if self.dream_steps <= 0:
            return self.model.value_head_z(z).item()

        # Ensure z is [B, d_z] — dream() requires 2D input
        z_2d = z if z.dim() == 2 else z.unsqueeze(0)  # [1, d_z]
        traj = self.model.transition.dream(
            z_2d, n_steps=self.dream_steps,
        )  # [D+1, B, d_z]
        n_t, B, _ = traj.shape
        all_z = traj.view(n_t * B, self.model.d_z)
        all_v = self.model.value_head_z(all_z).view(n_t, B)  # [D+1, B]
        gammas = torch.tensor(
            [self.dream_gamma ** t for t in range(n_t)], device=device,
        )
        # Average over B=1 with discounting
        return (all_v[:, 0] * gammas).sum().item() / gammas.sum().item()

    # ------------------------------------------------------------------
    #  EXPAND a leaf node: get prior policy + value
    # ------------------------------------------------------------------

    def _expand(
        self,
        node: MCTSNode,
        board: chess.Board,
        device: torch.device,
        z_override: Optional[torch.Tensor] = None,
        h_node_override: Optional[torch.Tensor] = None,
    ) -> float:
        """
        Expand a leaf node: create children with prior P(a), return value.

        For the root node, z_override / h_node_override can be passed
        to reuse the already-computed game_emb from encode_incremental().
        In that case z_override is game_emb (GameTransformer output) and
        we use policy_head (trained on this distribution).

        For child nodes (no override), _encode_board returns VAE mu, so
        we use policy_head_z (trained on VAE mu in Phase 2).

        For evaluation (value_head_z + optional dream rollout), we always
        use VAE mu (z_eval) to match the Phase 2 training distribution.
        At root, compute mu from game_emb via VAE posterior.
        """
        is_root = (z_override is not None and h_node_override is not None)
        if is_root:
            z, h_node = z_override, h_node_override
            z_eval = (
                self.model.vae_posterior(z)[0]  # mu from game_emb
                if self.use_vae_posterior else z
            )
        else:
            z, h_node = self._encode_board(board, device)
            z_eval = z  # _encode_board already returns VAE mu

        l_mask = legal_moves_mask(board).unsqueeze(0).to(device)  # [1,64,64]

        # Use the head that matches the input distribution.
        if is_root:
            logits = self.model.policy_head(z, h_node, l_mask)   # z = game_emb
        else:
            logits = self.model.policy_head_z(z, h_node, l_mask)  # z = VAE mu
        priors = F.softmax(logits.view(-1), dim=0)  # [4096]

        # Create child nodes for each legal move
        # Bulk transfer to CPU to avoid per-move Python-CUDA sync
        legal_flat = (l_mask.view(-1) > 0).nonzero(as_tuple=True)[0]
        legal_np = legal_flat.cpu().numpy()
        priors_np = priors.cpu().numpy()
        for i in range(len(legal_np)):
            move_idx = int(legal_np[i])
            node.children[move_idx] = MCTSNode(
                parent=node, move_idx=move_idx,
                prior=float(priors_np[move_idx]),
            )
        node.is_expanded = True

        # Evaluate (z_eval = VAE mu, matches value_head_z / transition training distribution)
        value = self._evaluate_leaf(z_eval, device)
        return value

    # ------------------------------------------------------------------
    #  SELECT: PUCT descent from root to unexpanded leaf
    # ------------------------------------------------------------------

    def _select_child(self, node: MCTSNode) -> MCTSNode:
        """Pick child with highest PUCT score."""
        total_n = node.visit_count
        sqrt_total = math.sqrt(total_n) if total_n > 0 else 1.0
        best_score = -float("inf")
        best_child = None

        for child in node.children.values():
            # Q is from parent's side-to-move perspective (negated child Q)
            q = -child.q_value
            u = self.c_puct * child.prior * sqrt_total / (1 + child.visit_count)
            score = q + u
            if score > best_score:
                best_score = score
                best_child = child

        return best_child

    # ------------------------------------------------------------------
    #  BACKUP: propagate value up the path
    # ------------------------------------------------------------------

    @staticmethod
    def _backup(path: List[MCTSNode], value: float) -> None:
        """
        Backpropagate value from leaf to root.
        Value is negated at each level (player alternation).
        """
        for node in reversed(path):
            node.value_sum += value
            node.visit_count += 1
            value = -value  # flip perspective

    # ------------------------------------------------------------------
    #  Public: run MCTS search, return visit-count policy
    # ------------------------------------------------------------------

    @torch.no_grad()
    def search(
        self,
        board: chess.Board,
        game_emb: torch.Tensor,    # [1, d_z]
        h_node: torch.Tensor,      # [1, 64, d_node]
        legal_mask: torch.Tensor,  # [1, 64, 64] (unused, recomputed inside)
        device: torch.device = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Run AlphaZero MCTS from current position.

        Same signature as LatentSearch.search() for drop-in replacement.

        Returns:
            search_policy: [4096] visit-count distribution (CPU)
            root_value:    [1] root Q-value (CPU)
        """
        if device is None:
            device = game_emb.device

        # 1. Create & expand root (reuse game_emb from incremental encoding)
        root = MCTSNode()
        root_value = self._expand(
            root, board, device,
            z_override=game_emb, h_node_override=h_node,
        )
        if not root.children:
            return torch.zeros(4096), torch.tensor([0.0])

        # 2. Dirichlet noise at root for exploration
        noise = torch.tensor(
            [random.gammavariate(self.dirichlet_alpha, 1.0)
             for _ in root.children],
        )
        noise = noise / noise.sum().clamp(min=1e-8)
        frac = self.dirichlet_frac
        for i, child in enumerate(root.children.values()):
            child.prior = (1 - frac) * child.prior + frac * noise[i].item()

        # 3. Run simulations
        for _ in range(self.n_simulations):
            node = root
            scratch = board.copy()
            path = [node]

            # SELECT: descend to unexpanded or terminal leaf
            while node.is_expanded and node.children and not node.is_terminal:
                node = self._select_child(node)
                path.append(node)
                move = _idx_to_move(node.move_idx, scratch)
                if move not in scratch.legal_moves:
                    # Illegal (shouldn't happen), treat as terminal draw
                    node.is_terminal = True
                    node.terminal_value = 0.0
                    break
                scratch.push(move)

            # EVALUATE
            if node.is_terminal:
                leaf_value = node.terminal_value
            elif scratch.is_game_over():
                # Terminal position — use real outcome
                node.is_terminal = True
                outcome = scratch.outcome()
                if outcome is None or outcome.winner is None:
                    leaf_value = 0.0
                elif outcome.winner == chess.WHITE:
                    leaf_value = 1.0
                else:
                    leaf_value = -1.0
                # Convert to side-to-move perspective at this node
                # scratch.turn is whose turn it WOULD be (but game ended)
                # The value is from White's perspective, flip if Black's turn
                if not scratch.turn:
                    leaf_value = -leaf_value
                node.terminal_value = leaf_value
            else:
                # EXPAND new leaf
                leaf_value = self._expand(node, scratch, device)

            # BACKUP (leaf_value is from side-to-move at the leaf)
            self._backup(path, leaf_value)

        # 4. Build visit-count policy
        policy = torch.zeros(4096)
        total_visits = sum(c.visit_count for c in root.children.values())
        if total_visits > 0:
            for move_idx, child in root.children.items():
                policy[move_idx] = child.visit_count / total_visits

        q_root = torch.tensor([root.q_value])
        return policy.cpu(), q_root.cpu()


# ---------------------------------------------------------------------------
#  Self-Play Game Generator
# ---------------------------------------------------------------------------

class SelfPlayGameGenerator:
    """
    Plays one complete chess game using incremental encoding + optional search.
    """

    def __init__(
        self,
        model: "ChessGNNModel",  # noqa: F821
        search: Optional[object] = None,  # LatentSearch, LatentMCTS, or None
        max_moves: int = 200,
        temperature: float = 1.0,
        temp_decay_move: int = 30,
        temp_final: float = 0.3,
        resign_threshold: float = -0.9,
        resign_check_moves: int = 5,
        outcome_gamma: float = 0.997,
    ):
        self.model = model
        self.search = search
        self.max_moves = max_moves
        self.temperature = temperature
        self.temp_decay_move = temp_decay_move
        self.temp_final = temp_final
        self.resign_threshold = resign_threshold
        self.resign_check_moves = resign_check_moves
        self.outcome_gamma = outcome_gamma

    @torch.no_grad()
    def play_game(self, device: torch.device) -> GameTrajectory:
        """Play a complete self-play game, return trajectory."""
        self.model.eval()
        board = chess.Board()
        kv_caches = None
        positions: List[PositionRecord] = []
        recent_values: Dict[chess.Color, List[float]] = {
            chess.WHITE: [],
            chess.BLACK: [],
        }
        resigned = False
        resigned_color: Optional[chess.Color] = None

        for move_num in range(self.max_moves):
            if board.is_game_over():
                break

            # 1. Encode current position incrementally
            game_emb, h_node, kv_caches = self.model.encode_incremental(
                board_to_graph(board).to(device),
                kv_caches=kv_caches,
                rope_offset=move_num,
            )
            # game_emb: [1, d_z], h_node: [1, 64, d_node]

            l_mask = legal_moves_mask(board).unsqueeze(0).to(device)  # [1, 64, 64]
            value_bootstrap = float(self.model.value_head(game_emb).item())

            # Resign only after the same side has seen a bad value repeatedly.
            stm_history = recent_values[board.turn]
            stm_history.append(value_bootstrap)
            if len(stm_history) > self.resign_check_moves:
                stm_history.pop(0)
            if (
                len(stm_history) >= self.resign_check_moves
                and all(v < self.resign_threshold for v in stm_history)
            ):
                resigned = True
                resigned_color = board.turn
                break

            # 2. Get search policy or raw policy
            if self.search is not None:
                search_policy, _ = self.search.search(
                    board, game_emb, h_node, l_mask, device,
                )
            else:
                logits = self.model.policy_head(game_emb, h_node, l_mask)
                search_policy = F.softmax(logits.view(-1), dim=0).cpu()

            # 3. Temperature-scaled sampling
            temp = self.temperature if move_num < self.temp_decay_move else self.temp_final
            probs = search_policy.float()
            if temp != 1.0:
                # Re-apply temperature to policy
                log_probs = torch.log(probs.clamp(min=1e-10))
                probs = F.softmax(log_probs / max(temp, 0.01), dim=0)

            # Ensure valid distribution
            if probs.sum() < 1e-8 or not torch.isfinite(probs).all():
                # Fallback to uniform over legal moves
                probs = l_mask.view(-1).float().cpu()
                probs = probs / probs.sum().clamp(min=1e-8)

            move_idx = torch.multinomial(probs, 1).item()

            # 4. Convert to chess.Move with promotion handling
            move = _idx_to_move(move_idx, board)

            # 5. Legality fallback
            if move not in board.legal_moves:
                legal = list(board.legal_moves)
                move = random.choice(legal)
                move_idx = move_to_index(move, board.turn)

            # 6. Store position (sparse policy)
            nonzero_mask = search_policy > 1e-8
            sp_indices = nonzero_mask.nonzero(as_tuple=True)[0].to(torch.int16)
            sp_values = search_policy[nonzero_mask].to(torch.float16)

            positions.append(PositionRecord(
                fen=board.fen(),
                policy_indices=sp_indices,
                policy_values=sp_values,
                move_played=move_idx,
                game_outcome=0.0,  # filled after game ends
                move_number=move_num,
                value_bootstrap=value_bootstrap,
            ))

            # 7. Play move
            board.push(move)

        # Determine game result
        if board.is_game_over():
            outcome = board.outcome()
            if outcome is None or outcome.winner is None:
                result = "1/2-1/2"
                termination = "draw"
            elif outcome.winner == chess.WHITE:
                result = "1-0"
                termination = "checkmate"
            else:
                result = "0-1"
                termination = "checkmate"
        elif resigned:
            result = "0-1" if resigned_color == chess.WHITE else "1-0"
            termination = "resignation"
        else:
            result = "1/2-1/2"  # max moves reached
            termination = "cutoff"

        # Fill game outcomes from side-to-move perspective
        total_positions = len(positions)
        for pos in positions:
            pos_board = chess.Board(pos.fen)
            if result == "1-0":
                pos.game_outcome = 1.0 if pos_board.turn == chess.WHITE else -1.0
            elif result == "0-1":
                pos.game_outcome = -1.0 if pos_board.turn == chess.WHITE else 1.0
            else:
                pos.game_outcome = 0.0
            plies_to_end = max(0, total_positions - 1 - pos.move_number)
            pos.outcome_discount = float(self.outcome_gamma ** plies_to_end)

        return GameTrajectory(
            positions=positions,
            result=result,
            total_moves=len(positions),
            termination=termination,
        )
