"""
Module: Parallel Self-Play with Batched GPU Inference

Architecture:
    Main Process
      |-- BatchedInferenceServer (threading.Thread)
      |     Holds GPU model. Reads from request_queue (shared by all workers).
      |     Batches up to batch_size requests, runs one GPU forward pass,
      |     dispatches EvalResponse to each worker's response_queue.
      |
      |-- Worker Process 0..N  (CPU only, no GPU model)
      |     RemoteMCTS / RemoteLatentSearch
      |     board_to_graph + legal_moves_mask (CPU numpy)
      |     Sends EvalRequest (numpy arrays) -> request_queue
      |     Blocks on its own response_queue -> receives (value, policy)
      |
      |-- Main Thread
            Collects GameTrajectory from result_queue
            Adds to ReplayBuffer

Windows note: mp.start_method='spawn' -- all worker functions must be
top-level (picklable). Linux/Vast uses fork explicitly so worker processes do
not import and re-run top-level launcher scripts.
"""

from __future__ import annotations

import math
import os
import queue
import random
import threading
import time
import traceback
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F


DEFAULT_RESPONSE_TIMEOUT_S = 60.0


# ---------------------------------------------------------------------------
#  IPC data structures (numpy only, picklable across processes)
# ---------------------------------------------------------------------------

@dataclass
class EvalRequest:
    """Sent from worker process to GPU inference server."""
    worker_id: int
    request_id: int
    node_features: np.ndarray   # [64, D_RAW_NODE]
    edge_index: np.ndarray      # [2, E]
    edge_features: np.ndarray   # [E, D_RAW_EDGE]
    edge_types: np.ndarray      # [E] int64
    legal_mask: np.ndarray      # [4096] float32


@dataclass
class EvalResponse:
    """Sent from GPU inference server to worker process."""
    request_id: int
    value: float                # scalar in [-1, 1]
    policy: np.ndarray          # [4096] float32, Phase 1 policy_head(game_emb) — root nodes
    policy_z: np.ndarray        # [4096] float32, Phase 2 policy_head_z(mu) — child nodes


# ---------------------------------------------------------------------------
#  GPU Inference Server (runs as threading.Thread in the main process)
# ---------------------------------------------------------------------------

class BatchedInferenceServer(threading.Thread):
    """
    Collects EvalRequests from multiple worker processes, batches them,
    runs a single GPU forward pass, and dispatches EvalResponse.

    Thread lifecycle:
        server = BatchedInferenceServer(model, device, request_queue, ...)
        for wid, rq in response_queues.items():
            server.register_worker(wid, rq)
        server.start()
        ...
        server.stop()
        server.join(timeout=5)
    """

    def __init__(
        self,
        model,
        device: torch.device,
        request_queue,
        batch_size: int = 64,
        timeout_ms: float = 5.0,
        use_amp: bool = False,
        dream_steps: int = 0,
    ):
        super().__init__(daemon=True, name="InferenceServer")
        self.model = model
        self.device = device
        self.request_queue = request_queue
        self.batch_size = batch_size
        self.timeout_s = timeout_ms / 1000.0
        self.use_amp = use_amp
        self.dream_steps = dream_steps

        # Per-worker response queues (registered before start())
        self._response_queues: Dict[int, object] = {}
        self._lock = threading.Lock()
        self._stop_event = threading.Event()

        # Diagnostics
        self.total_batches = 0
        self.total_requests = 0

    def register_worker(self, worker_id: int, response_queue) -> None:
        with self._lock:
            self._response_queues[worker_id] = response_queue

    def stop(self) -> None:
        self._stop_event.set()

    # ------------------------------------------------------------------
    def run(self) -> None:
        self.model.eval()
        while not self._stop_event.is_set():
            batch = self._collect_batch()
            if not batch:
                continue
            try:
                values, policies, policies_z = self._infer_batch(batch)
            except Exception as exc:
                # On error send uniform policy to unblock workers
                B = len(batch)
                values = np.zeros(B, dtype=np.float32)
                policies = np.full((B, 4096), 1.0 / 4096, dtype=np.float32)
                policies_z = policies
            try:
                self._dispatch(batch, values, policies, policies_z)
            except Exception:
                # Keep the server alive; workers have response timeouts and
                # will terminate cleanly if their queue cannot be served.
                traceback.print_exc()

    # ------------------------------------------------------------------
    def _collect_batch(self) -> List[EvalRequest]:
        """Collect up to batch_size requests within timeout_s."""
        batch = []
        deadline = time.monotonic() + self.timeout_s
        while len(batch) < self.batch_size:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                req = self.request_queue.get(timeout=min(remaining, 0.002))
                if req is None:
                    # poison pill from a worker that finished
                    continue
                batch.append(req)
            except Exception:
                break
        return batch

    # ------------------------------------------------------------------
    def _infer_batch(self, batch: List[EvalRequest]):
        """Batched GNN + value + policy inference. Returns (values[B], policies[B,4096])."""
        from .graph_representation import ChessGraph
        from .data_pipeline import _batch_graphs

        B = len(batch)

        # Reconstruct ChessGraph objects from numpy arrays
        graphs = []
        for req in batch:
            graphs.append(ChessGraph(
                node_features=torch.from_numpy(req.node_features.astype(np.float32)),
                edge_index=torch.from_numpy(req.edge_index.astype(np.int64)),
                edge_features=torch.from_numpy(req.edge_features.astype(np.float32)),
                edge_types=torch.from_numpy(req.edge_types.astype(np.int64)),
            ))

        # PyG-style batch and move to GPU
        batched = _batch_graphs(graphs).to(self.device, non_blocking=True)

        # Reconstruct legal mask [B, 64, 64]
        legal_np = np.stack([req.legal_mask.reshape(64, 64) for req in batch], axis=0)
        l_mask = torch.from_numpy(legal_np.astype(np.float32)).to(
            self.device, non_blocking=True
        )

        amp_ctx = torch.autocast(
            "cuda",
            enabled=self.use_amp and self.device.type == "cuda",
        )
        with torch.no_grad(), amp_ctx:
            # GNN encode -- batched.node_features is [B*64, D_RAW_NODE]
            h_node_flat, _ = self.model.gnn_encoder.encode(
                batched.node_features,
                batched.edge_features,
                batched.edge_index,
                batched.edge_types,
            )
            d_node = self.model.d_node
            h_node = h_node_flat.view(B, 64, d_node)  # [B, 64, d_node]

            # Attentive readout (same as GameLevelEncoder.readout_attn)
            h_4d = h_node.unsqueeze(1)                             # [B, 1, 64, d_node]
            attn_w = torch.sigmoid(
                self.model.game_encoder.readout_attn(h_4d)
            )                                                       # [B, 1, 64, 1]
            graph_emb = (attn_w * h_4d).sum(dim=2).squeeze(1)     # [B, d_node]

            z_pre = self.model.pos_to_z(graph_emb)                    # [B, d_z]

            # Run GameTransformer + SquareCrossAttention to get game_emb
            # (matches encode_incremental / encode_game training path).
            h_4d = h_node.unsqueeze(1)                             # [B, 1, 64, d_node]
            z_seq_in = z_pre.unsqueeze(1)                          # [B, 1, d_z]
            game_emb_seq = self.model.game_transformer(
                z_seq_in, attention_mask=None, is_causal=True,
            )                                                       # [B, 1, d_z]
            game_emb_seq = self.model.square_cross_attn(game_emb_seq, h_4d)
            game_emb = game_emb_seq.squeeze(1)                     # [B, d_z]

            # VAE posterior on game_emb (matches Phase 2 training where posterior
            # receives GameTransformer + SquareCrossAttention output, not raw pos_to_z).
            # Use deterministic mu for stable inference (no sampling noise).
            mu, _ = self.model.vae_posterior(game_emb)             # [B, d_z]

            # Value estimate (optional dream rollout from VAE mu)
            if self.dream_steps > 0:
                traj = self.model.transition.dream(
                    mu, n_steps=self.dream_steps
                )  # [D+1, B, d_z]
                n_t = traj.shape[0]
                all_z = traj.view(n_t * B, self.model.d_z)
                all_v = self.model.value_head_z(all_z).view(n_t, B)
                gammas = torch.tensor(
                    [0.95 ** t for t in range(n_t)],
                    device=self.device,
                )
                values_t = (all_v * gammas.unsqueeze(1)).sum(0) / gammas.sum()
            else:
                # Use value_head_z on VAE mu (matches Phase 2 training distribution)
                values_t = self.model.value_head_z(mu).view(B)  # [B]

            # Policy from policy_head (Phase 1 head, trained on game_emb — root nodes)
            logits = self.model.policy_head(game_emb, h_node, l_mask)    # [B, 64, 64]
            priors = F.softmax(logits.view(B, 4096), dim=1)               # [B, 4096]

            # Policy from policy_head_z (Phase 2 head, trained on VAE mu — child nodes)
            logits_z = self.model.policy_head_z(mu, h_node, l_mask)      # [B, 64, 64]
            priors_z = F.softmax(logits_z.view(B, 4096), dim=1)           # [B, 4096]

        self.total_batches += 1
        self.total_requests += B

        return (
            values_t.float().cpu().numpy(),
            priors.float().cpu().numpy(),
            priors_z.float().cpu().numpy(),
        )

    # ------------------------------------------------------------------
    def _dispatch(
        self,
        batch: List[EvalRequest],
        values: np.ndarray,
        policies: np.ndarray,
        policies_z: np.ndarray,
    ) -> None:
        with self._lock:
            queues = dict(self._response_queues)
        for i, req in enumerate(batch):
            rq = queues.get(req.worker_id)
            if rq is not None:
                try:
                    rq.put(EvalResponse(
                        request_id=req.request_id,
                        value=float(values[i]),
                        policy=policies[i].copy(),
                        policy_z=policies_z[i].copy(),
                    ), timeout=DEFAULT_RESPONSE_TIMEOUT_S)
                except Exception:
                    traceback.print_exc()


# ---------------------------------------------------------------------------
#  Helper: encode board and send IPC request (used by both Remote classes)
# ---------------------------------------------------------------------------

def _build_and_send(
    board,
    worker_id: int,
    req_id: int,
    request_queue,
    timeout_s: float = DEFAULT_RESPONSE_TIMEOUT_S,
):
    """Build EvalRequest from board (CPU), put on request_queue."""
    from chessgnn.graph_representation import board_to_graph
    from chessgnn.data_pipeline import legal_moves_mask

    graph = board_to_graph(board)
    legal = legal_moves_mask(board)  # [64, 64]
    req = EvalRequest(
        worker_id=worker_id,
        request_id=req_id,
        node_features=graph.node_features.numpy().astype(np.float32),
        edge_index=graph.edge_index.numpy().astype(np.int64),
        edge_features=graph.edge_features.numpy().astype(np.float32),
        edge_types=graph.edge_types.numpy().astype(np.int64),
        legal_mask=legal.numpy().reshape(4096).astype(np.float32),
    )
    request_queue.put(req, timeout=timeout_s)
    return req_id


def _recv_response(response_queue, req_id: int, timeout_s: float = DEFAULT_RESPONSE_TIMEOUT_S) -> EvalResponse:
    """Receive exactly the response for req_id, or fail fast."""
    try:
        resp = response_queue.get(timeout=timeout_s)
    except queue.Empty as exc:
        raise TimeoutError(
            f"Timed out waiting {timeout_s:.0f}s for inference response req_id={req_id}"
        ) from exc

    if not isinstance(resp, EvalResponse):
        raise RuntimeError(f"Unexpected inference response type: {type(resp).__name__}")
    if resp.request_id != req_id:
        raise RuntimeError(
            f"Inference response request_id mismatch: expected={req_id} got={resp.request_id}"
        )
    return resp


# ---------------------------------------------------------------------------
#  RemoteMCTS -- MCTS in worker process, GPU calls via IPC
# ---------------------------------------------------------------------------

class RemoteMCTS:
    """
    AlphaZero MCTS running in a worker process (CPU only).
    GPU evaluations are delegated to BatchedInferenceServer via IPC queues.

    Public API matches LatentMCTS.search() for drop-in use in game generation.
    """

    def __init__(
        self,
        worker_id: int,
        request_queue,
        response_queue,
        n_simulations: int = 200,
        c_puct: float = 2.5,
        dirichlet_alpha: float = 0.3,
        dirichlet_frac: float = 0.25,
    ):
        self.worker_id = worker_id
        self.request_queue = request_queue
        self.response_queue = response_queue
        self.n_simulations = n_simulations
        self.c_puct = c_puct
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_frac = dirichlet_frac
        self._req_counter = 0

    def _next_id(self) -> int:
        self._req_counter += 1
        return self._req_counter

    def _remote_evaluate(self, board):
        """Encode board, send to server, block until response.
        Returns (value, policy_np, policy_z_np).
        """
        req_id = self._next_id()
        _build_and_send(board, self.worker_id, req_id, self.request_queue)
        resp = _recv_response(self.response_queue, req_id)
        return resp.value, resp.policy, resp.policy_z

    # PUCT selection (identical to LatentMCTS._select_child)
    def _select_child(self, node):
        total_n = node.visit_count
        sqrt_total = math.sqrt(total_n) if total_n > 0 else 1.0
        best_score = -float("inf")
        best_child = None
        for child in node.children.values():
            q = -child.q_value
            u = self.c_puct * child.prior * sqrt_total / (1 + child.visit_count)
            score = q + u
            if score > best_score:
                best_score = score
                best_child = child
        return best_child

    # Backup (identical to LatentMCTS._backup)
    @staticmethod
    def _backup(path, value: float) -> None:
        for node in reversed(path):
            node.value_sum += value
            node.visit_count += 1
            value = -value

    def search(self, board):
        """
        Run full MCTS search.
        Returns (visit_policy [4096] np.float32, root_value float).
        """
        from chessgnn.self_play import MCTSNode, _idx_to_move
        from chessgnn.data_pipeline import legal_moves_mask

        # Expand root — use Phase 1 policy_head (game_emb) for root priors
        root_value, root_policy_np, _ = self._remote_evaluate(board)
        root = MCTSNode()
        root.is_expanded = True

        l_flat = legal_moves_mask(board).numpy().reshape(4096)
        legal_indices = np.where(l_flat > 0)[0]
        if len(legal_indices) == 0:
            return np.zeros(4096, dtype=np.float32), root_value

        for idx in legal_indices:
            root.children[int(idx)] = MCTSNode(
                parent=root,
                move_idx=int(idx),
                prior=float(root_policy_np[idx]),
            )

        # Dirichlet noise at root
        noise = np.random.dirichlet([self.dirichlet_alpha] * len(legal_indices))
        frac = self.dirichlet_frac
        for i, child in enumerate(root.children.values()):
            child.prior = (1 - frac) * child.prior + frac * float(noise[i])

        # Simulations
        for _ in range(self.n_simulations):
            node = root
            scratch = board.copy()
            path = [node]

            # SELECT
            while node.is_expanded and node.children and not node.is_terminal:
                node = self._select_child(node)
                path.append(node)
                move = _idx_to_move(node.move_idx, scratch)
                if move is None or move not in scratch.legal_moves:
                    node.is_terminal = True
                    node.terminal_value = 0.0
                    break
                scratch.push(move)

            # TERMINAL check
            if node.is_terminal:
                self._backup(path, node.terminal_value)
                continue

            outcome = scratch.outcome()
            if outcome is not None:
                if outcome.winner is None:
                    val = 0.0
                elif outcome.winner == scratch.turn:
                    val = 1.0
                else:
                    val = -1.0
                node.is_terminal = True
                node.terminal_value = val
                self._backup(path, val)
                continue

            # EXPAND: remote evaluation — use Phase 2 policy_head_z (VAE mu) for children
            value, _, policy_z_np = self._remote_evaluate(scratch)
            node.is_expanded = True
            l_flat2 = legal_moves_mask(scratch).numpy().reshape(4096)
            for idx in np.where(l_flat2 > 0)[0]:
                node.children[int(idx)] = MCTSNode(
                    parent=node,
                    move_idx=int(idx),
                    prior=float(policy_z_np[idx]),
                )
            self._backup(path, value)

        # Build visit-count policy
        visit_policy = np.zeros(4096, dtype=np.float32)
        total_visits = sum(c.visit_count for c in root.children.values())
        if total_visits > 0:
            for move_idx, child in root.children.items():
                visit_policy[move_idx] = child.visit_count / total_visits

        return visit_policy, root_value


# ---------------------------------------------------------------------------
#  RemoteLatentSearch -- simpler/faster alternative without MCTS
# ---------------------------------------------------------------------------

class RemoteLatentSearch:
    """
    Simple top-K look-ahead using remote GPU evaluation.
    Much faster than RemoteMCTS (only K+1 GPU calls vs 200*simulations).
    """

    def __init__(
        self,
        worker_id: int,
        request_queue,
        response_queue,
        top_k: int = 8,
        value_weight: float = 2.0,
    ):
        self.worker_id = worker_id
        self.request_queue = request_queue
        self.response_queue = response_queue
        self.top_k = top_k
        self.value_weight = value_weight
        self._req_counter = 0

    def _next_id(self) -> int:
        self._req_counter += 1
        return self._req_counter

    def _remote_evaluate(self, board):
        req_id = self._next_id()
        _build_and_send(board, self.worker_id, req_id, self.request_queue)
        resp = _recv_response(self.response_queue, req_id)
        return resp.value, resp.policy, resp.policy_z

    def search(self, board):
        """Returns (policy [4096] np.float32, root_value float)."""
        from chessgnn.self_play import _idx_to_move

        root_value, root_policy, _ = self._remote_evaluate(board)

        top_k = min(self.top_k, int((root_policy > 0).sum()))
        if top_k == 0:
            return np.zeros(4096, dtype=np.float32), root_value

        top_indices = np.argsort(root_policy)[-top_k:][::-1]

        logits = np.full(4096, -np.inf, dtype=np.float32)
        for idx in top_indices:
            move = _idx_to_move(int(idx), board)
            if move is None or move not in board.legal_moves:
                continue
            next_board = board.copy()
            next_board.push(move)
            child_val, _, _ = self._remote_evaluate(next_board)
            # child_val is from the opponent side-to-move perspective.
            # Match local LatentSearch: log_prior - value_weight * child_value.
            prior = max(float(root_policy[idx]), 1e-12)
            logits[int(idx)] = math.log(prior) - self.value_weight * float(child_val)

        valid = np.isfinite(logits)
        if valid.any():
            z = logits[valid]
            z = z - z.max()
            scores = np.zeros(4096, dtype=np.float32)
            scores[valid] = np.exp(z).astype(np.float32)
            scores /= max(float(scores.sum()), 1e-8)
        else:
            # Fallback: use root policy directly
            scores = np.zeros(4096, dtype=np.float32)
            for idx in top_indices:
                scores[int(idx)] = float(root_policy[idx])
            if scores.sum() > 0:
                scores /= scores.sum()

        return scores, root_value


class RemotePolicySearch:
    """
    Raw-policy self-play adapter for the parallel worker path.

    It performs one remote root evaluation and returns the model policy without
    top-K lookahead or MCTS. This matches search=None in SelfPlayGameGenerator.
    """

    def __init__(
        self,
        worker_id: int,
        request_queue,
        response_queue,
    ):
        self.worker_id = worker_id
        self.request_queue = request_queue
        self.response_queue = response_queue
        self._req_counter = 0

    def _next_id(self) -> int:
        self._req_counter += 1
        return self._req_counter

    def search(self, board):
        req_id = self._next_id()
        _build_and_send(board, self.worker_id, req_id, self.request_queue)
        resp = _recv_response(self.response_queue, req_id)
        return resp.policy.astype(np.float32), resp.value


# ---------------------------------------------------------------------------
#  Game-playing helpers (top-level for Windows spawn pickling)
# ---------------------------------------------------------------------------

def _play_single_game(
    searcher,
    max_moves: int,
    temperature: float,
    temp_threshold: int,
    temp_final: float,
    outcome_gamma: float = 0.997,
    resign_threshold: float = -0.9,
    resign_check_moves: int = 5,
):
    """
    Play one self-play game using the given searcher (RemoteMCTS or RemoteLatentSearch).
    Returns GameTrajectory.
    """
    import chess
    import torch
    from chessgnn.data_pipeline import move_to_index
    from chessgnn.self_play import _idx_to_move, PositionRecord, GameTrajectory

    board = chess.Board()
    positions = []
    recent_values = {chess.WHITE: [], chess.BLACK: []}
    resigned = False
    resigned_color = None

    for move_num in range(max_moves):
        if board.is_game_over():
            break

        legal_l = list(board.legal_moves)
        if not legal_l:
            break

        # Run searcher
        search_policy, root_value = searcher.search(board)
        value_bootstrap = float(root_value)

        stm_history = recent_values[board.turn]
        stm_history.append(value_bootstrap)
        if len(stm_history) > resign_check_moves:
            stm_history.pop(0)
        if (
            len(stm_history) >= resign_check_moves
            and all(v < resign_threshold for v in stm_history)
        ):
            resigned = True
            resigned_color = board.turn
            break

        # Collect valid (index, probability) pairs for legal moves
        legal_indices = []
        legal_probs = []
        for mv in legal_l:
            idx = move_to_index(mv, board.turn)
            if idx < 4096 and search_policy[idx] > 0:
                legal_indices.append(idx)
                legal_probs.append(float(search_policy[idx]))

        if not legal_indices:
            # Fallback: random legal move
            mv = random.choice(legal_l)
            move_idx = move_to_index(mv, board.turn)
        else:
            # Temperature-scaled sampling
            temp = temperature if move_num < temp_threshold else temp_final
            log_p = np.log(np.array(legal_probs, dtype=np.float64) + 1e-10)
            log_p = log_p / max(temp, 1e-8)
            log_p -= log_p.max()
            probs = np.exp(log_p)
            probs /= probs.sum()
            chosen = int(np.random.choice(len(legal_indices), p=probs))
            move_idx = legal_indices[chosen]

        # Store position (sparse search policy)
        nz = np.where(search_policy > 0)[0]
        pol_ind = nz.astype(np.int16)
        pol_val = search_policy[nz].astype(np.float16)
        positions.append(PositionRecord(
            fen=board.fen(),
            policy_indices=pol_ind,
            policy_values=pol_val,
            move_played=move_idx,
            game_outcome=0.0,  # filled in after game ends
            move_number=move_num,
            value_bootstrap=value_bootstrap,
        ))

        # Execute move
        move = _idx_to_move(move_idx, board)
        if move is None or move not in board.legal_moves:
            board.push(random.choice(list(board.legal_moves)))
        else:
            board.push(move)

    # Determine game outcome
    outcome = board.outcome()
    if outcome is None and resigned:
        result = "0-1" if resigned_color == chess.WHITE else "1-0"
        white_outcome = -1.0 if resigned_color == chess.WHITE else 1.0
        termination = "resignation"
    elif outcome is None:
        result = "1/2-1/2"
        white_outcome = 0.0
        termination = "cutoff"
    elif outcome.winner is None:
        result = "1/2-1/2"
        white_outcome = 0.0
        termination = "draw"
    elif outcome.winner == chess.WHITE:
        result = "1-0"
        white_outcome = 1.0
        termination = "checkmate"
    else:
        result = "0-1"
        white_outcome = -1.0
        termination = "checkmate"

    # Fill in outcomes from each side-to-move perspective
    total_positions = len(positions)
    for pos in positions:
        stm_board = chess.Board(pos.fen)
        if stm_board.turn == chess.WHITE:
            pos.game_outcome = white_outcome
        else:
            pos.game_outcome = -white_outcome
        plies_to_end = max(0, total_positions - 1 - pos.move_number)
        pos.outcome_discount = float(outcome_gamma ** plies_to_end)

    return GameTrajectory(
        positions=positions,
        result=result,
        total_moves=len(positions),
        termination=termination,
    )


def _game_worker(
    worker_id: int,
    config_dict: dict,
    request_queue,
    response_queue,
    result_queue,
    n_games: int,
) -> None:
    """
    Worker process: plays n_games self-play games using remote GPU evaluation.
    Puts each completed GameTrajectory in result_queue.
    Sends a None sentinel when all games are done.

    Must be a top-level function for Windows spawn (pickling).
    """
    seed = (time.time_ns() + os.getpid() * 1000003 + worker_id * 9176) & 0xFFFFFFFF
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    search_enabled = config_dict.get("search_enabled", True)
    use_mcts = config_dict.get("use_mcts", True)

    if not search_enabled:
        searcher = RemotePolicySearch(
            worker_id=worker_id,
            request_queue=request_queue,
            response_queue=response_queue,
        )
    elif use_mcts:
        searcher = RemoteMCTS(
            worker_id=worker_id,
            request_queue=request_queue,
            response_queue=response_queue,
            n_simulations=config_dict.get("mcts_simulations", 200),
            c_puct=config_dict.get("mcts_c_puct", 2.5),
            dirichlet_alpha=config_dict.get("mcts_dirichlet_alpha", 0.3),
            dirichlet_frac=config_dict.get("mcts_dirichlet_frac", 0.25),
        )
    else:
        searcher = RemoteLatentSearch(
            worker_id=worker_id,
            request_queue=request_queue,
            response_queue=response_queue,
            top_k=config_dict.get("search_top_k", 8),
            value_weight=config_dict.get("value_weight", 2.0),
        )

    max_moves = config_dict.get("max_game_length", 200)
    temperature = config_dict.get("temperature", 1.0)
    temp_threshold = config_dict.get("temperature_threshold", 30)
    temp_final = config_dict.get("temperature_final", 0.3)
    outcome_gamma = config_dict.get("outcome_gamma", 0.997)

    try:
        for _ in range(n_games):
            trajectory = _play_single_game(
                searcher,
                max_moves,
                temperature,
                temp_threshold,
                temp_final,
                outcome_gamma=outcome_gamma,
            )
            result_queue.put(trajectory, timeout=DEFAULT_RESPONSE_TIMEOUT_S)
    except Exception:
        traceback.print_exc()
    finally:
        # Sentinel signals this worker is done, even after timeout/mismatch.
        try:
            result_queue.put(None, timeout=DEFAULT_RESPONSE_TIMEOUT_S)
        except Exception:
            traceback.print_exc()


# ---------------------------------------------------------------------------
#  ParallelSelfPlayManager
# ---------------------------------------------------------------------------

class ParallelSelfPlayManager:
    """
    Orchestrates parallel self-play game generation.

    Usage:
        manager = ParallelSelfPlayManager(model, config)
        trajectories = manager.generate_games(50)
        for traj in trajectories:
            replay_buffer.add_game(traj)
    """

    def __init__(self, model, config):
        self.model = model
        self.config = config
        self.device = torch.device(config.device)

    def generate_games(
        self,
        n_games: int,
        n_workers: Optional[int] = None,
    ) -> List:
        """
        Generate n_games self-play games in parallel.
        Returns list of GameTrajectory.
        """
        import multiprocessing as mp

        if n_workers is None:
            n_workers = getattr(self.config, "phase3_parallel_workers", 4)
        n_workers = max(1, min(n_workers, n_games))

        if os.name != "nt" and "fork" in mp.get_all_start_methods():
            mp_ctx = mp.get_context("fork")
            start_method = "fork"
        else:
            mp_ctx = mp.get_context()
            start_method = mp_ctx.get_start_method()
        print(
            f"Parallel self-play: start_method={start_method} "
            f"workers={n_workers} games={n_games}",
            flush=True,
        )

        # Distribute games evenly across workers
        games_per_worker = [n_games // n_workers] * n_workers
        for i in range(n_games % n_workers):
            games_per_worker[i] += 1

        # --- IPC queues ---
        # Single shared request queue (all workers -> server)
        request_queue = mp_ctx.Queue(maxsize=n_workers * 8)
        # Per-worker response queues (server -> specific worker)
        response_queues = {i: mp_ctx.Queue() for i in range(n_workers)}
        # Result queue (workers -> main thread)
        result_queue = mp_ctx.Queue()

        # Config dict for workers (JSON-serializable, no tensors/model)
        cfg = self.config
        config_dict = {
            "search_enabled": cfg.phase3_search_enabled,
            "use_mcts": cfg.phase3_use_mcts,
            "max_game_length": cfg.phase3_max_game_length,
            "temperature": getattr(cfg, "phase3_self_play_temperature", 1.0),
            "temperature_threshold": getattr(cfg, "phase3_temperature_decay_move", 60),
            "temperature_final": getattr(cfg, "phase3_temperature_final", 0.3),
            "mcts_simulations": cfg.phase3_mcts_simulations,
            "mcts_c_puct": cfg.phase3_mcts_c_puct,
            "mcts_dirichlet_alpha": cfg.phase3_mcts_dirichlet_alpha,
            "mcts_dirichlet_frac": cfg.phase3_mcts_dirichlet_frac,
            "search_top_k": cfg.phase3_search_top_k,
            "value_weight": cfg.phase3_value_weight,
            "outcome_gamma": cfg.phase3_outcome_gamma,
        }

        # --- Prepare GPU inference server (threading.Thread) ---
        server = BatchedInferenceServer(
            model=self.model,
            device=self.device,
            request_queue=request_queue,
            batch_size=getattr(cfg, "phase3_inference_batch_size", 64),
            timeout_ms=getattr(cfg, "phase3_inference_timeout_ms", 5.0),
            use_amp=cfg.use_amp,
            dream_steps=cfg.phase3_mcts_dream_steps,
        )
        for wid, rq in response_queues.items():
            server.register_worker(wid, rq)

        # --- Start worker processes before starting the server thread.
        # Forking after a live thread exists is fragile; workers will block on
        # their response queue until the server starts immediately below.
        processes = []
        for wid in range(n_workers):
            p = mp_ctx.Process(
                target=_game_worker,
                args=(
                    wid,
                    config_dict,
                    request_queue,
                    response_queues[wid],
                    result_queue,
                    games_per_worker[wid],
                ),
                daemon=True,
            )
            p.start()
            processes.append(p)

        # --- Start GPU inference server after workers are forked ---
        server.start()

        # --- Collect results ---
        trajectories = []
        try:
            sentinels = 0
            while sentinels < n_workers:
                try:
                    item = result_queue.get(timeout=600)
                except Exception:
                    # Timeout: check if workers are still alive
                    alive = sum(1 for p in processes if p.is_alive())
                    if not server.is_alive():
                        raise RuntimeError(
                            f"Parallel inference server stopped while {alive} workers were still alive."
                        )
                    if alive == 0:
                        break
                    continue
                if item is None:
                    sentinels += 1
                else:
                    import numpy as np
                    import torch
                    for pos in item.positions:
                        if isinstance(pos.policy_indices, np.ndarray):
                            pos.policy_indices = torch.from_numpy(pos.policy_indices)
                            pos.policy_values = torch.from_numpy(pos.policy_values)
                    trajectories.append(item)
        finally:
            # Always tear down workers/server on KeyboardInterrupt/SIGTERM so
            # the parent can save an interrupted checkpoint cleanly.
            server.stop()
            server.join(timeout=5)
            for p in processes:
                p.join(timeout=10)
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=5)
                if p.is_alive():
                    try:
                        p.kill()
                    except AttributeError:
                        pass

        return trajectories
