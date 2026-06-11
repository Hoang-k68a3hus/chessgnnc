"""
ChessGNN Web Demo — Interactive UI to test model checkpoint outputs.

Run:
    python web_demo.py [--checkpoint PATH] [--port 8000]

Opens browser at http://localhost:8000
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
from pathlib import Path

import chess
import torch
import torch.nn.functional as F
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

# ── Project imports ──
sys.path.insert(0, str(Path(__file__).parent))
from chessgnn.model import ChessGNNModel
from chessgnn.graph_representation import board_to_graph, ChessGraph
from chessgnn.data_pipeline import legal_moves_mask, move_to_index, _batch_graphs

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("web_demo")

# ═══════════════════════════════════════════════════════════
#  Globals
# ═══════════════════════════════════════════════════════════

app = FastAPI(title="ChessGNN Demo")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

MODEL: ChessGNNModel | None = None
DEVICE = torch.device("cpu")
CHECKPOINT_META: dict = {}


# ═══════════════════════════════════════════════════════════
#  Model loading
# ═══════════════════════════════════════════════════════════

def load_model(checkpoint_path: str) -> ChessGNNModel:
    """Load ChessGNN model from checkpoint, auto-detecting hyperparams."""
    global MODEL, DEVICE, CHECKPOINT_META

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = ckpt["model_state_dict"]

    # Auto-detect model dimensions from checkpoint weights
    d_node = state["pos_to_z.0.weight"].shape[1]     # Linear(d_node -> d_z)
    d_z = state["pos_to_z.0.weight"].shape[0]
    d_edge = state["gnn_encoder.input_proj.edge_proj.0.weight"].shape[0]

    # Count GNN layers
    n_gnn = 0
    while f"gnn_encoder.layers.{n_gnn}.W_Q.weight" in state:
        n_gnn += 1

    if "gnn_encoder.layers.0.attn" in state:
      n_heads = state["gnn_encoder.layers.0.attn"].shape[0]
    else:
      n_heads = 8

    if "hierarchical.downsample_L1.conv.weight" in state:
      d_s = state["hierarchical.downsample_L1.conv.weight"].shape[0]
    else:
      d_s = d_z // 2

    if "hierarchical.downsample_L2.conv.weight" in state:
      d_p = state["hierarchical.downsample_L2.conv.weight"].shape[0]
    else:
      d_p = d_z // 4

    # Count game transformer layers
    n_gt = 0
    while f"game_transformer.layers.{n_gt}.W_qkv.weight" in state:
        n_gt += 1

    # Detect d_hidden_policy from adversarial
    if "adversarial.pi_w.net.0.weight" in state:
        d_hidden = state["adversarial.pi_w.net.0.weight"].shape[0]
    elif "adversarial.white_policy.net.0.weight" in state:
        d_hidden = state["adversarial.white_policy.net.0.weight"].shape[0]
    else:
        d_hidden = 512  # fallback

    log.info(f"Auto-detected: d_node={d_node}, d_edge={d_edge}, d_z={d_z}, "
         f"n_heads={n_heads}, d_s={d_s}, d_p={d_p}, "
         f"n_gnn={n_gnn}, n_gt={n_gt}, d_hidden={d_hidden}")

    model = ChessGNNModel(
        d_node=d_node, d_edge=d_edge, d_z=d_z,
      d_s=d_s, d_p=d_p,
      n_heads=n_heads,
        n_gnn_layers=n_gnn,
        n_game_transformer_layers=n_gt,
        d_hidden_policy=d_hidden,
    )
    missing_keys, unexpected_keys = model.load_state_dict(state, strict=False)
    if missing_keys or unexpected_keys:
      log.warning(
        "Loaded checkpoint with %d missing and %d unexpected keys; continuing with compatible weights.",
        len(missing_keys),
        len(unexpected_keys),
      )
    model.eval()

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(DEVICE)
    MODEL = model

    CHECKPOINT_META = {
        "path": os.path.basename(checkpoint_path),
        "phase": ckpt.get("phase", "?"),
        "epoch": ckpt.get("epoch", "?"),
        "metrics": {k: round(v, 6) if isinstance(v, float) else v
                    for k, v in ckpt.get("metrics", {}).items()},
        "params": sum(p.numel() for p in model.parameters()),
        "d_node": d_node, "d_edge": d_edge, "d_z": d_z,
        "n_gnn_layers": n_gnn,
        "device": str(DEVICE),
    }
    log.info(f"Model loaded: {CHECKPOINT_META['params']:,} params on {DEVICE}")
    return model


# ═══════════════════════════════════════════════════════════
#  Inference helpers
# ═══════════════════════════════════════════════════════════

def build_graph_sequence_and_board(initial_fen: str, move_history: list[str], T: int = 8):
    """
    Replay move_history from initial_fen.
    Returns (graph_seq, current_board) where current_board is the position
    after all moves are applied.
    """
    board = chess.Board(initial_fen)
    graphs = [board_to_graph(board)]

    for uci in move_history:
        try:
            move = chess.Move.from_uci(uci)
            if move in board.legal_moves:
                board.push(move)
                graphs.append(board_to_graph(board))
        except Exception:
            continue  # skip malformed moves

    # Pad/trim to T
    if len(graphs) < T:
        graphs = [graphs[0]] * (T - len(graphs)) + graphs
    else:
        graphs = graphs[-T:]

    return graphs, board  # board is now at the CURRENT (final) position


def run_inference(initial_fen: str, move_history: list[str]):
    """Run model inference. Returns dict with value, policy, top_moves, all_legal_moves."""
    if MODEL is None:
        return {"error": "Model not loaded"}

    T = 8
    graphs, current_board = build_graph_sequence_and_board(initial_fen, move_history, T)

    if current_board.is_game_over():
        return {
            "value": 0.0, "value_pct": 50.0, "top_moves": [],
            "all_legal_moves": {}, "from_heatmap": {}, "to_heatmap": {},
            "inference_ms": 0, "fen": current_board.fen(),
            "turn": "white" if current_board.turn == chess.WHITE else "black",
            "is_check": current_board.is_check(),
            "is_checkmate": current_board.is_checkmate(),
            "is_stalemate": current_board.is_stalemate(),
            "is_game_over": True, "n_legal_moves": 0,
        }

    # Build legal mask from CURRENT board (after replaying all moves)
    legal = legal_moves_mask(current_board).unsqueeze(0).to(DEVICE)  # [1, 64, 64]

    # Move graphs to device
    for g in graphs:
        g.node_features = g.node_features.to(DEVICE)
        g.edge_index = g.edge_index.to(DEVICE)
        g.edge_features = g.edge_features.to(DEVICE)
        g.edge_types = g.edge_types.to(DEVICE)

    t0 = time.time()
    with torch.no_grad():
        out = MODEL.forward_phase1(graphs, legal)
    elapsed_ms = (time.time() - t0) * 1000

    value = out["value"].item()
    policy_logits = out["policy"].view(-1)  # [4096]
    policy_probs = F.softmax(policy_logits, dim=-1)

    # Collect all legal moves with probabilities
    legal_moves_list = list(current_board.legal_moves)
    move_probs = []
    for move in legal_moves_list:
        idx = move.from_square * 64 + move.to_square
        prob = policy_probs[idx].item()
        move_probs.append((move, prob))
    move_probs.sort(key=lambda x: -x[1])

    # Top 10 for the table display
    top_moves = []
    for move, prob in move_probs[:10]:
        top_moves.append({
            "uci": move.uci(),
            "san": current_board.san(move),
            "from": chess.square_name(move.from_square),
            "to": chess.square_name(move.to_square),
            "prob": round(prob * 100, 2),
        })

    # All legal moves grouped by from-square (for interactive highlighting)
    all_legal_moves: dict[str, list[str]] = {}
    for move in legal_moves_list:
        f = chess.square_name(move.from_square)
        t = chess.square_name(move.to_square)
        all_legal_moves.setdefault(f, []).append(t)

    # Heatmaps
    from_heat: dict[str, float] = {}
    to_heat: dict[str, float] = {}
    for move, prob in move_probs:
        f = chess.square_name(move.from_square)
        t = chess.square_name(move.to_square)
        from_heat[f] = from_heat.get(f, 0) + prob
        to_heat[t] = to_heat.get(t, 0) + prob

    return {
        "value": round(value, 4),
        "value_pct": round((value + 1) / 2 * 100, 1),
        "top_moves": top_moves,
        "all_legal_moves": all_legal_moves,
        "from_heatmap": {k: round(v * 100, 1) for k, v in from_heat.items()},
        "to_heatmap": {k: round(v * 100, 1) for k, v in to_heat.items()},
        "inference_ms": round(elapsed_ms, 1),
        "fen": current_board.fen(),
        "turn": "white" if current_board.turn == chess.WHITE else "black",
        "is_check": current_board.is_check(),
        "is_checkmate": current_board.is_checkmate(),
        "is_stalemate": current_board.is_stalemate(),
        "is_game_over": current_board.is_game_over(),
        "n_legal_moves": len(legal_moves_list),
    }


# ═══════════════════════════════════════════════════════════
#  MCTS Search
# ═══════════════════════════════════════════════════════════

class _MCTSNode:
    """Single MCTS tree node. Value convention: white-positive in [-1, 1]."""
    __slots__ = ('board_fen', 'history_fens', 'parent', 'move_uci',
                 'prior', 'visit_count', 'value_sum', 'children',
                 'is_terminal', 'is_expanded')

    def __init__(self, board_fen: str, history_fens: list,
                 parent=None, move_uci=None, prior: float = 0.0):
        self.board_fen = board_fen
        self.history_fens = history_fens  # preceding FENs (up to T-1)
        self.parent = parent
        self.move_uci = move_uci
        self.prior = prior
        self.visit_count = 0
        self.value_sum = 0.0
        self.children: dict = {}
        self.is_terminal = False
        self.is_expanded = False

    def q(self) -> float:
        return self.value_sum / self.visit_count if self.visit_count > 0 else 0.0

    def best_child(self, c_puct: float):
        board = chess.Board(self.board_fen)
        sign = 1.0 if board.turn == chess.WHITE else -1.0
        sqrt_n = math.sqrt(max(self.visit_count, 1))
        def _score(child):
            return sign * child.q() + c_puct * child.prior * sqrt_n / (1 + child.visit_count)
        return max(self.children.values(), key=_score)


def _eval_position(board_fen: str, history_fens: list):
    """
    Run GNN model on a position.
    Returns (move_probs_dict, value_float, is_terminal_bool).
    value is white-positive in [-1, 1].
    """
    board = chess.Board(board_fen)
    if board.is_game_over():
        res = board.result()
        val = 1.0 if res == "1-0" else (-1.0 if res == "0-1" else 0.0)
        return {}, val, True

    T = 8
    all_fens = list(history_fens) + [board_fen]
    graphs = [board_to_graph(chess.Board(f)) for f in all_fens]
    if len(graphs) < T:
        graphs = [graphs[0]] * (T - len(graphs)) + graphs
    else:
        graphs = graphs[-T:]

    for g in graphs:
        g.node_features = g.node_features.to(DEVICE)
        g.edge_index = g.edge_index.to(DEVICE)
        g.edge_features = g.edge_features.to(DEVICE)
        g.edge_types = g.edge_types.to(DEVICE)

    legal = legal_moves_mask(board).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        out = MODEL.forward_phase1(graphs, legal)

    value = out["value"].item()
    policy_logits = out["policy"].view(-1)
    masked = policy_logits.clone()
    masked[legal.view(-1) == 0] = float('-inf')
    policy_probs = F.softmax(masked, dim=-1)

    move_probs: dict = {}
    for move in board.legal_moves:
        idx = move.from_square * 64 + move.to_square
        move_probs[move.uci()] = policy_probs[idx].item()

    return move_probs, value, False


def run_mcts(initial_fen: str, move_history: list,
             n_simulations: int = 30, c_puct: float = 1.5) -> dict:
    """
    MCTS using GNN value/policy network.
    Returns dict with best_move, best_san, value, visited_moves, elapsed_ms.
    """
    if MODEL is None:
        return {"error": "Model not loaded"}

    # Reconstruct FEN sequence from initial_fen + move_history
    board = chess.Board(initial_fen)
    fen_seq: list = [board.fen()]
    for uci in move_history:
        try:
            mv = chess.Move.from_uci(uci)
            if mv in board.legal_moves:
                board.push(mv)
                fen_seq.append(board.fen())
        except Exception:
            continue

    if board.is_game_over():
        return {"error": "Game is already over"}

    root = _MCTSNode(fen_seq[-1], fen_seq[:-1])
    t0 = time.time()

    for _ in range(n_simulations):
        node = root

        # Selection
        while node.is_expanded and not node.is_terminal and node.children:
            node = node.best_child(c_puct)

        # Evaluation + Expansion
        if node.is_terminal:
            value = node.q()
        else:
            move_probs, value, is_terminal = _eval_position(node.board_fen, node.history_fens)
            node.is_terminal = is_terminal
            if not is_terminal and move_probs:
                node.is_expanded = True
                parent_board = chess.Board(node.board_fen)
                child_hist = (node.history_fens + [node.board_fen])[-7:]
                for uci, prob in move_probs.items():
                    try:
                        mv = chess.Move.from_uci(uci)
                        parent_board.push(mv)
                        child_fen = parent_board.fen()
                        parent_board.pop()
                        node.children[uci] = _MCTSNode(
                            child_fen, child_hist, parent=node, move_uci=uci, prior=prob
                        )
                    except Exception:
                        continue

        # Backup (white-positive value propagated up)
        n = node
        while n is not None:
            n.visit_count += 1
            n.value_sum += value
            n = n.parent

    elapsed_ms = (time.time() - t0) * 1000
    if not root.children:
        return {"error": "No legal moves found"}

    best_uci = max(root.children, key=lambda u: root.children[u].visit_count)
    cur_board = chess.Board(fen_seq[-1])
    try:
        best_san = cur_board.san(chess.Move.from_uci(best_uci))
    except Exception:
        best_san = best_uci

    total_v = sum(c.visit_count for c in root.children.values())
    visited_moves = []
    for uci, child in sorted(root.children.items(), key=lambda kv: -kv[1].visit_count)[:10]:
        try:
            m_san = cur_board.san(chess.Move.from_uci(uci))
        except Exception:
            m_san = uci
        visited_moves.append({
            "uci": uci, "san": m_san,
            "from": uci[:2], "to": uci[2:4],
            "prob": round(child.visit_count / max(total_v, 1) * 100, 1),
            "visits": child.visit_count, "q": round(child.q(), 4),
        })

    log.info("MCTS: best=%s visits=%d/%d elapsed=%.0fms",
             best_uci, root.children[best_uci].visit_count, n_simulations, elapsed_ms)
    return {
        "best_move": best_uci, "best_san": best_san,
        "value": round(root.q(), 4),
        "visited_moves": visited_moves,
        "elapsed_ms": round(elapsed_ms, 1),
        "n_simulations": n_simulations,
    }


def pick_greedy_move(initial_fen: str, move_history: list) -> dict:
    """Pick the highest policy-probability move (no tree search)."""
    data = run_inference(initial_fen, move_history)
    if "error" in data or not data.get("top_moves"):
        return {"error": data.get("error", "No moves available")}
    best = data["top_moves"][0]
    return {
        "best_move": best["uci"], "best_san": best["san"],
        "value": data["value"],
        "visited_moves": data["top_moves"],
        "elapsed_ms": data["inference_ms"],
        "n_simulations": 0,
    }


# ═══════════════════════════════════════════════════════════
#  API Routes
# ═══════════════════════════════════════════════════════════

class AnalyzeRequest(BaseModel):
    fen: str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    move_history: list[str] = []


@app.get("/", response_class=HTMLResponse)
async def index():
    return FRONTEND_HTML


@app.get("/api/info")
async def info():
    return JSONResponse(CHECKPOINT_META)


@app.post("/api/analyze")
async def analyze(req: AnalyzeRequest):
    try:
        chess.Board(req.fen)  # validate FEN
    except Exception as e:
        return JSONResponse({"error": f"Invalid FEN: {e}"}, status_code=400)

    result = run_inference(req.fen, req.move_history)
    return JSONResponse(result)


@app.get("/api/checkpoints")
async def list_checkpoints():
    ckpt_dir = Path(__file__).parent / "checkpoints"
    files = sorted(ckpt_dir.glob("*.pt"))
    result = []
    for f in files:
        if "annotation" in f.name:
            continue
        size_mb = f.stat().st_size / 1e6
        result.append({"name": f.name, "size_mb": round(size_mb, 1)})
    return JSONResponse(result)


class LoadCheckpointRequest(BaseModel):
    name: str


@app.post("/api/load_checkpoint")
async def load_checkpoint_api(req: LoadCheckpointRequest):
    path = Path(__file__).parent / "checkpoints" / req.name
    if not path.is_file():
        return JSONResponse({"error": f"Not found: {req.name}"}, status_code=404)
    try:
        load_model(str(path))
        return JSONResponse(CHECKPOINT_META)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


class AIMoveRequest(BaseModel):
    fen: str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    move_history: list[str] = []
    n_simulations: int = 30   # 0 = greedy (policy top-1), >0 = MCTS sims


@app.post("/api/ai_move")
async def ai_move_api(req: AIMoveRequest):
    try:
        chess.Board(req.fen)
    except Exception as e:
        return JSONResponse({"error": f"Invalid FEN: {e}"}, status_code=400)
    n_sims = max(0, min(req.n_simulations, 400))
    if n_sims == 0:
        result = pick_greedy_move(req.fen, req.move_history)
    else:
        result = run_mcts(req.fen, req.move_history, n_simulations=n_sims)
    return JSONResponse(result)


# ═══════════════════════════════════════════════════════════
#  Frontend HTML (single-file, no build step)
# ═══════════════════════════════════════════════════════════

FRONTEND_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>ChessGNN Demo</title>
<style>
:root {
  --bg:#0f0f13; --bg2:#1a1a24; --bg3:#252535;
  --fg:#e0e0e8; --fg2:#a0a0b0; --accent:#6c8cff; --accent2:#ff6c8c;
  --green:#4caf88; --gold:#ffb74d;
  --sq-light:#b8c0d0; --sq-dark:#5c6480;
  --sq-size:clamp(36px, 7vw, 56px);
}
*{margin:0;padding:0;box-sizing:border-box;}
body{font-family:'Segoe UI',system-ui,sans-serif;background:var(--bg);color:var(--fg);height:100vh;overflow:hidden;}

.header{background:var(--bg2);border-bottom:1px solid var(--bg3);padding:8px 24px;display:flex;align-items:center;gap:12px;flex-wrap:wrap;}
.header h1{font-size:18px;font-weight:600;white-space:nowrap;}
.header h1 span{color:var(--accent);}
.header .meta{font-size:12px;color:var(--fg2);margin-left:auto;min-width:0;overflow:hidden;text-overflow:ellipsis;}
.main{display:flex;gap:14px;padding:10px 16px;max-width:1400px;margin:0 auto;height:calc(100vh - 44px);overflow:hidden;}

.board-panel{display:flex;flex-direction:column;gap:8px;flex-shrink:0;}
.board{display:grid;grid-template-columns:repeat(8,var(--sq-size));grid-template-rows:repeat(8,var(--sq-size));
       border:2px solid var(--bg3);border-radius:4px;overflow:hidden;user-select:none;}
.sq{width:var(--sq-size);height:var(--sq-size);display:flex;align-items:center;justify-content:center;
    font-size:clamp(26px, 5vw, 40px);cursor:pointer;position:relative;transition:filter .1s;}
.sq.light{background:var(--sq-light);}
.sq.dark{background:var(--sq-dark);}
.sq:hover{filter:brightness(1.12);}
.sq.selected{box-shadow:inset 0 0 0 4px var(--gold)!important;}
.sq.last-from,.sq.last-to{background:rgba(108,140,255,.28)!important;}
.sq.in-check{box-shadow:inset 0 0 0 4px #ff3c3c!important;animation:check-pulse 1s ease-in-out infinite alternate;}
@keyframes check-pulse{from{box-shadow:inset 0 0 0 4px #ff3c3c;}to{box-shadow:inset 0 0 0 4px #ff6c6c,0 0 12px rgba(255,60,60,.4);}}
.sq.legal-dot::after{content:'';position:absolute;width:26%;height:26%;border-radius:50%;
  background:rgba(20,20,20,.35);pointer-events:none;z-index:2;top:50%;left:50%;transform:translate(-50%,-50%);}
.sq.legal-capture::after{content:'';position:absolute;inset:0;border-radius:2px;
  border:4px solid rgba(20,20,20,.35);pointer-events:none;z-index:2;}
.sq .heat{position:absolute;inset:0;pointer-events:none;border-radius:2px;}
.sq .coord{position:absolute;font-size:clamp(7px,1.2vw,9px);color:rgba(0,0,0,.5);font-weight:700;z-index:3;}
.sq .coord.file{bottom:1px;right:2px;}
.sq .coord.rank{top:1px;left:2px;}
.sq.game-over{cursor:default;opacity:.85;}
.piece{position:relative;z-index:1;line-height:1;}
.wpc{color:#fffff0;text-shadow:0 0 3px rgba(0,0,0,.9),0 1px 4px #000,0 0 8px rgba(0,0,0,.5);}
.bpc{color:#18103a;text-shadow:0 0 4px rgba(255,255,255,.95),0 1px 3px rgba(255,255,255,.9),1px 0 3px rgba(255,255,255,.7),-1px 0 3px rgba(255,255,255,.7);}

.board-controls{display:flex;gap:8px;align-items:center;flex-wrap:wrap;}
.board-controls button{background:var(--bg3);border:1px solid #444;color:var(--fg);
  padding:6px 14px;border-radius:6px;cursor:pointer;font-size:13px;transition:all .15s;user-select:none;}
.board-controls button:hover{background:var(--accent);color:#fff;border-color:var(--accent);}
.board-controls button:active{transform:scale(.95);filter:brightness(.9);}
.board-controls button:focus-visible{outline:2px solid var(--accent);outline-offset:2px;}
.fen-input{flex:1;min-width:180px;background:var(--bg2);border:1px solid var(--bg3);
  color:var(--fg);padding:6px 10px;border-radius:6px;font-size:12px;font-family:monospace;transition:border-color .2s;}
.fen-input:focus{border-color:var(--accent);outline:none;}

.info-panel{flex:1;min-width:280px;display:flex;flex-direction:column;gap:10px;overflow-y:auto;padding-right:4px;}
.info-panel::-webkit-scrollbar{width:5px;}
.info-panel::-webkit-scrollbar-track{background:transparent;}
.info-panel::-webkit-scrollbar-thumb{background:var(--bg3);border-radius:3px;}
.card{background:var(--bg2);border:1px solid var(--bg3);border-radius:10px;padding:12px;transition:border-color .2s;}
.card:hover{border-color:#3a3a50;}
.card h3{font-size:11px;color:var(--fg2);text-transform:uppercase;letter-spacing:1px;margin-bottom:8px;}

.value-section{display:flex;align-items:center;gap:14px;}
.value-bar-outer{flex:1;height:28px;background:var(--accent2);border-radius:14px;overflow:hidden;position:relative;}
.value-bar-inner{height:100%;background:var(--green);border-radius:14px;transition:width .4s ease;}
.value-bar-label{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;
  font-size:13px;font-weight:600;color:#fff;text-shadow:0 1px 3px rgba(0,0,0,.5);}
.value-num{font-size:28px;font-weight:700;min-width:75px;text-align:center;}
.value-num.pos{color:var(--green);}
.value-num.neg{color:var(--accent2);}
.value-num.neu{color:var(--fg2);}

.move-table{width:100%;border-collapse:collapse;font-size:13px;}
.move-table th{text-align:left;color:var(--fg2);font-weight:500;padding:4px 8px;border-bottom:1px solid var(--bg3);}
.move-table td{padding:5px 8px;}
.move-table tr.mv{cursor:pointer;transition:background .15s;}
.move-table tr.mv:hover{background:var(--bg3);}
.move-table tr.mv:active{background:var(--accent);color:#fff;}
.prob-bar{height:6px;background:var(--accent);border-radius:3px;opacity:.75;transition:width .3s ease;}
.move-san{font-weight:600;color:var(--accent);}
.badge{display:inline-block;padding:3px 10px;border-radius:12px;font-size:11px;font-weight:600;transition:all .3s;}
.badge.check{background:#ff6c3c30;color:#ff6c3c;}
.badge.mate{background:#ff3c3c30;color:#ff3c3c;animation:badge-pulse 1.2s ease-in-out infinite alternate;}
.badge.draw{background:#ffb74d30;color:#ffb74d;}
.badge.ok{background:#4caf8830;color:#4caf88;}
@keyframes badge-pulse{from{opacity:.8;}to{opacity:1;transform:scale(1.03);}}

.ckpt-select{background:var(--bg3);border:1px solid #444;color:var(--fg);
  padding:6px 10px;border-radius:6px;font-size:12px;cursor:pointer;}
.ckpt-select:focus-visible{outline:2px solid var(--accent);outline-offset:2px;}
.heat-controls{display:flex;gap:6px;flex-wrap:wrap;}
.heat-btn{font-size:11px;padding:4px 10px;border-radius:12px;border:1px solid var(--bg3);
  background:var(--bg);color:var(--fg2);cursor:pointer;transition:all .15s;user-select:none;}
.heat-btn:hover{border-color:var(--fg2);}
.heat-btn:active{transform:scale(.95);}
.heat-btn.active{background:var(--accent);color:#fff;border-color:var(--accent);}
.history{font-size:12px;color:var(--fg2);line-height:1.8;height:120px;overflow-y:auto;scroll-behavior:smooth;}
.history::-webkit-scrollbar{width:6px;}
.history::-webkit-scrollbar-track{background:var(--bg);}
.history::-webkit-scrollbar-thumb{background:var(--bg3);border-radius:3px;}
.history::-webkit-scrollbar-thumb:hover{background:var(--fg2);}
.history span{background:var(--bg3);padding:2px 6px;border-radius:4px;margin:2px;display:inline-block;}
.history .move-num{color:var(--fg2);font-weight:600;font-size:11px;margin-right:1px;}

/* Promotion dialog */
.promo-overlay{position:fixed;inset:0;background:rgba(0,0,0,.6);z-index:100;display:flex;align-items:center;justify-content:center;backdrop-filter:blur(2px);}
.promo-dialog{background:var(--bg2);border:2px solid var(--accent);border-radius:12px;padding:20px;text-align:center;}
.promo-dialog h4{color:var(--fg);margin-bottom:12px;font-size:14px;}
.promo-pieces{display:flex;gap:8px;justify-content:center;}
.promo-piece{width:60px;height:60px;font-size:42px;display:flex;align-items:center;justify-content:center;
  border-radius:8px;cursor:pointer;border:2px solid var(--bg3);background:var(--bg);transition:all .15s;}
.promo-piece:hover{border-color:var(--accent);background:var(--bg3);transform:scale(1.1);}
.promo-piece:active{transform:scale(.95);}

/* Toast notifications */
.toast-container{position:fixed;top:16px;right:16px;z-index:200;display:flex;flex-direction:column;gap:8px;pointer-events:none;}
.toast{background:var(--bg2);border:1px solid var(--bg3);border-radius:8px;padding:10px 16px;font-size:13px;
  color:var(--fg);box-shadow:0 4px 16px rgba(0,0,0,.4);pointer-events:auto;
  animation:toast-in .3s ease;max-width:360px;}
.toast.error{border-color:var(--accent2);color:var(--accent2);}
.toast.success{border-color:var(--green);color:var(--green);}
.toast-exit{animation:toast-out .3s ease forwards;}
@keyframes toast-in{from{opacity:0;transform:translateX(40px);}to{opacity:1;transform:translateX(0);}}
@keyframes toast-out{from{opacity:1;transform:translateX(0);}to{opacity:0;transform:translateX(40px);}}

/* Game-over overlay */
.game-over-banner{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;
  background:rgba(15,15,19,.7);z-index:10;border-radius:4px;backdrop-filter:blur(1px);}
.game-over-banner span{background:var(--bg2);border:2px solid var(--gold);border-radius:12px;
  padding:12px 24px;font-size:18px;font-weight:700;color:var(--gold);text-align:center;}

.spinner{display:inline-block;width:14px;height:14px;border:2px solid var(--fg2);
  border-top-color:var(--accent);border-radius:50%;animation:spin .6s linear infinite;vertical-align:middle;}
@keyframes spin{to{transform:rotate(360deg);}}
.timing{font-size:11px;color:var(--fg2);}

@media(max-width:700px){
  :root{--sq-size:calc((100vw - 32px)/8);}
  .header{padding:6px 10px;gap:6px;}
  .header h1{font-size:15px;}
  .header .meta{font-size:10px;}
  .main{flex-direction:column;padding:8px;gap:8px;height:auto;overflow-y:auto;}
  .info-panel{min-width:0;width:100%;overflow-y:visible;}
  .board-controls button{padding:4px 8px;font-size:11px;}
  .fen-input{min-width:100px;font-size:11px;}
  .card{padding:10px;}
  .value-num{font-size:20px;min-width:55px;}
  body{height:auto;overflow:auto;}
}
</style>
</head>
<body>

<div class="header">
  <h1><span>&#9823;</span> ChessGNN <span>Demo</span></h1>
  <select id="ckpt-sel" class="ckpt-select" onchange="switchCheckpoint(this.value)"></select>
  <div class="meta" id="model-info">Loading...</div>
</div>

<div class="main">
  <div class="board-panel">
    <div id="board-wrapper" style="position:relative">
    <div id="board" class="board"></div>
    <div id="game-over-banner" class="game-over-banner" style="display:none"><span id="game-over-text"></span></div>
    </div>
    <div class="board-controls">
      <button onclick="resetBoard()">&#8635; New Game</button>
      <button onclick="undoMove()">&#8617; Undo</button>
      <button onclick="flipBoard()">&#8597; Flip</button>
      <input class="fen-input" id="fen-input"
             placeholder="Paste FEN then press Enter..."
             onkeydown="if(event.key==='Enter')loadFEN(this.value.trim())">
      <button onclick="loadFEN(document.getElementById('fen-input').value.trim())">Load FEN</button>
    </div>
    <div class="heat-controls">
      <button class="heat-btn" id="hb-none" onclick="setHeat('none')">No Heatmap</button>
      <button class="heat-btn active" id="hb-from" onclick="setHeat('from')">From-square</button>
      <button class="heat-btn" id="hb-to" onclick="setHeat('to')">To-square</button>
    </div>
  </div>

  <div class="info-panel">
    <div class="card" id="ai-card">
      <h3>AI Opponent &nbsp;<span id="ai-mode-badge" style="font-size:10px;padding:2px 8px;border-radius:10px;background:#4caf8830;color:#4caf88;display:none">ACTIVE</span></h3>
      <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-bottom:4px">
        <button class="heat-btn" id="ai-toggle-btn" onclick="toggleVsAI()">Enable AI</button>
        <span style="font-size:11px;color:var(--fg2)" id="ai-status"></span>
      </div>
      <div id="ai-options" style="display:none;flex-direction:column;gap:8px;margin-top:6px">
        <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap">
          <span style="font-size:12px;color:var(--fg2)">I play:</span>
          <button class="heat-btn active" id="cbtn-white" onclick="setPlayerColor('white')">White</button>
          <button class="heat-btn" id="cbtn-black" onclick="setPlayerColor('black')">Black</button>
        </div>
        <div style="display:flex;gap:6px;align-items:center">
          <span style="font-size:12px;color:var(--fg2);white-space:nowrap">Search:</span>
          <input id="sims-range" type="range" min="0" max="200" value="30" style="flex:1;cursor:pointer;accent-color:var(--accent)"
                 oninput="document.getElementById('sims-val').textContent=(+this.value===0?'Greedy':this.value+' sims')">
          <span id="sims-val" style="font-size:12px;min-width:55px;color:var(--fg)">30 sims</span>
        </div>
      </div>
    </div>
    <div class="card">
      <h3>Move History</h3>
      <div class="history" id="history"><span style="opacity:.5">No moves yet</span></div>
    </div>
    <div class="card">
      <h3>Evaluation <span class="timing" id="timing"></span></h3>
      <div class="value-section">
        <div class="value-num neu" id="value-num">&#8212;</div>
        <div style="flex:1">
          <div class="value-bar-outer">
            <div class="value-bar-inner" id="value-bar" style="width:50%"></div>
            <div class="value-bar-label" id="value-label">50%</div>
          </div>
          <div style="display:flex;justify-content:space-between;font-size:10px;color:var(--fg2);margin-top:2px">
            <span>Black wins &#8592;</span><span>&#8594; White wins</span>
          </div>
        </div>
      </div>
      <div style="margin-top:10px"><span class="badge ok" id="status-badge">&#8212;</span></div>
    </div>

    <div class="card">
      <h3>Top Moves (Policy Output)</h3>
      <table class="move-table">
        <thead><tr><th>#</th><th>Move</th><th>Prob%</th><th style="width:40%">Bar</th></tr></thead>
        <tbody id="moves-body"><tr><td colspan="4" style="color:var(--fg2);text-align:center;padding:16px">Analyzing...</td></tr></tbody>
      </table>
    </div>

    <div class="card">
      <h3>Model Info</h3>
      <div id="model-detail" style="font-size:12px;color:var(--fg2);line-height:1.9"></div>
    </div>
  </div>
</div>

<!-- Promotion dialog -->
<div id="promo-overlay" class="promo-overlay" style="display:none">
  <div class="promo-dialog">
    <h4>Promote pawn to:</h4>
    <div class="promo-pieces" id="promo-pieces"></div>
  </div>
</div>

<!-- Toast container -->
<div id="toast-container" class="toast-container"></div>

<script>
// =====================================================
//  Constants
// =====================================================
var WP = {P:'\u2659',N:'\u2658',B:'\u2657',R:'\u2656',Q:'\u2655',K:'\u2654'};
var BP = {p:'\u265F',n:'\u265E',b:'\u265D',r:'\u265C',q:'\u265B',k:'\u265A'};
var PIECES = Object.assign({}, WP, BP);
var START_FEN = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';

// =====================================================
//  State (single source of truth per concept)
// =====================================================
var initialFen   = START_FEN; // base position; changes only on Reset/LoadFEN
var moveHistory  = [];        // UCI moves from initialFen
var sanHistory   = [];        // SAN display history
var currentFen   = START_FEN; // latest FEN from server
var selectedSq   = null;      // from-square selected by user
var legalTargets = [];        // valid to-squares for selectedSq
var flipped      = false;
var heatMode     = 'from';
var lastAnalysis = null;
var lastFrom     = null;
var lastTo       = null;
var analysing    = false;
var pendingPromo  = null;  // {from, to} when awaiting promotion choice

// =====================================================
//  AI Opponent State
// =====================================================
var vsAI         = false;
var playerColor  = 'white';
var aiThinking   = false;

// =====================================================
//  Toast notifications (replaces alert())
// =====================================================
function showToast(msg, type, duration) {
  type = type || 'error';
  duration = duration || 4000;
  var container = document.getElementById('toast-container');
  var toast = document.createElement('div');
  toast.className = 'toast ' + type;
  toast.textContent = msg;
  container.appendChild(toast);
  setTimeout(function() {
    toast.classList.add('toast-exit');
    setTimeout(function() { toast.remove(); }, 300);
  }, duration);
}

// =====================================================
//  Promotion dialog
// =====================================================
function showPromotionDialog(fromSq, toSq, isWhite) {
  pendingPromo = {from: fromSq, to: toSq};
  var overlay = document.getElementById('promo-overlay');
  var container = document.getElementById('promo-pieces');
  var pieces = isWhite
    ? [{c:'q',s:'\u2655'},{c:'r',s:'\u2656'},{c:'b',s:'\u2657'},{c:'n',s:'\u2658'}]
    : [{c:'q',s:'\u265B'},{c:'r',s:'\u265C'},{c:'b',s:'\u265D'},{c:'n',s:'\u265E'}];
  container.innerHTML = '';
  pieces.forEach(function(p) {
    var btn = document.createElement('div');
    btn.className = 'promo-piece ' + (isWhite ? 'wpc' : 'bpc');
    btn.textContent = p.s;
    btn.onclick = function() { completePromotion(p.c); };
    container.appendChild(btn);
  });
  overlay.style.display = 'flex';
}

function completePromotion(pieceCode) {
  document.getElementById('promo-overlay').style.display = 'none';
  if (!pendingPromo) return;
  var uci = pendingPromo.from + pendingPromo.to + pieceCode;
  pendingPromo = null;
  var san = uci;
  if (lastAnalysis && lastAnalysis.top_moves) {
    for (var k = 0; k < lastAnalysis.top_moves.length; k++) {
      if (lastAnalysis.top_moves[k].uci === uci) {
        san = lastAnalysis.top_moves[k].san; break;
      }
    }
  }
  makeMove(uci, san);
}

// =====================================================
//  FEN parsing
// =====================================================
function parseFEN(fen) {
  var rows = fen.split(' ')[0].split('/');
  return rows.map(function(row) {
    var cells = [];
    for (var i = 0; i < row.length; i++) {
      var ch = row[i];
      if (ch >= '1' && ch <= '8') {
        for (var j = 0; j < parseInt(ch); j++) cells.push(null);
      } else {
        cells.push(ch);
      }
    }
    return cells;
  });
}

function sqName(rank8, file0) {
  return String.fromCharCode(97 + file0) + (8 - rank8);
}

function sqCoords(name) {
  return { file0: name.charCodeAt(0) - 97, rank8: 8 - parseInt(name[1]) };
}

function getTurnFromFen(fen) {
  return fen.split(' ')[1] === 'w' ? 'white' : 'black';
}

// =====================================================
//  Board rendering
// =====================================================
function renderBoard() {
  var parsed = parseFEN(currentFen);
  var el = document.getElementById('board');
  el.innerHTML = '';

  for (var ri = 0; ri < 8; ri++) {
    for (var ci = 0; ci < 8; ci++) {
      var rank8 = flipped ? 7 - ri : ri;
      var file0 = flipped ? 7 - ci : ci;
      var name  = sqName(rank8, file0);
      var piece = parsed[rank8][file0];

      var sq = document.createElement('div');
      var isLight = (rank8 + file0) % 2 === 0;
      sq.className = 'sq ' + (isLight ? 'light' : 'dark');
      sq.dataset.sq = name;
      if (lastAnalysis && lastAnalysis.is_game_over) sq.classList.add('game-over');

      if (name === lastFrom || name === lastTo) {
        sq.classList.add(name === lastFrom ? 'last-from' : 'last-to');
      }
      if (name === selectedSq) sq.classList.add('selected');

      if (legalTargets.indexOf(name) >= 0) {
        sq.classList.add(piece ? 'legal-capture' : 'legal-dot');
      }

      // King in check highlight
      if (lastAnalysis && lastAnalysis.is_check && piece) {
        var turn = lastAnalysis.turn;
        if ((turn === 'white' && piece === 'K') || (turn === 'black' && piece === 'k')) {
          sq.classList.add('in-check');
        }
      }

      // Heatmap overlay
      if (lastAnalysis && heatMode !== 'none') {
        var hm = heatMode === 'from' ? lastAnalysis.from_heatmap : lastAnalysis.to_heatmap;
        var val = hm[name] || 0;
        if (val > 0.5) {
          var heat = document.createElement('div');
          heat.className = 'heat';
          var alpha = Math.min(val / 55, 0.75).toFixed(2);
          heat.style.background = heatMode === 'from'
            ? 'rgba(108,140,255,' + alpha + ')'
            : 'rgba(76,175,136,' + alpha + ')';
          sq.appendChild(heat);
        }
      }

      // Piece
      if (piece) {
        var span = document.createElement('span');
        var isWp = (piece === piece.toUpperCase());
        span.className = 'piece ' + (isWp ? 'wpc' : 'bpc');
        span.textContent = PIECES[piece] || piece;
        sq.appendChild(span);
      }

      // Coords
      if (ci === 0) {
        var rc = document.createElement('span');
        rc.className = 'coord rank';
        rc.textContent = 8 - rank8;
        sq.appendChild(rc);
      }
      if (ri === 7) {
        var fc = document.createElement('span');
        fc.className = 'coord file';
        fc.textContent = String.fromCharCode(97 + file0);
        sq.appendChild(fc);
      }

      (function(n, p) {
        sq.addEventListener('click', function() { onSquareClick(n, p); });
      })(name, piece);

      el.appendChild(sq);
    }
  }
}

// =====================================================
//  Render analysis results
// =====================================================
function renderMoves() {
  var body = document.getElementById('moves-body');
  if (!lastAnalysis || !lastAnalysis.top_moves || !lastAnalysis.top_moves.length) {
    body.innerHTML = '<tr><td colspan="4" style="color:var(--fg2);text-align:center;padding:16px">No moves</td></tr>';
    return;
  }
  var maxP = lastAnalysis.top_moves[0].prob || 1;
  var html = '';
  lastAnalysis.top_moves.forEach(function(m, i) {
    var barW = Math.round(m.prob / maxP * 100);
    html += '<tr class="mv" onmouseenter="hlMove(\\'' + m.from + '\\',\\'' + m.to + '\\')" onmouseleave="clearHl()" onclick="makeMove(\\'' + m.uci + '\\',\\'' + m.san + '\\')">' +
      '<td style="color:var(--fg2)">' + (i+1) + '</td>' +
      '<td><span class="move-san">' + m.san + '</span>' +
      ' <span style="color:var(--fg2);font-size:11px">' + m.uci + '</span></td>' +
      '<td>' + m.prob + '%</td>' +
      '<td><div class="prob-bar" style="width:' + barW + '%"></div></td>' +
      '</tr>';
  });
  body.innerHTML = html;
}

function renderValue() {
  if (!lastAnalysis) return;
  var v = lastAnalysis.value;
  var p = lastAnalysis.value_pct;
  var numEl = document.getElementById('value-num');
  numEl.textContent = (v >= 0 ? '+' : '') + v.toFixed(3);
  numEl.className = 'value-num ' + (v > 0.05 ? 'pos' : v < -0.05 ? 'neg' : 'neu');
  document.getElementById('value-bar').style.width = p + '%';
  document.getElementById('value-label').textContent = 'White ' + p + '%';

  var badge = document.getElementById('status-badge');
  var banner = document.getElementById('game-over-banner');
  var bannerText = document.getElementById('game-over-text');
  if (lastAnalysis.is_checkmate) {
    badge.className = 'badge mate';
    var winner = lastAnalysis.turn === 'white' ? 'Black' : 'White';
    badge.textContent = 'CHECKMATE \u2014 ' + winner + ' wins';
    bannerText.textContent = '\u2654 CHECKMATE \u2014 ' + winner + ' wins!';
    banner.style.display = 'flex';
  } else if (lastAnalysis.is_stalemate) {
    badge.className = 'badge draw'; badge.textContent = 'STALEMATE';
    bannerText.textContent = '\u00bd\u2013\u00bd STALEMATE';
    banner.style.display = 'flex';
  } else if (lastAnalysis.is_game_over) {
    badge.className = 'badge draw'; badge.textContent = 'GAME OVER';
    bannerText.textContent = 'GAME OVER';
    banner.style.display = 'flex';
  } else {
    banner.style.display = 'none';
    if (lastAnalysis.is_check) {
      badge.className = 'badge check'; badge.textContent = 'CHECK!';
    } else {
      badge.className = 'badge ok';
      var side = lastAnalysis.turn === 'white' ? 'White' : 'Black';
      badge.textContent = side + ' to move \u00b7 ' + lastAnalysis.n_legal_moves + ' moves';
    }
  }
  document.getElementById('timing').textContent = '(' + lastAnalysis.inference_ms + 'ms)';
  document.getElementById('fen-input').value = lastAnalysis.fen;
}

function renderHistory() {
  var el = document.getElementById('history');
  if (!sanHistory.length) {
    el.innerHTML = '<span style="opacity:.5">No moves yet \u2014 click a piece to start</span>';
    return;
  }
  var html = '';
  for (var i = 0; i < sanHistory.length; i += 2) {
    var num = Math.floor(i/2) + 1;
    html += '<span>' + num + '. ' + sanHistory[i] + (sanHistory[i+1] ? ' ' + sanHistory[i+1] : '') + '</span> ';
  }
  el.innerHTML = html;
  el.scrollTop = el.scrollHeight;
}

// =====================================================
//  Helpers
// =====================================================
function lookupSAN(uci) {
  if (lastAnalysis && lastAnalysis.top_moves) {
    for (var k = 0; k < lastAnalysis.top_moves.length; k++) {
      if (lastAnalysis.top_moves[k].uci === uci) {
        return lastAnalysis.top_moves[k].san;
      }
    }
  }
  // Fallback: construct a basic SAN from UCI parts
  return uci;
}

// =====================================================
//  User interaction
// =====================================================
function onSquareClick(name, piece) {
  // Block interaction when game is over
  if (lastAnalysis && lastAnalysis.is_game_over) return;
  // Block when AI is thinking or when it is AI's turn in vs-AI mode
  if (aiThinking) return;
  if (vsAI && lastAnalysis) {
    var aiCol = playerColor === 'white' ? 'black' : 'white';
    if (lastAnalysis.turn === aiCol) return;
  }

  // Clicking a legal target -> make the move
  if (selectedSq && legalTargets.indexOf(name) >= 0) {
    // Check if this is a promotion
    var parsed = parseFEN(currentFen);
    var sc = sqCoords(selectedSq);
    var movingPiece = parsed[sc.rank8][sc.file0];
    var toRank = parseInt(name[1]);
    if ((movingPiece === 'P' && toRank === 8) || (movingPiece === 'p' && toRank === 1)) {
      // Show promotion dialog
      var isWhite = (movingPiece === 'P');
      showPromotionDialog(selectedSq, name, isWhite);
      selectedSq = null; legalTargets = [];
      renderBoard();
      return;
    }
    var uci = selectedSq + name;
    // Look up SAN from top_moves if available
    var san = lookupSAN(uci);
    makeMove(uci, san);
    return;
  }

  // Clicking empty square or non-selectable -> deselect
  if (!piece) {
    selectedSq = null; legalTargets = [];
    renderBoard(); return;
  }

  // Clicking already selected -> deselect
  if (name === selectedSq) {
    selectedSq = null; legalTargets = [];
    renderBoard(); return;
  }

  // Only allow selecting the side that's to move
  var turn = lastAnalysis ? lastAnalysis.turn : getTurnFromFen(currentFen);
  var isWhite = Object.prototype.hasOwnProperty.call(WP, piece);
  if ((turn === 'white' && !isWhite) || (turn === 'black' && isWhite)) {
    selectedSq = null; legalTargets = [];
    renderBoard(); return;
  }

  // Select piece and show ALL legal destinations from server data
  selectedSq = name;
  legalTargets = (lastAnalysis && lastAnalysis.all_legal_moves && lastAnalysis.all_legal_moves[name])
    ? lastAnalysis.all_legal_moves[name]
    : [];
  renderBoard();
}

function makeMove(uci, san, isAiMove) {
  if (analysing || aiThinking) return;
  // In vs-AI mode block the player from moving on AI's turn
  if (!isAiMove && vsAI && lastAnalysis && !lastAnalysis.is_game_over) {
    var aiCol = playerColor === 'white' ? 'black' : 'white';
    if (lastAnalysis.turn === aiCol) return;
  }
  selectedSq = null; legalTargets = [];
  lastFrom = uci.substring(0, 2);
  lastTo   = uci.substring(2, 4);
  moveHistory.push(uci);
  sanHistory.push(san || uci);
  renderBoard();
  renderHistory();
  analyze();
}

function analyze() {
  if (analysing) return;
  analysing = true;
  document.getElementById('timing').innerHTML = '<span class="spinner"></span>';

  fetch('/api/analyze', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ fen: initialFen, move_history: moveHistory }),
  })
  .then(function(r) { return r.json(); })
  .then(function(data) {
    if (data.error) {
      showToast('Server error: ' + data.error, 'error');
      // Undo the last move
      moveHistory.pop(); sanHistory.pop();
      analysing = false;
      document.getElementById('timing').textContent = '(error)';
      return;
    }
    lastAnalysis = data;
    currentFen   = data.fen;
    // If a piece was already selected, refresh its legal targets immediately
    if (selectedSq && data.all_legal_moves) {
      legalTargets = data.all_legal_moves[selectedSq] || [];
    }
    renderBoard();
    renderMoves();
    renderValue();
    renderHistory();
    analysing = false;
    checkAndTriggerAI();
  })
  .catch(function(e) {
    console.error(e);
    showToast('Network error \u2014 is the server running?', 'error');
    document.getElementById('timing').textContent = '(network error)';
    analysing = false;
  });
}

function hlMove(from, to) {
  document.querySelectorAll('.sq').forEach(function(sq) {
    if (sq.dataset.sq === from || sq.dataset.sq === to)
      sq.style.outline = '2px solid var(--gold)';
  });
}
function clearHl() {
  document.querySelectorAll('.sq').forEach(function(sq) { sq.style.outline = ''; });
}

// =====================================================
//  Controls
// =====================================================
function resetBoard() {
  initialFen = START_FEN; moveHistory = []; sanHistory = [];
  currentFen = START_FEN; selectedSq = null; legalTargets = [];
  lastFrom = null; lastTo = null; lastAnalysis = null;
  document.getElementById('fen-input').value = START_FEN;
  document.getElementById('game-over-banner').style.display = 'none';
  renderBoard();
  analyze();
}

function undoMove() {
  if (!moveHistory.length) return;
  moveHistory.pop(); sanHistory.pop();
  selectedSq = null; legalTargets = [];
  lastFrom = null; lastTo = null;
  analyze();
}

function flipBoard() { flipped = !flipped; renderBoard(); }

function loadFEN(fen) {
  if (!fen) return;
  initialFen = fen; moveHistory = []; sanHistory = [];
  currentFen = fen; selectedSq = null; legalTargets = [];
  lastFrom = null; lastTo = null; lastAnalysis = null;
  document.getElementById('game-over-banner').style.display = 'none';
  renderBoard();
  analyze();
}

function setHeat(mode) {
  heatMode = mode;
  document.querySelectorAll('.heat-btn').forEach(function(b){ b.classList.remove('active'); });
  document.getElementById('hb-' + mode).classList.add('active');
  renderBoard();
}

// =====================================================
//  Checkpoint management
// =====================================================
function loadCheckpoints() {
  return fetch('/api/checkpoints')
    .then(function(r){ return r.json(); })
    .then(function(list) {
      var sel = document.getElementById('ckpt-sel');
      sel.innerHTML = list.map(function(c) {
        return '<option value="' + c.name + '">' + c.name + ' (' + c.size_mb + 'MB)</option>';
      }).join('');
    });
}

function switchCheckpoint(name) {
  document.getElementById('model-info').innerHTML = 'Loading <span class="spinner"></span>';
  fetch('/api/load_checkpoint', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ name: name }),
  })
  .then(function(r){ return r.json(); })
  .then(function(info) {
    if (info.error) { showToast('Failed: ' + info.error, 'error'); return; }
    showModelInfo(info);
    analyze();
  });
}

function showModelInfo(info) {
  document.getElementById('model-info').textContent =
    'Phase ' + info.phase + ' \u00b7 Epoch ' + info.epoch +
    ' \u00b7 ' + ((info.params||0)/1e6).toFixed(1) + 'M params \u00b7 ' + info.device;
  document.getElementById('model-detail').innerHTML =
    '<b>Checkpoint:</b> ' + info.path + '<br>' +
    '<b>Phase:</b> ' + info.phase + ' &nbsp;<b>Epoch:</b> ' + info.epoch + '<br>' +
    '<b>Parameters:</b> ' + (info.params||0).toLocaleString() + '<br>' +
    '<b>Architecture:</b> d_node=' + info.d_node + ', d_edge=' + info.d_edge +
    ', d_z=' + info.d_z + ', GNN=' + info.n_gnn_layers + 'L<br>' +
    '<b>Device:</b> ' + info.device;
}

// =====================================================
//  AI Opponent Functions
// =====================================================
function toggleVsAI() {
  vsAI = !vsAI;
  var btn   = document.getElementById('ai-toggle-btn');
  var badge = document.getElementById('ai-mode-badge');
  var opts  = document.getElementById('ai-options');
  btn.textContent = vsAI ? 'Disable AI' : 'Enable AI';
  btn.classList.toggle('active', vsAI);
  badge.style.display = vsAI ? 'inline-block' : 'none';
  opts.style.display  = vsAI ? 'flex' : 'none';
  if (!vsAI) document.getElementById('ai-status').textContent = '';
  if (vsAI)  checkAndTriggerAI();
}

function setPlayerColor(color) {
  playerColor = color;
  document.getElementById('cbtn-white').classList.toggle('active', color === 'white');
  document.getElementById('cbtn-black').classList.toggle('active', color === 'black');
  resetBoard();
}

function checkAndTriggerAI() {
  if (!vsAI || aiThinking || analysing) return;
  if (!lastAnalysis || lastAnalysis.is_game_over) return;
  var aiColor = playerColor === 'white' ? 'black' : 'white';
  if (lastAnalysis.turn !== aiColor) return;
  triggerAIMove();
}

function triggerAIMove() {
  if (aiThinking) return;
  aiThinking = true;
  var n = parseInt(document.getElementById('sims-range').value) || 0;
  var label = n === 0 ? 'Greedy' : 'MCTS ' + n + ' sims';
  document.getElementById('ai-status').innerHTML = label + '... <span class="spinner"></span>';
  fetch('/api/ai_move', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ fen: initialFen, move_history: moveHistory, n_simulations: n }),
  })
  .then(function(r) { return r.json(); })
  .then(function(data) {
    aiThinking = false;
    if (data.error) {
      showToast('AI error: ' + data.error, 'error');
      document.getElementById('ai-status').textContent = 'Error: ' + data.error;
      return;
    }
    var method = data.n_simulations > 0 ? 'MCTS ' + data.n_simulations + 'sims' : 'Greedy';
    document.getElementById('ai-status').textContent =
      data.best_san + ' \u2014 ' + method + ' \u00b7 ' + data.elapsed_ms + 'ms';
    makeMove(data.best_move, data.best_san, true);
  })
  .catch(function(e) {
    aiThinking = false;
    console.error(e);
    showToast('AI network error', 'error');
    document.getElementById('ai-status').textContent = 'Network error';
  });
}

// =====================================================
//  Init
// =====================================================
function init() {
  renderBoard();
  loadCheckpoints().then(function() {
    return fetch('/api/info');
  }).then(function(r){ return r.json(); })
  .then(function(info) {
    showModelInfo(info);
    var sel = document.getElementById('ckpt-sel');
    for (var i = 0; i < sel.options.length; i++) {
      if (sel.options[i].value === info.path) { sel.selectedIndex = i; break; }
    }
  })
  .catch(function(e) {
    console.error('Init error:', e);
    document.getElementById('model-info').textContent = 'Failed to load model info';
  })
  .then(function() {
    analyze();
  });
}

init();
</script>
</body>
</html>
"""


# ═══════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════

def _epoch_from_name(path: Path) -> int:
    """Extract epoch number from checkpoint filename for proper numerical sorting."""
    import re
    m = re.search(r'ep(\d+)', path.name)
    return int(m.group(1)) if m else 0


def find_best_checkpoint() -> str:
    """Find the latest/best checkpoint to load by default."""
    ckpt_dir = Path(__file__).parent / "checkpoints"
    # Prefer Phase 3 (latest epoch), then Phase 2, then Phase 1
    candidates = sorted(ckpt_dir.glob("v2_phase3_ep*.pt"), key=_epoch_from_name, reverse=True)
    if candidates:
        return str(candidates[0])
    candidates = sorted(ckpt_dir.glob("v2_phase2_*.pt"), key=_epoch_from_name, reverse=True)
    if candidates:
        return str(candidates[0])
    candidates = sorted(ckpt_dir.glob("v2_phase1_*.pt"), key=_epoch_from_name, reverse=True)
    if candidates:
        return str(candidates[0])
    candidates = sorted(ckpt_dir.glob("phase0_best.pt"))
    if candidates:
        return str(candidates[0])
    candidates = sorted(ckpt_dir.glob("*.pt"))
    if candidates:
        return str(candidates[0])
    return ""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ChessGNN Web Demo")
    parser.add_argument("--checkpoint", "-c", type=str, default=None,
                        help="Path to checkpoint .pt file")
    parser.add_argument("--port", "-p", type=int, default=8000)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    args = parser.parse_args()

    ckpt = args.checkpoint or find_best_checkpoint()
    if not ckpt:
        log.error("No checkpoint found! Place .pt files in checkpoints/ or use --checkpoint")
        sys.exit(1)

    log.info(f"Loading checkpoint: {ckpt}")
    load_model(ckpt)

    log.info(f"Starting server at http://{args.host}:{args.port}")
    import webbrowser
    webbrowser.open(f"http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
