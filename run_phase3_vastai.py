#!/usr/bin/env python3
"""
ChessGNN Phase 3 Training — VastAI
Self-Play Reinforcement Learning (AlphaZero-style)

Logic y het Phase3SelfPlayTrainer trong chessgnn/training.py, chi khac:
  - nohup / tmux support
  - Signal handler graceful shutdown
  - Auto-detect project root
  - Auto-load Phase 2 checkpoint as starting point
  - GPU auto-config (RTX 5080, A100, T4, etc.)
  - Parallel self-play support

Dau vao: Phase 2 checkpoint (v2_phase2_best.pt, v2_phase2_final.pt, hoac v2_phase2_ep*.pt)

Cach chay:

    === TMUX (recommended) ===
    tmux new -s chess
    python run_phase3_vastai.py
    # Ctrl+B, D  de detach

    === NOHUP (simple) ===
    nohup python -u run_phase3_vastai.py > training_p3.log 2>&1 &
    tail -f training_p3.log

    # Stop gracefully:
    kill <PID>  # se save checkpoint before exit
"""

# ================================================================
# 0. Install Dependencies + Signal Handler
# ================================================================
import argparse
import re
import subprocess, sys, signal


def _parse_args():
    parser = argparse.ArgumentParser(
        description='ChessGNN Phase 3 self-play runner',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--checkpoint-dir', default=None,
                        help='Directory for loading/saving checkpoints')
    parser.add_argument('--checkpoint', default=None,
                        help='Explicit Phase 2/Phase 3 checkpoint to load')
    parser.add_argument('--iterations', type=int, default=None,
                        help='Override total Phase 3 iterations')
    parser.add_argument('--games-per-iter', type=int, default=None,
                        help='Override self-play games per iteration')
    parser.add_argument('--train-steps-per-iter', type=int, default=None,
                        help='Override training steps per iteration')
    parser.add_argument('--position-batch-size', type=int, default=None,
                        help='Override replay-position training batch size')
    parser.add_argument('--max-game-length', type=int, default=None,
                        help='Override max plies per self-play game')
    parser.add_argument('--mcts', action='store_true',
                        help='Use LatentMCTS instead of the default LatentSearch')
    parser.add_argument('--mcts-simulations', type=int, default=None,
                        help='Override MCTS simulations per move')
    parser.add_argument('--mcts-c-puct', type=float, default=None,
                        help='Override MCTS PUCT exploration constant')
    parser.add_argument('--mcts-dirichlet-alpha', type=float, default=None,
                        help='Override MCTS root Dirichlet alpha')
    parser.add_argument('--mcts-dirichlet-frac', type=float, default=None,
                        help='Override MCTS root Dirichlet noise fraction')
    parser.add_argument('--search-top-k', type=int, default=None,
                        help='Override LatentSearch top-K candidate moves')
    parser.add_argument('--dream-steps', type=int, default=None,
                        help='Override LatentSearch transition dream rollout steps')
    parser.add_argument('--value-weight', type=float, default=None,
                        help='Override LatentSearch value bonus weight')
    parser.add_argument('--value-outcome-weight', type=float, default=None,
                        help='Weight of terminal outcome in Phase 3 mixed value target')
    parser.add_argument('--outcome-gamma', type=float, default=None,
                        help='Per-ply discount for terminal outcome value targets')
    parser.add_argument('--no-mcts', action='store_true',
                        help='Use fast LatentSearch instead of MCTS')
    parser.add_argument('--no-search', action='store_true',
                        help='Disable search entirely and sample from raw policy')
    parser.add_argument('--parallel-workers', type=int, default=None,
                        help='Override parallel self-play workers')
    parser.add_argument('--inference-batch-size', type=int, default=None,
                        help='Override batched GPU inference server batch size')
    parser.add_argument('--no-parallel', action='store_true',
                        help='Disable parallel self-play workers')
    parser.add_argument('--save-interval', type=int, default=None,
                        help='Save v2_phase3_iterXXXX.pt every N completed iterations')
    parser.add_argument('--preempt-safe', action='store_true',
                        help='Spot/preemptible mode: cap save interval at 5 and favor robust resume')
    parser.add_argument('--checkpoint-keep-gb', type=float, default=None,
                        help='Disk budget for Phase 3 checkpoints before pruning old iter checkpoints')
    parser.add_argument('--test-mode', action='store_true',
                        help='Small smoke run: 1 iter, 1 game, 2 train steps, no MCTS/parallel')
    return parser.parse_args()


ARGS = _parse_args()

def signal_handler(signum, frame):
    print(f'\n\n!!! Signal {signum} received - graceful shutdown !!!')
    raise KeyboardInterrupt(f'Signal {signum}')

signal.signal(signal.SIGTERM, signal_handler)
signal.signal(signal.SIGINT, signal_handler)

pkgs = ['python-chess', 'torch-geometric', 'psutil']
r = subprocess.run(
    [sys.executable, '-m', 'pip', 'install', '-q'] + pkgs,
    capture_output=True, text=True,
)
print('Deps:', 'OK' if r.returncode == 0 else r.stderr[:200])

# ================================================================
# 1. Setup Paths
# ================================================================
import os, json, gc, math, time, logging
from pathlib import Path

def find_project_root():
    script_dir = Path(__file__).resolve().parent
    for candidate in [script_dir, script_dir.parent]:
        if (candidate / 'chessgnn' / '__init__.py').exists():
            return candidate
    for base in [Path.home(), Path('/workspace'), Path('/root')]:
        for hit in base.rglob('chessgnn/__init__.py'):
            return hit.parent.parent
    raise FileNotFoundError('Khong tim thay chessgnn/ - kiem tra project upload')

PROJECT_ROOT = find_project_root()
CKPT_DIR     = (
    Path(ARGS.checkpoint_dir).expanduser().resolve()
    if ARGS.checkpoint_dir
    else PROJECT_ROOT / 'checkpoints'
)

os.makedirs(CKPT_DIR, exist_ok=True)

root_str = str(PROJECT_ROOT)
if root_str not in sys.path:
    sys.path.insert(0, root_str)
os.chdir(root_str)

LOG_FILE = str(CKPT_DIR / 'phase3.log')
logging.basicConfig(
    level=logging.WARNING,
    format='%(asctime)s %(levelname)s %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler(sys.stdout),
    ],
)

print(f'Project root : {PROJECT_ROOT}')
print(f'Checkpoints  : {CKPT_DIR}')
print(f'Log file     : {LOG_FILE}')

# ================================================================
# 2. GPU + Imports
# ================================================================
import psutil
import torch, torch.nn as nn, torch.nn.functional as F

def gpu_stats():
    if not torch.cuda.is_available(): return 'GPU: N/A'
    a = torch.cuda.memory_allocated() / 1e9
    t = torch.cuda.get_device_properties(0).total_memory / 1e9
    return f'GPU: {a:.2f}/{t:.1f}GB ({a/t*100:.0f}%)'

def ram_stats():
    vm = psutil.virtual_memory()
    return f'RAM: {vm.used/1e9:.1f}/{vm.total/1e9:.1f}GB'

def mem_report(label=''):
    tag = f'[{label}] ' if label else ''
    print(f'  {tag}{gpu_stats()} | {ram_stats()}')

def aggressive_cleanup():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache(); torch.cuda.synchronize()

device  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
gpu_mem = 0
if torch.cuda.is_available():
    gpu_mem  = torch.cuda.get_device_properties(0).total_memory / 1e9
    gpu_name = torch.cuda.get_device_name(0)
    n_gpus   = torch.cuda.device_count()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    print(f'GPU: {gpu_name} x{n_gpus} ({gpu_mem:.1f} GB each)')
else:
    print('WARNING: No GPU!')

USE_AMP = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 7
print(f'AMP: {"on" if USE_AMP else "off"} | PyTorch {torch.__version__} | {device}')
mem_report('init')

from chessgnn import ChessGNNModel
from chessgnn.training import TrainConfig, Phase3SelfPlayTrainer, save_checkpoint_selfplay
print('Imports OK')
aggressive_cleanup()

# ================================================================
# 3. Configuration - Phase 3 Self-Play
# ================================================================

# Core iteration settings
TOTAL_ITERATIONS        = 200        # Total self-play iterations
GAMES_PER_ITER          = 50         # Games to generate per iteration
TRAIN_STEPS_PER_ITER    = 200        # Training steps per iteration
SAVE_INTERVAL           = 10         # Save checkpoint every N iterations
LOG_INTERVAL            = 10         # Log every N training steps
SAVE_CHECKPOINTS        = True
PREEMPT_SAFE            = bool(ARGS.preempt_safe)
CHECKPOINT_KEEP_GB      = 15.0

# Replay buffer
REPLAY_BUFFER_SIZE      = 500_000    # Max positions in buffer
REPLAY_TRAJECTORY_SIZE  = 5_000      # Max game trajectories

# Search settings
SEARCH_ENABLED          = True       # Enable latent search (False for fast debug)
USE_MCTS                = False      # True = LatentMCTS, False = LatentSearch
SEARCH_TOP_K            = 8          # Top-K moves to evaluate (LatentSearch)
DREAM_STEPS             = 0          # Keep latent target search conservative by default
VALUE_WEIGHT            = 2.0        # Weight for value in search policy
VALUE_OUTCOME_WEIGHT    = 0.7        # target = w*outcome*gamma^d + (1-w)*bootstrap
OUTCOME_GAMMA           = 0.997      # Mild per-ply discount for game outcome targets

# MCTS settings (if USE_MCTS=True)
MCTS_SIMULATIONS        = 400        # Simulations per move
MCTS_C_PUCT             = 2.5        # PUCT exploration constant
MCTS_DIRICHLET_ALPHA    = 0.3        # AlphaZero-style root noise
MCTS_DIRICHLET_FRAC     = 0.25       # Root noise fraction
MCTS_DREAM_STEPS        = 0          # 0 = ValueHead only

# Self-play game settings
MAX_GAME_LENGTH         = 200        # Max moves per game
SELF_PLAY_TEMPERATURE   = 1.5        # Higher temperature (1.0 -> 1.5) for early diversity
TEMPERATURE_DECAY_MOVE  = 60         # Delay decay (30 -> 60) for longer exploration
TEMPERATURE_FINAL       = 0.3        # Higher final temp (0.05 -> 0.3) to avoid locked patterns

# Training hyperparameters
POSITION_BATCH_SIZE     = 32         # Batch size for position training
ENCODER_LR              = 0.0        # 0 = frozen encoder
VALUE_LR                = 3e-5
POLICY_LR               = 3e-5
TRANSITION_LR           = 3e-5
HIERARCHICAL_LR         = 1e-4
ADVERSARIAL_LR          = 3e-4
VAE_LR                  = 1e-5
GRAD_CLIP               = 1.0

# Loss weights
HIERARCHICAL_WEIGHT     = 0.3
CONTRASTIVE_WEIGHT      = 0.2
NASH_WEIGHT             = 0.5
ADVERSARIAL_PROB        = 0.3        # Probability of adversarial loss

# Hierarchical settings
HIER_MIN_LEN            = 20         # Min game length for hierarchical training
HIER_Z_SEQ_LEN          = 60         # Max z-sequence length

# Parallel self-play (0 = sequential, >0 = multi-process + batched GPU)
# Will be auto-configured based on GPU memory below
INFERENCE_BATCH_SIZE    = 64
INFERENCE_TIMEOUT_MS    = 5.0

TRAIN_STATE_PATH = str(CKPT_DIR / 'phase3_train_state.json')

# Auto config theo GPU
if gpu_mem >= 70:      # A100 80GB
    D_NODE, D_EDGE, D_Z, N_GNN_LAYERS = 160, 80, 320, 6
    POSITION_BATCH_SIZE = 64
    PARALLEL_WORKERS = 16
    INFERENCE_BATCH_SIZE = 128
    cfg = f'A100 {gpu_mem:.0f}GB'
elif gpu_mem >= 35:    # A100 40GB
    D_NODE, D_EDGE, D_Z, N_GNN_LAYERS = 160, 80, 320, 6
    POSITION_BATCH_SIZE = 48
    PARALLEL_WORKERS = 8
    INFERENCE_BATCH_SIZE = 64
    cfg = f'A100 {gpu_mem:.0f}GB'
elif gpu_mem >= 28:    # RTX 5090 / 5080 32GB
    D_NODE, D_EDGE, D_Z, N_GNN_LAYERS = 160, 80, 320, 6
    POSITION_BATCH_SIZE = 48
    PARALLEL_WORKERS = 32
    INFERENCE_BATCH_SIZE = 64
    cfg = f'RTX 5090 {gpu_mem:.0f}GB'
elif gpu_mem >= 20:    # RTX 4090 / L4 24GB
    D_NODE, D_EDGE, D_Z, N_GNN_LAYERS = 160, 80, 320, 6
    POSITION_BATCH_SIZE = 32
    PARALLEL_WORKERS = 8
    INFERENCE_BATCH_SIZE = 32
    cfg = f'RTX/L4 {gpu_mem:.0f}GB'
elif gpu_mem >= 14:    # T4 / RTX 4080
    D_NODE, D_EDGE, D_Z, N_GNN_LAYERS = 160, 80, 320, 6
    POSITION_BATCH_SIZE = 16
    PARALLEL_WORKERS = 0   # Sequential on T4
    cfg = f'T4 {gpu_mem:.0f}GB'
else:                  # Low VRAM
    D_NODE, D_EDGE, D_Z, N_GNN_LAYERS = 128, 64, 256, 6
    POSITION_BATCH_SIZE = 8
    PARALLEL_WORKERS = 0
    cfg = f'Low VRAM {gpu_mem:.0f}GB'

if ARGS.iterations is not None:
    TOTAL_ITERATIONS = max(1, int(ARGS.iterations))
if ARGS.games_per_iter is not None:
    GAMES_PER_ITER = max(1, int(ARGS.games_per_iter))
if ARGS.train_steps_per_iter is not None:
    TRAIN_STEPS_PER_ITER = max(0, int(ARGS.train_steps_per_iter))
if ARGS.position_batch_size is not None:
    POSITION_BATCH_SIZE = max(1, int(ARGS.position_batch_size))
if ARGS.max_game_length is not None:
    MAX_GAME_LENGTH = max(1, int(ARGS.max_game_length))
if ARGS.mcts_simulations is not None:
    MCTS_SIMULATIONS = max(1, int(ARGS.mcts_simulations))
if ARGS.mcts_c_puct is not None:
    MCTS_C_PUCT = max(0.0, float(ARGS.mcts_c_puct))
if ARGS.mcts_dirichlet_alpha is not None:
    MCTS_DIRICHLET_ALPHA = max(1e-6, float(ARGS.mcts_dirichlet_alpha))
if ARGS.mcts_dirichlet_frac is not None:
    MCTS_DIRICHLET_FRAC = min(1.0, max(0.0, float(ARGS.mcts_dirichlet_frac)))
if ARGS.search_top_k is not None:
    SEARCH_TOP_K = max(1, int(ARGS.search_top_k))
if ARGS.dream_steps is not None:
    DREAM_STEPS = max(0, int(ARGS.dream_steps))
if ARGS.value_weight is not None:
    VALUE_WEIGHT = max(0.0, float(ARGS.value_weight))
if ARGS.value_outcome_weight is not None:
    VALUE_OUTCOME_WEIGHT = min(1.0, max(0.0, float(ARGS.value_outcome_weight)))
if ARGS.outcome_gamma is not None:
    OUTCOME_GAMMA = min(1.0, max(0.0, float(ARGS.outcome_gamma)))
if ARGS.mcts:
    USE_MCTS = True
if ARGS.no_mcts:
    USE_MCTS = False
if ARGS.no_search:
    SEARCH_ENABLED = False
    USE_MCTS = False
if ARGS.parallel_workers is not None:
    PARALLEL_WORKERS = max(0, int(ARGS.parallel_workers))
if ARGS.inference_batch_size is not None:
    INFERENCE_BATCH_SIZE = max(1, int(ARGS.inference_batch_size))
if ARGS.no_parallel:
    PARALLEL_WORKERS = 0
if os.name == 'nt' and PARALLEL_WORKERS > 0:
    print(
        'WARN: disabling parallel self-play on Windows runner; '
        'multiprocessing spawn would re-run the top-level training script. '
        'Use Linux/Colab/VastAI for --parallel-workers.',
        flush=True,
    )
    PARALLEL_WORKERS = 0
if ARGS.save_interval is not None:
    SAVE_INTERVAL = max(1, int(ARGS.save_interval))
if ARGS.checkpoint_keep_gb is not None:
    CHECKPOINT_KEEP_GB = max(1.0, float(ARGS.checkpoint_keep_gb))
if PREEMPT_SAFE:
    SAVE_INTERVAL = min(SAVE_INTERVAL, 5)
    cfg = f'{cfg} preempt-safe'
if ARGS.test_mode:
    TOTAL_ITERATIONS = 1
    GAMES_PER_ITER = 1
    TRAIN_STEPS_PER_ITER = 2
    POSITION_BATCH_SIZE = min(POSITION_BATCH_SIZE, 8)
    MAX_GAME_LENGTH = min(MAX_GAME_LENGTH, 20)
    SEARCH_ENABLED = False
    USE_MCTS = False
    MCTS_SIMULATIONS = min(MCTS_SIMULATIONS, 8)
    DREAM_STEPS = 0
    SEARCH_TOP_K = min(SEARCH_TOP_K, 4)
    PARALLEL_WORKERS = 0
    SAVE_INTERVAL = 1
    LOG_INTERVAL = 1
    SAVE_CHECKPOINTS = False
    cfg = f'{cfg} test-mode'

D_HIDDEN_POLICY = 640

print(f'\n=== Phase 3 Runtime Preset ===')
print(f'GPU          : {cfg}')
print(f'Preset model : d_node={D_NODE} d_edge={D_EDGE} d_z={D_Z} layers={N_GNN_LAYERS}')
print(f'Iterations   : {TOTAL_ITERATIONS}')
print(f'Games/iter   : {GAMES_PER_ITER}  Train steps/iter: {TRAIN_STEPS_PER_ITER}')
print(f'Batch        : {POSITION_BATCH_SIZE}')
print(f'Value target : outcome_weight={VALUE_OUTCOME_WEIGHT:g} outcome_gamma={OUTCOME_GAMMA:g}')
search_label = 'MCTS' if (SEARCH_ENABLED and USE_MCTS) else ('LatentSearch' if SEARCH_ENABLED else 'raw-policy')
print(f'Search       : {search_label} (enabled={SEARCH_ENABLED})')
if SEARCH_ENABLED and USE_MCTS:
    print(
        f'MCTS         : sims={MCTS_SIMULATIONS} c_puct={MCTS_C_PUCT:g} '
        f'dir_alpha={MCTS_DIRICHLET_ALPHA:g} dir_frac={MCTS_DIRICHLET_FRAC:g} '
        f'dream_steps={MCTS_DREAM_STEPS}'
    )
elif SEARCH_ENABLED:
    print(
        f'LatentSearch : top_k={SEARCH_TOP_K} dream_steps={DREAM_STEPS} '
        f'value_weight={VALUE_WEIGHT:g}'
    )
print(f'Parallel     : workers={PARALLEL_WORKERS} batch={INFERENCE_BATCH_SIZE}')
print(f'Replay buffer: {REPLAY_BUFFER_SIZE:,} positions')
print(f'Checkpoints  : {CKPT_DIR}')
print(f'Save interval: {SAVE_INTERVAL}  preempt_safe={PREEMPT_SAFE}  keep={CHECKPOINT_KEEP_GB:.1f}GB')
print(f'AMP          : {USE_AMP}')
if ARGS.checkpoint:
    print(f'Explicit ckpt: {ARGS.checkpoint}')
print('Note         : model architecture below may be overridden by checkpoint signature.')

# ================================================================
# 4. Build Model + Load Phase 2 Checkpoint
# ================================================================
def _iter_key(p):
    """Sort key for iteration-based checkpoints."""
    for part in p.stem.split('_'):
        if part.startswith('iter'):
            try: return int(part[4:])
            except: pass
        if part.startswith('ep'):
            try: return int(part[2:])
            except: pass
    return 999999 if 'final' in p.stem else (999998 if 'best' in p.stem else 0)


def _safe_mtime(p):
    try:
        return p.stat().st_mtime
    except OSError:
        return 0.0


def _resolve_checkpoint(path_text):
    path = Path(path_text).expanduser()
    if path.is_absolute():
        return path
    direct = PROJECT_ROOT / path
    if direct.is_file():
        return direct
    return CKPT_DIR / path

def _collect_p3_ckpts(root):
    c = []
    for pat in ['v2_phase3_iter*.pt', 'v2_phase3_ep*.pt', 'phase3_iter*.pt']:
        c += list(Path(root).rglob(pat))
    for n in ['v2_phase3_interrupted.pt', 'v2_phase3_final.pt', 'phase3_final.pt', 'v2_phase3_best.pt']:
        c += list(Path(root).rglob(n))
    return list(set(c))

def _collect_p2_ckpts(root):
    c = []
    for pat in [
        'v2_phase2_ep*.pt', 'phase2_ep*.pt',
        'v2_phase2d_ep*.pt', 'phase2d_ep*.pt',
    ]:
        c += list(Path(root).rglob(pat))
    for n in [
        'v2_phase2_final.pt', 'phase2_final.pt',
        'v2_phase2d_final.pt', 'phase2d_final.pt',
        'v2_phase2_best.pt', 'phase2_best.pt',
        'v2_phase2_ep031.pt',
    ]:
        c += list(Path(root).rglob(n))
    return list(set(c))


def _pick_latest(paths):
    return sorted(paths, key=lambda p: (_iter_key(p), _safe_mtime(p)))[-1] if paths else None


def _phase3_resume_priority(path: Path) -> int:
    name = path.name
    if 'interrupted' in name:
        return 4
    if 'final' in name:
        return 3
    if re.search(r'iter\d+', path.stem) or re.search(r'ep\d+', path.stem):
        return 2
    if 'best' in name:
        return 1
    return 0


def _phase3_checkpoint_iteration(path: Path) -> int:
    try:
        ckpt = torch.load(str(path), weights_only=False, map_location='cpu')
        if not isinstance(ckpt, dict):
            return _iter_key(path)
        return int(ckpt.get('iteration', ckpt.get('epoch', _iter_key(path))) or 0)
    except Exception as exc:
        try:
            size_mb = path.stat().st_size / 1e6
        except OSError:
            size_mb = 0.0
        print(f'  WARN: cannot inspect Phase 3 checkpoint {path} ({size_mb:.1f} MB): {exc}', flush=True)
        return -1


def _pick_phase3_checkpoint(paths):
    candidates = [p for p in paths if p.is_file()]
    if not candidates:
        return None
    scored = []
    for path in candidates:
        scored.append((
            _phase3_checkpoint_iteration(path),
            _phase3_resume_priority(path),
            _safe_mtime(path),
            path,
        ))
    scored.sort()
    return scored[-1][-1]


def _pick_phase2_checkpoint(paths):
    paths = [p for p in paths if p.is_file()]
    for name in ('v2_phase2_final.pt', 'phase2_final.pt', 'v2_phase2d_final.pt', 'phase2d_final.pt'):
        picked = _pick_latest([p for p in paths if p.name == name])
        if picked is not None:
            return picked
    for name in ('v2_phase2_best.pt', 'phase2_best.pt'):
        picked = _pick_latest([p for p in paths if p.name == name])
        if picked is not None:
            return picked
    return _pick_latest(paths)


def _preselect_checkpoint():
    if ARGS.checkpoint:
        return _resolve_checkpoint(ARGS.checkpoint), 'explicit'
    p3 = _pick_phase3_checkpoint(_collect_p3_ckpts(CKPT_DIR))
    if p3 is not None:
        return p3, 'phase3'
    p2 = _pick_phase2_checkpoint(_collect_p2_ckpts(CKPT_DIR))
    if p2 is not None:
        return p2, 'phase2'
    return None, 'scratch'


def _load_ckpt_cpu(path):
    try:
        ckpt = torch.load(str(path), weights_only=False, map_location='cpu')
    except Exception as exc:
        print(f'  WARN: cannot load checkpoint {path}: {exc}', flush=True)
        return None
    if not isinstance(ckpt, dict) or 'model_state_dict' not in ckpt:
        print(f'  WARN: {path.name} is not a model checkpoint; ignoring', flush=True)
        return None
    return ckpt


def _infer_arch_from_state(state):
    hints = {}
    node_w = state.get('gnn_encoder.input_proj.node_proj.0.weight')
    if hasattr(node_w, 'shape') and len(node_w.shape) == 2:
        hints['d_node'] = int(node_w.shape[0])
    edge_w = state.get('gnn_encoder.input_proj.edge_proj.0.weight')
    if hasattr(edge_w, 'shape') and len(edge_w.shape) == 2:
        hints['d_edge'] = int(edge_w.shape[0])
    z_w = state.get('pos_to_z.0.weight')
    if hasattr(z_w, 'shape') and len(z_w.shape) == 2:
        hints['d_z'] = int(z_w.shape[0])
    layer_ids = []
    for key in state:
        match = re.match(r'gnn_encoder\.layers\.(\d+)\.', key)
        if match:
            layer_ids.append(int(match.group(1)))
    if layer_ids:
        hints['n_gnn_layers'] = max(layer_ids) + 1
    temporal_ids = []
    for key in state:
        match = re.match(r'game_transformer\.layers\.(\d+)\.', key)
        if match:
            temporal_ids.append(int(match.group(1)))
    if temporal_ids:
        hints['n_temporal_layers'] = max(temporal_ids) + 1
    return hints


resume_ckpt, resume_source = _preselect_checkpoint()
resume_ckpt_obj = None
if resume_ckpt is not None and resume_ckpt.is_file():
    resume_ckpt_obj = _load_ckpt_cpu(resume_ckpt)
    if resume_ckpt_obj is None and resume_source == 'phase3' and not ARGS.checkpoint:
        # Fall back to Phase 2 if a stale/corrupt Phase 3 checkpoint exists.
        resume_ckpt = _pick_phase2_checkpoint(_collect_p2_ckpts(CKPT_DIR))
        resume_source = 'phase2' if resume_ckpt is not None else 'scratch'
        resume_ckpt_obj = _load_ckpt_cpu(resume_ckpt) if resume_ckpt is not None else None

if resume_ckpt_obj is not None:
    arch_hints = _infer_arch_from_state(resume_ckpt_obj.get('model_state_dict', {}))
    if arch_hints:
        preset_arch = (D_NODE, D_EDGE, D_Z, N_GNN_LAYERS)
        D_NODE = int(arch_hints.get('d_node', D_NODE))
        D_EDGE = int(arch_hints.get('d_edge', D_EDGE))
        D_Z = int(arch_hints.get('d_z', D_Z))
        N_GNN_LAYERS = int(arch_hints.get('n_gnn_layers', N_GNN_LAYERS))
        effective_arch = (D_NODE, D_EDGE, D_Z, N_GNN_LAYERS)
        print(
            'Architecture : inferred from '
            f'{resume_ckpt.name} '
            f'(d_node={D_NODE} d_edge={D_EDGE} d_z={D_Z} '
            f'gnn_layers={N_GNN_LAYERS})'
        )
        if effective_arch != preset_arch:
            print(
                'Architecture : checkpoint signature overrides GPU preset '
                f'{preset_arch} -> {effective_arch}'
            )
    else:
        print(
            'Architecture : no checkpoint signature found; using GPU preset '
            f'(d_node={D_NODE} d_edge={D_EDGE} d_z={D_Z} '
            f'gnn_layers={N_GNN_LAYERS})'
        )

model = ChessGNNModel(
    d_node=D_NODE, d_edge=D_EDGE, d_z=D_Z,
    n_gnn_layers=N_GNN_LAYERS,
    d_hidden_policy=D_HIDDEN_POLICY,
    include_phase3_modules=True,
)
n_params = sum(p.numel() for p in model.parameters())
print(
    f'Effective    : d_node={D_NODE} d_edge={D_EDGE} '
    f'd_z={D_Z} layers={N_GNN_LAYERS}'
)
print(f'Model: {n_params:,} params')

# State
start_iter     = 0
best_loss      = float('inf')
train_history  = []
games_trained  = 0
saved_opt_state     = None
saved_scaler_state  = None
saved_replay_buffer = None

ck = resume_ckpt_obj
if resume_ckpt is not None and ck is not None:
    print(f'\nLoading ({resume_source}): {resume_ckpt.name} ({resume_ckpt.stat().st_size/1e6:.0f} MB)')
    ck_state = ck.get('model_state_dict', {})
    cur_state = model.state_dict()
    load_state = {}
    shape_mismatch = []
    for key, value in ck_state.items():
        if key in cur_state and hasattr(value, 'shape') and cur_state[key].shape != value.shape:
            shape_mismatch.append((key, tuple(value.shape), tuple(cur_state[key].shape)))
            continue
        load_state[key] = value
    miss, unexp = model.load_state_dict(load_state, strict=False)
    ck_iter = int(ck.get('iteration', ck.get('epoch', 0)) or 0)
    ck_m = ck.get('metrics', {})

    if resume_source in ('phase3', 'explicit') and ck.get('phase') == 3:
        start_iter = ck_iter
        best_loss = ck_m.get('loss', float('inf'))
        saved_opt_state = ck.get('optimizer_state_dict')
        saved_scaler_state = ck.get('scaler_state_dict')
        saved_replay_buffer = ck.get('replay_buffer')

        ts_path = CKPT_DIR / 'phase3_train_state.json'
        if ts_path.is_file():
            try:
                ts = json.loads(ts_path.read_text())
                ts_iter = int(ts.get('iteration', 0) or 0)
                if ts_iter > start_iter:
                    print(
                        f'  WARN: train_state iter={ts_iter} is ahead of loaded '
                        f'checkpoint iter={start_iter}; keeping checkpoint iter.',
                        flush=True,
                    )
                elif 0 < ts_iter < start_iter:
                    print(
                        f'  WARN: train_state iter={ts_iter} is behind loaded '
                        f'checkpoint iter={start_iter}; keeping checkpoint iter.',
                        flush=True,
                    )
                best_loss = min(best_loss, float(ts.get('best_loss', float('inf'))))
                train_history = [
                    item for item in ts.get('history', [])
                    if int(item.get('iteration', 0) or 0) <= start_iter
                ]
                games_trained = int(ts.get('games_trained', 0) or 0)
                if train_history:
                    games_trained = int(
                        train_history[-1].get('games_cumulative', games_trained) or games_trained
                    )
                print(
                    f'Train state: iter={start_iter} '
                    f'best_loss={best_loss:.4f} games={games_trained:,}'
                )
            except Exception as exc:
                print(f'  WARN: ignoring invalid phase3_train_state.json: {exc}')
    else:
        # Starting from Phase 2 should always begin Phase 3 at iteration 0.
        start_iter = 0
        best_loss = float('inf')
        train_history = []
        games_trained = 0

    print(f'  source={resume_source} phase={ck.get("phase","?")} iter={ck_iter}  loss={ck_m.get("loss","?")!r}')
    print(f'  full_opt_state={saved_opt_state is not None}')
    print(f'  replay_buffer={saved_replay_buffer is not None}')
    if shape_mismatch:
        first = shape_mismatch[0]
        print(
            f'  skipped {len(shape_mismatch)} shape-mismatched keys '
            f'(first={first[0]} ckpt={first[1]} model={first[2]})'
        )
    if miss:
        print(f'  missing {len(miss)} keys (new Phase3 modules or skipped keys - OK)')
    if unexp:
        print(f'  unexpected {len(unexp)} keys')
    del ck
    resume_ckpt_obj = None
    aggressive_cleanup()
else:
    print('WARN: Khong co checkpoint Phase 2 hoac Phase 3 - train tu scratch')

model.to(device)
print(f'Model on {device}')
mem_report('model loaded')

if start_iter >= TOTAL_ITERATIONS:
    print(f'Phase 3 DONE ({start_iter}/{TOTAL_ITERATIONS}). Tang TOTAL_ITERATIONS de train them.')
    sys.exit(0)

print(f'\nPlan: iteration {start_iter+1} -> {TOTAL_ITERATIONS}  (best loss={best_loss:.4f})')

# ================================================================
# 5. Build Canonical Phase 3 Trainer
# ================================================================

config = TrainConfig(
    checkpoint_dir=str(CKPT_DIR),
    device=str(device),
    use_amp=USE_AMP,
    save_interval=SAVE_INTERVAL,
    log_interval=LOG_INTERVAL,
    phase3_games_per_iter=GAMES_PER_ITER,
    phase3_train_steps_per_iter=TRAIN_STEPS_PER_ITER,
    phase3_iterations=TOTAL_ITERATIONS,
    phase3_replay_buffer_size=REPLAY_BUFFER_SIZE,
    phase3_replay_trajectory_size=REPLAY_TRAJECTORY_SIZE,
    phase3_search_top_k=SEARCH_TOP_K,
    phase3_dream_steps=DREAM_STEPS,
    phase3_value_weight=VALUE_WEIGHT,
    phase3_value_outcome_weight=VALUE_OUTCOME_WEIGHT,
    phase3_outcome_gamma=OUTCOME_GAMMA,
    phase3_self_play_temperature=SELF_PLAY_TEMPERATURE,
    phase3_temperature_decay_move=TEMPERATURE_DECAY_MOVE,
    phase3_temperature_final=TEMPERATURE_FINAL,
    phase3_max_game_length=MAX_GAME_LENGTH,
    phase3_encoder_lr=ENCODER_LR,
    phase3_value_lr=VALUE_LR,
    phase3_policy_lr=POLICY_LR,
    phase3_transition_lr=TRANSITION_LR,
    phase3_hierarchical_lr=HIERARCHICAL_LR,
    phase3_adversarial_lr=ADVERSARIAL_LR,
    phase3_vae_lr=VAE_LR,
    phase3_grad_clip=GRAD_CLIP,
    phase3_hierarchical_weight=HIERARCHICAL_WEIGHT,
    phase3_contrastive_weight=CONTRASTIVE_WEIGHT,
    phase3_nash_weight=NASH_WEIGHT,
    phase3_adversarial_prob=ADVERSARIAL_PROB,
    phase3_hier_min_len=HIER_MIN_LEN,
    phase3_hier_z_seq_len=HIER_Z_SEQ_LEN,
    phase3_search_enabled=SEARCH_ENABLED,
    phase3_position_batch_size=POSITION_BATCH_SIZE,
    phase3_use_mcts=USE_MCTS,
    phase3_mcts_simulations=MCTS_SIMULATIONS,
    phase3_mcts_c_puct=MCTS_C_PUCT,
    phase3_mcts_dirichlet_alpha=MCTS_DIRICHLET_ALPHA,
    phase3_mcts_dirichlet_frac=MCTS_DIRICHLET_FRAC,
    phase3_mcts_dream_steps=MCTS_DREAM_STEPS,
    phase3_parallel_workers=PARALLEL_WORKERS,
    phase3_inference_batch_size=INFERENCE_BATCH_SIZE,
    phase3_inference_timeout_ms=INFERENCE_TIMEOUT_MS,
)

trainer = Phase3SelfPlayTrainer(model, config)

if saved_replay_buffer is not None:
    try:
        trainer.replay_buffer.load_state_dict(saved_replay_buffer)
        print(f'Replay buffer restored: {len(trainer.replay_buffer)} positions')
    except Exception as exc:
        print(f'WARN Replay buffer restore: {exc}')
if saved_opt_state is not None:
    try:
        trainer.optimizer.load_state_dict(saved_opt_state)
        print('Optimizer state restored')
    except Exception as exc:
        print(f'WARN Optimizer restore: {exc}')
if saved_scaler_state is not None:
    try:
        trainer.scaler.load_state_dict(saved_scaler_state)
        print('Scaler state restored')
    except Exception as exc:
        print(f'WARN Scaler restore: {exc}')

del saved_replay_buffer, saved_opt_state, saved_scaler_state
aggressive_cleanup()

search_name = 'MCTS' if (SEARCH_ENABLED and USE_MCTS) else ('LatentSearch' if SEARCH_ENABLED else 'disabled')
print(f'Trainer      : Phase3SelfPlayTrainer canonical path')
print(f'Search       : {search_name}')
print(f'Encoder      : {"trainable" if ENCODER_LR > 0 else "frozen"}')

# ================================================================
# 6. Helper Functions
# ================================================================

def save_checkpoint_p3(iteration, metrics, filename):
    """Save a canonical Phase 3 self-play checkpoint."""
    if not SAVE_CHECKPOINTS:
        print(f'  -> skip save {filename} (--test-mode)', flush=True)
        return
    save_checkpoint_selfplay(
        model,
        trainer,
        str(CKPT_DIR / filename),
        iteration,
        metrics=metrics or {},
    )


def _sync_parent_dir(path: Path) -> None:
    try:
        dir_fd = os.open(str(path.parent), getattr(os, 'O_DIRECTORY', 0))
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except (AttributeError, OSError):
        pass


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f'.{path.name}.tmp-{os.getpid()}-{time.time_ns()}')
    try:
        with open(tmp_path, 'w', encoding='utf-8') as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        _sync_parent_dir(path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _write_train_state(iteration, metrics):
    if not SAVE_CHECKPOINTS:
        return
    payload = {
        'iteration': iteration,
        'best_loss': float(best_loss),
        'games_trained': games_trained,
        'history': train_history,
        'config': {
            'total_iterations': TOTAL_ITERATIONS,
            'games_per_iter': GAMES_PER_ITER,
            'train_steps_per_iter': TRAIN_STEPS_PER_ITER,
            'position_batch_size': POSITION_BATCH_SIZE,
            'search_enabled': SEARCH_ENABLED,
            'use_mcts': USE_MCTS,
            'value_outcome_weight': VALUE_OUTCOME_WEIGHT,
            'outcome_gamma': OUTCOME_GAMMA,
            'parallel_workers': PARALLEL_WORKERS,
            'canonical_trainer': True,
        },
        'latest_metrics': metrics or {},
    }
    _atomic_write_text(Path(TRAIN_STATE_PATH), json.dumps(payload, indent=2))


def _cleanup_old_checkpoints():
    # Disk cleanup: keep checkpoint dir inside the configured budget.
    ckpt_gb = sum(f.stat().st_size for f in CKPT_DIR.glob('*.pt')) / 1e9
    if ckpt_gb <= CHECKPOINT_KEEP_GB:
        return
    old_iters = sorted(CKPT_DIR.glob('v2_phase3_iter*.pt'), key=_iter_key)
    target_gb = max(1.0, CHECKPOINT_KEEP_GB * 0.8)
    while len(old_iters) > 3 and ckpt_gb > target_gb:
        victim = old_iters.pop(0)
        gb = victim.stat().st_size / 1e9
        victim.unlink()
        ckpt_gb -= gb
        print(f'  -> deleted {victim.name} (-{gb:.1f}GB)', flush=True)


def _metric(metrics, key, default=0.0):
    value = metrics.get(key, default) if metrics else default
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


# ================================================================
# 7. Training Loop - Canonical Phase 3 Self-Play
# ================================================================

t_session = time.time()
fs = None

mem_report('start')
print(f'\n{"="*60}')
print(f'  Phase 3  iteration {start_iter+1} -> {TOTAL_ITERATIONS}')
print(f'  GPU={gpu_mem:.0f}GB  batch={POSITION_BATCH_SIZE}')
print(f'  AMP={USE_AMP}  clip={GRAD_CLIP}')
print(f'  Games/iter={GAMES_PER_ITER}  Train steps/iter={TRAIN_STEPS_PER_ITER}')
print(f'  Parallel workers={PARALLEL_WORKERS}')
print(f'  log_file={LOG_FILE}')
print(f'{"="*60}')

try:
    for iteration in range(start_iter + 1, TOTAL_ITERATIONS + 1):
        t_iter = time.time()
        print(
            f'\n  [Iter {iteration}/{TOTAL_ITERATIONS}] '
            f'canonical self-play + train...',
            flush=True,
        )

        metrics = trainer.train_iteration(iteration)
        elapsed = time.time() - t_iter
        games_trained += int(metrics.get('games_played', 0) or 0)

        loss = _metric(metrics, 'loss')
        em = {
            'iteration': iteration,
            **metrics,
            'loss': loss,
            'time_s': elapsed,
            'games_cumulative': games_trained,
        }
        train_history.append(em)

        print(
            f'    Games: {int(metrics.get("games_played", 0) or 0)} | '
            f'Avg len: {_metric(metrics, "avg_length"):.1f} | '
            f'W/B/D: {int(metrics.get("white_wins", 0) or 0)}/'
            f'{int(metrics.get("black_wins", 0) or 0)}/'
            f'{int(metrics.get("draws", 0) or 0)} | '
            f'cutoff={int(metrics.get("cutoffs", 0) or 0)} | '
            f'Buffer: {int(metrics.get("buffer_size", len(trainer.replay_buffer))):,}',
            flush=True,
        )

        summary = (
            f'\n  Iter {iteration}/{TOTAL_ITERATIONS} ({elapsed:.0f}s)'
            f' loss={loss:.4f}'
            f' value={_metric(metrics, "value"):.4f}'
            f' value_z={_metric(metrics, "value_z"):.4f}'
            f' value_tgt={_metric(metrics, "value_target_abs"):.3f}'
            f' policy={_metric(metrics, "policy"):.4f}'
            f' policy_z={_metric(metrics, "policy_z"):.4f}'
            f' trans={_metric(metrics, "transition"):.4f}'
            f' hier_L0={_metric(metrics, "hier_L0"):.4f}'
            f' adv={_metric(metrics, "adv_value"):.4f}'
            f' nash={_metric(metrics, "nash"):.4f}'
            f' steps={int(metrics.get("train_steps", 0) or 0)}'
            f' games={games_trained:,}'
        )
        print(summary, flush=True)
        mem_report(f'Iter{iteration}')

        fs = em

        if math.isfinite(loss) and loss < best_loss:
            best_loss = loss
            save_checkpoint_p3(iteration, em, 'v2_phase3_best.pt')
            print(f'  -> BEST loss={best_loss:.4f}', flush=True)

        if iteration % SAVE_INTERVAL == 0:
            save_checkpoint_p3(iteration, em, f'v2_phase3_iter{iteration:04d}.pt')

        _write_train_state(iteration, em)
        _cleanup_old_checkpoints()

        if iteration % 10 == 0:
            aggressive_cleanup()

except KeyboardInterrupt:
    print(f'\n!!! INTERRUPTED !!!', flush=True)
    interrupted_iter = int(fs['iteration']) if fs else start_iter
    if SAVE_CHECKPOINTS:
        save_checkpoint_p3(interrupted_iter, fs or {}, 'v2_phase3_interrupted.pt')
        _write_train_state(interrupted_iter, fs or {})
        print(f'  -> Saved v2_phase3_interrupted.pt (iter {interrupted_iter})', flush=True)
    else:
        print('  -> skip interrupted checkpoint (--test-mode)', flush=True)
else:
    save_checkpoint_p3(TOTAL_ITERATIONS, fs or {}, 'v2_phase3_final.pt')
    t_total = (time.time() - t_session) / 60
    print(f'\n{"="*60}', flush=True)
    print(f'  DONE! iterations={start_iter+1}->{TOTAL_ITERATIONS}'
          f'  best_loss={best_loss:.4f}'
          f'  games={games_trained:,}'
          f'  time={t_total:.0f}min', flush=True)
    print(f'{"="*60}', flush=True)
    mem_report('final')
