#!/usr/bin/env python3
"""
ChessGNN Phase 2 Training — VastAI
Logic y het Phase2Trainer trong chessgnn/training.py, chi khac:
  - nohup / tmux support
  - Signal handler graceful shutdown
  - Auto-detect project root + PGN search
  - RTX 5080 config
  - 4 optimizer (VAE, Transition, Diffusion, EBM) voi separate LR
  - KL warmup + encoder freeze schedule

Cach chay:

    === TMUX (recommended) ===
    tmux new -s chess
    python run_phase2_vastai.py
    # Ctrl+B, D  de detach

    === NOHUP (simple) ===
    nohup python -u run_phase2_vastai.py > training_p2.log 2>&1 &
    tail -f training_p2.log

    # Stop gracefully:
    kill <PID>  # se save checkpoint before exit
"""

# ================================================================
# 0. Install Dependencies + Signal Handler
# ================================================================
import argparse
import importlib.util
import math
import subprocess, sys, signal


print('run_phase2_vastai.py: starting...', flush=True)


def _parse_args():
    parser = argparse.ArgumentParser(
        description='ChessGNN Phase 2 Training - VastAI',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--checkpoint-dir', default='checkpoints',
                        help='Directory for loading/saving checkpoints')
    parser.add_argument('--checkpoint', default=None,
                        help='Load from specific checkpoint path (phase1 or phase2)')
    parser.add_argument('--init-from-phase1', action='store_true',
                        help='Ignore Phase 2 checkpoints/train_state and initialize Phase 2 from the latest Phase 1 checkpoint')
    parser.add_argument('--allow-scratch-phase2', action='store_true',
                        help='Allow Phase 2 to start from random weights if no usable checkpoint is found')
    parser.add_argument('--phase2-mode', default='split',
                        choices=['split', 'joint'],
                        help='Phase 2 runner: split runs 2A->2B->2C->2D; joint uses legacy Phase2Trainer')
    parser.add_argument('--phase2-start-stage', default='auto',
                        choices=['auto', '2a', '2b', '2c', '2d'],
                        help='Split Phase 2 start stage; auto skips completed stages')
    parser.add_argument('--phase2-stop-stage', default='2d',
                        choices=['2a', '2b', '2c', '2d'],
                        help='Split Phase 2 stop stage')
    parser.add_argument('--phase2a-epochs', type=int, default=None,
                        help='Override Stage 2A max epochs')
    parser.add_argument('--phase2b-epochs', type=int, default=None,
                        help='Override Stage 2B max epochs')
    parser.add_argument('--phase2c-epochs', type=int, default=None,
                        help='Override Stage 2C max epochs')
    parser.add_argument('--phase2d-epochs', type=int, default=None,
                        help='Override Stage 2D max epochs')
    parser.add_argument('--pgn-dir', default=None,
                        help='Optional local PGN directory to prioritize (skip download if found)')
    parser.add_argument('--epochs', type=int, default=None,
                        help='Override total training epochs')
    parser.add_argument('--max-games', type=int, default=None,
                        help='Override max games per epoch')
    parser.add_argument('--max-steps-per-epoch', type=int, default=None,
                        help='Cap valid train steps per epoch (<=0 means no cap)')
    parser.add_argument('--log-interval', type=int, default=None,
                        help='Print Phase 2 training progress every N valid steps')
    parser.add_argument('--max-seq-len', type=int, default=None,
                        help='Override temporal window for world-model dataloader')
    parser.add_argument('--batch-size', type=int, default=None,
                        help='Override batch size after auto GPU config')
    parser.add_argument('--num-workers', type=int, default=None,
                        help='Override dataloader workers after auto GPU config')
    parser.add_argument('--min-elo', type=int, default=None,
                        help='Override min ELO filter')
    parser.add_argument('--phase2-anchor-value-weight', type=float, default=1.0,
                        help='Weight for Phase2 anchor loss on value_head')
    parser.add_argument('--phase2-anchor-policy-weight', type=float, default=1.0,
                        help='Weight for Phase2 anchor loss on policy_head')
    parser.add_argument('--phase2-kl-max-beta', type=float, default=0.25,
                        help='Maximum KL beta for Phase2 cosine warmup schedule')
    parser.add_argument('--phase2c-lr', type=float, default=None,
                        help='Override isolated Stage 2C diffusion learning rate')
    parser.add_argument('--phase2-diffusion-policy-consistency-weight', type=float, default=0.1,
                        help='Policy-consistency weight for Phase 2 diffusion training')
    parser.add_argument('--update-ratio-vae', type=int, default=1,
                        help='Step VAE optimizer every N optimizer-update events')
    parser.add_argument('--update-ratio-transition', type=int, default=1,
                        help='Step Transition optimizer every N optimizer-update events')
    parser.add_argument('--update-ratio-diffusion', type=int, default=1,
                        help='Step Diffusion optimizer every N optimizer-update events')
    parser.add_argument('--update-ratio-ebm', type=int, default=1,
                        help='Step EBM optimizer every N optimizer-update events')
    parser.add_argument('--update-ratio-encoder', type=int, default=1,
                        help='Step Encoder optimizer every N optimizer-update events')
    parser.add_argument('--loss-norm-enabled', action='store_true',
                        help='Normalize branch losses by moving average before weighted summation')
    parser.add_argument('--loss-norm-alpha', type=float, default=0.01,
                        help='EMA alpha for branch loss normalization baselines')
    parser.add_argument('--loss-norm-clip-min', type=float, default=0.25,
                        help='Minimum clamp for normalized branch losses')
    parser.add_argument('--loss-norm-clip-max', type=float, default=4.0,
                        help='Maximum clamp for normalized branch losses')
    parser.add_argument('--phase2-encoder-receives-vae-grad', action='store_true',
                        help='Allow encoder to receive gradients from VAE branch (policy_z, value_z, recon)')
    parser.add_argument('--phase2-encoder-receives-diff-ebm-grad', action='store_true',
                        help='Allow encoder to receive gradients from Diffusion and EBM branches')
    parser.add_argument('--phase1-skip-value-loss', action='store_true',
                        help='Skip value loss in Phase 1 (useful when value head is pre-trained via distillation)')
    parser.add_argument('--phase2-skip-value-loss', action='store_true',
                        help='Skip value loss in Phase 2 (useful when value head is pre-trained via distillation)')
    parser.add_argument('--freeze-value-head', action='store_true',
                        help='Freeze value_head and value_head_z parameters (protect distillation quality)')
    parser.add_argument('--strict-resume', action='store_true',
                        help='Fail immediately if checkpoint/model keys mismatch during resume')
    parser.add_argument('--max-shape-mismatch', type=int, default=None,
                        help='Fail if number of shape-mismatched checkpoint keys exceeds this threshold')
    parser.add_argument('--reset-phase2-optimizers', action='store_true',
                        help='Resume model weights but skip Phase2 optimizer/scheduler/scaler state restore')
    parser.add_argument('--use-phase1-rtx-profile', action='store_true',
                        help='Force profile BS,DN,DE,DZ,GL,DH,GA,NW = 32,192,96,384,6,640,4,16')
    parser.add_argument('--compile', action='store_true',
                        help='Enable torch.compile on encoder, transformer, and decoder (may increase first-epoch time)')
    parser.add_argument('--compile-mode', default='reduce-overhead',
                        choices=['default', 'reduce-overhead', 'max-autotune'],
                        help='torch.compile mode (reduce-overhead is safest for 16GB)')
    parser.add_argument('--no-compile-diffusion', action='store_true',
                        help='Exclude diffusion decoder from torch.compile (saves VRAM, slight speed tradeoff)')
    parser.add_argument('--skip-phase3-modules', action='store_true', default=True,
                        help='Skip creating Phase 3 modules (AdversarialDynamics + HierarchicalGameTransformer) to save VRAM during Phase 2')
    parser.add_argument('--include-phase3-modules', dest='skip_phase3_modules', action='store_false',
                        help='Include Phase 3 modules even during Phase 2 (uses more VRAM)')
    parser.add_argument('--test-mode', action='store_true',
                        help='Quick smoke mode (<=2 epochs, smaller max_games)')
    parser.add_argument('--no-save-checkpoints', action='store_true',
                        help='Disable checkpoint/train_state saving (phase2.log is still written)')
    return parser.parse_args()


ARGS = _parse_args()


def _as_finite_float(value, name: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric value, got {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _as_non_negative_float(value, name: str) -> float:
    out = _as_finite_float(value, name)
    if out < 0:
        raise ValueError(f"{name} must be >= 0, got {out}")
    return out


def _coerce_finite_float(value, default: float) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float(default)
    return out if math.isfinite(out) else float(default)


def _coerce_non_negative_int(value, default: int = 0) -> int:
    try:
        out = int(value)
    except (TypeError, ValueError):
        return int(default)
    return out if out >= 0 else int(default)


def _json_sanitize_finite(value):
    if isinstance(value, dict):
        return {k: _json_sanitize_finite(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_sanitize_finite(v) for v in value]
    if isinstance(value, tuple):
        return [_json_sanitize_finite(v) for v in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def _validate_args(args):
    stage_order = {'2a': 0, '2b': 1, '2c': 2, '2d': 3}
    if args.phase2_start_stage != 'auto':
        if stage_order[args.phase2_start_stage] > stage_order[args.phase2_stop_stage]:
            raise ValueError("--phase2-start-stage must be <= --phase2-stop-stage")
    for name in (
        "phase2a_epochs",
        "phase2b_epochs",
        "phase2c_epochs",
        "phase2d_epochs",
    ):
        value = getattr(args, name)
        if value is not None and int(value) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be > 0")

    args.phase2_anchor_value_weight = _as_non_negative_float(
        args.phase2_anchor_value_weight, "--phase2-anchor-value-weight",
    )
    args.phase2_anchor_policy_weight = _as_non_negative_float(
        args.phase2_anchor_policy_weight, "--phase2-anchor-policy-weight",
    )
    args.phase2_kl_max_beta = _as_non_negative_float(
        args.phase2_kl_max_beta, "--phase2-kl-max-beta",
    )

    args.loss_norm_alpha = _as_non_negative_float(
        args.loss_norm_alpha, "--loss-norm-alpha",
    )
    if args.loss_norm_alpha > 1.0:
        raise ValueError("--loss-norm-alpha must be <= 1.0")

    args.loss_norm_clip_min = _as_non_negative_float(
        args.loss_norm_clip_min, "--loss-norm-clip-min",
    )
    args.loss_norm_clip_max = _as_non_negative_float(
        args.loss_norm_clip_max, "--loss-norm-clip-max",
    )
    if args.loss_norm_clip_max < args.loss_norm_clip_min:
        raise ValueError("--loss-norm-clip-max must be >= --loss-norm-clip-min")


_validate_args(ARGS)

def signal_handler(signum, frame):
    print(f'\n\n!!! Signal {signum} received — graceful shutdown !!!')
    raise KeyboardInterrupt(f'Signal {signum}')

signal.signal(signal.SIGTERM, signal_handler)
signal.signal(signal.SIGINT, signal_handler)

_PKG_IMPORTS = {
    'python-chess': 'chess',
    'torch-geometric': 'torch_geometric',
    'psutil': 'psutil',
    'gdown': 'gdown',
}
missing_pkgs = [
    pkg for pkg, module_name in _PKG_IMPORTS.items()
    if importlib.util.find_spec(module_name) is None
]
if missing_pkgs:
    print(f'Deps: installing missing packages {missing_pkgs}...', flush=True)
    r = subprocess.run(
        [sys.executable, '-m', 'pip', 'install', '-q'] + missing_pkgs,
        capture_output=True, text=True,
    )
    print('Deps:', 'OK' if r.returncode == 0 else r.stderr[:200], flush=True)
else:
    print('Deps: OK (already installed)', flush=True)

# ================================================================
# 1. Setup Paths
# ================================================================
import os, shutil, json, gc, time, logging
from pathlib import Path

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True,max_split_size_mb:128,garbage_collection_threshold:0.8')

def find_project_root():
    script_dir = Path(__file__).resolve().parent
    for candidate in [script_dir, script_dir.parent]:
        if (candidate / 'chessgnn' / '__init__.py').exists():
            return candidate
    for base in [Path.home(), Path('/workspace'), Path('/root')]:
        for hit in base.rglob('chessgnn/__init__.py'):
            return hit.parent.parent
    raise FileNotFoundError('Khong tim thay chessgnn/ — kiem tra project upload')

PROJECT_ROOT = find_project_root()
def _resolve_project_path(path_value):
    p = Path(path_value)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


CKPT_DIR     = _resolve_project_path(ARGS.checkpoint_dir)
DOWNLOAD_DIR = PROJECT_ROOT / 'downloads'

os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(DOWNLOAD_DIR, exist_ok=True)

root_str = str(PROJECT_ROOT)
if root_str not in sys.path:
    sys.path.insert(0, root_str)
os.chdir(root_str)

LOG_FILE = str(CKPT_DIR / 'phase2.log')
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
# 2. Download PGN tu Google Drive
# ================================================================
import gdown, importlib, re, html as _html

GDRIVE_PGN_FOLDER_ID = '1uovVRKt4iaBBSO00cstpEZT0Ro7g0zBM'
PGN_DOWNLOAD_DIR     = DOWNLOAD_DIR / 'pgn_games'

# ----------------------------------------------------------------
#  Neu ban upload san thu muc PGN len server, set bien nay:
#  PGN_LOCAL_DIR = Path('/workspace/pgn_games')
# ----------------------------------------------------------------
PGN_LOCAL_DIR = Path(ARGS.pgn_dir) if ARGS.pgn_dir else None
if PGN_LOCAL_DIR is not None and not PGN_LOCAL_DIR.is_absolute():
    PGN_LOCAL_DIR = _resolve_project_path(str(PGN_LOCAL_DIR))

if PGN_LOCAL_DIR is not None:
    print(f'PGN local dir (CLI): {PGN_LOCAL_DIR}')

def _find_existing_pgn():
    search_dirs = [
        PGN_LOCAL_DIR,
        DOWNLOAD_DIR / 'pgn_games',
        PROJECT_ROOT / 'pgn_games',
        PROJECT_ROOT / 'data',
        PROJECT_ROOT / 'pgn',
        Path('/workspace/pgn_games'),
        Path('/workspace/pgn'),
        Path('/root/pgn_games'),
    ]
    if ARGS.test_mode:
        # Smoke tests can use the tiny repository fixture when no training PGN
        # directory has been synced yet. Keep this out of full training so a
        # stray test.pgn never masks a missing real dataset.
        search_dirs.append(PROJECT_ROOT)
    for d in search_dirs:
        if d is None or not d.is_dir():
            continue
        found = list(d.rglob('*.pgn'))
        if found:
            print(f'PGN found: {d}  ({len(found)} files)')
            return found
    return []

existing_pgn = _find_existing_pgn()

if existing_pgn:
    total_mb = sum(f.stat().st_size for f in existing_pgn) / 1e6
    print(f'PGN files da co: {len(existing_pgn)} files ({total_mb:.0f} MB) — skip download')
else:
    os.makedirs(PGN_DOWNLOAD_DIR, exist_ok=True)
    print('Upgrading gdown...')
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--upgrade', 'gdown'], capture_output=True)
    importlib.reload(gdown)
    try:
        import gdown.download_folder as _gdf
        importlib.reload(_gdf)
        if hasattr(_gdf, 'FOLDER_CONTENTS_LIMIT'):
            _gdf.FOLDER_CONTENTS_LIMIT = 10_000
    except Exception:
        _gdf = None
    print(f'gdown {gdown.__version__}')

    folder_ok = False
    try:
        gdown.download_folder(id=GDRIVE_PGN_FOLDER_ID, output=str(PGN_DOWNLOAD_DIR), quiet=False, use_cookies=False)
        folder_ok = True
    except Exception as e:
        print(f'download_folder loi: {e}')

    if not folder_ok:
        import requests
        print('Fallback: scrape folder HTML...')
        resp = requests.get(
            f'https://drive.google.com/drive/folders/{GDRIVE_PGN_FOLDER_ID}?hl=en',
            headers={'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) Chrome/120.0.0.0'},
            timeout=30,
        )
        text = _html.unescape(resp.text)
        pairs = re.findall(r'\["([\w-]{20,})",\s*(?:null|"[^"]*"),\s*"([^"]+\.pgn)"', text)
        if not pairs:
            ids   = list(dict.fromkeys(re.findall(r'/file/d/([\w-]{20,})/', text)))
            names = list(dict.fromkeys(re.findall(r'([\w-]+\.pgn)', text)))
            pairs = list(zip(ids, names)) if ids and names else []
        downloaded = 0
        for file_id, file_name in sorted(set(pairs)):
            if not file_name.endswith('.pgn'): continue
            out_path = str(PGN_DOWNLOAD_DIR / file_name)
            if os.path.isfile(out_path): continue
            try:
                if gdown.download(id=file_id, output=out_path, quiet=True, fuzzy=False):
                    downloaded += 1
                    if downloaded % 10 == 0: print(f'  {downloaded}/{len(pairs)} ...')
            except Exception as e2:
                print(f'  FAIL {file_name}: {e2}')
        print(f'Download xong: {downloaded} files')
    pgn_files = sorted(PGN_DOWNLOAD_DIR.rglob('*.pgn'))
    if not pgn_files:
        pgn_files = sorted(DOWNLOAD_DIR.rglob('*.pgn'))

if existing_pgn:
    pgn_files = sorted(existing_pgn)

total_gb = sum(f.stat().st_size for f in pgn_files) / 1e9
print(f'\n=== PGN Files ({len(pgn_files)} files, {total_gb:.2f} GB) ===')
for f in pgn_files[:8]:
    print(f'  {f.name:55s}  {f.stat().st_size/1e6:7.1f} MB')
if len(pgn_files) > 8:
    print(f'  ... va {len(pgn_files)-8} files nua')
pgn_files = [str(f) for f in pgn_files]
if not pgn_files:
    raise RuntimeError('Khong tai duoc file PGN nao!')

# ================================================================
# 2b. Validate PGN headers — auto-detect ELO availability
# ================================================================
import chess, chess.pgn

def _check_pgn_elo(pgn_paths, sample_per_file=5):
    """Read a few games from a few files to check if WhiteElo header exists."""
    n_with_elo = 0
    n_checked = 0
    pgn_logger = logging.getLogger('chess.pgn')
    prev_level = pgn_logger.level
    pgn_logger.setLevel(logging.CRITICAL)
    try:
        for pgn_path in pgn_paths[:5]:
            try:
                with open(pgn_path, encoding='utf-8', errors='ignore') as f:
                    for _ in range(sample_per_file):
                        game = chess.pgn.read_game(f)
                        if game is None:
                            break
                        if getattr(game, 'errors', None):
                            continue
                        n_checked += 1
                        w = game.headers.get('WhiteElo', '?')
                        b = game.headers.get('BlackElo', '?')
                        if w != '?' and b != '?':
                            try:
                                int(w); int(b)
                                n_with_elo += 1
                            except ValueError:
                                pass
            except Exception:
                pass
    finally:
        pgn_logger.setLevel(prev_level)
    return n_checked, n_with_elo

n_checked, n_with_elo = _check_pgn_elo(pgn_files)
print(f'\nPGN validation: {n_with_elo}/{n_checked} games have ELO headers')
if n_checked > 0 and n_with_elo == 0:
    print('  WARNING: No games have ELO headers! Setting MIN_ELO = 0')
    _FORCE_MIN_ELO_ZERO = True
elif n_checked > 0 and n_with_elo < n_checked // 2:
    print(f'  WARNING: Only {n_with_elo}/{n_checked} have ELO. Setting MIN_ELO = 0')
    _FORCE_MIN_ELO_ZERO = True
else:
    _FORCE_MIN_ELO_ZERO = False

# ================================================================
# 3. GPU + Imports (y het Phase 1)
# ================================================================
import psutil
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader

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

def aggressive_cleanup(sync: bool = False):
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        if sync:
            try:
                torch.cuda.synchronize()
            except Exception:
                pass

device  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
gpu_mem = 0
if torch.cuda.is_available():
    gpu_mem  = torch.cuda.get_device_properties(0).total_memory / 1e9
    gpu_name = torch.cuda.get_device_name(0)
    n_gpus   = torch.cuda.device_count()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    # ── Performance: allow reduced-precision fp16 matmul accumulations ──
    # Safe for modern GPUs (RTX 20xx+), gives 5-15% matmul speedup.
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
    # ── Performance: enable cuDNN frontend (heuristic auto-tuner for conv/norm fusions) ──
    if hasattr(torch.backends.cudnn, 'allow_tf32_v2'):
        torch.backends.cudnn.allow_tf32_v2 = True
    print(f'GPU: {gpu_name} x{n_gpus} ({gpu_mem:.1f} GB each)')
else:
    print('WARNING: No GPU!')

USE_AMP = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 7
print(f'AMP: {"on" if USE_AMP else "off"} | PyTorch {torch.__version__} | {device}')

if torch.cuda.is_available():
    try:
        torch.multiprocessing.set_sharing_strategy('file_system')
        print('Torch sharing strategy: file_system')
    except Exception as exc:
        print(f'WARN: could not set torch sharing strategy: {exc}')

mem_report('init')

from chessgnn import ChessGNNModel
from chessgnn.data_pipeline import create_dataloader
from chessgnn.training import (
    TrainConfig,
    Phase2Trainer,
    TrainingOrchestrator,
    load_phase2_stage_checkpoint,
    phase2_stage_checkpoint_name,
)
print('Imports OK')
aggressive_cleanup(sync=True)  # sync only once after imports

# ================================================================
# 4. Configuration — Phase 2
# ================================================================
MAX_GAMES    = int(ARGS.max_games) if ARGS.max_games is not None else 1_000_000
MIN_ELO      = int(ARGS.min_elo) if ARGS.min_elo is not None else 2000
MAX_SEQ_LEN  = int(ARGS.max_seq_len) if ARGS.max_seq_len is not None else 256
MAX_STEPS_PER_EPOCH = int(ARGS.max_steps_per_epoch) if ARGS.max_steps_per_epoch is not None else 0
if MAX_STEPS_PER_EPOCH <= 0:
    MAX_STEPS_PER_EPOCH = 0

TOTAL_EPOCHS            = int(ARGS.epochs) if ARGS.epochs is not None else 50
PHASE2A_EPOCHS          = int(ARGS.phase2a_epochs) if ARGS.phase2a_epochs is not None else 30
PHASE2B_EPOCHS          = int(ARGS.phase2b_epochs) if ARGS.phase2b_epochs is not None else 20
PHASE2C_EPOCHS          = int(ARGS.phase2c_epochs) if ARGS.phase2c_epochs is not None else 15
PHASE2D_EPOCHS          = int(ARGS.phase2d_epochs) if ARGS.phase2d_epochs is not None else 10
LR_VAE                  = 1.5e-4
LR_TRANSITION           = 4.5e-4   # MSE transition (was 3e-3 with NLL → NaN; MSE is stabler)
LR_DIFFUSION            = 4.5e-4
LR_EBM                  = 1.5e-4
GRAD_CLIP               = 1.0
# Loss weights.
KL_WARMUP_EPOCHS        = 10
KL_MAX_BETA             = float(ARGS.phase2_kl_max_beta)
FREEZE_ENCODER_EPOCHS   = 10
# Keep weighted losses balanced so VAE does not dominate by scale.
VAE_WEIGHT              = 1.0
TRANSITION_WEIGHT       = 1.0
DIFFUSION_WEIGHT        = 0.5
EBM_WEIGHT              = 0.3
SAVE_INTERVAL           = 1
LOG_INTERVAL            = 100
if ARGS.log_interval is not None:
    LOG_INTERVAL = max(1, int(ARGS.log_interval))
SAVE_CHECKPOINTS        = not ARGS.no_save_checkpoints

TRAIN_STATE_PATH = str(CKPT_DIR / 'phase2_train_state.json')

if ARGS.test_mode:
    TOTAL_EPOCHS = min(TOTAL_EPOCHS, 2)
    PHASE2A_EPOCHS = min(PHASE2A_EPOCHS, 2)
    PHASE2B_EPOCHS = min(PHASE2B_EPOCHS, 2)
    PHASE2C_EPOCHS = min(PHASE2C_EPOCHS, 2)
    PHASE2D_EPOCHS = min(PHASE2D_EPOCHS, 2)
    MAX_GAMES = min(MAX_GAMES, 2_000)
    print('TEST MODE: epochs<=2, max_games<=2k')

# Auto-detect: override MIN_ELO nếu PGN không có ELO headers
if _FORCE_MIN_ELO_ZERO:
    MIN_ELO = 0

# Default Phase2 profile: match Phase1 model dimensions, and tune only
# batch/accum/worker knobs for VRAM. Loading a Phase1 checkpoint with a
# smaller Phase2 Transformer silently randomizes core temporal weights.
if ARGS.use_phase1_rtx_profile:
    BS, DN, DE, DZ, GL, DH, GA, NW = 32, 192, 96, 384, 6, 640, 4, 16
    _VRAM_TIER = 'forced'
    cfg = f'Forced Phase1-compatible profile ({gpu_mem:.0f}GB)'
else:
    # ── VRAM-aware auto-tuning ──
    if gpu_mem >= 35:
        BS, DN, DE, DZ, GL, DH, GA, NW = 64, 192, 96, 384, 6, 640, 4, 12
        _VRAM_TIER = 'high'
    elif gpu_mem >= 20:
        BS, DN, DE, DZ, GL, DH, GA, NW = 16, 192, 96, 384, 6, 640, 6, 8
        _VRAM_TIER = 'mid'
    elif gpu_mem >= 15:
        BS, DN, DE, DZ, GL, DH, GA, NW = 8, 192, 96, 384, 6, 640, 8, 4
        _VRAM_TIER = 'low'
    else:
        BS, DN, DE, DZ, GL, DH, GA, NW = 4, 160, 80, 320, 4, 512, 8, 2
        _VRAM_TIER = 'min'
    cfg = f'Phase1-compatible default ({gpu_mem:.0f}GB)'

BATCH_SIZE, D_NODE, D_EDGE, D_Z = BS, DN, DE, DZ
N_GNN_LAYERS, D_HIDDEN_POLICY   = GL, DH
GRAD_ACCUM, NUM_WORKERS          = GA, NW
N_HEADS                          = 8
D_S                              = D_Z // 2
D_P                              = D_Z // 4
N_TEMPORAL_LAYERS                = 6
N_TEMPORAL_HEADS                 = 8

def _pre_epoch_key(p):
    for part in p.stem.lower().split('_'):
        if part.startswith('ep'):
            try:
                return int(part[2:])
            except Exception:
                pass
    return None


def _pre_safe_mtime(p):
    try:
        return p.stat().st_mtime
    except Exception:
        return 0.0


def _pre_pick_latest_checkpoint(candidates):
    if not candidates:
        return None

    def _pick_latest_by_mtime(paths):
        return sorted(paths, key=_pre_safe_mtime)[-1] if paths else None

    ep_ckpts = [p for p in candidates if _pre_epoch_key(p) is not None]
    if ep_ckpts:
        return sorted(ep_ckpts, key=lambda p: (_pre_epoch_key(p), _pre_safe_mtime(p)))[-1]

    for marker in ('interrupted', 'final', 'best'):
        picked = _pick_latest_by_mtime([
            p for p in candidates if marker in p.stem.lower()
        ])
        if picked is not None:
            return picked

    return _pick_latest_by_mtime(candidates)


def _pre_pick_phase1_init_checkpoint(candidates):
    if not candidates:
        return None

    def _pick_latest_by_mtime(paths):
        return sorted(paths, key=_pre_safe_mtime)[-1] if paths else None

    for marker in ('final', 'best', 'interrupted'):
        picked = _pick_latest_by_mtime([
            p for p in candidates if marker in p.stem.lower()
        ])
        if picked is not None:
            return picked

    ep_ckpts = [p for p in candidates if _pre_epoch_key(p) is not None]
    if ep_ckpts:
        return sorted(ep_ckpts, key=lambda p: (_pre_epoch_key(p), _pre_safe_mtime(p)))[-1]

    return _pick_latest_by_mtime(candidates)


def _pre_collect_p2_ckpts(root):
    c = []
    for pat in ['v2_phase2_ep*.pt', 'phase2_ep*.pt']:
        c += list(Path(root).rglob(pat))
    for n in [
        'v2_phase2_final.pt', 'phase2_final.pt',
        'v2_phase2_best.pt', 'phase2_best.pt',
        'v2_phase2_interrupted.pt', 'phase2_interrupted.pt',
    ]:
        c += list(Path(root).rglob(n))
    return list(set(c))


def _pre_collect_p1_ckpts(root):
    c = []
    for pat in ['v2_phase1_ep*.pt', 'phase1_ep*.pt']:
        c += list(Path(root).rglob(pat))
    for n in [
        'v2_phase1_final.pt', 'phase1_final.pt',
        'v2_phase1_best.pt', 'phase1_best.pt',
        'v2_phase1_interrupted.pt', 'phase1_interrupted.pt',
    ]:
        c += list(Path(root).rglob(n))
    return list(set(c))


def _preselect_arch_checkpoint():
    if ARGS.checkpoint:
        return _resolve_project_path(ARGS.checkpoint)
    if ARGS.init_from_phase1:
        return _pre_pick_phase1_init_checkpoint(_pre_collect_p1_ckpts(CKPT_DIR))

    p2_ckpt = _pre_pick_latest_checkpoint(_pre_collect_p2_ckpts(CKPT_DIR))
    if p2_ckpt is not None:
        return p2_ckpt
    return _pre_pick_phase1_init_checkpoint(_pre_collect_p1_ckpts(CKPT_DIR))


def _infer_arch_from_checkpoint(path):
    if path is None or not Path(path).is_file():
        return {}
    try:
        ck_arch = torch.load(str(path), weights_only=False, map_location='cpu')
        state = ck_arch.get('model_state_dict', {}) if isinstance(ck_arch, dict) else {}
    except Exception as exc:
        print(f'  WARN: cannot infer architecture from {path}: {exc}')
        return {}

    hints = {'path': Path(path)}
    pos_w = state.get('pos_to_z.0.weight')
    if pos_w is not None and getattr(pos_w, 'dim', lambda: 0)() == 2:
        hints['d_z'] = int(pos_w.shape[0])
        hints['d_node'] = int(pos_w.shape[1])

    edge_w = state.get('gnn_encoder.input_proj.edge_proj.0.weight')
    if edge_w is None:
        edge_w = state.get('game_encoder.gnn.input_proj.edge_proj.0.weight')
    if edge_w is not None and getattr(edge_w, 'dim', lambda: 0)() == 2:
        hints['d_edge'] = int(edge_w.shape[0])

    gnn_layers = []
    gt_layers = []
    for key in state:
        m = re.match(r'gnn_encoder\.layers\.(\d+)\.', key)
        if m:
            gnn_layers.append(int(m.group(1)))
        m = re.match(r'game_transformer\.layers\.(\d+)\.', key)
        if m:
            gt_layers.append(int(m.group(1)))
    if gnn_layers:
        hints['n_gnn_layers'] = max(gnn_layers) + 1
    if gt_layers:
        hints['n_temporal_layers'] = max(gt_layers) + 1

    inv_freq = state.get('game_transformer.rope.inv_freq')
    d_z_hint = hints.get('d_z')
    if inv_freq is not None and d_z_hint:
        denom = 2 * int(inv_freq.numel())
        if denom > 0 and d_z_hint % denom == 0:
            hints['n_temporal_heads'] = d_z_hint // denom

    adv_w = state.get('adversarial.pi_w.net.0.weight')
    if adv_w is not None and getattr(adv_w, 'dim', lambda: 0)() == 2:
        hints['d_hidden_policy'] = int(adv_w.shape[0])

    del ck_arch
    aggressive_cleanup(sync=False)
    return hints


_ARCH_HINTS = _infer_arch_from_checkpoint(_preselect_arch_checkpoint())
if _ARCH_HINTS:
    D_NODE = int(_ARCH_HINTS.get('d_node', D_NODE))
    D_EDGE = int(_ARCH_HINTS.get('d_edge', D_EDGE))
    D_Z = int(_ARCH_HINTS.get('d_z', D_Z))
    N_GNN_LAYERS = int(_ARCH_HINTS.get('n_gnn_layers', N_GNN_LAYERS))
    N_TEMPORAL_LAYERS = int(_ARCH_HINTS.get('n_temporal_layers', N_TEMPORAL_LAYERS))
    N_TEMPORAL_HEADS = int(_ARCH_HINTS.get('n_temporal_heads', N_TEMPORAL_HEADS))
    D_HIDDEN_POLICY = int(_ARCH_HINTS.get('d_hidden_policy', D_HIDDEN_POLICY))
    D_S = D_Z // 2
    D_P = D_Z // 4
    print(
        'Architecture : inferred from '
        f"{_ARCH_HINTS['path'].name} "
        f"(d_node={D_NODE} d_edge={D_EDGE} d_z={D_Z} "
        f"gnn_layers={N_GNN_LAYERS} temporal={N_TEMPORAL_LAYERS}x{N_TEMPORAL_HEADS})"
    )

# ── VRAM-aware diffusion: fewer steps = less activation memory ──
if _VRAM_TIER in ('low', 'min'):
    DIFFUSION_STEPS              = 10    # halved from 20 → saves ~50% diffusion VRAM
else:
    DIFFUSION_STEPS              = 20
N_DIFFUSION_LAYERS               = 4
N_EBM_LAYERS                     = 3
N_EBM_HEADS                      = 4
# ── Gradient checkpointing: trades ~30% compute for ~50% activation VRAM ──
# The #1 VRAM optimization — already built into ChessGNNEncoder & GameTransformer.
USE_GRADIENT_CHECKPOINTING       = True
# ── VAE reconstruction positions: fewer → less decoder VRAM ──
if _VRAM_TIER == 'high':
    PHASE2_RECON_POSITIONS       = 4
elif _VRAM_TIER == 'mid':
    PHASE2_RECON_POSITIONS       = 3
else:
    PHASE2_RECON_POSITIONS       = 2
if ARGS.batch_size is not None:
    BATCH_SIZE = max(1, int(ARGS.batch_size))
CPU_WORKER_MAX = max((os.cpu_count() or 1) - 1, 0)
if ARGS.num_workers is not None:
    NUM_WORKERS = max(0, min(int(ARGS.num_workers), CPU_WORKER_MAX))
else:
    # Default to the maximum practical DataLoader parallelism. The VRAM profile
    # provides a conservative floor, but PGN streaming is usually CPU/I/O bound.
    NUM_WORKERS = max(NUM_WORKERS, CPU_WORKER_MAX)

AVAILABLE_RAM_GB = psutil.virtual_memory().available / 1e9

print(f'\n=== Phase 2 Config ===')
print(f'GPU          : {cfg}')
print(f'VRAM tier    : {_VRAM_TIER}  checkpointing={"on" if USE_GRADIENT_CHECKPOINTING else "off"}')
print(f'Mode         : {ARGS.phase2_mode}  start={ARGS.phase2_start_stage} stop={ARGS.phase2_stop_stage}')
print(f'Games/epoch  : {MAX_GAMES:,}  Min Elo: {MIN_ELO}')
print(f'Model        : d_node={D_NODE} d_edge={D_EDGE} d_z={D_Z} layers={N_GNN_LAYERS}')
print(f'Batch        : {BATCH_SIZE} * accum{GRAD_ACCUM} = eff {BATCH_SIZE*GRAD_ACCUM}')
print(f'Epochs       : {TOTAL_EPOCHS}  AMP={USE_AMP}')
print(f'Stage epochs : 2A={PHASE2A_EPOCHS} 2B={PHASE2B_EPOCHS} 2C={PHASE2C_EPOCHS} 2D={PHASE2D_EPOCHS}')
print(f'Diffusion    : {DIFFUSION_STEPS} steps  recon_positions={PHASE2_RECON_POSITIONS}')
print(f'LR           : vae={LR_VAE} trans={LR_TRANSITION} diff={LR_DIFFUSION} ebm={LR_EBM}')
print(f'KL warmup    : {KL_WARMUP_EPOCHS} epochs  KL max beta={KL_MAX_BETA:.3f}  Freeze encoder: {FREEZE_ENCODER_EPOCHS} epochs')
print(f'Anchor Wts   : value={ARGS.phase2_anchor_value_weight} policy={ARGS.phase2_anchor_policy_weight}')
print(
    'Update ratio : '
    f'vae={max(1, ARGS.update_ratio_vae)} '
    f'trans={max(1, ARGS.update_ratio_transition)} '
    f'diff={max(1, ARGS.update_ratio_diffusion)} '
    f'ebm={max(1, ARGS.update_ratio_ebm)} '
    f'enc={max(1, ARGS.update_ratio_encoder)}'
)
print(
    'Loss norm    : '
    f'enabled={ARGS.loss_norm_enabled} '
    f'alpha={ARGS.loss_norm_alpha} '
    f'clip=[{ARGS.loss_norm_clip_min}, {ARGS.loss_norm_clip_max}]'
)
print(f'Resume Guard : strict={ARGS.strict_resume} max_shape_mismatch={ARGS.max_shape_mismatch}')
print(f'Resume Opts  : reset_phase2_optimizers={ARGS.reset_phase2_optimizers}')
print(f'Init Source  : init_from_phase1={ARGS.init_from_phase1} allow_scratch={ARGS.allow_scratch_phase2}')
print(f'Encoder Grad : receives_vae_grad={ARGS.phase2_encoder_receives_vae_grad} receives_diff_ebm_grad={ARGS.phase2_encoder_receives_diff_ebm_grad}')
print(f'Value Loss   : phase1={not ARGS.phase1_skip_value_loss} phase2={not ARGS.phase2_skip_value_loss} freeze_value_head={ARGS.freeze_value_head}')
print(f'Save Ckpt    : enabled={SAVE_CHECKPOINTS} interval={SAVE_INTERVAL}')
print(f'Phase3 Mods  : {"SKIPPED (VRAM saved)" if ARGS.skip_phase3_modules else "INCLUDED"}')
print(f'PGN files    : {len(pgn_files)}')
print(f'Checkpoints  : {CKPT_DIR}')
est_batches = max(1, MAX_GAMES // max(BATCH_SIZE, 1))
print(f'Est batches  : ~{est_batches:,}/epoch')
if MAX_STEPS_PER_EPOCH > 0:
    print(f'Step cap     : {MAX_STEPS_PER_EPOCH:,}/epoch')
elif est_batches >= 10_000:
    print('WARN: epoch rat dai, nen dat --max-steps-per-epoch de tranh overtrain trong 1 epoch')

# ================================================================
# 5. Build Model + Resume (Phase 1 -> Phase 2)
# ================================================================
model = ChessGNNModel(
    d_node=D_NODE, d_edge=D_EDGE, d_z=D_Z,
    d_s=D_S, d_p=D_P,
    n_heads=N_HEADS,
    n_gnn_layers=N_GNN_LAYERS,
    temporal_window=MAX_SEQ_LEN,
    n_temporal_layers=N_TEMPORAL_LAYERS,
    n_temporal_heads=N_TEMPORAL_HEADS,
    diffusion_steps=DIFFUSION_STEPS,
    n_diffusion_layers=N_DIFFUSION_LAYERS,
    n_ebm_layers=N_EBM_LAYERS,
    n_ebm_heads=N_EBM_HEADS,
    d_hidden_policy=D_HIDDEN_POLICY,
    dropout=0.1,
    use_gradient_checkpointing=USE_GRADIENT_CHECKPOINTING,
    include_phase3_modules=not ARGS.skip_phase3_modules,
)
n_params = sum(p.numel() for p in model.parameters())
print(f'Model: {n_params:,} params  (Phase3 modules: {"included" if not ARGS.skip_phase3_modules else "SKIPPED — VRAM saved"})')

def _epoch_key(p):
    for part in p.stem.lower().split('_'):
        if part.startswith('ep'):
            try:
                return int(part[2:])
            except Exception:
                pass
    return None

def _safe_mtime(p):
    try:
        return p.stat().st_mtime
    except Exception:
        return 0.0

def _pick_latest_checkpoint(candidates):
    if not candidates:
        return None

    def _pick_latest_by_mtime(paths):
        return sorted(paths, key=_safe_mtime)[-1] if paths else None

    # Prefer explicit epoch checkpoints to avoid accidentally resuming from stale
    # final/best files left from a previous run.
    ep_ckpts = [p for p in candidates if _epoch_key(p) is not None]
    if ep_ckpts:
        return sorted(ep_ckpts, key=lambda p: (_epoch_key(p), _safe_mtime(p)))[-1]

    interrupted_ckpts = [p for p in candidates if 'interrupted' in p.stem.lower()]
    picked = _pick_latest_by_mtime(interrupted_ckpts)
    if picked is not None:
        return picked

    final_ckpts = [p for p in candidates if 'final' in p.stem.lower()]
    picked = _pick_latest_by_mtime(final_ckpts)
    if picked is not None:
        return picked

    best_ckpts = [p for p in candidates if 'best' in p.stem.lower()]
    picked = _pick_latest_by_mtime(best_ckpts)
    if picked is not None:
        return picked

    return _pick_latest_by_mtime(candidates)

def _pick_phase1_init_checkpoint(candidates):
    if not candidates:
        return None

    def _pick_latest_by_mtime(paths):
        return sorted(paths, key=_safe_mtime)[-1] if paths else None

    # For Phase1->Phase2 initialization, prefer completed/best supervised
    # weights over an arbitrary latest epoch. Fall back to interrupted/latest
    # epoch when Phase 1 did not finish cleanly.
    for marker in ('final', 'best', 'interrupted'):
        picked = _pick_latest_by_mtime([
            p for p in candidates if marker in p.stem.lower()
        ])
        if picked is not None:
            return picked

    ep_ckpts = [p for p in candidates if _epoch_key(p) is not None]
    if ep_ckpts:
        return sorted(ep_ckpts, key=lambda p: (_epoch_key(p), _safe_mtime(p)))[-1]

    return _pick_latest_by_mtime(candidates)

def _collect_p2_ckpts(root):
    c = []
    for pat in ['v2_phase2_ep*.pt', 'phase2_ep*.pt']:
        c += list(Path(root).rglob(pat))
    for n in [
        'v2_phase2_final.pt', 'phase2_final.pt',
        'v2_phase2_best.pt', 'phase2_best.pt',
        'v2_phase2_interrupted.pt', 'phase2_interrupted.pt',
    ]:
        c += list(Path(root).rglob(n))
    return list(set(c))

def _collect_p1_ckpts(root):
    c = []
    for pat in ['v2_phase1_ep*.pt', 'phase1_ep*.pt']:
        c += list(Path(root).rglob(pat))
    for n in [
        'v2_phase1_final.pt', 'phase1_final.pt',
        'v2_phase1_best.pt', 'phase1_best.pt',
        'v2_phase1_interrupted.pt', 'phase1_interrupted.pt',
    ]:
        c += list(Path(root).rglob(n))
    return list(set(c))

# State
start_epoch   = 0
best_loss     = float('inf')
train_history = []
games_trained = 0
saved_trainer_state = None

# Load train_state.json
ts_path = CKPT_DIR / 'phase2_train_state.json'
if ARGS.phase2_mode == 'split':
    print('Split mode: using staged checkpoints; ignoring phase2_train_state.json')
elif ARGS.init_from_phase1:
    print('Init from Phase1 requested: ignoring Phase2 checkpoints and phase2_train_state.json')
elif ts_path.is_file():
    try:
        ts = json.loads(ts_path.read_text())
    except Exception as e:
        print(f'  WARN: bo qua {ts_path.name} do parse error: {e}')
        ts = {}
    start_epoch = _coerce_non_negative_int(ts.get('epoch', 0), default=0)
    best_loss = _coerce_finite_float(ts.get('best_loss', float('inf')), float('inf'))
    train_history = ts.get('history', [])
    if not isinstance(train_history, list):
        train_history = []
    games_trained = _coerce_non_negative_int(ts.get('games_trained', 0), default=0)
    print(f'Train state: epoch={start_epoch} best_loss={best_loss:.4f} games={games_trained:,}')

if ARGS.phase2_mode == 'split' or ARGS.init_from_phase1:
    start_epoch = 0
    best_loss = float('inf')
    train_history = []
    games_trained = 0

# Try Phase 2 checkpoint first (resume training), unless fresh Phase1 init is requested.
resume_ckpt = None
resume_source = 'phase1'

if ARGS.checkpoint:
    resume_ckpt = _resolve_project_path(ARGS.checkpoint)
    name_l = resume_ckpt.name.lower()
    resume_source = 'phase2' if 'phase2' in name_l else 'phase1'
    print(f'Checkpoint specified: {resume_ckpt}')
elif ARGS.phase2_mode == 'split' or ARGS.init_from_phase1:
    all_p1 = _collect_p1_ckpts(CKPT_DIR)
    resume_ckpt = _pick_phase1_init_checkpoint(all_p1)
    resume_source = 'phase1'
else:
    all_p2 = _collect_p2_ckpts(CKPT_DIR)
    resume_ckpt = _pick_latest_checkpoint(all_p2)
    resume_source = 'phase2'

    # Fallback: Phase 1 checkpoint (start Phase 2 from Phase 1 weights)
    if resume_ckpt is None:
        all_p1 = _collect_p1_ckpts(CKPT_DIR)
        resume_ckpt = _pick_phase1_init_checkpoint(all_p1)
        resume_source = 'phase1'

ck = None
if resume_ckpt and resume_ckpt.is_file():
    print(f'\nLoading ({resume_source}): {resume_ckpt.name} ({resume_ckpt.stat().st_size/1e6:.0f} MB)')
    ck = torch.load(str(resume_ckpt), weights_only=False, map_location='cpu')
    if not isinstance(ck, dict) or 'model_state_dict' not in ck:
        print(f'  WARN: {resume_ckpt.name} bi corrupt (ck={type(ck).__name__}) — bo qua')
        ck = None
        resume_ckpt = None
elif resume_ckpt:
    print(f'WARN: checkpoint not found: {resume_ckpt} — train tu scratch')
if resume_ckpt and ck is not None:
    ck_phase = ck.get('phase') if isinstance(ck, dict) else None
    if ck_phase == 2:
        resume_source = 'phase2'
    elif ck_phase in (0, 1):
        resume_source = 'phase1'

    # Filter state_dict parameters due to architecture resizing
    phase1_core_prefixes = (
        'gnn_encoder.',
        'game_encoder.',
        'pos_to_z.',
        'game_transformer.',
        'square_cross_attn.',
        'value_head.',
        'policy_head.',
    )
    state_dict = ck['model_state_dict']
    cur_state = model.state_dict()
    filtered_dict = {}
    shape_mismatch_keys = []
    derived_schedule_keys = []
    for k, v in state_dict.items():
        # Diffusion schedule buffers are deterministic from diffusion_steps.
        # When Phase 2 uses a VRAM-tuned diffusion_steps value different from
        # the checkpoint, these buffers should be regenerated from the current
        # model config instead of restored from the checkpoint.
        if k.startswith('diffusion.schedule.'):
            derived_schedule_keys.append(k)
            continue
        if k in cur_state and cur_state[k].shape != v.shape:
            shape_mismatch_keys.append(k)
            print(f'  WARN: Skipping {k} due to shape mismatch: ckpt {v.shape} != model {cur_state[k].shape}')
            continue
        filtered_dict[k] = v

    miss, unexp = model.load_state_dict(filtered_dict, strict=False)
    shape_mismatch_count = len(shape_mismatch_keys)
    matched_keys = sum(1 for k in filtered_dict if k in cur_state)
    if shape_mismatch_count:
        print(f'  shape_mismatch={shape_mismatch_count}')
    if derived_schedule_keys:
        print(
            f'  info: skipped {len(derived_schedule_keys)} diffusion schedule buffers '
            f'(reinitialized for current diffusion_steps)'
        )
    print(
        f'  load summary: matched={matched_keys}/{len(cur_state)} '
        f'shape_mismatch={shape_mismatch_count} '
        f'missing={len(miss)} unexpected={len(unexp)}'
    )

    phase1_shape_mismatch = [
        k for k in shape_mismatch_keys if k.startswith(phase1_core_prefixes)
    ]
    phase1_missing = [k for k in miss if k.startswith(phase1_core_prefixes)]
    phase1_unexpected = [k for k in unexp if k.startswith(phase1_core_prefixes)]
    if resume_source == 'phase1':
        phase1_total = sum(1 for k in cur_state if k.startswith(phase1_core_prefixes))
        phase1_loaded = sum(
            1
            for k in filtered_dict
            if k in cur_state and k.startswith(phase1_core_prefixes)
        )
        print(f'  phase1 core: loaded={phase1_loaded}/{phase1_total}')
        if phase1_shape_mismatch or phase1_missing or phase1_unexpected:
            detail_parts = []
            if phase1_shape_mismatch:
                detail_parts.append(
                    'phase1_shape_mismatch='
                    + ', '.join(phase1_shape_mismatch[:8])
                )
            if phase1_missing:
                detail_parts.append(
                    'phase1_missing=' + ', '.join(phase1_missing[:8])
                )
            if phase1_unexpected:
                detail_parts.append(
                    'phase1_unexpected=' + ', '.join(phase1_unexpected[:8])
                )
            raise RuntimeError(
                'Phase 1 core checkpoint compatibility failed: '
                + ' | '.join(detail_parts)
            )

    if ARGS.max_shape_mismatch is not None and shape_mismatch_count > ARGS.max_shape_mismatch:
        raise RuntimeError(
            f'Resume aborted: shape mismatch count {shape_mismatch_count} exceeds '
            f'--max-shape-mismatch={ARGS.max_shape_mismatch}'
        )

    if ARGS.strict_resume:
        strict_issues = []
        if resume_source == 'phase1':
            if phase1_shape_mismatch:
                strict_issues.append(f'phase1_shape_mismatch={len(phase1_shape_mismatch)}')
            if phase1_missing:
                strict_issues.append(f'phase1_missing={len(phase1_missing)}')
            if phase1_unexpected:
                strict_issues.append(f'phase1_unexpected={len(phase1_unexpected)}')
        else:
            if shape_mismatch_count > 0:
                strict_issues.append(f'shape_mismatch={shape_mismatch_count}')
            if miss:
                strict_issues.append(f'missing={len(miss)}')
            if unexp:
                strict_issues.append(f'unexpected={len(unexp)}')
        if strict_issues:
            raise RuntimeError(
                'Strict resume aborted due to key mismatch: ' + ', '.join(strict_issues)
            )

    ck_ep = ck.get('epoch', 0)
    ck_m  = ck.get('metrics', {})
    if resume_source == 'phase2':
        if start_epoch > ck_ep:
            print(
                f'  WARN: train_state epoch={start_epoch} > ckpt epoch={ck_ep}; '
                'using checkpoint epoch to avoid skipping updates'
            )
        start_epoch = ck_ep
        if len(train_history) > start_epoch:
            train_history = train_history[:start_epoch]
            if train_history:
                games_trained = int(train_history[-1].get('games_cumulative', games_trained))
            else:
                games_trained = 0
        ck_loss = _coerce_finite_float(ck_m.get('loss', float('inf')), float('inf'))
        best_loss = min(best_loss, ck_loss)
        saved_trainer_state = {}
        trainer_state_blob = ck.get('trainer_state') if isinstance(ck.get('trainer_state'), dict) else ck
        legacy_state_map = {
            'opt_vae': 'opt_vae_state_dict',
            'opt_transition': 'opt_transition_state_dict',
            'opt_diffusion': 'opt_diffusion_state_dict',
            'opt_ebm': 'opt_ebm_state_dict',
            'opt_encoder': 'opt_encoder_state_dict',
            'scaler': 'scaler_state_dict',
        }
        for key in (
            'opt_vae', 'opt_transition', 'opt_diffusion',
            'opt_ebm', 'opt_encoder',
            'sched_vae', 'sched_transition', 'sched_diffusion',
            'sched_ebm', 'sched_encoder',
            'scaler', 'step_count', 'recon_ema', 'loss_ema', 'opt_update_event',
        ):
            value = trainer_state_blob.get(key)
            if value is None and key in legacy_state_map:
                value = ck.get(legacy_state_map[key])
            if value is not None:
                saved_trainer_state[key] = value
    else:
        # Phase1->Phase2 init: reset phase2 progress and optimizer state.
        start_epoch = 0
        best_loss = float('inf')
        train_history = []
        games_trained = 0
    print(f'  source={resume_source} epoch={ck_ep}  loss={ck_m.get("loss","?")!r}')
    print(f'  full_opt_state={"opt_vae" in (saved_trainer_state or {})}')
    if miss:  print(f'  missing {len(miss)} keys (new modules — OK)')
    if unexp: print(f'  unexpected {len(unexp)} keys')
    setattr(model, '_phase2_launcher_init_source', resume_source)
    setattr(model, '_phase2_launcher_init_checkpoint', str(resume_ckpt))
    del ck; aggressive_cleanup(sync=False)
else:
    start_epoch = 0
    best_loss = float('inf')
    train_history = []
    games_trained = 0
    print('WARN: Khong co checkpoint — train tu scratch')
    print('')
    print('  ╔══════════════════════════════════════════════════════════════╗')
    print('  ║  ⚠️  NO Phase 1 CHECKPOINT — training Phase 2 from scratch  ║')
    print('  ║                                                              ║')
    print('  ║  Consequences:                                               ║')
    print('  ║  • Encoder is RANDOM (never pre-trained)                     ║')
    print('  ║  • Encoder frozen for first 10 epochs, then unfrozen BUT     ║')
    print('  ║    receives ZERO gradient (detach_vae=True by default)       ║')
    print('  ║  • Value head (anchor_value) will NOT learn — stays ~1.0    ║')
    print('  ║  • Policy head learns only from frozen random features      ║')
    print('  ║                                                              ║')
    print('  ║  RECOMMENDED: run Phase 1 first, or set:                     ║')
    print('  ║    --phase2-encoder-receives-vae-grad                        ║')
    print('  ╚══════════════════════════════════════════════════════════════╝')
    print('')
    has_split_resume = False
    if ARGS.phase2_mode == 'split' and not ARGS.init_from_phase1:
        has_split_resume = any(
            (CKPT_DIR / phase2_stage_checkpoint_name(stage, final=True)).is_file()
            for stage in ('2a', '2b', '2c', '2d')
        )
    if not ARGS.allow_scratch_phase2 and not has_split_resume:
        raise RuntimeError(
            'No usable Phase 1/Phase 2 checkpoint found. '
            'Run Phase 1 first or pass --checkpoint / --checkpoint-dir. '
            'Use --allow-scratch-phase2 only for intentional debugging.'
        )

# ── Aggressive cleanup before moving model to GPU ──
# The 230MB checkpoint leaves CPU-side tensor refs; clear them and
# synchronise CUDA to avoid fragmentation during the big .to() call.
aggressive_cleanup(sync=True)
mem_report('pre-gpu')

model.to(device)
print(f'Model on {device}')
mem_report('model loaded')

# ── torch.compile (optional, controlled by --compile flag) ──
if ARGS.compile and hasattr(torch, 'compile'):
    compile_mode = ARGS.compile_mode
    print(f'torch.compile: mode={compile_mode} ...')
    _compile_opts = {'mode': compile_mode} if compile_mode != 'default' else {}
    try:
        # Compile the three heaviest sub-modules independently.
        # Individual compilation avoids recompilation cascades when one
        # module's output shape changes (important for GNN with variable edges).
        model.game_encoder.gnn = torch.compile(
            model.game_encoder.gnn, **_compile_opts,
        )
        model.game_transformer = torch.compile(
            model.game_transformer, **_compile_opts,
        )
        model.vae_decoder = torch.compile(
            model.vae_decoder, **_compile_opts,
        )
        if not ARGS.no_compile_diffusion:
            model.diffusion = torch.compile(
                model.diffusion, **_compile_opts,
            )
        print(f'  Compiled: gnn, transformer, vae_decoder'
              f'{", diffusion" if not ARGS.no_compile_diffusion else ""}')
        # Warm-up: run a dummy forward to trigger compilation now (not during
        # the first real training step).
        print('  Warming up compiled modules (one-time overhead)...')
        with torch.no_grad():
            # Use correct raw feature dimensions for GNN input
            from chessgnn.graph_representation import D_RAW_NODE, D_RAW_EDGE, NUM_EDGE_TYPES
            _dummy_nodes = torch.randn(2, 64, D_RAW_NODE, device=device)
            _dummy_edges = torch.randn(10, D_RAW_EDGE, device=device)
            _dummy_ei = torch.randint(0, 128, (2, 10), device=device)
            _dummy_et = torch.randint(0, NUM_EDGE_TYPES, (10,), device=device)
            _dummy_z = torch.randn(2, 4, D_Z, device=device)
            _dummy_mask = torch.ones(2, 4, dtype=torch.bool, device=device)
            # Warm GNN
            try:
                _ = model.game_encoder.gnn.encode(
                    _dummy_nodes, _dummy_edges, _dummy_ei, _dummy_et,
                )
            except Exception:
                pass
            # Warm transformer
            try:
                _ = model.game_transformer(_dummy_z, attention_mask=_dummy_mask, is_causal=True)
            except Exception:
                pass
            # Warm VAE decoder
            try:
                _ = model.vae_decoder(_dummy_z[:1].reshape(2, D_Z))
            except Exception:
                pass
            if not ARGS.no_compile_diffusion:
                try:
                    _h_node = torch.randn(2, 64, D_NODE, device=device)
                    _h_edge = torch.randn(5, D_EDGE, device=device)
                    _e_idx = torch.randint(0, 128, (2, 5), device=device)
                    _ = model.diffusion.training_loss(_h_node, _h_edge, _e_idx, _dummy_z[:1])
                except Exception:
                    pass
        del _dummy_nodes, _dummy_edges, _dummy_ei, _dummy_et, _dummy_z, _dummy_mask
        aggressive_cleanup(sync=True)
        print('  Warm-up complete.')
    except Exception as e:
        print(f'  WARN: torch.compile setup failed: {e}')
        print('  Continuing without compilation.')
else:
    print('torch.compile: disabled (use --compile to enable)')
mem_report('compile done')

if ARGS.phase2_mode == 'joint' and start_epoch >= TOTAL_EPOCHS:
    print(f'Phase 2 DONE ({start_epoch}/{TOTAL_EPOCHS}). Tang TOTAL_EPOCHS de train them.')
    sys.exit(0)

if ARGS.phase2_mode == 'split':
    print(
        f'\nPlan: split Phase 2 {ARGS.phase2_start_stage} -> {ARGS.phase2_stop_stage} '
        f'(2A={PHASE2A_EPOCHS}, 2B={PHASE2B_EPOCHS}, '
        f'2C={PHASE2C_EPOCHS}, 2D={PHASE2D_EPOCHS})'
    )
else:
    print(f'\nPlan: epoch {start_epoch+1} -> {TOTAL_EPOCHS}  (best loss={best_loss:.4f})')

# ================================================================
# 6. DataLoader (y het Phase 1)
# ================================================================
STREAMING_DATA = True
PIN_MEMORY = device.type == 'cuda'
PREFETCH_FACTOR = 2 if STREAMING_DATA else 2

if STREAMING_DATA:
    if AVAILABLE_RAM_GB < 8:
        NUM_WORKERS = min(NUM_WORKERS, 1)
        PIN_MEMORY = False
        PREFETCH_FACTOR = 1
    elif AVAILABLE_RAM_GB < 12:
        NUM_WORKERS = min(NUM_WORKERS, 2)
        PIN_MEMORY = False
        PREFETCH_FACTOR = 1
    elif AVAILABLE_RAM_GB < 20:
        NUM_WORKERS = min(NUM_WORKERS, 4)
        PREFETCH_FACTOR = 1
    else:
        NUM_WORKERS = min(NUM_WORKERS, CPU_WORKER_MAX)
        PREFETCH_FACTOR = 2

print(
    f'Auto-tune    : available RAM {AVAILABLE_RAM_GB:.1f}GB '
    f'cpu_worker_max={CPU_WORKER_MAX} -> workers={NUM_WORKERS}, '
    f'pin_memory={PIN_MEMORY}, prefetch={PREFETCH_FACTOR}'
)

train_loader = create_dataloader(
    pgn_paths=pgn_files,
    batch_size=BATCH_SIZE,
    num_workers=NUM_WORKERS,
    temporal_window=MAX_SEQ_LEN,
    phase='world_model',
    streaming=STREAMING_DATA,
    pin_memory=PIN_MEMORY,
    persistent_workers=NUM_WORKERS > 0,
    prefetch_factor=PREFETCH_FACTOR,
    min_elo=MIN_ELO,
    max_games=MAX_GAMES,
)
print(
    f'DataLoader OK: {len(pgn_files)} PGN files | batch={BATCH_SIZE} | workers={NUM_WORKERS} '
    f'| window={MAX_SEQ_LEN} | phase=world_model | streaming={STREAMING_DATA} '
    f'| pin_memory={PIN_MEMORY} | prefetch={PREFETCH_FACTOR} '
    f'| ~{MAX_GAMES//BATCH_SIZE:,} batches/epoch'
)

# ================================================================
# 7. Training Loop — Hook into robust Phase2Trainer
# ================================================================

# Put local variables into a TrainConfig
config = TrainConfig(
    device=str(device),
    use_amp=USE_AMP,
    checkpoint_dir=str(CKPT_DIR),
    gradient_accum_steps=GRAD_ACCUM,
    log_interval=LOG_INTERVAL,
    save_interval=SAVE_INTERVAL,

    # Phase 2 specifics
    phase2_epochs=TOTAL_EPOCHS,
    phase2_split_enabled=ARGS.phase2_mode == 'split',
    phase2a_max_epochs=PHASE2A_EPOCHS,
    phase2b_max_epochs=PHASE2B_EPOCHS,
    phase2c_max_epochs=PHASE2C_EPOCHS,
    phase2d_epochs=PHASE2D_EPOCHS,
    phase2_batch_size=BATCH_SIZE,
    phase2_kl_warmup=KL_WARMUP_EPOCHS,
    phase2_kl_max_beta=KL_MAX_BETA,
    phase2_freeze_encoder_epochs=FREEZE_ENCODER_EPOCHS,
    phase2_grad_clip=GRAD_CLIP,
    phase2_max_steps_per_epoch=MAX_STEPS_PER_EPOCH,
    
    # LR Settings
    phase2_lr_vae=LR_VAE,
    phase2_lr_transition=LR_TRANSITION,
    phase2_lr_diffusion=LR_DIFFUSION,
    phase2_lr_ebm=LR_EBM,
    phase2c_lr=(
        float(ARGS.phase2c_lr)
        if ARGS.phase2c_lr is not None
        else TrainConfig.phase2c_lr
    ),
    
    # Loss Weights
    phase2_vae_weight=VAE_WEIGHT,
    phase2_transition_weight=TRANSITION_WEIGHT,
    phase2_diffusion_weight=DIFFUSION_WEIGHT,
    phase2_diffusion_policy_consistency_weight=(
        float(ARGS.phase2_diffusion_policy_consistency_weight)
    ),
    phase2_ebm_weight=EBM_WEIGHT,
    phase2_value_z_weight=1.5,  # moderate emphasis on VAE value head (was 10.0 — too dominant vs anchor=0.25)
    phase2_recon_positions=PHASE2_RECON_POSITIONS,
    phase2_anchor_value_weight=ARGS.phase2_anchor_value_weight,
    phase2_anchor_policy_weight=ARGS.phase2_anchor_policy_weight,

    # Phase 1-2 Integration Fixes
    phase2_policy_z_weight=1.0,                     # Train policy_head_z
    phase2_encoder_receives_vae_grad=ARGS.phase2_encoder_receives_vae_grad,
    phase2_encoder_receives_diff_ebm_grad=ARGS.phase2_encoder_receives_diff_ebm_grad,
    phase2_transition_use_mu_target=True,           # Use deterministic mu for transition
    # Update ratio controls
    phase2_update_ratio_vae=max(1, ARGS.update_ratio_vae),
    phase2_update_ratio_transition=max(1, ARGS.update_ratio_transition),
    phase2_update_ratio_diffusion=max(1, ARGS.update_ratio_diffusion),
    phase2_update_ratio_ebm=max(1, ARGS.update_ratio_ebm),
    phase2_update_ratio_encoder=max(1, ARGS.update_ratio_encoder),
    # EMA loss normalization
    phase2_loss_norm_enabled=ARGS.loss_norm_enabled,
    phase2_loss_norm_alpha=ARGS.loss_norm_alpha,
    phase2_loss_norm_clip_min=ARGS.loss_norm_clip_min,
    phase2_loss_norm_clip_max=ARGS.loss_norm_clip_max,

    # Value loss control (for distillation workflows)
    phase1_use_value_loss=not ARGS.phase1_skip_value_loss,
    phase2_use_value_loss=not ARGS.phase2_skip_value_loss,
    freeze_value_head=ARGS.freeze_value_head,

    # ── Performance tuning ──
    phase2_empty_cache_interval=64,  # empty_cache every 64 optimizer steps (was 16)
)

def _checkpoint_matches_current_model(path: Path) -> bool:
    try:
        ckpt = torch.load(str(path), weights_only=False, map_location='cpu')
        state = ckpt.get('model_state_dict', {}) if isinstance(ckpt, dict) else {}
    except Exception as exc:
        print(f'  WARN: cannot inspect checkpoint {path.name}: {exc}', flush=True)
        return False
    cur_state = model.state_dict()
    mismatched = [
        key for key, value in state.items()
        if key in cur_state
        and not key.startswith('diffusion.schedule.')
        and cur_state[key].shape != value.shape
    ]
    if mismatched:
        print(
            f'  WARN: checkpoint {path.name} incompatible with current model; '
            f'ignoring it for auto-skip (shape_mismatch={len(mismatched)}, '
            f'first={mismatched[0]})',
            flush=True,
        )
    del ckpt
    return not mismatched

def _run_split_phase2():
    stage_order = ('2a', '2b', '2c', '2d')
    start_idx = 0 if ARGS.phase2_start_stage == 'auto' else stage_order.index(ARGS.phase2_start_stage)
    stop_idx = stage_order.index(ARGS.phase2_stop_stage)
    if start_idx > stop_idx:
        raise RuntimeError('--phase2-start-stage must be <= --phase2-stop-stage')

    selected_stages = stage_order[start_idx:stop_idx + 1]
    if ARGS.no_save_checkpoints:
        print(
            'WARN: --no-save-checkpoints is ignored in split mode; '
            'stage checkpoints are required for 2A->2B->2C->2D resume.',
            flush=True,
        )
    if resume_source == 'phase2' and saved_trainer_state:
        print('WARN: legacy joint trainer state is ignored in split mode.', flush=True)

    print(f'\n{"="*60}', flush=True)
    print('  Phase 2 Split Pipeline', flush=True)
    print(f'  Stages: {" -> ".join(s.upper() for s in selected_stages)}', flush=True)
    print(f'  Checkpoints: {CKPT_DIR}', flush=True)
    print(f'  GPU={gpu_mem:.0f}GB  batch={BATCH_SIZE}  accum={GRAD_ACCUM}', flush=True)
    print(f'  AMP={USE_AMP}  workers={NUM_WORKERS}  log_interval={LOG_INTERVAL}', flush=True)
    if MAX_STEPS_PER_EPOCH > 0:
        print(f'  Step cap: {MAX_STEPS_PER_EPOCH} valid steps/epoch', flush=True)
    print(f'{"="*60}', flush=True)

    t_split = time.time()
    history = []
    orchestrator = TrainingOrchestrator(model, config)
    try:
        for stage in selected_stages:
            final_path = CKPT_DIR / phase2_stage_checkpoint_name(stage, final=True)
            if final_path.is_file():
                if not _checkpoint_matches_current_model(final_path):
                    print(
                        f'\nStage {stage.upper()}: existing checkpoint is incompatible; retraining stage.',
                        flush=True,
                    )
                    aggressive_cleanup(sync=False)
                else:
                    print(
                        f'\nStage {stage.upper()}: checkpoint exists ({final_path.name}); skipping.',
                        flush=True,
                    )
                    load_phase2_stage_checkpoint(model, final_path, strict=False)
                    continue

            t_stage = time.time()
            history.extend(orchestrator._run_phase2_stage_isolated(stage, train_loader))
            print(
                f'  Stage {stage.upper()} done in {(time.time() - t_stage) / 60:.1f} min',
                flush=True,
            )
            mem_report(f'{stage.upper()} done')
    except KeyboardInterrupt:
        print('\n!!! INTERRUPTED split Phase 2 !!!', flush=True)
        raise
    finally:
        model.to(device)
        aggressive_cleanup(sync=False)

    final_stage = selected_stages[-1]
    final_path = CKPT_DIR / phase2_stage_checkpoint_name(final_stage, final=True)
    if final_path.is_file():
        load_phase2_stage_checkpoint(model, final_path, strict=False)
        print(f'  Loaded final selected stage checkpoint: {final_path.name}', flush=True)

    t_total = (time.time() - t_split) / 60
    print(f'\n{"="*60}', flush=True)
    print(
        f'  DONE split Phase 2 through {final_stage.upper()} '
        f'epochs=2A:{PHASE2A_EPOCHS} 2B:{PHASE2B_EPOCHS} '
        f'2C:{PHASE2C_EPOCHS} 2D:{PHASE2D_EPOCHS} '
        f'history_items={len(history)} time={t_total:.1f}min',
        flush=True,
    )
    print(f'{"="*60}', flush=True)
    mem_report('final')


if ARGS.phase2_mode == 'split':
    _run_split_phase2()
    sys.exit(0)

trainer = Phase2Trainer(model, config)

# Prepare trainer state for load if resuming
if resume_source == 'phase2' and saved_trainer_state:
    if ARGS.reset_phase2_optimizers:
        print('Trainer state restore skipped (--reset-phase2-optimizers).')
    else:
        trainer.load_state_dict(saved_trainer_state)
        restored = ', '.join(sorted(saved_trainer_state.keys()))
        print(f'Trainer state restored ({restored}).')

saved_trainer_state = None
aggressive_cleanup(sync=False)

t_session = time.time()
fs = None

mem_report('start')
print(f'\n{"="*60}')
print(f'  Phase 2  epoch {start_epoch+1} -> {TOTAL_EPOCHS}')
print(f'  GPU={gpu_mem:.0f}GB  batch={BATCH_SIZE}  accum={GRAD_ACCUM}')
print(f'  AMP={USE_AMP}  clip={GRAD_CLIP}  workers={NUM_WORKERS}')
print(f'  Freeze encoder: first {FREEZE_ENCODER_EPOCHS} epochs')
print(f'  KL warmup: {KL_WARMUP_EPOCHS} epochs')
if MAX_STEPS_PER_EPOCH > 0:
    print(f'  Step cap: {MAX_STEPS_PER_EPOCH} valid steps/epoch')
print(f'  log_file={LOG_FILE}')
print(f'{"="*60}')

try:
    for epoch in range(start_epoch + 1, TOTAL_EPOCHS + 1):
        t_ep = time.time()
        metrics = trainer.train_epoch(
            train_loader,
            epoch,
            max_steps=MAX_STEPS_PER_EPOCH if MAX_STEPS_PER_EPOCH > 0 else None,
        )
        
        el  = time.time() - t_ep
        loss = _coerce_finite_float(metrics.get("loss", float('nan')), float('nan'))
        games_trained += metrics.get("n_steps", 0) * BATCH_SIZE
        valid_epoch = math.isfinite(loss) and metrics.get("n_steps", 0) > 0
        if not valid_epoch:
            print('  -> WARN: invalid epoch metrics (NaN loss or zero steps); skip BEST update', flush=True)
        
        # Format similar to old save logic to maintain compatibility
        em = {
            'epoch': epoch, 'loss': loss,
            'vae': metrics.get("vae", 0), 'kl': metrics.get("kl", 0), 'recon': metrics.get("recon", 0),
            'value_z': metrics.get("value_z", 0), 'policy_z': metrics.get("policy_z", 0),
            'anchor_value': metrics.get("anchor_value", 0), 'anchor_policy': metrics.get("anchor_policy", 0),
            'transition': metrics.get("transition", 0), 'diffusion': metrics.get("diffusion", 0),
            'ebm': metrics.get("ebm", 0), 'ebm_gap': metrics.get("ebm_gap", 0),
            'beta': metrics.get("beta", 0),
            'time_s': el, 'n_steps': metrics.get("n_steps", 0),
            'games_cumulative': games_trained,
            'freeze_encoder': epoch <= FREEZE_ENCODER_EPOCHS,
            'step_cap': MAX_STEPS_PER_EPOCH,
            'hit_step_cap': bool(metrics.get("hit_max_steps", False)),
        }
        for k, v in metrics.items():
            if k.startswith('opt_') or k.startswith('loss_ema_'):
                em[k] = v
        train_history.append(em)

        summary = (f'\n  E{epoch:02d}/{TOTAL_EPOCHS} ({el:.0f}s)'
                   f' loss={loss:.4f}'
                   f' vae={metrics.get("vae", 0):.4f} trans={metrics.get("transition", 0):.4f}'
                   f' diff={metrics.get("diffusion", 0):.4f} ebm={metrics.get("ebm", 0):.4f}'
                   f' policy_z={metrics.get("policy_z", 0):.4f}'
                   f' anchor_v={metrics.get("anchor_value", 0):.4f}'
                   f' anchor_p={metrics.get("anchor_policy", 0):.4f}'
                   f' opt_succ={metrics.get("opt_vae_success_rate", 0):.2f}/'
                   f'{metrics.get("opt_transition_success_rate", 0):.2f}/'
                   f'{metrics.get("opt_diffusion_success_rate", 0):.2f}/'
                   f'{metrics.get("opt_ebm_success_rate", 0):.2f}'
                   f' beta={metrics.get("beta", 0):.4f}')
        if epoch <= FREEZE_ENCODER_EPOCHS:
            summary += ' [encoder frozen]'
        if metrics.get("hit_max_steps", False):
            summary += ' [step-cap reached]'
        print(summary, flush=True)
        mem_report(f'E{epoch}')

        fs = {'epoch': epoch, 'phase': 2, 'metrics': em}
        if SAVE_CHECKPOINTS:
            fs['model_state_dict'] = model.state_dict()
            fs.update(trainer.state_dict())

        if valid_epoch and loss < best_loss:
            best_loss = loss
            if SAVE_CHECKPOINTS:
                torch.save(fs, str(CKPT_DIR / 'v2_phase2_best.pt'))
                print(f'  -> BEST loss={best_loss:.4f}', flush=True)
            else:
                print(f'  -> BEST loss={best_loss:.4f} [no-save]', flush=True)

        if SAVE_CHECKPOINTS and epoch % SAVE_INTERVAL == 0:
            fn = f'v2_phase2_ep{epoch:03d}.pt'
            torch.save(fs, str(CKPT_DIR / fn))
            print(f'  -> {fn}', flush=True)

        if SAVE_CHECKPOINTS:
            train_state_payload = {
                'epoch': epoch, 'best_loss': float(best_loss),
                'games_trained': games_trained, 'history': train_history,
                'config': {'total_epochs': TOTAL_EPOCHS, 'max_games': MAX_GAMES,
                           'batch': BATCH_SIZE, 'lr_vae': LR_VAE,
                           'lr_transition': LR_TRANSITION, 'lr_diffusion': LR_DIFFUSION,
                           'lr_ebm': LR_EBM, 'kl_warmup': KL_WARMUP_EPOCHS,
                           'kl_max_beta': KL_MAX_BETA,
                           'freeze_encoder': FREEZE_ENCODER_EPOCHS,
                           'max_steps_per_epoch': MAX_STEPS_PER_EPOCH,
                           'anchor_value_weight': ARGS.phase2_anchor_value_weight,
                           'anchor_policy_weight': ARGS.phase2_anchor_policy_weight,
                           'update_ratio_vae': max(1, ARGS.update_ratio_vae),
                           'update_ratio_transition': max(1, ARGS.update_ratio_transition),
                           'update_ratio_diffusion': max(1, ARGS.update_ratio_diffusion),
                           'update_ratio_ebm': max(1, ARGS.update_ratio_ebm),
                           'update_ratio_encoder': max(1, ARGS.update_ratio_encoder),
                           'loss_norm_enabled': ARGS.loss_norm_enabled,
                           'loss_norm_alpha': ARGS.loss_norm_alpha,
                            'loss_norm_clip_min': ARGS.loss_norm_clip_min,
                            'loss_norm_clip_max': ARGS.loss_norm_clip_max,
                            'encoder_receives_vae_grad': ARGS.phase2_encoder_receives_vae_grad,
                            'encoder_receives_diff_ebm_grad': ARGS.phase2_encoder_receives_diff_ebm_grad,
                            'n_pgn': len(pgn_files)},
            }
            Path(TRAIN_STATE_PATH).write_text(
                json.dumps(_json_sanitize_finite(train_state_payload), indent=2, allow_nan=False)
            )

            # Disk cleanup: giu < 15 GB
            ckpt_gb = sum(f.stat().st_size for f in CKPT_DIR.glob('*.pt')) / 1e9
            if ckpt_gb > 15:
                old_eps = sorted(CKPT_DIR.glob('v2_phase2_ep*.pt'), key=_epoch_key)
                while len(old_eps) > 3 and ckpt_gb > 12:
                    victim = old_eps.pop(0)
                    gb = victim.stat().st_size / 1e9
                    victim.unlink()
                    ckpt_gb -= gb
                    print(f'  -> xoa {victim.name} (-{gb:.1f}GB)', flush=True)

        aggressive_cleanup(sync=False)  # avoid sync overhead during training

except KeyboardInterrupt:
    print(f'\n!!! INTERRUPTED !!!', flush=True)
    if SAVE_CHECKPOINTS:
        emergency = {
            'epoch':                       fs['epoch'] if fs else start_epoch,
            'phase':                       2,
            'model_state_dict':            model.state_dict(),
            'metrics':                     fs['metrics'] if fs else {},
        }
        emergency.update(trainer.state_dict())
        torch.save(emergency, str(CKPT_DIR / 'v2_phase2_interrupted.pt'))
        print(f'  -> Saved v2_phase2_interrupted.pt (epoch {emergency["epoch"]})', flush=True)
    else:
        print('  -> No interrupted checkpoint saved (--no-save-checkpoints)', flush=True)
else:
    if SAVE_CHECKPOINTS:
        torch.save(fs, str(CKPT_DIR / 'v2_phase2_final.pt'))
    else:
        print('  -> No final checkpoint saved (--no-save-checkpoints)', flush=True)
    t_total = (time.time() - t_session) / 60
    print(f'\n{"="*60}', flush=True)
    print(f'  DONE! epochs={start_epoch+1}->{TOTAL_EPOCHS}'
          f'  best_loss={best_loss:.4f}'
          f'  games={games_trained:,}'
          f'  time={t_total:.0f}min', flush=True)
    print(f'{"="*60}', flush=True)
    mem_report('final')
