#!/usr/bin/env python3
"""
ChessGNN Phase 1 Training — VastAI
Logic y het Phase1Trainer trong chessgnn/training.py, chi khac:
  - nohup / tmux support
  - Signal handler graceful shutdown
  - Auto-detect project root + PGN search
  - RTX 5080 config
  - Single optimizer (AdamW) with CosineAnnealingLR
  - Auto-resume from Phase 0 distillation checkpoint or Phase 1 checkpoint

Cach chay:

    === TMUX (recommended) ===
    tmux new -s chess
    python run_phase1_vastai.py
    # Ctrl+B, D  de detach

    === NOHUP (simple) ===
    nohup python -u run_phase1_vastai.py > training_p1.log 2>&1 &
    tail -f training_p1.log

    # Stop gracefully:
    kill <PID>  # se save checkpoint before exit
"""

# ================================================================
# 0. Install Dependencies + Signal Handler
# ================================================================
import argparse
import math
import subprocess, sys, signal


def _parse_args():
    parser = argparse.ArgumentParser(
        description='ChessGNN Phase 1 Training - VastAI',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--checkpoint-dir', default='checkpoints',
                        help='Directory for loading/saving checkpoints')
    parser.add_argument('--checkpoint', default=None,
                        help='Load from specific checkpoint path (phase0 or phase1)')
    parser.add_argument('--pgn-dir', default=None,
                        help='Optional local PGN directory to prioritize (skip download if found)')
    parser.add_argument('--epochs', type=int, default=None,
                        help='Override total training epochs')
    parser.add_argument('--max-games', type=int, default=None,
                        help='Override max games per epoch')
    parser.add_argument('--max-steps-per-epoch', type=int, default=None,
                        help='Cap valid train steps per epoch (<=0 means no cap)')
    parser.add_argument('--max-seq-len', type=int, default=None,
                        help='Override temporal window for supervised dataloader')
    parser.add_argument('--batch-size', type=int, default=None,
                        help='Override batch size after auto GPU config')
    parser.add_argument('--num-workers', type=int, default=None,
                        help='Override dataloader workers after auto GPU config')
    parser.add_argument('--min-elo', type=int, default=None,
                        help='Override min ELO filter')
    parser.add_argument('--lr', type=float, default=None,
                        help='Override learning rate')
    parser.add_argument('--weight-decay', type=float, default=1e-5,
                        help='Weight decay for AdamW optimizer')
    parser.add_argument('--label-smoothing', type=float, default=0.05,
                        help='Label smoothing for policy cross-entropy (0=off, only over legal moves)')
    parser.add_argument('--grad-clip', type=float, default=1.0,
                        help='Gradient clipping norm')
    parser.add_argument('--skip-value-loss', action='store_true',
                        help='Skip value loss (useful when value head is pre-trained via distillation)')
    parser.add_argument('--freeze-value-head', action='store_true',
                        help='Freeze value_head + value_head_z parameters (protect distillation quality)')
    parser.add_argument('--strict-resume', action='store_true',
                        help='Fail immediately if checkpoint/model keys mismatch during resume')
    parser.add_argument('--max-shape-mismatch', type=int, default=None,
                        help='Fail if number of shape-mismatched checkpoint keys exceeds this threshold')
    parser.add_argument('--reset-optimizer', action='store_true',
                        help='Resume model weights but skip optimizer/scheduler/scaler state restore')
    parser.add_argument('--use-phase0-rtx-profile', action='store_true',
                        help='Force profile BS,DN,DE,DZ,GL,DH,GA,NW = 32,192,96,384,6,640,4,16')
    parser.add_argument('--test-mode', action='store_true',
                        help='Quick smoke mode (<=2 epochs, smaller max_games)')
    parser.add_argument('--no-save-checkpoints', action='store_true',
                        help='Disable checkpoint/train_state saving (phase1.log is still written)')
    parser.add_argument('--no-amp', action='store_true',
                        help='Disable AMP even on capable GPUs')
    parser.add_argument('--gradient-checkpointing', action='store_true', default=True,
                        help='Enable gradient checkpointing on GNN + Transformer (default: on). '
                             'Saves ~6 GB VRAM at the cost of ~30%% more compute. '
                             'Use --no-gradient-checkpointing to disable.')
    parser.add_argument('--no-gradient-checkpointing', action='store_true',
                        help='Disable gradient checkpointing (use full activation storage)')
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
    if args.lr is not None:
        args.lr = _as_non_negative_float(args.lr, "--lr")
    args.label_smoothing = _as_non_negative_float(args.label_smoothing, "--label-smoothing")
    if args.label_smoothing > 1.0:
        raise ValueError("--label-smoothing must be <= 1.0")
    args.weight_decay = _as_non_negative_float(args.weight_decay, "--weight-decay")
    args.grad_clip = _as_non_negative_float(args.grad_clip, "--grad-clip")


_validate_args(ARGS)


def signal_handler(signum, frame):
    print(f'\n\n!!! Signal {signum} received — graceful shutdown !!!')
    raise KeyboardInterrupt(f'Signal {signum}')


signal.signal(signal.SIGTERM, signal_handler)
signal.signal(signal.SIGINT, signal_handler)

pkgs = ['python-chess', 'torch-geometric', 'psutil', 'gdown']
r = subprocess.run(
    [sys.executable, '-m', 'pip', 'install', '-q'] + pkgs,
    capture_output=True, text=True,
)
print('Deps:', 'OK' if r.returncode == 0 else r.stderr[:200])

# ================================================================
# 1. Setup Paths
# ================================================================
import os, shutil, json, gc, time, logging
from pathlib import Path
from typing import Iterable

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')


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

LOG_FILE = str(CKPT_DIR / 'phase1.log')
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
# 3. GPU + Imports (y het Phase 2)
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


def aggressive_cleanup():
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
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
    print(f'GPU: {gpu_name} x{n_gpus} ({gpu_mem:.1f} GB each)')
else:
    print('WARNING: No GPU!')

USE_AMP = (
    torch.cuda.is_available()
    and torch.cuda.get_device_capability()[0] >= 7
    and not ARGS.no_amp
)
USE_GRADIENT_CHECKPOINTING = (
    torch.cuda.is_available()
    and not ARGS.no_gradient_checkpointing
)
print(f'AMP: {"on" if USE_AMP else "off"} | GradientCheckpointing: {"on" if USE_GRADIENT_CHECKPOINTING else "off"} | PyTorch {torch.__version__} | {device}')

if torch.cuda.is_available():
    try:
        torch.multiprocessing.set_sharing_strategy('file_system')
        print('Torch sharing strategy: file_system')
    except Exception as exc:
        print(f'WARN: could not set torch sharing strategy: {exc}')

mem_report('init')

from chessgnn.model import ChessGNNModel
from chessgnn.data_pipeline import create_dataloader
from chessgnn.training import TrainConfig, Phase1Trainer
print('Imports OK')
aggressive_cleanup()

# ================================================================
# 4. Configuration — Phase 1
# ================================================================
MAX_GAMES    = int(ARGS.max_games) if ARGS.max_games is not None else 1_000_000
MIN_ELO      = int(ARGS.min_elo) if ARGS.min_elo is not None else 2000
MAX_SEQ_LEN  = int(ARGS.max_seq_len) if ARGS.max_seq_len is not None else 128
MAX_STEPS_PER_EPOCH = int(ARGS.max_steps_per_epoch) if ARGS.max_steps_per_epoch is not None else 0
if MAX_STEPS_PER_EPOCH <= 0:
    MAX_STEPS_PER_EPOCH = 0

TOTAL_EPOCHS            = int(ARGS.epochs) if ARGS.epochs is not None else 50
LR                      = float(ARGS.lr) if ARGS.lr is not None else 5e-5
WEIGHT_DECAY            = ARGS.weight_decay
LABEL_SMOOTHING         = ARGS.label_smoothing
GRAD_CLIP               = ARGS.grad_clip
SAVE_INTERVAL           = 1
LOG_INTERVAL            = 100
SAVE_CHECKPOINTS        = not ARGS.no_save_checkpoints

TRAIN_STATE_PATH = str(CKPT_DIR / 'phase1_train_state.json')

if ARGS.test_mode:
    TOTAL_EPOCHS = min(TOTAL_EPOCHS, 2)
    MAX_GAMES = min(MAX_GAMES, 2_000)
    print('TEST MODE: epochs<=2, max_games<=2k')

# Auto-detect: override MIN_ELO nếu PGN không có ELO headers
if _FORCE_MIN_ELO_ZERO:
    MIN_ELO = 0

# Default Phase1 profile
if gpu_mem >= 35:
    BS, DN, DE, DZ, GL, DH, GA, NW = 72, 192, 96, 384, 6, 640, 4, 16
elif gpu_mem >= 20:
    BS, DN, DE, DZ, GL, DH, GA, NW = 40, 192, 96, 384, 6, 640, 4, 12
elif gpu_mem >= 15:
    BS, DN, DE, DZ, GL, DH, GA, NW = 8, 192, 96, 384, 6, 640, 4, 8
else:
    BS, DN, DE, DZ, GL, DH, GA, NW = 4, 160, 80, 320, 4, 512, 8, 2

if ARGS.use_phase0_rtx_profile:
    BS, DN, DE, DZ, GL, DH, GA, NW = 32, 192, 96, 384, 6, 640, 4, 16
    cfg = f'Forced Phase0-compatible profile ({gpu_mem:.0f}GB)'
else:
    cfg = f'Phase1 default ({gpu_mem:.0f}GB)'

BATCH_SIZE, D_NODE, D_EDGE, D_Z = BS, DN, DE, DZ
N_GNN_LAYERS, D_HIDDEN_POLICY   = GL, DH
GRAD_ACCUM, NUM_WORKERS          = GA, NW
N_HEADS                          = 8
D_S                              = D_Z // 2
D_P                              = D_Z // 4
N_TEMPORAL_LAYERS                = 6
N_TEMPORAL_HEADS                 = 8
DIFFUSION_STEPS                  = 20
N_DIFFUSION_LAYERS               = 4
N_EBM_LAYERS                     = 3
N_EBM_HEADS                      = 4
if ARGS.batch_size is not None:
    BATCH_SIZE = max(1, int(ARGS.batch_size))
if ARGS.num_workers is not None:
    NUM_WORKERS = max(0, int(ARGS.num_workers))
NUM_WORKERS = max(0, min(NUM_WORKERS, max((os.cpu_count() or 1) - 1, 0)))

AVAILABLE_RAM_GB = psutil.virtual_memory().available / 1e9

print(f'\n=== Phase 1 Config ===')
print(f'GPU          : {cfg}')
print(f'Games/epoch  : {MAX_GAMES:,}  Min Elo: {MIN_ELO}')
print(f'Model        : d_node={D_NODE} d_edge={D_EDGE} d_z={D_Z} layers={N_GNN_LAYERS} heads={N_HEADS}')
print(f'Batch        : {BATCH_SIZE} * accum{GRAD_ACCUM} = eff {BATCH_SIZE*GRAD_ACCUM}')
print(f'Epochs       : {TOTAL_EPOCHS}  AMP={USE_AMP}')
print(f'LR           : {LR}  weight_decay={WEIGHT_DECAY}')
print(f'Loss         : label_smoothing={LABEL_SMOOTHING}  value_loss={not ARGS.skip_value_loss}')
print(f'Freeze       : value_head={ARGS.freeze_value_head}')
print(f'Grad clip    : {GRAD_CLIP}')
print(f'Grad ckpt    : {USE_GRADIENT_CHECKPOINTING} (saves ~6GB VRAM, +30% compute)')
print(f'Save Ckpt    : enabled={SAVE_CHECKPOINTS} interval={SAVE_INTERVAL}')
print(f'PGN files    : {len(pgn_files)}')
print(f'Checkpoints  : {CKPT_DIR}')
est_batches = max(1, MAX_GAMES // max(BATCH_SIZE, 1))
print(f'Est batches  : ~{est_batches:,}/epoch')
if MAX_STEPS_PER_EPOCH > 0:
    print(f'Step cap     : {MAX_STEPS_PER_EPOCH:,}/epoch')
elif est_batches >= 10_000:
    print('WARN: epoch rat dai, nen dat --max-steps-per-epoch de tranh overtrain trong 1 epoch')

# ================================================================
# 5. Build Model + Resume (Phase 0 -> Phase 1)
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
)
n_params = sum(p.numel() for p in model.parameters())
print(f'Model: {n_params:,} params')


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

    # Prefer explicit epoch checkpoints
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


def _collect_p0_ckpts(root):
    c = []
    for pat in ['phase0_ep*.pt', 'distill_epoch_*.pt']:
        c += list(Path(root).rglob(pat))
    for n in [
        'phase0_final.pt', 'phase0_best.pt',
        'phase0_best (1).pt',
    ]:
        c += list(Path(root).rglob(n))
    return list(set(c))


# State
start_epoch   = 0
best_loss     = float('inf')
train_history = []
games_trained = 0
saved_optimizer_state = None
saved_scheduler_state = None
saved_scaler_state    = None

# Load train_state.json
ts_path = CKPT_DIR / 'phase1_train_state.json'
if ts_path.is_file():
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

# Try Phase 1 checkpoint first (resume training)
resume_ckpt = None
resume_source = 'phase0'

if ARGS.checkpoint:
    resume_ckpt = _resolve_project_path(ARGS.checkpoint)
    name_l = resume_ckpt.name.lower()
    resume_source = 'phase1' if 'phase1' in name_l else 'phase0'
    print(f'Checkpoint specified: {resume_ckpt}')
else:
    all_p1 = _collect_p1_ckpts(CKPT_DIR)
    resume_ckpt = _pick_latest_checkpoint(all_p1)
    resume_source = 'phase1'

    # Fallback: Phase 0 checkpoint (start Phase 1 from distillation weights)
    if resume_ckpt is None:
        all_p0 = _collect_p0_ckpts(CKPT_DIR)
        resume_ckpt = _pick_latest_checkpoint(all_p0)
        resume_source = 'phase0'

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
    if ck_phase == 1:
        resume_source = 'phase1'
    elif ck_phase in (0,):
        resume_source = 'phase0'

    # Filter state_dict parameters due to architecture resizing.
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
    for k, v in state_dict.items():
        if k in cur_state and cur_state[k].shape != v.shape:
            shape_mismatch_keys.append(k)
            print(f'  WARN: Skipping {k} due to shape mismatch: ckpt {v.shape} != model {cur_state[k].shape}')
            continue
        filtered_dict[k] = v

    shape_mismatch_count = len(shape_mismatch_keys)
    if shape_mismatch_count:
        print(f'  shape_mismatch={shape_mismatch_count}')

    graph_schema_mismatch = [
        k for k in shape_mismatch_keys
        if (
            'input_proj.edge_proj' in k
            or 'edge_type_emb.type_embed' in k
            or 'vae_decoder.edge_type_head' in k
            or 'vae_decoder.edge_feat_head' in k
        )
    ]
    if graph_schema_mismatch and ARGS.checkpoint is None:
        print(
            '  WARN: Auto checkpoint uses an older graph edge schema; '
            'skipping resume and training Phase 1 from scratch.'
        )
        resume_source = 'scratch'
        start_epoch = 0
        best_loss = float('inf')
        train_history = []
        games_trained = 0
        saved_optimizer_state = None
        saved_scheduler_state = None
        saved_scaler_state = None
        miss, unexp = [], []
    else:
        miss, unexp = model.load_state_dict(filtered_dict, strict=False)

    if resume_source != 'scratch':
        matched_keys = sum(1 for k in filtered_dict if k in cur_state)
        phase1_total = sum(1 for k in cur_state if k.startswith(phase1_core_prefixes))
        phase1_loaded = sum(
            1
            for k in filtered_dict
            if k in cur_state and k.startswith(phase1_core_prefixes)
        )
        phase1_missing = [k for k in miss if k.startswith(phase1_core_prefixes)]
        phase1_shape_mismatch = [
            k for k in shape_mismatch_keys if k.startswith(phase1_core_prefixes)
        ]
        print(
            f'  load summary: matched={matched_keys}/{len(cur_state)} '
            f'shape_mismatch={shape_mismatch_count} '
            f'missing={len(miss)} unexpected={len(unexp)}'
        )
        print(f'  phase1 core: loaded={phase1_loaded}/{phase1_total}')

        if phase1_shape_mismatch or phase1_missing:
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
            raise RuntimeError(
                'Phase 1 core checkpoint compatibility failed: '
                + ' | '.join(detail_parts)
            )

        if miss:
            missing_groups = {}
            for key in miss:
                group = key.split('.', 1)[0]
                missing_groups[group] = missing_groups.get(group, 0) + 1
            groups_text = ', '.join(
                f'{name}={count}' for name, count in sorted(missing_groups.items())
            )
            print(f'  missing groups: {groups_text}')

    if resume_source != 'scratch' and ARGS.max_shape_mismatch is not None and shape_mismatch_count > ARGS.max_shape_mismatch:
        raise RuntimeError(
            f'Resume aborted: shape mismatch count {shape_mismatch_count} exceeds '
            f'--max-shape-mismatch={ARGS.max_shape_mismatch}'
        )

    if resume_source != 'scratch' and ARGS.strict_resume:
        strict_issues = []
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
    if resume_source == 'scratch':
        ck_ep = 0
        ck_m = {}
    elif resume_source == 'phase1':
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
        # Save optimizer/scheduler/scaler states for restore
        saved_optimizer_state = ck.get('optimizer_state_dict')
        saved_scheduler_state = ck.get('scheduler_state_dict')
        saved_scaler_state    = ck.get('scaler_state_dict')
    else:
        # Phase0->Phase1 init: reset phase1 progress and optimizer state.
        start_epoch = 0
        best_loss = float('inf')
        train_history = []
        games_trained = 0
    ck_loss_for_log = ck_m.get('loss', ck_m.get('total', '?'))
    print(f'  source={resume_source} epoch={ck_ep}  loss={ck_loss_for_log!r}')
    if miss:  print(f'  missing {len(miss)} keys (new modules - OK)')
    if unexp: print(f'  unexpected {len(unexp)} keys')
    del ck; aggressive_cleanup()
else:
    print('WARN: Khong co checkpoint — train tu scratch')
    print('')
    print('  ╔══════════════════════════════════════════════════════════════╗')
    print('  ║  ⚠️  NO CHECKPOINT — training Phase 1 from scratch          ║')
    print('  ║                                                              ║')
    print('  ║  Consequences:                                               ║')
    print('  ║  • All weights are RANDOM (no pre-training)                  ║')
    print('  ║  • Policy head & value head start from scratch               ║')
    print('  ║  • Training will take longer to converge                     ║')
    print('  ║                                                              ║')
    print('  ║  RECOMMENDED: run Phase 0 (distillation) first               ║')
    print('  ╚══════════════════════════════════════════════════════════════╝')
    print('')

model.to(device)
print(f'Model on {device}')
mem_report('model loaded')

if start_epoch >= TOTAL_EPOCHS:
    print(f'Phase 1 DONE ({start_epoch}/{TOTAL_EPOCHS}). Tang TOTAL_EPOCHS de train them.')
    sys.exit(0)

print(f'\nPlan: epoch {start_epoch+1} -> {TOTAL_EPOCHS}  (best loss={best_loss:.4f})')

# ================================================================
# 6. DataLoader (y het Phase 2)
# ================================================================
STREAMING_DATA = True
PIN_MEMORY = device.type == 'cuda'
PREFETCH_FACTOR = 2 if STREAMING_DATA else 2
CPU_WORKER_CAP = max((os.cpu_count() or 1) - 1, 0)

if STREAMING_DATA:
    worker_cap = CPU_WORKER_CAP
    if AVAILABLE_RAM_GB < 8:
        worker_cap = min(worker_cap, 1)
        PIN_MEMORY = False
        PREFETCH_FACTOR = 1
    elif AVAILABLE_RAM_GB < 12:
        worker_cap = min(worker_cap, 2)
        PIN_MEMORY = False
        PREFETCH_FACTOR = 1
    elif AVAILABLE_RAM_GB < 20:
        worker_cap = min(worker_cap, 4)
        PREFETCH_FACTOR = 1
    else:
        worker_cap = CPU_WORKER_CAP
        PREFETCH_FACTOR = 2

    NUM_WORKERS = min(NUM_WORKERS, worker_cap)

NUM_WORKERS = max(0, min(NUM_WORKERS, CPU_WORKER_CAP))

print(f'Auto-tune    : available RAM {AVAILABLE_RAM_GB:.1f}GB -> workers={NUM_WORKERS}, pin_memory={PIN_MEMORY}, prefetch={PREFETCH_FACTOR}')

train_loader = create_dataloader(
    pgn_paths=pgn_files,
    batch_size=BATCH_SIZE,
    num_workers=NUM_WORKERS,
    temporal_window=MAX_SEQ_LEN,
    phase='supervised',           # ★ Phase 1 = supervised learning
    streaming=STREAMING_DATA,
    pin_memory=PIN_MEMORY,
    persistent_workers=NUM_WORKERS > 0,
    prefetch_factor=PREFETCH_FACTOR,
    min_elo=MIN_ELO,
    max_games=MAX_GAMES,
)
print(
    f'DataLoader OK: {len(pgn_files)} PGN files | batch={BATCH_SIZE} | workers={NUM_WORKERS} '
    f'| window={MAX_SEQ_LEN} | phase=supervised | streaming={STREAMING_DATA} '
    f'| pin_memory={PIN_MEMORY} | prefetch={PREFETCH_FACTOR} '
    f'| ~{MAX_GAMES//BATCH_SIZE:,} batches/epoch'
)

# ================================================================
# 7. Training Loop — Hook into robust Phase1Trainer
# ================================================================

# Put local variables into a TrainConfig
config = TrainConfig(
    device=str(device),
    use_amp=USE_AMP,
    checkpoint_dir=str(CKPT_DIR),
    gradient_accum_steps=GRAD_ACCUM,
    log_interval=LOG_INTERVAL,

    # Phase 1 specifics
    phase1_epochs=TOTAL_EPOCHS,
    phase1_lr=LR,
    phase1_batch_size=BATCH_SIZE,
    phase1_grad_clip=GRAD_CLIP,
    phase1_weight_decay=WEIGHT_DECAY,
    phase1_max_steps_per_epoch=MAX_STEPS_PER_EPOCH,
    phase1_label_smoothing=LABEL_SMOOTHING,
    phase1_use_value_loss=not ARGS.skip_value_loss,
    freeze_value_head=ARGS.freeze_value_head,

    # Architecture (passed through to model init, already set)
    max_seq_len=MAX_SEQ_LEN,
    n_game_transformer_layers=N_TEMPORAL_LAYERS,
)

trainer = Phase1Trainer(model, config)


def _format_lrs(lrs: Iterable[float]) -> str:
    return ', '.join(f'{float(lr):.3e}' for lr in lrs)


def _lr_matches_config(
    lrs: Iterable[float],
    target_lr: float,
    rel_tol: float = 1e-6,
    abs_tol: float = 1e-12,
) -> bool:
    return all(
        math.isclose(float(lr), float(target_lr), rel_tol=rel_tol, abs_tol=abs_tol)
        for lr in lrs
    )


# Restore optimizer/scheduler/scaler states if resuming Phase 1
if resume_source == 'phase1' and not ARGS.reset_optimizer:
    loaded_optimizer_lrs = None
    scheduler_base_lrs = None
    reset_lr_scheduler = False

    if saved_optimizer_state is not None:
        trainer.optimizer.load_state_dict(saved_optimizer_state)
        loaded_optimizer_lrs = [g.get('lr', LR) for g in trainer.optimizer.param_groups]
        print(f'  Loaded optimizer state (ckpt lr={_format_lrs(loaded_optimizer_lrs)})')
        if not _lr_matches_config(loaded_optimizer_lrs, LR):
            reset_lr_scheduler = True

    if saved_scheduler_state is not None:
        scheduler_base_lrs = saved_scheduler_state.get('base_lrs')
        if scheduler_base_lrs is not None and not _lr_matches_config(scheduler_base_lrs, LR):
            reset_lr_scheduler = True

    if reset_lr_scheduler:
        for group in trainer.optimizer.param_groups:
            group['lr'] = LR
            group['initial_lr'] = LR
        trainer.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            trainer.optimizer,
            T_max=max(1, TOTAL_EPOCHS - start_epoch + 1),
            eta_min=LR * 0.01,
        )
        print(
            f'  LR mismatch on resume -> reset optimizer lr/scheduler to {LR:.3e} '
            f'(ckpt optimizer lr={_format_lrs(loaded_optimizer_lrs or []) or "N/A"}, '
            f'ckpt scheduler base_lrs={_format_lrs(scheduler_base_lrs or []) or "N/A"})'
        )
    elif saved_scheduler_state is not None:
        trainer.scheduler.load_state_dict(saved_scheduler_state)
        print(f'  Loaded scheduler state (base_lrs={_format_lrs(trainer.scheduler.base_lrs)})')

    if saved_scaler_state is not None:
        trainer.scaler.load_state_dict(saved_scaler_state)
        print('  Loaded scaler state')
elif resume_source == 'phase1' and ARGS.reset_optimizer:
    print('  Optimizer state restore skipped (--reset-optimizer)')

effective_lrs = [g['lr'] for g in trainer.optimizer.param_groups]
print(
    f'  Effective optimizer lr after restore: {_format_lrs(effective_lrs)} '
    f'| scheduler_last_lr={_format_lrs(trainer.scheduler.get_last_lr())}'
)

saved_optimizer_state = None
saved_scheduler_state = None
saved_scaler_state    = None
aggressive_cleanup()

t_session = time.time()
fs = None

mem_report('start')
print(f'\n{"="*60}')
print(f'  Phase 1  epoch {start_epoch+1} -> {TOTAL_EPOCHS}')
print(f'  GPU={gpu_mem:.0f}GB  batch={BATCH_SIZE}  accum={GRAD_ACCUM}')
print(f'  AMP={USE_AMP}  clip={GRAD_CLIP}  workers={NUM_WORKERS}')
if MAX_STEPS_PER_EPOCH > 0:
    print(f'  Step cap: {MAX_STEPS_PER_EPOCH} valid steps/epoch')
print(f'  log_file={LOG_FILE}')
print(f'{"="*60}')

try:
    for epoch in range(start_epoch + 1, TOTAL_EPOCHS + 1):
        t_ep = time.time()
        metrics = trainer.train_epoch(
            train_loader,
            epoch=epoch,
        )

        el  = time.time() - t_ep
        loss = _coerce_finite_float(metrics.get("loss", float('nan')), float('nan'))
        games_trained += metrics.get("n_steps", 0) * BATCH_SIZE
        valid_epoch = math.isfinite(loss) and metrics.get("n_steps", 0) > 0
        if not valid_epoch:
            print('  -> WARN: invalid epoch metrics (NaN loss or zero steps); skip BEST update', flush=True)

        # Format similar to Phase 2 save logic to maintain compatibility
        em = {
            'epoch': epoch, 'loss': loss,
            'policy_loss': metrics.get("policy_loss", 0),
            'value_loss': metrics.get("value_loss", 0),
            'policy_acc_top1': metrics.get("policy_acc_top1", 0),
            'lr': metrics.get("lr", 0),
            'time_s': el, 'n_steps': metrics.get("n_steps", 0),
            'games_cumulative': games_trained,
            'step_cap': MAX_STEPS_PER_EPOCH,
            'hit_step_cap': bool(metrics.get("hit_max_steps", False)),
        }
        train_history.append(em)

        summary = (f'\n  E{epoch:02d}/{TOTAL_EPOCHS} ({el:.0f}s)'
                   f' loss={loss:.4f}'
                   f' policy={metrics.get("policy_loss", 0):.4f}'
                   f' value={metrics.get("value_loss", 0):.4f}'
                   f' acc={metrics.get("policy_acc_top1", 0):.4f}'
                   f' lr={metrics.get("lr", 0):.2e}')
        if metrics.get("hit_max_steps", False):
            summary += ' [step-cap reached]'
        print(summary, flush=True)
        mem_report(f'E{epoch}')

        fs = {'epoch': epoch, 'phase': 1, 'metrics': em}
        if SAVE_CHECKPOINTS:
            fs['model_state_dict'] = model.state_dict()
            fs['optimizer_state_dict'] = trainer.optimizer.state_dict()
            fs['scheduler_state_dict'] = trainer.scheduler.state_dict()
            fs['scaler_state_dict'] = trainer.scaler.state_dict()

        if valid_epoch and loss < best_loss:
            best_loss = loss
            if SAVE_CHECKPOINTS:
                torch.save(fs, str(CKPT_DIR / 'v2_phase1_best.pt'))
                print(f'  -> BEST loss={best_loss:.4f}', flush=True)
            else:
                print(f'  -> BEST loss={best_loss:.4f} [no-save]', flush=True)

        if SAVE_CHECKPOINTS and epoch % SAVE_INTERVAL == 0:
            fn = f'v2_phase1_ep{epoch:03d}.pt'
            torch.save(fs, str(CKPT_DIR / fn))
            print(f'  -> {fn}', flush=True)

        if SAVE_CHECKPOINTS:
            train_state_payload = {
                'epoch': epoch, 'best_loss': float(best_loss),
                'games_trained': games_trained, 'history': train_history,
                'config': {'total_epochs': TOTAL_EPOCHS, 'max_games': MAX_GAMES,
                           'batch': BATCH_SIZE, 'lr': LR,
                           'label_smoothing': LABEL_SMOOTHING,
                           'skip_value_loss': ARGS.skip_value_loss,
                           'freeze_value_head': ARGS.freeze_value_head,
                           'max_steps_per_epoch': MAX_STEPS_PER_EPOCH,
                           'n_pgn': len(pgn_files)},
            }
            Path(TRAIN_STATE_PATH).write_text(
                json.dumps(_json_sanitize_finite(train_state_payload), indent=2, allow_nan=False)
            )

            # Disk cleanup: giu < 15 GB
            ckpt_gb = sum(f.stat().st_size for f in CKPT_DIR.glob('*.pt')) / 1e9
            if ckpt_gb > 15:
                old_eps = sorted(CKPT_DIR.glob('v2_phase1_ep*.pt'), key=_epoch_key)
                while len(old_eps) > 3 and ckpt_gb > 12:
                    victim = old_eps.pop(0)
                    gb = victim.stat().st_size / 1e9
                    victim.unlink()
                    ckpt_gb -= gb
                    print(f'  -> xoa {victim.name} (-{gb:.1f}GB)', flush=True)

        aggressive_cleanup()

except KeyboardInterrupt:
    print(f'\n!!! INTERRUPTED !!!', flush=True)
    if SAVE_CHECKPOINTS:
        emergency = {
            'epoch':                       fs['epoch'] if fs else start_epoch,
            'phase':                       1,
            'model_state_dict':            model.state_dict(),
            'optimizer_state_dict':        trainer.optimizer.state_dict(),
            'scheduler_state_dict':        trainer.scheduler.state_dict(),
            'scaler_state_dict':           trainer.scaler.state_dict(),
            'metrics':                     fs['metrics'] if fs else {},
        }
        torch.save(emergency, str(CKPT_DIR / 'v2_phase1_interrupted.pt'))
        print(f'  -> Saved v2_phase1_interrupted.pt (epoch {emergency["epoch"]})', flush=True)
    else:
        print('  -> No interrupted checkpoint saved (--no-save-checkpoints)', flush=True)
else:
    if SAVE_CHECKPOINTS:
        torch.save(fs, str(CKPT_DIR / 'v2_phase1_final.pt'))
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
