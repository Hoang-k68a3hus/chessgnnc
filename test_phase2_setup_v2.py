#!/usr/bin/env python3
"""
Test Phase 2 Setup — từ đầu đến tạo dataset xong (ko train)
Dựa vào run_phase2_vastai.py, nhưng dừng ở dataloader + test 1 batch
"""

def main():
    # ================================================================
    # 0. Install Dependencies
    # ================================================================
    import argparse
    import math
    import subprocess, sys, signal

    print("=" * 60)
    print("  Test Phase 2 Setup — Init Dependencies")
    print("=" * 60)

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
    CKPT_DIR = PROJECT_ROOT / 'checkpoints'
    DOWNLOAD_DIR = PROJECT_ROOT / 'downloads'

    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(DOWNLOAD_DIR, exist_ok=True)

    root_str = str(PROJECT_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    os.chdir(root_str)

    LOG_FILE = str(CKPT_DIR / 'test_phase2.log')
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
    # 2. Find PGN Files
    # ================================================================
    print("\n" + "=" * 60)
    print("  Finding PGN Files")
    print("=" * 60)

    def _find_existing_pgn():
        search_dirs = [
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

    pgn_files = _find_existing_pgn()

    if not pgn_files:
        print('WARNING: Khong tim thay file PGN nao!')
        print('  Dang tai tu Google Drive...')
        
        import gdown, importlib, re, html as _html
        GDRIVE_PGN_FOLDER_ID = '1uovVRKt4iaBBSO00cstpEZT0Ro7g0zBM'
        PGN_DOWNLOAD_DIR = DOWNLOAD_DIR / 'pgn_games'
        os.makedirs(PGN_DOWNLOAD_DIR, exist_ok=True)
        
        try:
            gdown.download_folder(
                id=GDRIVE_PGN_FOLDER_ID, 
                output=str(PGN_DOWNLOAD_DIR), 
                quiet=False, 
                use_cookies=False
            )
            pgn_files = sorted(PGN_DOWNLOAD_DIR.rglob('*.pgn'))
        except Exception as e:
            print(f'Download failed: {e}')
            pgn_files = sorted(DOWNLOAD_DIR.rglob('*.pgn'))

    if not pgn_files:
        print('ERROR: No PGN files found!')
        sys.exit(1)

    total_gb = sum(f.stat().st_size for f in pgn_files) / 1e9
    print(f'\n=== PGN Files ({len(pgn_files)} files, {total_gb:.2f} GB) ===')
    for f in pgn_files[:8]:
        print(f'  {f.name:55s}  {f.stat().st_size/1e6:7.1f} MB')
    if len(pgn_files) > 8:
        print(f'  ... va {len(pgn_files)-8} files nua')
    pgn_files = [str(f) for f in pgn_files]

    # ================================================================
    # 2b. Validate PGN Headers
    # ================================================================
    print("\n" + "=" * 60)
    print("  Validating PGN Headers")
    print("=" * 60)

    import chess, chess.pgn

    def _check_pgn_elo(pgn_paths, sample_per_file=5):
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
    print(f'PGN validation: {n_with_elo}/{n_checked} games have ELO headers')

    _FORCE_MIN_ELO_ZERO = False
    if n_checked > 0 and n_with_elo == 0:
        print('  WARNING: No games have ELO headers! Setting MIN_ELO = 0')
        _FORCE_MIN_ELO_ZERO = True
    elif n_checked > 0 and n_with_elo < n_checked // 2:
        print(f'  WARNING: Only {n_with_elo}/{n_checked} have ELO. Setting MIN_ELO = 0')
        _FORCE_MIN_ELO_ZERO = True

    # ================================================================
    # 3. GPU + Imports
    # ================================================================
    print("\n" + "=" * 60)
    print("  GPU Setup & Imports")
    print("=" * 60)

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
    from chessgnn.training import TrainConfig
    print('Imports OK')
    aggressive_cleanup()

    # ================================================================
    # 4. Configuration
    # ================================================================
    print("\n" + "=" * 60)
    print("  Phase 2 Configuration")
    print("=" * 60)

    MAX_GAMES    = 10_000  # test với số nhỏ
    MIN_ELO      = 0 if _FORCE_MIN_ELO_ZERO else 2000
    MAX_SEQ_LEN  = 256
    BATCH_SIZE   = 8
    NUM_WORKERS  = 0  # Windows: use 0 workers for testing, 2+ for production

    AVAILABLE_RAM_GB = psutil.virtual_memory().available / 1e9

    print(f'GPU          : {gpu_mem:.0f}GB')
    print(f'Games/epoch  : {MAX_GAMES:,}  Min Elo: {MIN_ELO}')
    print(f'Batch        : {BATCH_SIZE}')
    print(f'Seq len      : {MAX_SEQ_LEN}')
    print(f'Workers      : {NUM_WORKERS} (0 for Windows test, 2+ for production)')
    print(f'Available RAM: {AVAILABLE_RAM_GB:.1f}GB')

    # ================================================================
    # 5. Build Model
    # ================================================================
    print("\n" + "=" * 60)
    print("  Building Model")
    print("=" * 60)

    D_NODE, D_EDGE, D_Z = 192, 96, 384
    D_S = D_Z // 2
    D_P = D_Z // 4
    N_HEADS = 8
    N_GNN_LAYERS = 6
    D_HIDDEN_POLICY = 640
    N_TEMPORAL_LAYERS = 2
    N_TEMPORAL_HEADS = 4
    DIFFUSION_STEPS = 20
    N_DIFFUSION_LAYERS = 4
    N_EBM_LAYERS = 3
    N_EBM_HEADS = 4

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
    )

    n_params = sum(p.numel() for p in model.parameters())
    print(f'Model: {n_params:,} params')

    model.to(device)
    print(f'Model on {device}')
    mem_report('model loaded')

    # ================================================================
    # 6. Create DataLoader
    # ================================================================
    print("\n" + "=" * 60)
    print("  Creating DataLoader for Phase 2")
    print("=" * 60)

    STREAMING_DATA = True
    PIN_MEMORY = False  # Windows: keep False
    PREFETCH_FACTOR = 1

    print(f'Streaming    : {STREAMING_DATA}')
    print(f'Pin memory   : {PIN_MEMORY}')
    print(f'Prefetch     : {PREFETCH_FACTOR}')
    print(f'Platform     : Windows (num_workers=0)')

    try:
        train_loader = create_dataloader(
            pgn_paths=pgn_files,
            batch_size=BATCH_SIZE,
            num_workers=NUM_WORKERS,
            temporal_window=MAX_SEQ_LEN,
            phase='world_model',
            streaming=STREAMING_DATA,
            pin_memory=PIN_MEMORY,
            persistent_workers=False,  # Windows: False for num_workers=0
            prefetch_factor=PREFETCH_FACTOR,
            min_elo=MIN_ELO,
            max_games=MAX_GAMES,
        )
        print(
            f'\nDataLoader OK: {len(pgn_files)} PGN files'
            f' | batch={BATCH_SIZE} | workers={NUM_WORKERS}'
            f' | window={MAX_SEQ_LEN} | phase=world_model'
            f' | streaming={STREAMING_DATA}'
        )
    except Exception as e:
        print(f'ERROR creating dataloader: {e}')
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # ================================================================
    # 7. Load & Inspect One Batch
    # ================================================================
    print("\n" + "=" * 60)
    print("  Loading & Inspecting First Batch")
    print("=" * 60)

    try:
        batch_count = 0
        for batch in train_loader:
            batch_count += 1
            print(f'\nBatch #{batch_count}:')
            print(f'  Keys: {list(batch.keys())}')
            
            for key in sorted(batch.keys()):
                val = batch[key]
                if isinstance(val, torch.Tensor):
                    print(f'    {key:30s}: {val.shape} {val.dtype}')
                elif isinstance(val, list):
                    print(f'    {key:30s}: list of {len(val)} items')
                elif isinstance(val, int):
                    print(f'    {key:30s}: {val}')
                else:
                    print(f'    {key:30s}: {type(val).__name__}')
            
            # Check value_targets distribution (like the training log)
            if 'value_targets' in batch:
                vt_flat = batch['value_targets'].reshape(-1)
                pos = (vt_flat > 0.1).sum().item()
                neg = (vt_flat < -0.1).sum().item()
                zero = ((vt_flat >= -0.1) & (vt_flat <= 0.1)).sum().item()
                total = int(vt_flat.numel())
                print(f'\n  value_targets distribution:')
                print(f'    +1: {pos} ({100.0*pos/max(total,1):.1f}%)')
                print(f'    -1: {neg} ({100.0*neg/max(total,1):.1f}%)')
                print(f'     0: {zero} ({100.0*zero/max(total,1):.1f}%)')
                print(f'    total: {total}')
            
            mem_report('batch loaded')
            
            if batch_count >= 3:  # Load first 3 batches to test
                print(f'\n... loaded {batch_count} batches successfully!')
                break
            
    except Exception as e:
        print(f'ERROR loading batch: {e}')
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # ================================================================
    # Success
    # ================================================================
    print("\n" + "=" * 60)
    print("  SUCCESS - Phase 2 Setup Complete!")
    print("=" * 60)
    print(f'Log file: {LOG_FILE}')
    print('\nReady to train with: python run_phase2_vastai.py')
    print('  (for production: set NUM_WORKERS >= 2 in run_phase2_vastai.py)\n')


if __name__ == '__main__':
    main()
