# ChessGNN — Agent Instructions

ChessGNN is a deep learning chess engine using Graph Neural Networks with a 3-phase training pipeline (supervised → world model → self-play RL). See [ARCHITECTURE_ANALYSIS.md](./ARCHITECTURE_ANALYSIS.md) for a module-by-module breakdown.

## Quick Start

```bash
# Phase 1 supervised training (notebook)
# Open train_phase1.ipynb or run locally:
python run_phase0_local.py --data-dir <path> --n-workers 64 --depth 10

# Phase 2 world model
python run_phase2_vastai.py

# Phase 3 self-play RL
python run_phase3_vastai.py

# Web demo
python web_demo.py --checkpoint checkpoints/v2_phase2_best.pt --port 8000

# Run tests
pytest tests/ -v
```

## Project Conventions

### Python & Typing
- **Python 3.10+** — uses `from __future__ import annotations` everywhere
- **Full type hints** on all function signatures and `@dataclass` fields
- **Google-style docstrings**: module-level overview + `Args:`/`Returns:` sections
- Module-level logger: `logger = logging.getLogger(__name__)`

### Naming Conventions
- `d_*` = dimension (e.g., `d_node=128`, `d_z=256`)
- `n_*` = count/layers (e.g., `n_heads=8`)
- `h_*` = hidden/embedding tensor (e.g., `h_node_seq`)
- `*_seq` = sequence tensor shape `[B, T, ...]`
- `*_flat` = flattened `[B*T, ...]`

### Configuration
- Central config: `TrainConfig` dataclass in [`chessgnn/training.py`](chessgnn/training.py)
- Preset factories: `TrainConfig.kaggle_t4()`, `TrainConfig.high_end()` auto-tune to VRAM
- Device: `torch.device(config.device)` — defaults to CUDA if available

### Import Pattern
```python
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
```

## Architecture

### Core Modules (`chessgnn/`)

| Module | Role |
|--------|------|
| `graph_representation.py` | Chess board → heterogeneous graph (29-dim nodes, 37-dim edges, 20 edge types) |
| `gnn_encoder.py` | Edge-Conditioned GATv2 encoder |
| `spatio_temporal.py` | `GameLevelEncoder` — single GNN forward for all B×T positions |
| `game_transformer.py` | Causal Transformer with RoPE + SquareCrossAttention |
| `world_model_vae.py` | VAE posterior, decoder, transition model, value/policy heads |
| `diffusion_decoder.py` | Conditional diffusion for graph refinement |
| `ebm_correction.py` | Energy-based model for legality (Langevin SGLD) |
| `adversarial_latent.py` | Latent-space adversarial RL (Nash equilibrium) |
| `hierarchical_temporal.py` | Multi-scale temporal abstraction (L0/L1/L2) |
| `model.py` | `ChessGNNModel` — unified wrapper for all sub-modules |
| `training.py` | `Phase1Trainer`, `Phase2Trainer`, `Phase3Trainer`, `TrainingOrchestrator` |
| `data_pipeline.py` | `FullGameDataset`, `FENDataset`, custom graph collation |
| `self_play.py` | MCTS, `LatentSearch`, replay buffer |
| `parallel_self_play.py` | Multi-process GPU-batched MCTS inference |
| `knowledge_distillation.py` | Stockfish/Leela teacher distillation |

### Data Flow (Phase 1 Forward Pass)
```
PGN → FullGameDataset → [B,T,64,29] + edges
  → GameLevelEncoder (batched GNN) → [B,T,64,d_node] + [B,T,d_z]
  → GameTransformer (6 layers causal + RoPE)
  → SquareCrossAttention
  → ValueHead [B,T,1] + PolicyHead [B,T,64,64]
```

## Known Pitfalls

| Issue | Details | Mitigation |
|-------|---------|------------|
| **Phase 2 gradient soup** | Single backward with 4 components (VAE/Transition/Diffusion/EBM) causes gradient conflicts. Loss scale mismatch up to 1000× | Curriculum learning, per-component update ratios, `phase2_loss_norm_enabled` |
| **EBM dead** | Hard negatives are trivially distinguishable; EBM loss frozen ~0.005 | Skip EBM early in curriculum (default off) |
| **VAE KL dominates** | KL penalty consumes most of loss budget; reconstruction stays ~1.0 | KL warmup cosine schedule, free-bits |
| **Encoder freezing** | `phase2_freeze_encoder_epochs` doesn't auto-unfreeze — requires both encoder gradient flags to be True | Check flags explicitly when enabling encoder training |
| **AMP + multi-optimizer** | Shared `GradScaler` across 5 optimizers causes issues when one overflows | Diff/EBM branch runs in fp32 (`autocast(enabled=False)`) |
| **Windows multiprocessing** | Must use `mp.start_method='spawn'`; all worker functions must be top-level picklable | Keep worker functions module-level |

See [PHASE2_DEEP_REVIEW.md](./PHASE2_DEEP_REVIEW.md) and [chessgnn_phase2_logic_bugs.md](./chessgnn_phase2_logic_bugs.md) for deeper analysis of Phase 2 issues.

## Checkpoint Format

```python
{
    'model_state_dict': {...},
    'optimizer_state_dict': {...},
    'scheduler_state_dict': {...},
    'scaler_state_dict': {...},      # GradScaler (AMP)
    'epoch': int,
    'phase': str,
    'metrics': {loss, acc, val_loss, ...},
    'config': TrainConfig(...)
}
```

## Edge Deployment

Export pipeline: PyTorch → ONNX (fp32/fp16/int8) → ONNX Runtime.
Scripts in [`edge_AI/`](edge_AI/). See deployment reports for latency/memory benchmarks.

## Dependencies

**Required:** `torch`, `torch_geometric`, `python-chess`, `numpy`
**Optional:** `stockfish` (distillation), `psutil` (memory stats), `tqdm` (progress bars)

No `requirements.txt` — dependencies are installed inline in notebooks (`!pip install`).
