"""
Training Monitoring & Logging Utilities

Real-time progress tracking, ETA, memory usage, moving averages.
"""

import time
import logging
from collections import deque
from typing import Dict, Optional
import torch

logger = logging.getLogger('train')


class MetricsTracker:
    """Track metrics with moving average, min/max, smoothing."""
    
    def __init__(self, window_size: int = 50):
        self.window_size = window_size
        self.metrics: Dict[str, deque] = {}
        self.totals: Dict[str, float] = {}
        self.counts: Dict[str, int] = {}
    
    def update(self, **kwargs):
        """Add new metric values."""
        for key, val in kwargs.items():
            if isinstance(val, torch.Tensor):
                val = val.item()
            if key not in self.metrics:
                self.metrics[key] = deque(maxlen=self.window_size)
                self.totals[key] = 0.0
                self.counts[key] = 0
            
            self.metrics[key].append(val)
            self.totals[key] += val
            self.counts[key] += 1
    
    def get_avg(self, key: str) -> float:
        """Get moving average (last window_size values)."""
        if key not in self.metrics or not self.metrics[key]:
            return 0.0
        return sum(self.metrics[key]) / len(self.metrics[key])
    
    def get_epoch_avg(self, key: str) -> float:
        """Get average over entire epoch."""
        if key not in self.totals or self.counts[key] == 0:
            return 0.0
        return self.totals[key] / self.counts[key]
    
    def reset_epoch(self):
        """Reset epoch totals (keep moving window)."""
        self.totals = {k: 0.0 for k in self.totals}
        self.counts = {k: 0 for k in self.counts}


class ProgressTracker:
    """Track training progress with ETA, speed, GPU memory."""
    
    def __init__(self, total_steps: int, name: str = "Training"):
        self.total_steps = total_steps
        self.name = name
        self.current_step = 0
        self.start_time = time.time()
        self.step_times = deque(maxlen=50)
        self.last_log_step = 0
        self.last_log_time = self.start_time
    
    def update(self, n: int = 1):
        """Advance progress."""
        t_before = time.time()
        self.current_step += n
        t_after = time.time()
        self.step_times.append((t_after - t_before) / max(n, 1))
    
    def get_speed(self) -> float:
        """Steps per second."""
        if not self.step_times:
            return 0.0
        avg_step_time = sum(self.step_times) / len(self.step_times)
        if avg_step_time <= 0:
            return 0.0
        return 1.0 / avg_step_time
    
    def get_eta_seconds(self) -> float:
        """Estimated seconds remaining."""
        speed = self.get_speed()
        if speed <= 0:
            return float('inf')
        remaining = self.total_steps - self.current_step
        if remaining <= 0:
            return 0.0
        return remaining / speed
    
    def get_progress(self) -> float:
        """Progress as fraction [0, 1]."""
        if self.total_steps <= 0:
            return 0.0  # Unknown total, don't show progress %
        return min(1.0, self.current_step / max(self.total_steps, 1))
    
    def format_time(self, seconds: float) -> str:
        """Format seconds as HH:MM:SS."""
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = int(seconds % 60)
        if h > 0:
            return f"{h}h{m:02d}m"
        return f"{m}m{s:02d}s"
    
    def get_gpu_memory(self) -> str:
        """Get current GPU memory usage."""
        if not torch.cuda.is_available():
            return "N/A"
        allocated = torch.cuda.memory_allocated() / 1e9
        reserved = torch.cuda.memory_reserved() / 1e9
        return f"{allocated:.2f}GB / {reserved:.2f}GB"
    
    def log_progress(self, metrics: Optional[Dict] = None, log_interval: int = 50):
        """Log progress if needed."""
        if self.current_step - self.last_log_step < log_interval:
            return
        
        elapsed = time.time() - self.last_log_time
        speed = (self.current_step - self.last_log_step) / max(elapsed, 1e-6)
        eta_sec = self.get_eta_seconds()
        progress_pct = 100.0 * self.get_progress()
        
        # Format message based on whether we know total steps
        if self.total_steps > 0:
            eta_str = self.format_time(eta_sec) if eta_sec != float('inf') else "??"
            msg = (
                f"\n[{progress_pct:5.1f}%] Step {self.current_step}/{self.total_steps} "
                f"({speed:6.2f} step/s) "
                f"ETA {eta_str} "
                f"GPU {self.get_gpu_memory()}"
            )
        else:
            # Unknown total (iterable dataset)
            msg = (
                f"\n[Step {self.current_step}] "
                f"({speed:6.2f} step/s) "
                f"GPU {self.get_gpu_memory()}"
            )
        
        if metrics:
            metric_str = " ".join(f"{k}={v:.4f}" for k, v in list(metrics.items())[:4])
            msg += f"\n        {metric_str}"
        
        logger.info(msg)
        self.last_log_step = self.current_step
        self.last_log_time = time.time()


class EpochTracker:
    """Track one full epoch with progress bar."""
    
    def __init__(self, epoch: int, total_epochs: int, total_batches: int):
        self.epoch = epoch
        self.total_epochs = total_epochs
        self.total_batches = total_batches
        self.progress = ProgressTracker(total_batches, f"Epoch {epoch}/{total_epochs}")
        self.metrics = MetricsTracker()
        self.start_time = time.time()
    
    def log_batch(self, batch_idx: int, **metrics):
        """Log metrics for batch."""
        self.metrics.update(**metrics)
        self.progress.update(1)
        
        if batch_idx > 0 and batch_idx % 50 == 0:
            avg_metrics = {k: self.metrics.get_avg(k) for k in metrics.keys()}
            self.progress.log_progress(avg_metrics, log_interval=50)
    
    def finish(self):
        """Finalize epoch, return summary."""
        elapsed = time.time() - self.start_time
        real_batches = self.progress.current_step  # Actual batches processed
        summary = {
            'epoch': self.epoch,
            'total_epochs': self.total_epochs,
            'batches': real_batches if self.total_batches == 0 else self.total_batches,
            'time_s': elapsed,
        }
        
        # Epoch averages
        for metric_name in self.metrics.totals.keys():
            summary[metric_name] = self.metrics.get_epoch_avg(metric_name)
        
        logger.info(
            f"Epoch {self.epoch}/{self.total_epochs} "
            f"({elapsed:.1f}s) — "
            f"loss={summary.get('loss', 0):.4f} "
            f"acc={summary.get('policy_acc_top1', 0):.3f}"
        )
        return summary


def format_metrics(metrics: Dict, title: str = "Metrics") -> str:
    """Pretty-print metrics dict."""
    lines = [f"{'='*50}", f"  {title}", f"{'='*50}"]
    for key, val in sorted(metrics.items()):
        if isinstance(val, float):
            lines.append(f"  {key:<30s}: {val:>12.6f}")
        else:
            lines.append(f"  {key:<30s}: {val:>12}")
    lines.append(f"{'='*50}")
    return "\n".join(lines)
