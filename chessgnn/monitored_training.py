"""
Enhanced Phase Trainers with Real-Time Monitoring

Wraps Phase trainers with detailed progress tracking.
"""

import logging
from typing import Dict
import torch
from torch.utils.data import DataLoader

from .training import (
    Phase1Trainer, Phase2Trainer, Phase3TrainerLegacy, Phase3SelfPlayTrainer,
    TrainConfig,
)
from .model import ChessGNNModel
from .monitoring import EpochTracker, format_metrics

logger = logging.getLogger('train')

# Backward compat alias
Phase3Trainer = Phase3TrainerLegacy


class MonitoredPhase1Trainer(Phase1Trainer):
    """Full-game Phase 1 trainer with progress monitoring."""

    def train_epoch_monitored(
        self, dataloader: DataLoader, epoch: int, total_epochs: int,
        max_batches: int = 0,
    ) -> Dict:
        self.model.train()

        try:
            total_batches = len(dataloader)
        except (TypeError, AttributeError):
            total_batches = max_batches if max_batches > 0 else 0

        tracker = EpochTracker(epoch, total_epochs, total_batches)

        for batch_idx, batch in enumerate(dataloader):
            step_metrics = self.train_step(batch)
            tracker.log_batch(batch_idx, **step_metrics)
            if max_batches > 0 and batch_idx >= max_batches - 1:
                break

        self.end_epoch()
        summary = tracker.finish()
        logger.info(format_metrics(summary, f"Phase 1 Epoch {epoch}"))
        return summary


class MonitoredPhase2Trainer(Phase2Trainer):
    """Full-game Phase 2 trainer with progress monitoring."""

    def train_epoch_monitored(
        self, dataloader: DataLoader, epoch: int, total_epochs: int,
        max_batches: int = 0,
    ) -> Dict:
        self.model.train()

        try:
            total_batches = len(dataloader)
        except (TypeError, AttributeError):
            total_batches = max_batches if max_batches > 0 else 0

        tracker = EpochTracker(epoch, total_epochs, total_batches)

        for batch_idx, batch in enumerate(dataloader):
            step_metrics = self.train_step(batch, epoch)
            tracker.log_batch(batch_idx, **step_metrics)
            if max_batches > 0 and batch_idx >= max_batches - 1:
                break

        summary = tracker.finish()
        logger.info(format_metrics(summary, f"Phase 2 Epoch {epoch}"))
        return summary


class MonitoredPhase3Trainer(Phase3TrainerLegacy):
    """Full-game Phase 3 trainer with progress monitoring (legacy)."""

    def train_epoch_monitored(
        self, dataloader: DataLoader, epoch: int, total_epochs: int,
        max_batches: int = 0,
    ) -> Dict:
        self.model.train()

        try:
            total_batches = len(dataloader)
        except (TypeError, AttributeError):
            total_batches = max_batches if max_batches > 0 else 0

        tracker = EpochTracker(epoch, total_epochs, total_batches)

        for batch_idx, batch in enumerate(dataloader):
            step_metrics = self.train_step(batch)
            tracker.log_batch(batch_idx, **step_metrics)
            if max_batches > 0 and batch_idx >= max_batches - 1:
                break

        summary = tracker.finish()
        logger.info(format_metrics(summary, f"Phase 3 Epoch {epoch}"))
        return summary


class MonitoredPhase3SelfPlayTrainer(Phase3SelfPlayTrainer):
    """Self-Play Phase 3 trainer with progress monitoring."""

    def train_iteration_monitored(
        self, iteration: int, total_iterations: int,
    ) -> Dict:
        """One iteration with progress tracking."""
        # Phase A: Generate games
        gen_stats = self.generate_games(self.config.phase3_games_per_iter)
        logger.info(
            f"  Generated {gen_stats['games_played']} games "
            f"(avg_len={gen_stats['avg_length']:.0f}, "
            f"W={gen_stats['white_wins']} B={gen_stats['black_wins']} "
            f"D={gen_stats['draws']})"
        )

        if len(self.replay_buffer) < self.config.phase3_position_batch_size:
            return gen_stats

        # Phase B: Train with progress tracking
        n_train = self.config.phase3_train_steps_per_iter
        tracker = EpochTracker(iteration, total_iterations, n_train)

        for step_idx in range(n_train):
            step_metrics = self.train_step()
            tracker.log_batch(step_idx, **step_metrics)

        summary = tracker.finish()
        summary.update(gen_stats)
        logger.info(format_metrics(summary, f"Phase 3 Iter {iteration}"))
        return summary
