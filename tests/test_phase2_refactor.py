"""Focused regression tests for the Phase-2 refactor path."""

from __future__ import annotations

import os
import sys

import chess
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chessgnn.data_pipeline import chess_collate_fn, legal_moves_mask, move_to_index
from chessgnn.graph_representation import board_to_graph
from chessgnn.model import ChessGNNModel
from chessgnn.training import (
    Phase2ATrainer,
    Phase2BTrainer,
    Phase2CTrainer,
    Phase2DTrainer,
    Phase2GateMetricTracker,
    Phase2Trainer,
    TrainConfig,
    TrainingOrchestrator,
    find_phase2_split_resume_checkpoint,
    load_phase2_stage_checkpoint,
    phase2_stage_checkpoint_name,
    save_phase2_stage_checkpoint,
)


def _tiny_model(**kwargs) -> ChessGNNModel:
    """Build a lightweight model for CPU regression tests."""
    defaults = dict(
        d_node=32,
        d_edge=16,
        d_z=64,
        d_s=32,
        d_p=16,
        n_heads=4,
        n_gnn_layers=1,
        n_game_transformer_layers=1,
        n_transition_layers=1,
        d_ff=128,
        max_seq_len=4,
        diffusion_steps=3,
        n_diffusion_layers=1,
        n_ebm_layers=1,
        n_ebm_heads=2,
        d_hidden_policy=64,
        dropout=0.0,
    )
    defaults.update(kwargs)
    return ChessGNNModel(**defaults)


def _collated_phase2_batch() -> dict:
    """Create a compact t -> t+1 batch with valid actions and legal masks."""
    moves = ["e2e4", "e7e5", "g1f3", "b8c6"]
    board = chess.Board()
    graphs_t = []
    legal_masks = []
    action_targets = []
    graphs_t1 = []

    for uci in moves:
        graphs_t.append(board_to_graph(board))
        legal_masks.append(legal_moves_mask(board))
        action_targets.append(move_to_index(chess.Move.from_uci(uci), board.turn))
        board.push_uci(uci)
        graphs_t1.append(board_to_graph(board))

    sample = {
        "graph_seq_t": graphs_t,
        "graph_seq_t1": graphs_t1,
        "attention_mask": torch.ones(len(moves), dtype=torch.bool),
        "attention_mask_t1": torch.ones(len(moves), dtype=torch.bool),
        "legal_masks": legal_masks,
        "policy_targets": action_targets,
        "value_targets": [0.0] * len(moves),
    }
    return chess_collate_fn([sample, sample])


def test_action_conditioned_transition_paths() -> None:
    """Transition supports explicit action plans for dreaming and rollouts."""
    model = _tiny_model()
    z_start = torch.randn(2, model.d_z)
    actions = torch.randint(0, 64 * 64, (2, 3))

    dream = model.transition.dream(z_start, n_steps=3, action_sequence=actions)
    rollout = model.transition.rollout_with_actions(z_start, actions)

    assert dream.shape == (4, 2, model.d_z)
    assert rollout.shape == (2, 4, model.d_z)
    assert torch.isfinite(dream).all()
    assert torch.isfinite(rollout).all()


def test_phase2_reports_new_health_metrics() -> None:
    """Phase-2 trainer exposes rollout/reconstruction/latent diagnostics."""
    model = _tiny_model()
    config = TrainConfig(
        device="cpu",
        phase2_freeze_encoder_epochs=0,
        phase2_encoder_receives_vae_grad=True,
        phase2_transition_rollout_horizon=2,
        phase2_recon_positions=1,
        phase2_ebm_diffusion_negative_steps=1,
    )
    trainer = Phase2Trainer(model, config)

    metrics = trainer.train_step(_collated_phase2_batch(), epoch=1)

    for key in (
        "transition_rollout",
        "recon_node",
        "recon_edge_exist",
        "active_dims",
        "posterior_std_mean",
        "diffusion_policy_consistency",
        "encoder_grad_path_enabled",
    ):
        assert key in metrics


def test_phase2_split_config_defaults_and_checkpoint_names() -> None:
    """Split pipeline is the default and has stable checkpoint names."""
    config = TrainConfig(device="cpu")

    assert config.phase2_split_enabled is True
    assert phase2_stage_checkpoint_name("2a", final=True) == "v2_phase2a_final.pt"
    assert phase2_stage_checkpoint_name("2b", final=True) == "v2_phase2b_final.pt"
    assert phase2_stage_checkpoint_name("2c", final=True) == "v2_phase2c_final.pt"
    assert phase2_stage_checkpoint_name("2d", final=True) == "v2_phase2_final.pt"
    assert phase2_stage_checkpoint_name("2d", epoch=7) == "v2_phase2d_ep7.pt"


def test_phase2_stage_selective_module_init() -> None:
    """Selective Phase 2 stages can be constructed without missing attributes."""
    model_2a = _tiny_model(phase2_stage="2a", include_phase3_modules=False)
    assert model_2a.vae_decoder is not None
    assert model_2a.h_node_to_z is not None
    assert model_2a.value_head_z is not None
    assert model_2a.policy_head_z is not None
    assert model_2a.transition is None
    assert model_2a.diffusion is None
    assert model_2a.ebm is None
    assert model_2a.phase2_parameters()["transition"] == []
    assert model_2a.param_count()["transition"] == 0

    model_2b = _tiny_model(phase2_stage="2b", include_phase3_modules=False)
    assert model_2b.transition is not None
    assert model_2b.vae_decoder is None
    assert model_2b.diffusion is None
    assert model_2b.ebm is None
    assert model_2b.phase2_parameters()["transition"]
    assert model_2b.phase2_parameters()["diffusion"] == []

    model_2c = _tiny_model(phase2_stage="2c", include_phase3_modules=False)
    assert model_2c.diffusion is not None
    assert model_2c.policy_head_z is not None
    assert model_2c.transition is None
    assert model_2c.vae_decoder is None
    assert model_2c.ebm is None

    model_full = _tiny_model(phase2_stage="full", include_phase3_modules=False)
    assert model_full.transition is not None
    assert model_full.diffusion is not None
    assert model_full.ebm is not None

    model_2d = _tiny_model(phase2_stage="2d", include_phase3_modules=False)
    assert model_2d.vae_decoder is not None
    assert model_2d.h_node_to_z is not None
    assert model_2d.transition is not None
    assert model_2d.diffusion is not None
    assert model_2d.ebm is not None


def test_phase2_stage_checkpoint_helpers_roundtrip(tmp_path) -> None:
    """Stage checkpoint helpers save, load, and report the next resume stage."""
    model = _tiny_model(phase2_stage="2a", include_phase3_modules=False)

    ckpt_path = save_phase2_stage_checkpoint(
        model,
        tmp_path,
        "2a",
        epoch=3,
        metrics={"loss": 1.25},
        gate_metrics={"active_dim_frac": 0.4},
        final=True,
    )

    resume = find_phase2_split_resume_checkpoint(tmp_path)
    assert resume["completed_stage"] == "2a"
    assert resume["resume_stage"] == "2b"
    assert resume["checkpoint_path"] == ckpt_path
    assert resume["checkpoint_is_final"] is True

    model_loaded = _tiny_model(phase2_stage="2a", include_phase3_modules=False)
    loaded = load_phase2_stage_checkpoint(model_loaded, ckpt_path)
    assert loaded["stage"] == "2A"
    assert loaded["metrics"]["loss"] == 1.25


def test_phase2a_trainer_trains_only_vae_foundation_modules() -> None:
    """Stage 2A trains VAE/head modules and leaves transition/diffusion/EBM unloaded."""
    model = _tiny_model(phase2_stage="2a", include_phase3_modules=False)
    config = TrainConfig(
        device="cpu",
        phase2_recon_positions=1,
        phase2a_max_epochs=1,
        phase2_max_steps_per_epoch=1,
    )
    trainer = Phase2ATrainer(model, config)

    assert model.transition is None
    assert model.diffusion is None
    assert model.ebm is None
    assert not any(p.requires_grad for p in model.game_transformer.parameters())
    assert any(p.requires_grad for p in model.vae_posterior.parameters())

    metrics = trainer.train_step(_collated_phase2_batch(), epoch=1)

    for key in (
        "vae",
        "recon",
        "kl",
        "value_z",
        "policy_z",
        "bridge",
        "active_dim_frac",
        "posterior_std_mean",
    ):
        assert key in metrics
        assert torch.isfinite(torch.tensor(metrics[key]))


def test_phase2a_anchor_metrics_do_not_affect_backward_loss() -> None:
    """Stage 2A anchor losses are diagnostics, not dead weighted loss terms."""
    model = _tiny_model(phase2_stage="2a", include_phase3_modules=False)
    config = TrainConfig(
        device="cpu",
        phase2_recon_positions=1,
        phase2_anchor_value_weight=1000.0,
        phase2_anchor_policy_weight=1000.0,
    )
    trainer = Phase2ATrainer(model, config)

    metrics = trainer.train_step(_collated_phase2_batch(), epoch=1)
    expected = (
        metrics["recon_effective"]
        + metrics["beta"] * metrics["kl"]
        + config.phase2_value_z_weight * metrics["value_z"]
        + config.phase2_policy_z_weight * metrics["policy_z"]
        + config.phase2_bridge_weight * metrics["bridge"]
    )

    assert metrics["anchor_value"] >= 0.0
    assert metrics["anchor_policy"] >= 0.0
    assert abs(metrics["vae"] - expected) < 1e-4


def test_gate_plateau_rejects_increasing_losses() -> None:
    """Quality gates must not treat divergence as a plateau."""
    tracker = Phase2GateMetricTracker(window=3)
    for recon in (1.0, 1.0, 1.0, 1.2, 1.2, 1.2):
        tracker.update({"recon": recon})

    assert tracker.relative_improvement("recon", window=3) < 0.0
    assert not tracker.loss_plateau("recon", threshold=0.05, window=3)


def test_split_stage_trainers_do_not_inherit_joint_trainer() -> None:
    """Split trainers use helper composition instead of Phase2Trainer init."""
    assert not issubclass(Phase2ATrainer, Phase2Trainer)
    assert not issubclass(Phase2BTrainer, Phase2Trainer)
    assert not issubclass(Phase2CTrainer, Phase2Trainer)


def test_run_phase2a_saves_final_and_can_resume_periodic(tmp_path) -> None:
    """Orchestrator can run Stage 2A standalone and resume from periodic checkpoints."""
    dataloader = [_collated_phase2_batch()]
    config = TrainConfig(
        checkpoint_dir=str(tmp_path),
        device="cpu",
        phase2_recon_positions=1,
        phase2a_max_epochs=1,
        phase2_max_steps_per_epoch=1,
        save_interval=1,
    )
    model = _tiny_model(phase2_stage="2a", include_phase3_modules=False)
    orch = TrainingOrchestrator(model, config)

    history = orch.run_phase2a(dataloader)

    assert history
    assert (tmp_path / "v2_phase2a_ep1.pt").is_file()
    assert (tmp_path / "v2_phase2a_final.pt").is_file()

    periodic = torch.load(
        tmp_path / "v2_phase2a_ep1.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert periodic["trainer_state"]

    resumed_model = _tiny_model(phase2_stage="2a", include_phase3_modules=False)
    resumed_trainer = Phase2ATrainer(resumed_model, config)
    load_phase2_stage_checkpoint(resumed_model, tmp_path / "v2_phase2a_ep1.pt")
    resumed_trainer.load_state_dict(periodic["trainer_state"])
    metrics = resumed_trainer.train_step(_collated_phase2_batch(), epoch=1)
    assert "vae" in metrics


def test_phase2b_trainer_trains_only_transition() -> None:
    """Stage 2B freezes encoder/VAE and trains transition dynamics only."""
    model = _tiny_model(phase2_stage="2b", include_phase3_modules=False)
    config = TrainConfig(
        device="cpu",
        phase2b_max_epochs=1,
        phase2_max_steps_per_epoch=1,
    )
    trainer = Phase2BTrainer(model, config)

    assert model.transition is not None
    assert model.diffusion is None
    assert model.ebm is None
    assert not any(p.requires_grad for p in model.vae_posterior.parameters())
    assert any(p.requires_grad for p in model.transition.parameters())

    metrics = trainer.train_step(_collated_phase2_batch(), epoch=1)

    for key in ("transition", "transition_rollout", "weighted_loss"):
        assert key in metrics
        assert torch.isfinite(torch.tensor(metrics[key]))


def test_phase2c_trainer_trains_only_diffusion() -> None:
    """Stage 2C freezes encoder/VAE/heads and trains diffusion only."""
    model = _tiny_model(phase2_stage="2c", include_phase3_modules=False)
    config = TrainConfig(
        device="cpu",
        phase2c_max_epochs=1,
        phase2_max_steps_per_epoch=1,
    )
    trainer = Phase2CTrainer(model, config)

    assert model.diffusion is not None
    assert model.transition is None
    assert model.ebm is None
    assert model.policy_head_z is not None
    assert not any(p.requires_grad for p in model.vae_posterior.parameters())
    assert not any(p.requires_grad for p in model.policy_head_z.parameters())
    assert any(p.requires_grad for p in model.diffusion.parameters())

    metrics = trainer.train_step(_collated_phase2_batch(), epoch=1)

    for key in (
        "diffusion",
        "diffusion_node",
        "diffusion_edge",
        "cosine_sim_sampled_vs_real",
        "diffusion_node_edge_ratio",
    ):
        assert key in metrics
        assert torch.isfinite(torch.tensor(metrics[key]))


def test_run_phase2b_phase2c_save_final_and_resume_periodic(tmp_path) -> None:
    """Stages 2B/2C save final checkpoints and their periodic states resume."""
    dataloader = [_collated_phase2_batch()]
    config = TrainConfig(
        checkpoint_dir=str(tmp_path),
        device="cpu",
        phase2_recon_positions=1,
        phase2b_max_epochs=1,
        phase2c_max_epochs=1,
        phase2_max_steps_per_epoch=1,
        save_interval=1,
    )

    # Seed the prerequisite Stage 2A final checkpoint.
    model_2a = _tiny_model(phase2_stage="2a", include_phase3_modules=False)
    save_phase2_stage_checkpoint(
        model_2a,
        tmp_path,
        "2a",
        epoch=1,
        trainer_state={},
        metrics={},
        gate_metrics={},
        final=True,
    )

    model_2b = _tiny_model(phase2_stage="2b", include_phase3_modules=False)
    orch_2b = TrainingOrchestrator(model_2b, config)
    history_2b = orch_2b.run_phase2b(dataloader)
    assert history_2b
    assert (tmp_path / "v2_phase2b_ep1.pt").is_file()
    assert (tmp_path / "v2_phase2b_final.pt").is_file()

    periodic_2b = torch.load(
        tmp_path / "v2_phase2b_ep1.pt",
        map_location="cpu",
        weights_only=False,
    )
    resumed_2b = _tiny_model(phase2_stage="2b", include_phase3_modules=False)
    trainer_2b = Phase2BTrainer(resumed_2b, config)
    load_phase2_stage_checkpoint(resumed_2b, tmp_path / "v2_phase2b_ep1.pt")
    trainer_2b.load_state_dict(periodic_2b["trainer_state"])
    metrics_2b = trainer_2b.train_step(_collated_phase2_batch(), epoch=1)
    assert "transition" in metrics_2b

    model_2c = _tiny_model(phase2_stage="2c", include_phase3_modules=False)
    orch_2c = TrainingOrchestrator(model_2c, config)
    history_2c = orch_2c.run_phase2c(dataloader)
    assert history_2c
    assert (tmp_path / "v2_phase2c_ep1.pt").is_file()
    assert (tmp_path / "v2_phase2c_final.pt").is_file()

    periodic_2c = torch.load(
        tmp_path / "v2_phase2c_ep1.pt",
        map_location="cpu",
        weights_only=False,
    )
    resumed_2c = _tiny_model(phase2_stage="2c", include_phase3_modules=False)
    trainer_2c = Phase2CTrainer(resumed_2c, config)
    load_phase2_stage_checkpoint(resumed_2c, tmp_path / "v2_phase2c_ep1.pt")
    trainer_2c.load_state_dict(periodic_2c["trainer_state"])
    metrics_2c = trainer_2c.train_step(_collated_phase2_batch(), epoch=1)
    assert "diffusion" in metrics_2c


def test_phase2d_trainer_joint_refinement_uses_low_lrs() -> None:
    """Stage 2D trains all Phase-2 components jointly with low LR scaling."""
    model = _tiny_model(phase2_stage="2d", include_phase3_modules=False)
    config = TrainConfig(
        device="cpu",
        phase2_recon_positions=1,
        phase2d_epochs=1,
        phase2d_lr_multiplier=0.3,
        phase2d_ebm_lr=7e-5,
        phase2_max_steps_per_epoch=1,
        phase2_ebm_diffusion_negative_steps=1,
    )
    trainer = Phase2DTrainer(model, config)

    assert trainer.opt_vae.param_groups[0]["lr"] == config.phase2_lr_vae * 0.3
    assert trainer.opt_transition.param_groups[0]["lr"] == config.phase2_lr_transition * 0.3
    assert trainer.opt_diffusion.param_groups[0]["lr"] == config.phase2_lr_diffusion * 0.3
    assert trainer.opt_ebm.param_groups[0]["lr"] == config.phase2d_ebm_lr
    assert len(trainer.opt_encoder.param_groups[0]["params"]) == 1
    assert not any(p.requires_grad for p in model.game_transformer.parameters())

    metrics = trainer.train_step(_collated_phase2_batch(), epoch=1)

    for key in ("vae", "transition", "diffusion", "ebm", "weighted_loss"):
        assert key in metrics
        assert torch.isfinite(torch.tensor(metrics[key]))


def test_split_run_phase2_end_to_end_saves_final(tmp_path) -> None:
    """run_phase2 executes split stages even if the deprecated flag is false."""
    dataloader = [_collated_phase2_batch()]
    config = TrainConfig(
        checkpoint_dir=str(tmp_path),
        device="cpu",
        phase2_split_enabled=False,
        phase2_recon_positions=1,
        phase2a_max_epochs=1,
        phase2b_max_epochs=1,
        phase2c_max_epochs=1,
        phase2d_epochs=1,
        phase2_max_steps_per_epoch=1,
        phase2_ebm_diffusion_negative_steps=1,
        save_interval=1,
    )
    model = _tiny_model(phase2_stage="2a", include_phase3_modules=False)
    orch = TrainingOrchestrator(model, config)

    history = orch.run_phase2(dataloader)

    assert history
    assert (tmp_path / "v2_phase2a_final.pt").is_file()
    assert (tmp_path / "v2_phase2b_final.pt").is_file()
    assert (tmp_path / "v2_phase2c_final.pt").is_file()
    assert (tmp_path / "v2_phase2_final.pt").is_file()

    final = torch.load(
        tmp_path / "v2_phase2_final.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert final["phase"] == 2
    assert final["stage"] == "2D"
    target = _tiny_model(phase2_stage="2d", include_phase3_modules=False)
    target.load_state_dict(final["model_state_dict"])
