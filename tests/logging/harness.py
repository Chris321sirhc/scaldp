"""Small environments, real CPU trainers and a recording W&B boundary."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any
import torch

from scaldp.trainers.base import create_base_trainer
from scaldp.config import load_config
from scaldp.supervision.oracle import OracleLabelBatch
from scaldp.runs.telemetry import RunLogger

ROOT = Path(__file__).resolve().parents[2]
JOINTS = (
    "hip_1",
    "ankle_1",
    "hip_2",
    "ankle_2",
    "hip_3",
    "ankle_3",
    "hip_4",
    "ankle_4",
)


class RecordingRun:
    id = "logging-test"
    step = 0

    def __init__(self):
        self.rows, self.notes = [], {}
        self.config = SimpleNamespace(update=self.update)

    def update(self, payload, allow_val_change=False):
        self.notes.update(payload)

    def log(self, payload, step=None):
        self.rows.append((dict(payload), step))


def logger() -> Any:
    result: Any = RunLogger.__new__(RunLogger)
    result.enabled = True
    result.run = RecordingRun()
    result._wandb = SimpleNamespace(Video=lambda path, format: ("video", path))
    return result


class TinyEnv:
    """Four independent one-step episodes, one off-grid oracle sample.

    Reward/termination log entries stand in for env-manager extras, not trainer
    metrics. The real task config and MetricsManager supply applied-action terms;
    missing configured terms remain absent rather than invented.
    """

    num_envs = 4
    device = torch.device("cpu")
    episode_length_buf = torch.zeros(4, dtype=torch.long)

    def __init__(self):
        self.reward: Any = 1.0
        self.complete = True
        self.labels = torch.tensor([0, 0, 1, 1])
        self.valid = torch.tensor([True, True, True, False])
        self.action_manager = SimpleNamespace(
            action=torch.zeros(4, 8),
            prev_action=torch.zeros(4, 8),
            prev_prev_action=torch.zeros(4, 8),
        )
        # Use the task's real configured terms and real MetricsManager. A missing
        # term stays missing today and starts emitting when P3 adds it to the fork.
        import src.tasks  # register repository task configs
        from mjlab.tasks.registry import load_env_cfg
        from mjlab.managers import MetricsManager

        cfg = load_env_cfg("Ant-Flat", play=False)
        selected = {
            key: value
            for key, value in cfg.metrics.items()
            if key
            in ("action_abs_mean", "action_saturation", "action_nominal_exceedance")
        }
        self.metrics_manager = MetricsManager(selected, self)

    def reset(self):
        return torch.zeros(4, 48), torch.zeros(4, 48)

    def close(self):
        pass

    def terrain_labels(self):
        return OracleLabelBatch(
            labels=self.labels,
            columns=torch.tensor([0, 0, 1, 7]),
            rows=torch.zeros(4, dtype=torch.long),
            column_in_range=self.valid,
            row_in_range=torch.ones(4, dtype=torch.bool),
        )

    def step(self, action):
        self.action_manager.action = action
        self.metrics_manager.compute()
        metrics = self.metrics_manager.reset() if self.complete else {}
        rewards = (
            self.reward.clone()
            if isinstance(self.reward, torch.Tensor)
            else torch.full((4,), self.reward)
        )
        return (
            torch.zeros(4, 48),
            torch.zeros(4, 48),
            rewards,
            torch.full((4,), self.complete, dtype=torch.bool),
            torch.zeros(4, dtype=torch.bool),
            {
                "log": {
                    "Episode_Reward/progress": float(rewards.mean()),
                    **(
                        {"Episode_Termination/torso_too_low": 4.0}
                        if self.complete
                        else {}
                    ),
                    **metrics,
                }
            },
        )


def config(*, guided=False, diagnostics=False):
    cfg = load_config(ROOT / "configs/trudi/ant_flat_vs_ppo.yaml")
    cfg["network"].update(
        actor_width=16, critic_width=16, critic_atoms=5, auxiliary_feature_dim=8
    )
    cfg["training"].update(
        rollout_steps=4,
        epochs=1,
        minibatches=1,
        total_transitions=10**9,
        checkpoint_interval_transitions=10**9,
        evaluation_interval_transitions=10**9,
        critic_boundary_restart_threshold=2.0,
        term_grad_norm_every=1 if diagnostics else 0,
    )
    cfg["monitor_current"] = {"enabled": False}
    if guided:
        from tests.trudi.test_trudi_candidate_a_routing import routed_trainer_config

        cfg["guided_distillation"] = routed_trainer_config()["guided_distillation"]
        cfg["terrain_family"] = "mixed"
        cfg["guided_distillation"]["diagnostics_every"] = 1 if diagnostics else 0
    return cfg


def runner(directory, *, student=False, guided=False, diagnostics=False) -> Any:
    from scaldp.runs.runner import CTrudiMjlabRunner
    from scaldp.runs.action_matching_runner import (
        ActionMatchingMjlabRunner,
    )
    from scaldp.actions.bounds import resolve_action_bounds
    from scaldp.supervision.guided_kd import TeacherCollectionStats

    cls = ActionMatchingMjlabRunner if student else CTrudiMjlabRunner
    result: Any = cls.__new__(cls)
    result.config = config(guided=guided, diagnostics=diagnostics)
    torch.manual_seed(0)
    result.trainer = create_base_trainer(result.config, 4, "cpu")
    result.env = TinyEnv()
    result.actor_raw, result.critic_raw = result.env.reset()
    result.actor_obs, result.critic_obs = result.trainer.normalize_collection(
        result.actor_raw, result.critic_raw
    )
    result.episode_return = torch.zeros(4)
    result.episode_length = torch.zeros(4)
    result.curriculum_audit = None
    result.logger = logger()
    result.log_dir = Path(directory)
    result.repo_root = ROOT
    result._stop_requested = False
    result.families = ("stairs", "slopes")
    result.save = (
        lambda name=None: result.log_dir
        / f"model_{result.trainer.global_transitions}.pt"
    )
    if student:
        result.task_episode_return = torch.zeros(4)
        result.previous_labels = None
        result.teacher_box = None
        result.teachers = SimpleNamespace(
            deterministic_targets=lambda obs, labels: torch.full((4, 8), 0.5)
        )
        result.support = resolve_action_bounds(None, 8)
        result.support_is_unit = True
        result.delta, result.lambda_, result.dt = 0.1, 0.5, 1 / 60
        result.distance_name = "huber"
        result.stairs_slice = {
            "enabled": False,
            "interval_transitions": 0,
            "replaces_mixed": False,
        }
    if guided:
        result._guided_gate = SimpleNamespace(
            routing=object(), query=lambda obs, labels: torch.full((4, 8), 0.5)
        )
        result._guided_collection_stats = TeacherCollectionStats(
            JOINTS, 0.02, families=result.families
        )
    return result


def wire(runner):
    return {
        key: value
        for payload, _step in runner.logger.run.rows
        for key, value in payload.items()
    }
