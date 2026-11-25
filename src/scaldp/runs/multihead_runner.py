"""Scope: Multihead orchestration; composes existing learner, logger and media; shared lifecycle from runs.lifecycle. NOT congruent with canonical_reverse_base; not a Base control or action-matching evidence.
Non-goals: No algorithm, logging, format or validation-order changes.
Shapes: Existing family observation/action and checkpoint shapes.
Dtype/device: Preserve tensor placement and dtype.
RNG: Preserve constructor, sampling and restore order; shared RNG helpers live in checkpoints.io.
Gradients: Preserve attached learner terms and detached collection/metrics.
State identity: No new module nesting or state keys; checkpoint fields keep their order.
Configuration: Existing family settings and frozen versioned contracts.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, cast

from scaldp.runs.lifecycle import RunSession

import torch

from scaldp.checkpoints.io import (
    load_checkpoint,
    save_checkpoint,
)
from scaldp.envs.oracle_labels import OracleLabelBatch, route_switches
from scaldp.training_eval.common import _mean_or_none
from scaldp.training_eval.common import _scalar_log, release_cached_memory
from scaldp.runs.metadata import checkpoint_metadata
from scaldp.trainers.multihead import (
    MultiTeacherStudentTrainer,
)
from scaldp.runs.telemetry import RunLogger


from scaldp.training_eval.common import oracle_metrics


class StudentMjlabRunner:
    def __init__(
        self,
        env: Any,
        config: dict[str, Any],
        log_dir: Path,
        repo_root: Path,
        teachers: Any,
        logger: RunLogger | None = None,
        video_seconds: float = 10.0,
    ) -> None:
        self.env = env
        self.config = config
        self.log_dir = log_dir
        self.repo_root = repo_root
        self.session = RunSession.attach(
            logger
            or RunSession.open(
                False, project="", run_name="", config=config, log_root=log_dir
            ),
            log_dir,
        )
        self.logger = self.session
        self.video_seconds = video_seconds
        self.routing_mode = str(config["routing_mode"])
        self.trainer = MultiTeacherStudentTrainer(
            config, env.num_envs, env.device, teachers
        )
        self.actor_raw, self.critic_raw = env.reset()
        self.actor_obs, self.critic_obs = self.trainer.normalize_collection(
            self.actor_raw, self.critic_raw
        )
        self.episode_return = torch.zeros(env.num_envs, device=env.device)
        self.episode_length = torch.zeros(env.num_envs, device=env.device)
        self.previous_labels: torch.Tensor | None = None

    @property
    def progress(self) -> float:
        """Fraction of the transition budget consumed -- the KD anneal's only input."""
        budget = int(self.config["training"]["total_transitions"])
        return min(self.trainer.global_transitions / budget, 1.0) if budget > 0 else 1.0

    def collect_and_update(self) -> dict[str, float]:
        rollout_steps = self.config["training"]["rollout_steps"]
        finished_returns: list[float] = []
        finished_lengths: list[float] = []
        terminated_count = 0.0
        environment_log: dict[str, list[float]] = {}
        routing_log: dict[str, list[float]] = {}
        for _ in range(rollout_steps):
            episode_length = self.env.episode_length_buf.clone()
            labels = self.env.terrain_labels()
            for key, value in oracle_metrics(
                labels, self.trainer.families, self.previous_labels
            ).items():
                routing_log.setdefault(key, []).append(value)
            self.previous_labels = labels.labels
            with torch.no_grad():
                # The teachers see the RAW observation: they carry their own normalizer
                # from PPO training and must never see the student's statistics.
                teacher_actions = self.trainer.teacher_targets(
                    self.actor_raw, labels.labels
                )
                action, value = self.trainer.action_and_value(
                    self.actor_obs, self.critic_obs, labels.labels, sampler="sde"
                )
            next_actor_raw, next_critic_raw, reward, terminated, truncated, info = (
                self.env.step(action)
            )
            self.episode_return += reward
            self.episode_length += 1
            done = terminated | truncated
            if bool(done.any()):
                done_ids = done.nonzero(as_tuple=False).flatten()
                finished_returns.extend(self.episode_return[done_ids].tolist())
                finished_lengths.extend(self.episode_length[done_ids].tolist())
                terminated_count += float(terminated[done_ids].sum())
                self.episode_return[done_ids] = 0.0
                self.episode_length[done_ids] = 0.0
            for log_key, log_value in _scalar_log(info).items():
                environment_log.setdefault(log_key, []).append(log_value)
            with torch.no_grad():
                next_actor_obs, next_critic_obs = self.trainer.normalize_collection(
                    next_actor_raw, next_critic_raw
                )
                _, bootstrap = self.trainer.action_and_value(
                    next_actor_obs, next_critic_obs, labels.labels, sampler="sde"
                )
            self.trainer.add_transition(
                actor_observations=self.actor_obs,
                critic_observations=self.critic_obs,
                next_actor_observations=next_actor_obs,
                next_critic_observations=next_critic_obs,
                actions=action,
                rewards=reward,
                terminated=terminated,
                truncated=truncated,
                values=value,
                bootstrap_values=bootstrap,
                episode_lengths=episode_length,
                terrain_labels=labels.labels,
                label_valid=labels.valid,
                teacher_actions=teacher_actions,
            )
            self.actor_raw, self.critic_raw = next_actor_raw, next_critic_raw
            self.actor_obs, self.critic_obs = next_actor_obs, next_critic_obs
        metrics = self.trainer.update(self.progress)
        if finished_returns:
            metrics["episode_return_mean"] = sum(finished_returns) / len(
                finished_returns
            )
            metrics["episode_length_mean"] = sum(finished_lengths) / len(
                finished_lengths
            )
            metrics["episodes_finished"] = float(len(finished_returns))
            metrics["terminated_fraction"] = terminated_count / len(finished_returns)
        for key, values in environment_log.items():
            metrics[f"env/{key}"] = sum(values) / len(values)
        for key, values in routing_log.items():
            metrics[key] = sum(values) / len(values)
        return metrics

    def save(self, name: str | None = None) -> Path:
        path = self.log_dir / (name or f"model_{self.trainer.global_transitions}.pt")
        metadata = checkpoint_metadata(self.config, self.repo_root, "sde")
        metadata["routing_mode"] = self.routing_mode
        metadata["terrain_columns"] = [
            {
                "column": column.column,
                "sub_terrain": column.sub_terrain,
                "family": column.family,
            }
            for column in self.env.column_map
        ]
        environment_config = self.env.env.cfg
        metadata["resolved_environment_config"] = {
            "type": f"{type(environment_config).__module__}.{type(environment_config).__qualname__}",
            "repr": repr(environment_config),
        }
        payload = self.trainer.checkpoint_payload(self.routing_mode, metadata)
        RunSession.write_checkpoint(path, payload, numbered=False)
        loaded = load_checkpoint(path, map_location=self.env.device)
        original = payload["student_checkpoint"]["student"]
        restored = loaded["student_checkpoint"]["student"]
        if original.keys() != restored.keys() or any(
            not torch.equal(original[key], restored[key]) for key in original
        ):
            raise RuntimeError("student checkpoint round-trip differs")
        return path

    def load(self, path: str | Path) -> None:
        payload = load_checkpoint(path, map_location=self.env.device)
        if payload["metadata"].get("task_id") != self.config["task_id"]:
            raise ValueError("checkpoint task does not match requested environment")
        self.trainer.load_checkpoint_payload(payload)
        with torch.no_grad():
            self.actor_obs = self.trainer.actor_normalizer(self.actor_raw)
            self.critic_obs = self.trainer.critic_normalizer(self.critic_raw)

    @torch.no_grad()
    def evaluate(self, episodes: int) -> dict[str, Any]:
        from scaldp.training_eval.training import multihead_evaluate

        return multihead_evaluate(self, episodes)

    def train(self, max_iterations: int | None = None) -> Path:
        budget = int(self.config["training"]["total_transitions"])
        checkpoint_interval = int(
            self.config["training"]["checkpoint_interval_transitions"]
        )
        evaluation_interval = int(
            self.config["training"]["evaluation_interval_transitions"]
        )
        # Same split as the specialist runner: metrics every evaluation, clip every
        # Nth. See trudi/runner.py:train for why this is derived from the transition
        # grid rather than counted.
        video_every = max(
            1, int(self.config["training"].get("video_every_n_evaluations", 1))
        )
        next_checkpoint = (
            (self.trainer.global_transitions // checkpoint_interval) + 1
        ) * checkpoint_interval
        next_evaluation = (
            (self.trainer.global_transitions // evaluation_interval) + 1
        ) * evaluation_interval
        latest: Path | None = None
        while self.trainer.global_transitions < budget:
            if max_iterations is not None and self.trainer.iteration >= max_iterations:
                break
            started = time.perf_counter()
            metrics = self.collect_and_update()
            metrics.update(
                iteration=self.trainer.iteration,
                transitions=self.trainer.global_transitions,
                progress=self.progress,
                seconds=time.perf_counter() - started,
            )
            print(json.dumps(metrics, sort_keys=True), flush=True)
            self.logger.log(
                metrics, prefix="train", step=self.trainer.global_transitions
            )
            if self.trainer.global_transitions >= next_checkpoint:
                latest = self.save()
                next_checkpoint += checkpoint_interval
            if self.trainer.global_transitions >= next_evaluation:
                try:
                    report = self.evaluate(int(self.config["evaluation"]["episodes"]))
                except (torch.cuda.OutOfMemoryError, RuntimeError) as error:
                    print(
                        f"[student] evaluation failed at {self.trainer.global_transitions}: {error}",
                        flush=True,
                    )
                    release_cached_memory()
                else:
                    console = {
                        k: v for k, v in report.items() if k != "episodes_detail"
                    }
                    print(json.dumps(console, sort_keys=True), flush=True)
                    self.logger.log(
                        report,
                        prefix="evaluation",
                        step=self.trainer.global_transitions,
                    )
                if (
                    self.trainer.global_transitions // evaluation_interval
                ) % video_every == 0:
                    RunSession.attach(self.logger, self.log_dir).report(
                        "media", lambda: self.record_clip()
                    )
                next_evaluation += evaluation_interval
        return (
            self.save("model_final.pt")
            if latest is None or latest.name != "model_final.pt"
            else latest
        )

    def record_clip(self) -> Path | None:
        from scaldp.media.schedule import multihead_record_clip

        return multihead_record_clip(self)


__all__ = ["oracle_metrics", "StudentMjlabRunner"]
