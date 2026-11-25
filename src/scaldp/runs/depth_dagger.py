"""Scope: Depth DAgger learner and routed targets; composes frozen teachers and CNN policy.
Non-goals: No algorithm, logging, format or validation-order changes.
Shapes: Existing family observation/action and checkpoint shapes.
Dtype/device: Preserve tensor placement and dtype.
RNG: Preserve constructor, sampling and restore order; shared RNG helpers live in checkpoints.io.
Gradients: Preserve attached learner terms and detached collection/metrics.
State identity: No new module nesting or state keys; checkpoint fields keep their order.
Configuration: Existing family settings and frozen versioned contracts.
"""

from __future__ import annotations

from scaldp.checkpoints.contracts import config_depth_encoder_kind, depth_encoder_schema
from scaldp.observations.depth_encoder_ids import ENCODER_V1
from scaldp.policies.depth import build_depth_cnn

import math
from dataclasses import replace
from typing import Sequence

import torch
from torch import Tensor

from scaldp.supervision.guided_kd import TeacherGate, TeacherGateError
from scaldp.config_guided import GuidedKdSettings
from scaldp.supervision.manifests import CANONICAL_FAMILIES

DEPTH_TASK_ID = "Unitree-Go2-Rough-G1Cmd-Depth"


class RoutedDepthTargets:
    """Use Gate G to query frozen Go2 specialists and keep validity separate."""

    def __init__(
        self,
        settings: GuidedKdSettings,
        *,
        env: object,
        oracle_families: Sequence[str],
        device: str | torch.device,
    ) -> None:
        routing = settings.routing
        if routing is None or not routing.experts:
            raise TeacherGateError("depth DAgger needs resolved routed experts")
        if routing.families != CANONICAL_FAMILIES:
            raise TeacherGateError(
                f"depth DAgger requires families {list(CANONICAL_FAMILIES)}"
            )
        if (settings.teacher.observation_dim, settings.teacher.action_dim) != (234, 12):
            raise TeacherGateError("depth DAgger teacher contract must be 234->12")
        # Keep only the typed, verified teacher metadata needed by Gate G; DAgger has no KD path.
        inactive = replace(
            settings, lambda_=0.0, sde_pass=False, teacher_action_distance=False
        )
        self.gate = TeacherGate(
            inactive,
            task_id=DEPTH_TASK_ID,
            terrain_family="mixed",
            teacher_observation_dim=234,
            device=device,
        )
        self.gate.validate_routing(oracle_families)
        self.action_contract = self.gate.validate_environment(env)

    @torch.no_grad()
    def query(
        self, raw_observation: Tensor, labels: Tensor, valid: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Return raw PPO means and the independent oracle learning mask."""
        if (
            valid.shape != labels.shape
            or valid.dtype != torch.bool
            or valid.device != raw_observation.device
        ):
            raise TeacherGateError(
                "depth DAgger validity must be a bool mask on the observation device"
            )
        return self.gate.query(raw_observation, labels), valid


class DepthDaggerRunner:
    """Collect bounded, student-visited depth transitions for routed DAgger."""

    def __init__(
        self,
        env,
        settings,
        *,
        oracle_families=CANONICAL_FAMILIES,
        device=None,
        targets=None,
        resolved_config=None,
        repo_root=None,
    ):
        import copy
        from pathlib import Path
        from tensordict import TensorDict
        from rsl_rl.storage import RolloutStorage
        from scaldp.observations.extract import extract_depth_observation_groups

        self.env = env
        self.device = torch.device(device or env.device)
        self.resolved_config = copy.deepcopy(resolved_config)
        self.config = self.resolved_config or {}
        self.repo_root = Path(repo_root or Path.cwd()).resolve()
        self.completed_cycles = self.optimizer_steps = self.transitions = 0
        self._collecting = False
        self.episode_returns = torch.zeros(env.num_envs, device=self.device)
        self.episode_lengths = torch.zeros(env.num_envs, device=self.device)
        self.groups = {"student": ["actor", "camera"]}
        self.steps = 24
        raw, info = self._result(env.env.reset())
        actor, camera, _critic, _teacher = extract_depth_observation_groups(
            raw, info, task_id=DEPTH_TASK_ID
        )
        env.refresh_observations(raw, info)
        self.obs = TensorDict(
            {"actor": actor, "camera": camera},
            batch_size=[env.num_envs],
            device=self.device,
        )
        self.student = self._make_student(
            self.obs, self.device, config_depth_encoder_kind(self.config)
        )
        self.student.update_normalization(self.obs)
        self.targets = targets or RoutedDepthTargets(
            settings, env=env.env, oracle_families=oracle_families, device=self.device
        )
        self.storage = RolloutStorage(
            "distillation",
            env.num_envs,
            self.steps,
            self.obs,
            [12],
            device=str(self.device),
        )
        self.valid = torch.zeros(
            self.steps, env.num_envs, dtype=torch.bool, device=self.device
        )
        self.optimizer = torch.optim.Adam(self.student.parameters(), lr=1e-3)
        self.max_grad_norm = 1.0

    @staticmethod
    def _result(result):
        return (
            result if isinstance(result, tuple) and len(result) == 2 else (result, {})
        )

    @staticmethod
    def build_env(config, num_envs, device, seed, *, render_mode=None):
        """Build the locked uniform depth grid after checking the registered camera."""
        from scaldp.envs.builders import build_mixed_family_env

        perception = config["perception"]

        def validate(cfg):
            sensors = {sensor.name: sensor for sensor in (cfg.scene.sensors or ())}
            camera = sensors.get(perception["sensor"])
            shape = tuple(config["contract"]["camera_shape"])
            if camera is None or (camera.height, camera.width, camera.fovy) != (
                shape[1],
                shape[2],
                perception["fovy"],
            ):
                raise ValueError("resolved depth camera differs from saved config")
            if camera.parent_body != perception["parent_body"] or tuple(
                camera.pos
            ) != tuple(perception["pos"]):
                raise ValueError("resolved depth mount differs from saved config")
            if tuple(camera.quat) != tuple(perception["quat"]):
                raise ValueError("resolved depth quaternion differs from saved config")
            term = cfg.observations["camera"].terms[perception["sensor"]]
            if (
                term.params["near"],
                term.params["far"],
                term.delay_min_lag,
                term.delay_max_lag,
            ) != (
                perception["near"],
                perception["far"],
                perception["latency_steps"],
                perception["latency_steps"],
            ):
                raise ValueError(
                    "resolved depth range or delay differs from saved config"
                )

        terrain = config["terrain"]
        kwargs = {"render_mode": render_mode} if render_mode else {}
        return build_mixed_family_env(
            num_envs,
            str(device),
            seed,
            task_id=DEPTH_TASK_ID,
            families=CANONICAL_FAMILIES,
            num_rows=10,
            num_cols=20,
            difficulty_range=tuple(terrain["difficulty_range"]),
            restrict_to_teacher_subterrains=True,
            family_allocation="uniform",
            configure_env_cfg=validate,
            **kwargs,
        )

    @classmethod
    def from_config(
        cls,
        config,
        settings,
        num_envs,
        device,
        seed,
        *,
        oracle_families=CANONICAL_FAMILIES,
        repo_root=None,
        run_dir=None,
    ):
        video = (config.get("logging") or {}).get("video") or {}
        if video.get("enabled") and run_dir is None:
            raise ValueError("depth DAgger training video requires a run directory")
        env = cls.build_env(
            config,
            num_envs,
            device,
            seed,
            render_mode="rgb_array" if video.get("enabled") else None,
        )
        if video.get("enabled"):
            from scaldp.media.training import attach_training_video

            attach_training_video(
                env,
                run_dir,
                interval=video["interval_transitions"],
                length=video["length_frames"],
            )
        return cls(
            env,
            settings,
            oracle_families=oracle_families,
            device=device,
            resolved_config=config,
            repo_root=repo_root,
        )

    @staticmethod
    def _make_student(obs, device, encoder_kind=ENCODER_V1):
        from scaldp.inference.loading import make_dagger_student

        return make_dagger_student(obs, device, encoder_kind)

    @torch.no_grad()
    def act(self, groups):
        from tensordict import TensorDict

        obs = TensorDict(
            groups, batch_size=[groups["actor"].shape[0]], device=self.device
        )
        action = self.student(obs)
        if not torch.isfinite(action).all():
            raise ValueError("depth DAgger student produced nonfinite actions")
        return action

    @torch.no_grad()
    def collect_rollout(self):
        from scaldp.observations.extract import extract_depth_observation_groups
        from scaldp.supervision.teacher_stats import TeacherActionStats
        from scaldp.runs.telemetry import finished_episode_metrics

        if self.storage.step:
            raise RuntimeError("clear the prior depth DAgger rollout before collecting")
        families = CANONICAL_FAMILIES
        route_counts = torch.zeros(len(families), dtype=torch.int64, device=self.device)
        valid_rows = invalid_rows = 0
        teacher_stats = TeacherActionStats(families)
        env_log, env_counts, finished_returns, finished_lengths = {}, {}, [], []
        self._collecting = True
        for row in range(self.steps):
            raw_teacher = self.env.teacher_observations()
            labels = self.env.terrain_labels()
            target, valid = self.targets.query(raw_teacher, labels.labels, labels.valid)
            valid_rows += int(valid.sum())
            invalid_rows += valid.numel() - int(valid.sum())
            route_counts += torch.bincount(
                labels.labels[valid], minlength=len(families)
            )
            teacher_stats.observe(target, labels.labels, valid)
            state = self.obs.clone()
            action = self.act({"actor": state["actor"], "camera": state["camera"]})
            result = self.env.env.step(action)
            observation, reward, terminated, truncated, info = result
            self.episode_returns += reward.float()
            self.episode_lengths += 1
            done = terminated.bool() | truncated.bool()
            if bool(done.any()):
                finished_returns.extend(self.episode_returns[done].tolist())
                finished_lengths.extend(self.episode_lengths[done].tolist())
                self.episode_returns[done] = 0
                self.episode_lengths[done] = 0
            entries = info.get("log", {}) if isinstance(info, dict) else {}
            if isinstance(entries, dict):
                for key, value in entries.items():
                    if isinstance(value, torch.Tensor) and value.numel() == 1:
                        value = value.item()
                    if (
                        isinstance(value, (int, float))
                        and not isinstance(value, bool)
                        and math.isfinite(value)
                    ):
                        env_log[key] = env_log.get(key, 0.0) + float(value)
                        env_counts[key] = env_counts.get(key, 0) + 1
            actor, camera, _critic, _teacher = extract_depth_observation_groups(
                observation, info, task_id=DEPTH_TASK_ID
            )
            self.env.refresh_observations(observation, info)
            transition = self.storage.Transition()
            transition.observations, transition.actions = state, action
            transition.privileged_actions, transition.rewards = target, reward.float()
            transition.dones = done
            self.storage.add_transition(transition)
            self.valid[row].copy_(valid)
            self.obs = type(self.obs)(
                {"actor": actor, "camera": camera},
                batch_size=[self.env.num_envs],
                device=self.device,
            )
        self._collecting = False
        self.transitions += self.storage.step * self.env.num_envs
        total_rows = self.storage.step * self.env.num_envs
        metrics = {
            "transitions": total_rows,
            "rollout_transitions": total_rows,
            "dagger/oracle/valid_fraction": valid_rows / total_rows,
            "dagger/oracle/invalid_rows": invalid_rows,
        }
        for index, family in enumerate(families):
            count = int(route_counts[index])
            metrics[f"dagger/oracle/count_{family}"] = count
            metrics[f"dagger/oracle/share_{family}"] = count / max(valid_rows, 1)
        metrics.update(
            {f"dagger/{key}": value for key, value in teacher_stats.drain().items()}
        )
        metrics.update({key: value / env_counts[key] for key, value in env_log.items()})
        episode_metrics = finished_episode_metrics(
            self, finished_returns, finished_lengths
        )
        if episode_metrics:
            metrics["Train/mean_reward"] = episode_metrics["rolling_task_return_mean"]
            metrics["Train/mean_episode_length"] = episode_metrics[
                "rolling_episode_length_mean"
            ]
        return {**metrics, "valid": self.valid[: self.storage.step]}

    def update(self):
        from tensordict import TensorDict

        if self.storage.step != self.steps:
            raise RuntimeError(f"depth DAgger update needs {self.steps} collected rows")
        count = int(self.valid.sum())
        if count == 0:
            self.storage.clear()
            self.valid.zero_()
            self.completed_cycles += 1
            return {"loss": None, "valid": 0, "skipped": True}
        self.optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for row in range(self.steps):
            mask = self.valid[row]
            if not mask.any():
                continue
            obs = self.storage.observations[row][mask]
            target = self.storage.privileged_actions[row][mask]
            error = (self.student(obs) - target).square().sum()
            loss = error / (12 * count)
            loss.backward()
            total += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(self.student.parameters(), self.max_grad_norm)
        self.optimizer.step()
        self.optimizer_steps += 1
        actor = self.storage.observations["actor"].reshape(-1, 47)
        self.student.update_normalization(
            TensorDict(
                {"actor": actor}, batch_size=[actor.shape[0]], device=self.device
            )
        )
        self.storage.clear()
        self.valid.zero_()
        self.completed_cycles += 1
        return {"loss": total, "valid": count, "skipped": False}

    @staticmethod
    def _schemas(config, teachers):
        from scaldp.checkpoints.depth import dagger_schemas

        return dagger_schemas(config, teachers)

    def _teacher_provenance(self):
        from scaldp.supervision.manifests import sha256

        routing = self.targets.gate.routing
        manifest = self.resolved_config["guided_distillation"]["teacher"]["manifest"]
        return {
            "manifest": manifest,
            "manifest_sha256": sha256(self.repo_root / manifest),
            "experts": [
                {
                    "family": e.family,
                    "path": e.path,
                    "task_id": e.task_id,
                    "sha256": e.sha256,
                }
                for e in routing.experts
            ],
        }

    @classmethod
    def _validate_payload(cls, payload):
        from scaldp.checkpoints.depth import validate_dagger_payload

        return validate_dagger_payload(payload)

    def checkpoint_payload(self):
        import copy
        from scaldp.checkpoints.io import (
            capture_rng_state,
        )

        if self.storage.step != 0 or bool(self.valid.any()):
            raise RuntimeError("checkpoint needs an empty rollout")
        if self.resolved_config is None:
            raise ValueError("checkpoint needs the resolved config")
        provenance = self._teacher_provenance()
        return {
            "format_version": 1,
            "algorithm": "routed_depth_dagger",
            "student": copy.deepcopy(self.student.state_dict()),
            "optimizer": copy.deepcopy(self.optimizer.state_dict()),
            "rng": capture_rng_state(),
            "clocks": {
                k: getattr(self, k)
                for k in ("completed_cycles", "optimizer_steps", "transitions")
            },
            "resolved_config": copy.deepcopy(self.resolved_config),
            "schemas": self._schemas(self.resolved_config, provenance),
            "storage": {"cursor": 0},
        }

    def load_checkpoint_payload(self, payload, *, training=False):
        import copy
        from scaldp.checkpoints.io import (
            restore_rng_state,
        )

        config, schemas = self._validate_payload(payload)
        if config != self.resolved_config:
            raise ValueError("checkpoint config differs from this runner")
        if hasattr(self, "targets") and schemas != self._schemas(
            config, self._teacher_provenance()
        ):
            raise ValueError("checkpoint teacher provenance differs")
        if training and (
            not hasattr(self, "targets")
            or self.storage.step != 0
            or bool(self.valid.any())
        ):
            raise RuntimeError("resume needs verified teachers and an empty rollout")
        try:
            self.student.load_state_dict(payload["student"], strict=True)
        except RuntimeError as error:
            raise ValueError(
                "depth DAgger student state does not match CNNModel schema"
            ) from error
        if training:
            self.optimizer.load_state_dict(payload["optimizer"])
            restore_rng_state(payload["rng"])
            for name, value in payload["clocks"].items():
                setattr(self, name, value)
        else:
            self.student.eval()
            [p.requires_grad_(False) for p in self.student.parameters()]
        return copy.deepcopy(schemas)

    @classmethod
    def from_checkpoint(cls, payload, *, device="cpu"):
        from scaldp.inference.loading import load_dagger_actor

        return load_dagger_actor(payload, device=device)


__all__ = ["RoutedDepthTargets", "DepthDaggerRunner", "DEPTH_TASK_ID", "_CNN_CONFIG"]


from scaldp.checkpoints.depth import _CNN_CONFIG, dagger_model_schema as _model_schema


# Preserve historical pickle lookup paths after the owner move.
RoutedDepthTargets.__module__ = "scaldp.trainers.depth_dagger"
DepthDaggerRunner.__module__ = "scaldp.trainers.depth_dagger"
