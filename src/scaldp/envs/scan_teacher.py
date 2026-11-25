"""Scope: Admit and cache the native noisy scan actor on a depth world.
Non-goals: No camera/critic bridge, teacher loading or observation computation.
Shapes: Float32 (B,234) or (B,388), exact native scan actor signature.
Dtype/device: Convert the manager result to float32; retain its device.
RNG: Refresh from reset/step results only; provider reads draw no noise.
Gradients: Cache detached copies and return owned copies to consumers.
State identity: One provider shared by KD, AM and managed diagnostics.
Configuration: Compare the actual group and scan sensor against the native recipe.
"""

from __future__ import annotations
import copy
from scaldp.observations.contracts import actor_observation_signature, facts, freeze
from scaldp.observations.extract import extract_scan_teacher_observation

__all__ = ["ScanTeacherObservation"]


class ScanTeacherObservation:
    def __init__(self, cfg):
        from mjlab.tasks.registry import load_env_cfg

        group = copy.deepcopy(cfg.observations["teacher_scan"])
        actual_name = group.terms["height_scan"].params["sensor_name"]
        native_name = actual_name.removeprefix("teacher_")
        forward = native_name == "forward_terrain_scan"
        task = "Unitree-Go2-Rough-G1Cmd-FwdScan" if forward else "Unitree-Go2-Rough-G1Cmd"
        native = load_env_cfg(task, play=False)
        self._observation_dim = 388 if forward else 234
        # Normalize the private sensor alias for comparison with source policies.
        group.terms["height_scan"].params["sensor_name"] = native_name
        sensor = copy.deepcopy(next(s for s in cfg.scene.sensors if s.name == actual_name))
        sensor.name = native_name

        def signature(group, sensors):
            return actor_observation_signature({
                "profile": "scan",
                "schema_version": 1,
                "groups": {"actor": [self._observation_dim]},
                "manager": {"actor": facts(group)},
                "sensors": facts(sensors),
            })

        actual = signature(group, (sensor,))
        expected = signature(native.observations["actor"], native.scene.sensors)
        if actual != expected or tuple(cfg.observations["teacher_scan"].terms) != tuple(
            native.observations["actor"].terms
        ):
            raise ValueError("scan teacher observation signature differs from native noisy actor")
        self._signature = freeze(actual)
        self._scan = None

    def refresh(self, observation, info, *, batch_size, device):
        # Invalidate first: a failed refresh cannot serve the previous state.
        self._scan = None
        scan = extract_scan_teacher_observation(
            observation, info, observation_dim=self._observation_dim
        )
        if scan.shape[0] != batch_size or scan.device != device:
            raise ValueError("scan teacher group must share actor batch size and device")
        self._scan = scan.detach().clone()

    def observation(self):
        if self._scan is None:
            raise RuntimeError("scan teacher observation requires a successful reset/step refresh")
        return self._signature, self._scan.clone()
