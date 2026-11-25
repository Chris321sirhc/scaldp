"""Interactive policy state, independent of Viser and simulator construction."""

from __future__ import annotations

import threading
import torch


class ControlPolicy:
    def __init__(self, actor, action_dim, device="cpu", camera_callback=None):
        self.actor, self.action_dim, self.device = actor, action_dim, device
        self.camera_callback = camera_callback
        self.zero = False
        self._lock = threading.RLock()

    def set_zero(self, enabled):
        with self._lock:
            enabled = bool(enabled)
            if self.zero and not enabled:
                self.actor.reset((0,))
            self.zero = enabled

    def reset(self, env_ids=(0,)):
        with self._lock:
            self.actor.reset(env_ids)

    def __call__(self, observation):
        with self._lock, torch.inference_mode():
            groups = (
                dict(observation)
                if not torch.is_tensor(observation)
                else {"actor": observation}
            )
            if self.camera_callback is not None and "camera" in groups:
                self.camera_callback(groups["camera"])
            batch = next(iter(groups.values())).shape[0]
            if self.zero:
                return torch.zeros(batch, self.action_dim, device=self.device)
            action = self.actor(groups)
            if (
                action.shape != (batch, self.action_dim)
                or not torch.isfinite(action).all()
            ):
                raise ValueError(
                    "policy returned invalid action shape or nonfinite actions"
                )
            return action


class SessionEnv:
    """Keep manual and automatic environment resets aligned with actor carry."""

    def __init__(self, env, policy, chooser=None):
        self.env, self.policy, self.chooser = env, policy, chooser

    def __getattr__(self, name):
        return getattr(self.env, name)

    def reset(self, *args, **kwargs):
        if self.chooser is not None:
            self.chooser.before_reset()
        result = self.env.reset(*args, **kwargs)
        self.policy.reset()
        if self.chooser is not None:
            self.chooser.after_reset()
        return result

    def step(self, actions):
        result = self.env.step(actions)
        # RslRlVecEnvWrapper returns observation, reward, dones, extras.
        done = result[2]
        ids = torch.nonzero(done, as_tuple=False).flatten().tolist()
        if ids:
            self.policy.reset(ids)
        return result


def depth_display_image(camera):
    """Encode the consumed normalized depth as RGB for Viser's image widget."""
    if camera.ndim != 4 or camera.shape[1] != 1:
        raise ValueError("depth display expects camera (N,1,H,W)")
    frame = ((camera[0, 0].detach().cpu() + 0.5).clamp(0, 1) * 255).to(torch.uint8)
    return frame.unsqueeze(-1).expand(-1, -1, 3).contiguous().numpy()
