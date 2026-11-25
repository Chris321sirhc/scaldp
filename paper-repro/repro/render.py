"""Roll out one episode and turn it into frames, for our arm.

Transcribed from `reppo_dime_rev_kl.py:613-747` (`make_render_fn`), mjx branch only.
The reference arm gets video for free because that function is inside the trainer it
runs; our arm reimplements the trainer's outer loop and so inherited none of it. All
40 our-arm cells of campaign 6726574 recorded zero videos for exactly that reason,
while all 35 reference cells recorded four each.

The two details worth copying rather than reinventing:

- The render env is `make_env`'s SECOND return at `num_envs=1`. The first is the
  RandomizeInitialWrapper, which stores its state as `env_state` and has no
  `render_trajectory`; patch 0001 fixed the same mistake upstream-side.
- Frames come from every SECOND step (`i % 2 == 0`), which is what upstream does to
  keep the video small. At 30 fps a 1000-step DMC episode is then a 16-second clip.

mjlab is deliberately not handled: `MjlabEnvWrapper.render_trajectory` raises, because
mjlab records through its own recorder. An mjlab task asking for video gets a clear
refusal rather than an empty file.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import torch

FRAME_STRIDE = 2  # `reppo_dime_rev_kl.py:719-720`
RENDER_FPS = 30  # cfg.hyperparameters.render_fps default, `:910`


def make_render_env(plan, seed: int):
    """A single-environment copy of the task, used only for video."""
    if plan.task.backend != "mjx":
        raise NotImplementedError(
            f"video for the {plan.task.backend!r} backend is not wired up. mjlab records "
            "through mjlab's own recorder, not through render_trajectory."
        )
    from src.env_utils.torch_wrappers.mujoco_playground_env import make_env

    _, render_env = make_env(
        env_name=plan.task.upstream_env,
        seed=seed,
        num_envs=1,
        num_eval_envs=1,
        device_rank=0,
        use_tuned_reward=False,
        use_domain_randomization=False,
        use_push_randomization=False,
    )
    return render_env


@torch.no_grad()
def render_episode(
    render_env: Any,
    act: Callable[[torch.Tensor], torch.Tensor],
    normalize: Callable[[torch.Tensor], torch.Tensor],
    *,
    height: int = 240,
    width: int = 320,
) -> np.ndarray | None:
    """One deterministic episode as a (T, H, W, C) uint8 array, or None.

    `act` is the same deterministic ODE sampler `repro.evaluate` measures with, so
    the clip shows the policy the number describes rather than a stochastic cousin
    of it.
    """
    obs = render_env.reset()
    states = [render_env.state]

    for step in range(render_env.max_episode_steps):
        actions = act(normalize(obs))
        next_obs, _, dones, _, _ = render_env.step(actions)
        if step % FRAME_STRIDE == 0:
            states.append(render_env.state)
        if dones.any():
            break
        obs = next_obs

    frames = render_env.render_trajectory(states, height=height, width=width)
    if frames is None or len(frames) == 0:
        return None
    return np.asarray(frames)


def as_wandb_video(frames: np.ndarray, fps: int = RENDER_FPS):
    """(T, H, W, C) -> a `wandb.Video`, in the layout wandb wants.

    Upstream writes GIF here (`:1220`). We write mp4: the same 500-frame episode is
    roughly an order of magnitude smaller, and every wandb client plays it.
    """
    import wandb

    array = np.asarray(frames)
    if array.ndim == 4 and array.shape[-1] in (1, 3, 4):  # (T, H, W, C) -> (T, C, H, W)
        array = array.transpose(0, 3, 1, 2)
    return wandb.Video(np.ascontiguousarray(array), fps=fps, format="mp4")
