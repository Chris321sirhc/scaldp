"""Learned/deployable routing utilities for the teacher-side MoE arm.

The oracle half of routing — live-position column resolution, curriculum column
maps, family fallback — already lives in this repository's
``scripts/ppo_router_demo.py`` (``OraclePpoDispatcher``), which resolves every
route from the robot's current world position and fails closed on unknown
sub-terrains. Do not duplicate it here; this module holds only the pieces the
oracle demonstrator deliberately excluded:

- :class:`Hysteresis` — majority vote over the last ``window`` choices, the
  anti-flap remedy. Not wired into any baseline: the no-hysteresis
  switch-count measurement is the honest one (see
  ``docs/current/ppo-router-visualization-plan.md``), and this class is the
  *named, reported* remedy if boundary chatter is observed. A majority vote
  adds latency only when the signal is genuinely ambiguous, where a dwell timer
  imposes it on every switch.
- :class:`FeasibilityHead` / :class:`FeasibilityRouter` — routing on predicted
  *achievable performance* rather than terrain identity: a small head per
  specialist predicts its velocity-tracking reward from the current scan and
  the router takes the argmax, falling back to a generalist when no specialist
  looks competent. The oracle needs privileged terrain labels and cannot ship;
  a feasibility score is computed from the same height scan the policy already
  sees. Training these heads is compute and stays under the hold.
- :func:`latest_specialist_checkpoints` — discovery of the four specialist
  checkpoints in *our* log tree, keyed on our task set.

The formulations are the supervisor's (karam@ecae408, ``velocity/router.py``),
reimplemented in this repository's conventions per the 2026-08-17 own-code
decision; attribution belongs in the thesis text. See
``docs/plans/moe-arm-routing-extraction.md``.
"""

from __future__ import annotations

import os
from itertools import pairwise
from pathlib import Path

import torch
import torch.nn as nn

# Specialist name -> the log experiment its checkpoints land in (per-variant
# log dirs, see rl_cfg.py). Keyed on OUR task set: the teachers are the v1-noisy
# twins, not the clean specialists.
SPECIALIST_EXPERIMENTS = {
  "stairs": "g1_velocity_stairs_noisy",
  "slopes": "g1_velocity_slopes_noisy",
  "random_rough": "g1_velocity_random_rough_noisy",
  "waves": "g1_velocity_waves_noisy",
}
SPECIALISTS = tuple(SPECIALIST_EXPERIMENTS)
SPECIALIST_ROOT_ENV = "G1_SPECIALIST_ROOT"
DEFAULT_SPECIALIST_ROOT = Path(__file__).resolve().parents[4] / "logs" / "rsl_rl"


def latest_specialist_checkpoints(
  root: str | Path | None = None,
) -> dict[str, str] | None:
  """Newest checkpoint per specialist, or None if any is missing.

  Registration of the MoE task is conditional on this returning a full set, so
  the task tree never carries a half-loaded mixture. ``G1_SPECIALIST_ROOT``
  repoints discovery (e.g. at a synced cluster log tree).
  """
  base = Path(root or os.environ.get(SPECIALIST_ROOT_ENV, DEFAULT_SPECIALIST_ROOT))
  found: dict[str, str] = {}
  for name, experiment in SPECIALIST_EXPERIMENTS.items():
    runs = sorted((base / experiment).glob("*/model_*.pt"))
    if not runs:
      return None
    best = max(runs, key=lambda p: (p.parent.name, int(p.stem.split("_")[1])))
    found[name] = str(best)
  return found


class Hysteresis:
  """Majority vote over the last ``window`` choices, to stop mid-stride flapping."""

  def __init__(self, num_envs: int, num_choices: int, window: int, device: str):
    self.window = window
    self.num_choices = num_choices
    self._votes = torch.zeros(num_envs, window, dtype=torch.long, device=device)
    self._i = 0
    self._filled = 0

  def __call__(self, choice: torch.Tensor) -> torch.Tensor:
    self._votes[:, self._i] = choice
    self._i = (self._i + 1) % self.window
    self._filled = min(self._filled + 1, self.window)
    votes = self._votes[:, : self._filled]
    counts = torch.zeros(votes.shape[0], self.num_choices, device=votes.device)
    counts.scatter_add_(1, votes, torch.ones_like(votes, dtype=torch.float))
    return counts.argmax(dim=1)

  def reset(self, env_ids: torch.Tensor) -> None:
    self._votes[env_ids] = 0


class FeasibilityHead(nn.Module):
  """Predicts one specialist's velocity-tracking reward on the current scan.

  Trained by regression onto ``exp(-||v - v_cmd|| / sigma)`` — what the policy
  will achieve here, not what the terrain is called.
  """

  def __init__(self, in_dim: int, hidden: tuple[int, ...] = (256, 128)):
    super().__init__()
    dims = (in_dim, *hidden)
    layers: list[nn.Module] = []
    for a, b in pairwise(dims):
      layers += [nn.Linear(a, b), nn.ELU()]
    layers += [nn.Linear(dims[-1], 1), nn.Sigmoid()]
    self.network = nn.Sequential(*layers)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.network(x).squeeze(-1)


class FeasibilityRouter:
  """Argmax over per-specialist predicted tracking score, with a generalist fallback.

  ``abstain_below`` is the score under which no specialist is trusted and index
  ``len(specialists)`` (the generalist) is returned instead — the escape hatch
  that makes the arm a *mixture with an abstain* rather than a hard partition.
  """

  def __init__(
    self, heads: dict[str, FeasibilityHead], abstain_below: float = 0.0
  ):
    self.names = [n for n in SPECIALISTS if n in heads]
    self.heads = [heads[n] for n in self.names]
    self.abstain_below = abstain_below

  @torch.no_grad()
  def scores(self, features: torch.Tensor) -> torch.Tensor:
    return torch.stack([h(features) for h in self.heads], dim=1)

  @torch.no_grad()
  def __call__(self, features: torch.Tensor) -> torch.Tensor:
    s = self.scores(features)
    best = s.argmax(dim=1)
    if self.abstain_below > 0.0:
      best = torch.where(
        s.gather(1, best.unsqueeze(1)).squeeze(1) < self.abstain_below,
        torch.full_like(best, len(self.names)),
        best,
      )
    return best
