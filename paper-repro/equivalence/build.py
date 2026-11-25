"""Construct both actors with the shared stub score and matched parameters.

Every constructor value here is traceable to `config/reppo_dime_torch.yaml`. Nothing
is chosen; where our constructor takes an argument the reference has no key for, the
default is used and the divergence register says so.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

SUBDIR = Path(__file__).resolve().parents[1]
REPO = SUBDIR.parent
VENDOR = SUBDIR / "vendor" / "trudi-b564c531"

for path in (str(REPO), str(VENDOR)):
    if path not in sys.path:
        sys.path.insert(0, path)

from trudi.policies.diffusion import CANONICAL_DT_FACTORS, DiffusionActor

from src.networks.reppo_dime.common.torch_schedulers import get_cosine_schedule  # noqa: E402
from src.networks.reppo_dime.torch_dime_integrators import (  # noqa: E402
    logratio,
    ode_integrator,
    sde_integrator,
    sde_integrator_with_kl,
)
from src.networks.reppo_dime.torch_dime_models import DIMEActor, DiffusionModel  # noqa: E402

from .stub_score import ReferenceStubAdapter, StubScore  # noqa: E402

# config/reppo_dime_torch.yaml
DIFF_STEPS = 8          # diffusion.diff_steps
INIT_STD = 2.5          # diffusion.init_std
FRICTION = 1.0          # diffusion.friction
KL_START = 0.01         # kl_start
ENT_START = 0.01        # ent_start
ENT_TARGET_MULT = 4.0   # ent_target_mult
KL_BOUND = 0.1          # kl_bound
DT_MIN = 0.001          # diffusion.dt_schedule.min
DT_S = 0.008            # diffusion.dt_schedule.s
DT_POW = 2              # diffusion.dt_schedule.pow


def build_pair(observation_dim: int, action_dim: int, seed: int = 1234):
    """Return (ours, ours_reference, theirs, theirs_reference, stub).

    Both sides get a frozen copy of themselves as the trust-region target, which is
    what an update at iteration 0 sees: old policy identical to new, so the KL should
    be exactly zero. Any drift from zero at that point is a bug, not a difference.
    """
    stub = StubScore(observation_dim, action_dim, seed=seed)

    ours = DiffusionActor(
        observation_dim=observation_dim,
        action_dim=action_dim,
        steps=DIFF_STEPS,
        initial_std=INIT_STD,
        entropy_start=ENT_START,
        kl_start=KL_START,
        entropy_target_mult=ENT_TARGET_MULT,
        dt_base=1.0 / DIFF_STEPS,
        dt_factors=CANONICAL_DT_FACTORS,
        friction_init=FRICTION,
    )
    ours.forward_score = stub
    ours_reference = ours.reference_copy()

    def make_theirs():
        model = DiffusionModel(
            action_dim=action_dim,
            observation_dim=observation_dim,
            fwd_model=ReferenceStubAdapter(stub),
            bwd_model=None,                 # diffusion.learn_backward: false
            diff_steps=DIFF_STEPS,
            init_std=INIT_STD,
            friction=FRICTION,
            per_dim_friction=True,          # diffusion.per_dim_friction: true
            learn_dt=False,                 # diffusion.learn_dt: false
            per_step_dt=False,              # diffusion.per_step_dt: false
            learn_prior=False,              # diffusion.learn_prior: false
            learn_betas=False,              # diffusion.learn_betas: false
            learn_friction=True,            # diffusion.learn_friction: true
            learn_mass_matrix=False,        # diffusion.learn_mass_matrix: false
            dt_schedule=get_cosine_schedule(DIFF_STEPS, min=DT_MIN, s=DT_S, pow=DT_POW),
        )
        return DIMEActor(
            action_dim=action_dim,
            observation_dim=observation_dim,
            diffusion_model=model,
            sde_integrator=sde_integrator,
            sde_integrator_with_kl=sde_integrator_with_kl,
            ode_integrator=ode_integrator,
            logratio=logratio,
            kl_start=KL_START,
            ent_start=ENT_START,
        )

    theirs = make_theirs()
    theirs_reference = make_theirs()
    theirs_reference.load_state_dict(theirs.state_dict())
    theirs_reference.requires_grad_(False)
    theirs_reference.eval()

    return ours, ours_reference, theirs, theirs_reference, stub


def dt_tables() -> tuple[torch.Tensor, torch.Tensor]:
    """Our pre-evaluated dt factors against the reference's live cosine schedule."""
    schedule = get_cosine_schedule(DIFF_STEPS, min=DT_MIN, s=DT_S, pow=DT_POW)
    theirs = torch.stack([schedule(torch.tensor(float(i))) for i in range(DIFF_STEPS)])
    ours = torch.tensor(CANONICAL_DT_FACTORS)
    return ours, theirs
