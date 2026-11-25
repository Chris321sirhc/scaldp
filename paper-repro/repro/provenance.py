"""Build our arm's config with every value traced to a reference key.

The failure this exists to prevent: a value chosen by whoever wrote the harness.
A match would then prove nothing, because the choice could be compensating for a
real bug, and a mismatch would prove nothing either.

So every entry below is a `Traced`: the value, and the `config/reppo_dime_torch.yaml`
key it came from. `build_our_config` refuses to emit a config containing any value
whose source is unknown. Where our code has no counterpart for a reference key, the
source is `REGISTER`, and `docs/divergence-register.md` has to carry the entry.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .recipe import Plan

SUBDIR = Path(__file__).resolve().parents[1]
REPO = SUBDIR.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

REGISTER = SUBDIR / "docs" / "divergence-register.md"


@dataclass(frozen=True)
class Traced:
    value: Any
    source: str  # a reference config key, or "REGISTER: <entry>", or "env" / "plan"

    def __post_init__(self):
        if not self.source:
            raise ValueError(f"value {self.value!r} has no provenance")


# Our config key -> (reference key, value). Reference values read from
# vendor/trudi-b564c531/config/reppo_dime_torch.yaml.
def _traced(plan: Plan, observation_dim: int, action_dim: int) -> dict[str, Traced]:
    """Every value our arm uses, each with the reference key it came from."""
    task = plan.task
    return {
        # contract: probed from the constructed env, never written down
        "contract.actor_observation_dim": Traced(observation_dim, "env"),
        "contract.critic_observation_dim": Traced(observation_dim, "env (asymmetric_obs is false for mjx_dmc)"),
        "contract.action_dim": Traced(action_dim, "env"),
        # network
        "network.actor_width": Traced(512, "diffusion.score_model.num_hid"),
        "network.actor_layers": Traced(2, "diffusion.score_model.num_layers: reference counts its output layer, ours counts hidden layers"),
        "network.critic_width": Traced(512, "critic_hidden_dim"),
        "network.critic_atoms": Traced(151, "num_bins"),
        "network.critic_support": Traced(
            [float(task.vmin), float(task.vmax)],
            "vmin / vmax via env.vmin / env.vmax"
            if task.backend == "mjx"
            else "REGISTER: the reference has no Ant config, so this is MEASURED from a pilot, "
                 "not taken from upstream. See docs/divergence-register.md.",
        ),
        "network.auxiliary_feature_dim": Traced(512, "critic_hidden_dim (REGISTER B8: reference features and predictor use critic width)"),
        "network.score_activation": Traced("gelu", "ControlNetwork activations (torch_control_net.py:59) (REGISTER N5)"),
        "network.time_embedding": Traced("fourier_mlp", "ControlNetwork time coder (torch_control_net.py:36-48) (REGISTER B5)"),
        "network.score_output_clip": Traced(1e4, "diffusion.score_model.outer_clip (REGISTER B6)"),
        "network.critic_target_mode": Traced("hl_gauss", "reppo_util.hl_gauss (REGISTER B1)"),
        "network.critic_zero_dist": Traced(True, "Critic.forward adds 40.9 * zero_dist (torch_models.py:235) (REGISTER B3)"),
        # diffusion
        "diffusion.steps": Traced(8, "diffusion.diff_steps"),
        "diffusion.initial_std": Traced(2.5, "diffusion.init_std"),
        "diffusion.friction": Traced(1.0, "diffusion.friction"),
        "diffusion.entropy_start": Traced(0.01, "ent_start"),
        "diffusion.kl_start": Traced(0.01, "kl_start"),
        "diffusion.entropy_target_mult": Traced(4.0, "ent_target_mult"),
        "diffusion.kl_bound": Traced(0.1, "kl_bound"),
        "diffusion.dt_base": Traced(1.0 / 8, "diffusion.dt_schedule, softplus(inv_softplus(1/diff_steps))"),
        "diffusion.learn_backward": Traced(False, "diffusion.learn_backward"),
        # training
        "training.learning_rate": Traced(3e-4, "lr"),
        "training.rollout_steps": Traced(plan.num_steps, "num_steps"),
        "training.epochs": Traced(4, "num_epochs"),
        "training.minibatches": Traced(128, "num_mini_batches"),
        "training.gamma": Traced(task.gamma, "gamma"),
        "training.gae_lambda": Traced(0.95, "lmbda (the TD trace, not GAE)"),
        "training.max_grad_norm": Traced(0.5, "max_grad_norm"),
        "training.polyak": Traced(1.0, "REGISTER: reference has the key but never reads it; a hard copy. 1.0 is arithmetically that."),
        "training.critic_truncation_mask": Traced(True, "reppo_dime_rev_kl.py:251-268 masks truncated rows from both losses (REGISTER B2)"),
        "training.normalizer_chan_delta": Traced("pre", "recommended current Chan formula; reference-compatible post remains an explicit switch (REGISTER B9)"),
        "aux_loss_mult": Traced(1.0, "aux_loss_mult"),
        # run identity
        "seed": Traced(plan.seed, "plan"),
        "algorithm_profile": Traced("canonical_reverse_base", "the rev-KL trainer, docs/P0"),
    }


def build_our_config(plan: Plan, observation_dim: int, action_dim: int) -> dict[str, Any]:
    """Assemble the config `trudi.trainers.base.registry.create_base_trainer` consumes."""
    traced = _traced(plan, observation_dim, action_dim)

    unsourced = [key for key, entry in traced.items() if not entry.source]
    if unsourced:
        raise ValueError(f"values with no provenance: {unsourced}")

    if not REGISTER.exists():
        raise FileNotFoundError(
            f"{REGISTER} is missing. Entries marked REGISTER above must be documented "
            "there before this config may be used."
        )

    from trudi.policies.diffusion import CANONICAL_DT_FACTORS

    config: dict[str, Any] = {
        "algorithm_profile": traced["algorithm_profile"].value,
        "seed": traced["seed"].value,
        "aux_loss_mult": traced["aux_loss_mult"].value,
        "contract": {},
        "network": {},
        "diffusion": {"dt_factors": list(CANONICAL_DT_FACTORS)},
        "training": {},
    }
    for key, entry in traced.items():
        if "." not in key:
            continue
        section, name = key.split(".", 1)
        config[section][name] = entry.value

    return config


def provenance_table(plan: Plan, observation_dim: int, action_dim: int) -> str:
    """A markdown table of every value and where it came from, for the run record."""
    build_our_config(plan, observation_dim, action_dim)  # validates before reporting
    lines = ["| our key | value | reference source |", "|---|---|---|"]
    for key, entry in _traced(plan, observation_dim, action_dim).items():
        lines.append(f"| `{key}` | `{entry.value}` | {entry.source} |")
    return "\n".join(lines)
