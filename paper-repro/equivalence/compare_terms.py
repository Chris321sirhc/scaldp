"""Compare our diffusion actor against the reference, term by term, on CPU.

    uv run python -m equivalence.compare_terms

Both actors get the same stub score, the same parameters, and the same pre-drawn
noise, so any difference is implementation, not sampling. Writes equivalence/report.md.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch

from .build import ENT_TARGET_MULT, KL_BOUND, build_pair, dt_tables
from .tape import NoiseTape, replayed

BATCH = 64
OBS_DIM = 11
ACTION_DIM = 3
DIFF_STEPS = 8
TOL = 1e-5


@dataclass
class Term:
    name: str
    ours: torch.Tensor
    theirs: torch.Tensor

    @property
    def max_abs(self) -> float:
        return float((self.ours - self.theirs).abs().max())

    @property
    def max_rel(self) -> float:
        denominator = self.theirs.abs().clamp_min(1e-8)
        return float(((self.ours - self.theirs).abs() / denominator).max())

    @property
    def agrees(self) -> bool:
        return self.max_abs <= TOL or self.max_rel <= TOL


class StubCritic(torch.nn.Module):
    """A deterministic Q both sides share. Ours wants a tensor, theirs a 4-tuple."""

    def __init__(self, observation_dim: int, action_dim: int, seed: int = 77) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.register_buffer("w_obs", torch.randn(observation_dim, generator=generator) * 0.1)
        self.register_buffer("w_action", torch.randn(action_dim, generator=generator) * 0.1)

    def value(self, observation: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return observation @ self.w_obs + action @ self.w_action

    def forward(self, observation, action):
        return self.value(observation, action)


class ReferenceCriticAdapter(torch.nn.Module):
    def __init__(self, critic: StubCritic) -> None:
        super().__init__()
        self.critic = critic

    def forward(self, observation, action):
        value = self.critic.value(observation, action)
        return value, None, None, None


def fresh_tape(seed: int, draws: int = DIFF_STEPS + 1) -> NoiseTape:
    return NoiseTape.draw([(BATCH, ACTION_DIM)] * draws, seed=seed, label="chain")


def perturb(ours, theirs, delta: float) -> None:
    """Move both reference (old) actors' friction by the same amount.

    With old identical to new the trajectory KL is exactly zero on both sides, which
    proves nothing about the KL expression. Shifting the old policy's friction gives
    the term something to measure.
    """
    with torch.no_grad():
        ours.raw_friction.add_(delta)
        theirs.diffusion_model.friction.add_(delta)


def collect_terms() -> tuple[list[Term], dict[str, str]]:
    torch.manual_seed(0)
    ours, ours_old, theirs, theirs_old, _ = build_pair(OBS_DIM, ACTION_DIM)
    critic = StubCritic(OBS_DIM, ACTION_DIM)
    their_critic = ReferenceCriticAdapter(critic)

    observation = torch.randn(BATCH, OBS_DIM, generator=torch.Generator().manual_seed(5))

    terms: list[Term] = []
    notes: dict[str, str] = {}

    # --- static parameters -------------------------------------------------
    our_dt, their_dt = dt_tables()
    terms.append(Term("dt schedule (8 factors)", our_dt, their_dt))
    terms.append(
        Term(
            "friction (softplus)",
            torch.nn.functional.softplus(ours.raw_friction),
            torch.nn.functional.softplus(theirs.diffusion_model.friction),
        )
    )
    terms.append(
        Term("temperature alpha", ours.temperature(), theirs.temperature())
    )
    terms.append(
        Term("lagrangian beta", ours.lagrangian(), theirs.lagrangian())
    )

    # --- identical old policy: the KL must be exactly zero -----------------
    with replayed(fresh_tape(1)):
        _, our_zero = ours.trajectory_dime_loss(
            observation, observation, critic, ours_old, KL_BOUND
        )
    with replayed(fresh_tape(1)):
        _, _, _, _, their_zero = theirs.sde_sample_and_kl(observation, theirs_old)
    terms.append(
        Term(
            "trajectory KL, old == new (must be 0)",
            our_zero["reverse_kl"].reshape(1),
            their_zero.mean().reshape(1),
        )
    )
    notes["zero_kl"] = (
        f"ours {float(our_zero['reverse_kl']):.3e}, theirs {float(their_zero.mean()):.3e}"
    )

    # --- perturbed old policy: the KL now has something to measure ---------
    perturb(ours_old, theirs_old, delta=0.25)

    with replayed(fresh_tape(2)):
        our_loss, our_metrics = ours.trajectory_dime_loss(
            observation, observation, critic, ours_old, KL_BOUND
        )
    with replayed(fresh_tape(2)):
        their_action, their_run, their_sto, their_terminal, their_kl = theirs.sde_sample_and_kl(
            observation, theirs_old
        )
        their_log_probs = their_run + their_sto + their_terminal
        their_entropy = -their_run.mean()
        their_qf, *_ = their_critic(observation, their_action)
        their_alpha = theirs.temperature()
        their_beta = theirs.lagrangian()
        their_actor_loss = torch.where(
            their_kl < KL_BOUND,
            -their_qf + their_alpha.detach() * their_log_probs,
            their_kl * their_beta.detach(),
        ).mean()
        their_target_entropy = their_action.shape[-1] * ENT_TARGET_MULT
        their_entropy_loss = (their_target_entropy + their_entropy).detach() * their_alpha
        their_lagrangian_loss = -their_beta * (their_kl - KL_BOUND).mean().detach()
        their_total = (their_actor_loss + their_entropy_loss + their_lagrangian_loss).mean()

    terms.append(Term("trajectory KL, perturbed old", our_metrics["reverse_kl"].reshape(1), their_kl.mean().reshape(1)))
    terms.append(Term("trajectory KL max", our_metrics["reverse_kl_max"].reshape(1), their_kl.max().reshape(1)))
    terms.append(Term("entropy", our_metrics["entropy"].reshape(1), their_entropy.reshape(1)))
    terms.append(Term("mean Q on the sampled action", our_metrics["actor_reward"].reshape(1), their_qf.mean().reshape(1)))
    terms.append(Term("target entropy", torch.tensor([float(our_metrics["entropy_target"])]), torch.tensor([float(their_target_entropy)])))
    terms.append(Term("total actor loss", our_loss.reshape(1), their_total.reshape(1)))

    # --- sampled actions ---------------------------------------------------
    with replayed(fresh_tape(3)):
        our_sde = ours.sample(observation, sampler="sde")
    with replayed(fresh_tape(3)):
        their_sde, *_ = theirs.sde_sample_and_kl(observation, theirs_old)
    terms.append(Term("action, SDE sampler", our_sde, their_sde))

    with replayed(fresh_tape(4, draws=1)):
        our_ode = ours.sample(observation, sampler="ode")
    with replayed(fresh_tape(4, draws=1)):
        their_ode, *_ = theirs.ode_sample(observation, ode_coef=1.0)
    terms.append(Term("action, ODE sampler", our_ode, their_ode))

    # --- gradients ---------------------------------------------------------
    ours.zero_grad(set_to_none=True)
    with replayed(fresh_tape(2)):
        our_grad_loss, _ = ours.trajectory_dime_loss(
            observation, observation, critic, ours_old, KL_BOUND
        )
    our_grad_loss.backward()
    our_friction_grad = ours.raw_friction.grad.detach().clone()

    theirs.zero_grad(set_to_none=True)
    with replayed(fresh_tape(2)):
        a, r, s, t, k = theirs.sde_sample_and_kl(observation, theirs_old)
        lp = r + s + t
        q, *_ = their_critic(observation, a)
        al = torch.where(k < KL_BOUND, -q + theirs.temperature().detach() * lp, k * theirs.lagrangian().detach()).mean()
        el = (a.shape[-1] * ENT_TARGET_MULT + (-r.mean())).detach() * theirs.temperature()
        ll = -theirs.lagrangian() * (k - KL_BOUND).mean().detach()
        (al + el + ll).mean().backward()
    their_friction_grad = theirs.diffusion_model.friction.grad.detach().clone()

    terms.append(Term("d(loss)/d(friction)", our_friction_grad, their_friction_grad))

    return terms, notes


def render(terms: list[Term], notes: dict[str, str]) -> str:
    agree = [t for t in terms if t.agrees]
    disagree = [t for t in terms if not t.agrees]

    lines = [
        "# P4a: numerical equivalence report",
        "",
        "Generated by `uv run python -m equivalence.compare_terms`. CPU, seconds.",
        "",
        f"Both actors share one stub score, one stub critic, and one pre-drawn noise tape "
        f"({DIFF_STEPS + 1} draws of shape ({BATCH}, {ACTION_DIM})). Any difference below is "
        "implementation, not sampling.",
        "",
        f"**{len(agree)} of {len(terms)} terms agree** at tolerance {TOL:g}.",
        "",
        "| term | max abs diff | max rel diff | |",
        "|---|---|---|---|",
    ]
    for term in terms:
        mark = "ok" if term.agrees else "**DIFFERS**"
        lines.append(f"| {term.name} | {term.max_abs:.3e} | {term.max_rel:.3e} | {mark} |")

    lines += ["", "## Reading it", ""]
    if not disagree:
        lines.append(
            "Every compared term matches. The trust-region mathematics, the DIME entropy "
            "bound, the squashing, the actor loss and its gradient are the same computation "
            "in both implementations. Whatever separates the two arms end to end is *not* in "
            "the diffusion actor; the divergence register points at the critic instead "
            "(entries B1 to B3)."
        )
    else:
        lines.append("Terms that differ, in order:")
        lines.append("")
        for term in disagree:
            lines.append(f"- **{term.name}**: max abs {term.max_abs:.3e}, max rel {term.max_rel:.3e}")
    lines += [
        "",
        f"With the old policy identical to the new one the trajectory KL is exactly zero on "
        f"both sides ({notes['zero_kl']}), which is the sanity check that the KL term is "
        "wired at all. The perturbed row shifts the old policy's friction by 0.25 so the term "
        "has something to measure.",
        "",
        "## What this does not cover",
        "",
        "The critic. `StubCritic` is a fixed linear map standing in for both, precisely so "
        "the actor can be compared in isolation. Register entries B1 (target distribution "
        "construction), B2 (missing truncation mask) and B3 (the `zero_dist` logit prior) are "
        "critic-side and are untouched by this report.",
        "",
        "The score networks. They cannot be weight-matched (B4, B5), so both sides run the "
        "shared stub. This isolates the integrator maths and says nothing about the "
        "architectures.",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    terms, notes = collect_terms()
    report = render(terms, notes)
    Path(__file__).with_name("report.md").write_text(report)
    print(report)
    return 0 if all(t.agrees for t in terms) else 1


if __name__ == "__main__":
    raise SystemExit(main())
