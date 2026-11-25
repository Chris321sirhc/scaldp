"""Scope: Shared masked value and gradient diagnostics; composes torch autograd with no trainer inheritance.
Non-goals: No objective selection, optimizer mutation or logging publication.
Shapes: Per-state inputs (B,), attached scalar terms, ordered parameter sequence; scalar metric tensors.
Dtype/device: Value metrics retain input placement; cosine follows flattened gradient placement.
RNG: Draw nothing.
Gradients: All results detach; autograd.grad retains the loss graph and does not write .grad buffers.
State identity: Metric-name tuples retain the existing log contract; no modules or buffers.
Configuration: Caller selects gradient diagnostic cadence; empty branches and zero-gradient cosines remain NaN.
"""

from collections.abc import Mapping, Sequence
import torch

# S-T-TERM-LOGGING: the masked actor terms of Eq. 19 (see `trajectory_dime_loss`).
# The three `actor_term_*` batch means sum to that objective's actor loss exactly;
# the `unmasked_*` means are the same per-state quantities averaged over the states
# on one side of the trust-region mask; `kl_compliant_fraction` is the mask's other
# side (its complement is the pre-existing `kl_violation_fraction`). Names are part
# of the training-log contract -- schema in `docs/plans/term-logging-metrics.md`.
TERM_VALUE_METRICS = (
    "actor_term_reward",
    "actor_term_alpha_logp",
    "actor_term_beta_kl",
    "unmasked_reward_compliant",
    "unmasked_reward_violated",
    "unmasked_alpha_logp_compliant",
    "unmasked_alpha_logp_violated",
    "unmasked_beta_kl_compliant",
    "unmasked_beta_kl_violated",
    "kl_compliant_fraction",
)
# Sampled companions (`training.term_grad_norm_every`, 0 = off). Emitted only on
# updates where the cadence hits, so consumers must treat absence as "not sampled".
TERM_GRAD_METRICS = (
    "grad_norm_actor_term_reward",
    "grad_norm_actor_term_alpha_logp",
    "grad_norm_actor_term_beta_kl",
    "grad_cosine_reward_vs_beta_kl",
)


def masked_term_metrics(
    q_value: torch.Tensor,
    log_probs: torch.Tensor,
    trajectory_kl: torch.Tensor,
    violated: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Detached per-update values of the masked actor terms (Eq. 19 split).

    With ``v = violated`` per state, the objective at `trajectory_dime_loss` is
    ``mean((1-v) * -Q + (1-v) * alpha * log_probs + v * beta * KL)``. The three
    ``actor_term_*`` means are exactly its three masked addends, so they sum to the
    actor loss. Means of Q, ``alpha*log_probs`` and ``beta*KL`` cannot rebuild them:
    for ``Q=[2,4], alpha_logp=[1,3], betaKL=[5,7], v=[0,1]`` the terms are ``-1``,
    ``0.5``, ``3.5`` and the actor target is ``3``. The ``unmasked_*`` keys average
    the same per-state quantities over one side of the mask alone; an empty side
    reads NaN, which downstream log consumers treat as missing coverage. Everything
    here is logging-only; callers may compute it under ``no_grad`` but the outputs
    are detached regardless.
    """
    v = violated.to(q_value.dtype)
    side_means = {
        "unmasked_reward_compliant": (-q_value)[~violated],
        "unmasked_reward_violated": (-q_value)[violated],
        "unmasked_alpha_logp_compliant": (alpha * log_probs)[~violated],
        "unmasked_alpha_logp_violated": (alpha * log_probs)[violated],
        "unmasked_beta_kl_compliant": (beta * trajectory_kl)[~violated],
        "unmasked_beta_kl_violated": (beta * trajectory_kl)[violated],
    }
    metrics = {
        "actor_term_reward": ((1.0 - v) * -q_value).mean(),
        "actor_term_alpha_logp": ((1.0 - v) * alpha * log_probs).mean(),
        "actor_term_beta_kl": (v * beta * trajectory_kl).mean(),
        "kl_compliant_fraction": (~violated).to(q_value.dtype).mean(),
    }
    for name, selected in side_means.items():
        # An empty side has no mean: NaN, never zero (zero would invent coverage).
        metrics[name] = (
            selected.mean()
            if selected.numel() > 0
            else torch.full(
                (), float("nan"), device=q_value.device, dtype=q_value.dtype
            )
        )
    return {name: value.detach() for name, value in metrics.items()}


def masked_term_grad_diagnostics(
    terms: Mapping[str, torch.Tensor],
    cosine_pair: tuple[torch.Tensor, torch.Tensor],
    params: Sequence[torch.nn.Parameter],
) -> dict[str, torch.Tensor]:
    """Sampled per-term gradient norms w.r.t. ``params``, plus one gradient cosine.

    Runs ``torch.autograd.grad(..., retain_graph=True)``, so the caller's own
    ``backward`` on the same graph is unaffected and no ``.grad`` buffer is touched
    and no optimizer state moves. Parameters that a term does not reach contribute
    zero. The cosine uses the UNMASKED ``mean(-Q)`` and ``mean(beta*KL)`` gradients:
    on a typical update few states violate, so the masked KL term's gradient is
    usually exactly zero and its cosine would be undefined; the unmasked pair is the
    always-defined conflict direction between the two sides. The cosine is NaN when
    either gradient is zero.
    """
    params = tuple(params)

    def _flat_grad(term: torch.Tensor) -> torch.Tensor:
        if not term.requires_grad:
            # A term can be graph-free (e.g. a masked-out KL whose KL input is
            # detached upstream): its gradient is then exactly zero, which is what
            # a zero vector reports. autograd.grad itself would raise.
            return (
                torch.cat(
                    [
                        torch.zeros(p.numel(), device=p.device, dtype=p.dtype)
                        for p in params
                    ]
                )
                if params
                else torch.zeros(0)
            )
        grads = torch.autograd.grad(term, params, retain_graph=True, allow_unused=True)
        return torch.cat(
            [
                gradient.reshape(-1)
                if gradient is not None
                else torch.zeros(
                    parameter.numel(), device=parameter.device, dtype=parameter.dtype
                )
                for gradient, parameter in zip(grads, params)
            ]
        )

    metrics: dict[str, torch.Tensor] = {}
    for name in ("actor_term_reward", "actor_term_alpha_logp", "actor_term_beta_kl"):
        metrics[f"grad_norm_{name}"] = _flat_grad(terms[name]).norm().detach()
    reward_flat = _flat_grad(cosine_pair[0])
    kl_flat = _flat_grad(cosine_pair[1])
    dot = float(reward_flat.dot(kl_flat))
    denom = float(reward_flat.norm() * kl_flat.norm())
    cosine = float("nan") if denom == 0.0 else dot / denom
    metrics["grad_cosine_reward_vs_beta_kl"] = torch.tensor(
        cosine, device=reward_flat.device, dtype=reward_flat.dtype
    )
    return metrics


__all__ = [
    "TERM_VALUE_METRICS",
    "TERM_GRAD_METRICS",
    "masked_term_metrics",
    "masked_term_grad_diagnostics",
]
