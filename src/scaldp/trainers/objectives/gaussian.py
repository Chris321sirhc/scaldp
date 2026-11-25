"""Scope: Gaussian objective adapter adds profile dispatch; composes public actor trajectory terms.
Non-goals: No environment identity, policy math or checkpoint format changes.
Shapes: Rollout (T,N,O), actions (T,N,A), scalar returns (T,N).
Dtype/device: Preserve incoming tensor dtype/device; modules follow .to().
RNG: Preserve allocation and sampling order; use supplied or existing generators.
Gradients: Collection columns detach; diagnostic metrics detach; update terms stay attached.
State identity: Existing tensor keys, column order and optimizer membership are unchanged.
Configuration: Existing validated profile, rollout and diagnostics settings only.
"""


class GaussianObjective:
    """Stateless objective strategy; actor keeps estimator and parameter ownership."""

    def __call__(self, actor, *args, **kwargs):
        return actor.trajectory_terms(*args, **kwargs)

    def legacy(self, actor, *args, **kwargs):
        # Public policy API owns density and one-step KL; adapt old extras locally.
        extras = kwargs.pop("extras", None)
        result = self(actor, *args, **kwargs)
        if extras is not None:
            extras["violated"] = result.violated
            if extras.get("want_terms"):
                extras["terms"] = dict(result.terms)
        return result.loss, dict(result.diagnostics)


__all__ = ["GaussianObjective"]
