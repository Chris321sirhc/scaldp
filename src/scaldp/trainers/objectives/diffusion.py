"""Scope: Diffusion objective adapter adds profile dispatch; composes public actor trajectory terms.
Non-goals: No environment identity, policy math or checkpoint format changes.
Shapes: Rollout (T,N,O), actions (T,N,A), scalar returns (T,N).
Dtype/device: Preserve incoming tensor dtype/device; modules follow .to().
RNG: Preserve allocation and sampling order; use supplied or existing generators.
Gradients: Collection columns detach; diagnostic metrics detach; update terms stay attached.
State identity: Existing tensor keys, column order and optimizer membership are unchanged.
Configuration: Existing validated profile, rollout and diagnostics settings only.
"""


class DiffusionObjective:
    """Stateless objective strategy; actor keeps estimator and parameter ownership."""

    def __init__(self, profile="reverse"):
        self.profile = profile

    def __call__(self, actor, *args, **kwargs):
        return actor.trajectory_terms(*args, profile=self.profile, **kwargs)

    def legacy(self, actor, *args, **kwargs):
        if self.profile == "forward":
            return actor.forward_trajectory_dime_loss(*args, **kwargs)
        return actor.trajectory_dime_loss(*args, **kwargs)


__all__ = ["DiffusionObjective"]
