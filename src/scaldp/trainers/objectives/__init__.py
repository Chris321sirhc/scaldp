"""Scope: Objective strategies compose actor estimators and shared trust-region math.
Non-goals: No environment identity, policy math or checkpoint format changes.
Shapes: Rollout (T,N,O), actions (T,N,A), scalar returns (T,N).
Dtype/device: Preserve incoming tensor dtype/device; modules follow .to().
RNG: Preserve allocation and sampling order; use supplied or existing generators.
Gradients: Collection columns detach; diagnostic metrics detach; update terms stay attached.
State identity: Existing tensor keys, column order and optimizer membership are unchanged.
Configuration: Existing validated profile, rollout and diagnostics settings only.
"""

__all__ = []
