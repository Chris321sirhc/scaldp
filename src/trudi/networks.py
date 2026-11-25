"""Compatibility forwarder. Logic lives in trudi.policies.critic, trudi.policies.mlp, trudi.policies.score, trudi.policies.time.
Kept because: Historical symbol aliases retained under plan §4: 21 local checkpoints do not exhaust the historical archive; explicit symbol tests record identity.
Do not edit or patch this module."""

from scaldp.policies.mlp import _mlp
from scaldp.policies.time import timestep_embedding, FourierTimeCoder
from scaldp.policies.score import TimeConditionedScore
from scaldp.policies.critic import DistributionalCritic, hl_gauss

__all__ = [
    "_mlp",
    "timestep_embedding",
    "FourierTimeCoder",
    "TimeConditionedScore",
    "DistributionalCritic",
    "hl_gauss",
]
