"""Grouped depth actors; source validation precedes separate target admission."""

from __future__ import annotations
import torch
import copy

from scaldp.eval.protocols.native import facts
from .common import (
    UnsupportedActor,
    description,
    freeze_module,
    plain_recipe,
    read_source,
    source_recipe,
    validate_normalizer_state,
)
from .flat import base_model, validate_base_source


GAUSSIAN_PROFILE = "gaussian_reverse_base"


from scaldp.inference.adapters.depth import (
    ppo_model,
    validate_ppo_source,
    dagger_model,
    construct,
    _gaussian,
)
