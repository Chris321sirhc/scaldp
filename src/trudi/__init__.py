"""Repository-owned PyTorch C-TruDi integration for mjlab.

Imports stay lazy so hash/config validation remains host-light on machines where
PyTorch intentionally exists only inside the simulation container.
"""

__all__ = [
    "DiffusionActor",
    "DistributionalCritic",
    "EmpiricalNormalizer",
    "load_config",
    "validate_config",
]


def __getattr__(name: str):
    if name in {"load_config", "validate_config"}:
        from scaldp import config

        return getattr(config, name)
    if name == "DiffusionActor":
        from scaldp.policies.diffusion import DiffusionActor

        return DiffusionActor
    if name == "DistributionalCritic":
        from scaldp.policies.critic import DistributionalCritic

        return DistributionalCritic
    if name == "EmpiricalNormalizer":
        from scaldp.observations.normalizer import EmpiricalNormalizer

        return EmpiricalNormalizer
    raise AttributeError(name)
