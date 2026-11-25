"""Scope: Select a training family and delegate to its existing admission and run flow.
Non-goals: No shared interpretation of family-specific options or training logic.
Shapes: argparse namespaces and argv string sequences.
Dtype/device: Family parsers retain their device defaults.
RNG: Dispatch and parsing draw no random values.
Gradients: No tensor operations.
State identity: Existing family/profile/checkpoint identities remain unchanged.
Configuration: Each family owns its original parser and defaults.
"""

from __future__ import annotations

from importlib import import_module
import sys

__all__ = ["TRAINING_FAMILIES", "family_module", "family_parser", "family_main", "main"]

TRAINING_FAMILIES = {
    "trudi": "scaldp.runs.launch_base",
    "forward_trudi": "scaldp.runs.launch_base",
    "candidate_a": "scaldp.runs.launch_base",
    "gaussian": "scaldp.runs.launch_base",
    "depth_student": "scaldp.runs.launch_base",
    "multihead_student": "scaldp.runs.launch_multihead",
    "action_matching": "scaldp.runs.launch_action_matching",
    "multihead": "scaldp.runs.launch_multihead",
    "depth_dagger": "scaldp.runs.launch_depth_dagger",
}


def family_module(family: str):
    """Load only the selected family's implementation."""
    try:
        module = TRAINING_FAMILIES[family]
    except KeyError:
        raise ValueError(
            f"unsupported training family {family!r}; choose from {tuple(TRAINING_FAMILIES)}"
        ) from None
    return import_module(module)


def family_parser(family: str):
    parser = family_module(family).parser()
    profile = {
        "forward_trudi": "forward_trajectory_kl_base",
        "gaussian": "gaussian_reverse_base",
    }.get(family)
    if profile:
        parser.set_defaults(profile=profile)
    return parser


def family_main(family: str, argv=None):
    """Preserve the old mains' argv and exception semantics, including DAgger's return."""
    module = family_module(family)
    profile = {
        "forward_trudi": "forward_trajectory_kl_base",
        "gaussian": "gaussian_reverse_base",
    }.get(family)
    if profile:
        argv = list(sys.argv[1:] if argv is None else argv)
        parsed = family_parser(family).parse_args(argv)
        if parsed.profile != profile:
            raise ValueError(f"{family} requires profile {profile!r}")
        if not any(x == "--profile" or x.startswith("--profile=") for x in argv):
            argv = ["--profile", profile, *argv]
    if family == "depth_dagger":
        return module.main(argv)
    if argv is None:
        return module.main()
    previous = sys.argv
    try:
        sys.argv = [previous[0], *argv]
        return module.main()
    finally:
        sys.argv = previous


def main(argv=None):
    """Consume only the new family selector; let the family parse all other arguments."""
    import argparse

    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument("--family", choices=tuple(TRAINING_FAMILIES), required=True)
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv in (["--help"], ["-h"]):
        selector.print_help()
        return 0
    args, remaining = selector.parse_known_args(argv)
    return family_main(args.family, remaining)
