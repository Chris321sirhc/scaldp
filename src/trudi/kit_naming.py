"""Compatibility forwarder. Logic lives in trudi.runs.naming.
Kept because: Source-only imports await P7; python -m trudi.kit_naming delegates its historical CLI to runs.naming.
Do not edit or patch this module."""

from scaldp.runs.naming import (
    KNOWN_ALGOS,
    NOISE_TOKENS,
    PURPOSE_TOKENS,
    ROBOT_PREFIXES,
    TAG_ROBOT,
    UnknownRobotError,
    _ALGO_RE,
    _SEED_RE,
    _SEED_TAIL_RE,
    _TOKEN_RE,
    _UID_RE,
    _UID_TAIL_RE,
    main,
    mode_slug,
    os,
    parse_name,
    re,
    recipe_prefix,
    robot_prefix,
    run_name,
    run_uid,
    sys,
    terrain_slug,
    wandb_fields,
)

__all__ = [
    "KNOWN_ALGOS",
    "NOISE_TOKENS",
    "PURPOSE_TOKENS",
    "ROBOT_PREFIXES",
    "TAG_ROBOT",
    "UnknownRobotError",
    "_ALGO_RE",
    "_SEED_RE",
    "_SEED_TAIL_RE",
    "_TOKEN_RE",
    "_UID_RE",
    "_UID_TAIL_RE",
    "main",
    "mode_slug",
    "os",
    "parse_name",
    "re",
    "recipe_prefix",
    "robot_prefix",
    "run_name",
    "run_uid",
    "sys",
    "terrain_slug",
    "wandb_fields",
]

if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
