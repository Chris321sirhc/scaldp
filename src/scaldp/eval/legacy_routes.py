"""EF6b: explicit `--eval-spec` branches for the three legacy evaluation CLIs.

A legacy CLI enters this module only when its argv names `--eval-spec`; every
other invocation keeps its own parser, defaults, outputs and identities. The
spec owns the world, episodes, seeds and policy, so this branch refuses every
legacy flag instead of merging two sources of world defaults. Each CLI admits
only its own loader family, so an old entry point never relabels another
family's evaluation. Execution delegates to the unified `scaldp.eval.cli`;
preview is the default and `run` must be named.
"""

from __future__ import annotations

import argparse
import sys

FLAG = "--eval-spec"

# Loader families each legacy entry point evaluated before EF6b. A spec cell
# outside its CLI's family refuses; the unified CLI accepts every loader.
CLI_LOADERS = {
    "eval_ppo_reference": frozenset(
        {"ppo_rsl_rl", "ppo_safe_rl", "go2_depth_ppo", "go2_depth_privileged_ppo"}
    ),
    "eval_trudi_mjlab": frozenset({"ctrudi", "go2_depth_trudi", "go2_depth_gaussian"}),
    "eval_routed_stratified": frozenset(
        {
            "ctrudi",
            "oracle_ppo",
            "ppo_rsl_rl",
            "go2_depth_ppo",
            "go2_depth_dagger",
            "go2_depth_trudi",
            "go2_depth_gaussian",
        }
    ),
}


def requested(argv) -> bool:
    """True when argv selects the new-spec branch (`--eval-spec X` or `--eval-spec=X`)."""
    return any(arg == FLAG or arg.startswith(FLAG + "=") for arg in argv)


def parser(cli: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog=f"{cli} {FLAG}",
        description=(
            f"Evaluate a pinned eval-spec/v1 through the unified evaluator. "
            f"Legacy {cli} flags are refused: the spec declares world, episodes and policy."
        ),
    )
    p.add_argument(
        "task", nargs="?", help="KIT positional task; must match every selected cell"
    )
    p.add_argument(FLAG, dest="eval_spec", required=True, metavar="SPEC")
    p.add_argument(
        "--eval-operation",
        choices=("preview", "run"),
        default="preview",
        help="preview (default) reads no checkpoint; run needs --output and --runtime-evidence",
    )
    p.add_argument("--cell", action="append", default=[])
    p.add_argument("--cell-index", action="append", type=int, default=[])
    p.add_argument("--all", action="store_true")
    p.add_argument("--output")
    p.add_argument("--device", default="cpu")
    p.add_argument("--runtime-evidence")
    return p


def unified_argv(cli: str, argv) -> list[str]:
    """Validate a new-spec invocation of `cli` and build the unified CLI argv."""
    if cli not in CLI_LOADERS:
        raise ValueError(f"unknown legacy evaluation CLI {cli!r}")
    args, extra = parser(cli).parse_known_args(list(argv))
    if extra:
        raise ValueError(
            f"{FLAG} refuses legacy {cli} arguments; the spec declares world, "
            f"episodes and policy: {' '.join(extra)}"
        )
    from .spec import expand_cells, load_spec, load_suite

    spec = load_spec(args.eval_spec)
    foreign = sorted(
        {
            f"{cell.policy.id}:{cell.policy.loader}"
            for cell in expand_cells(spec, load_suite(spec.suite.path))
            if cell.policy.loader not in CLI_LOADERS[cli]
        }
    )
    if foreign:
        raise ValueError(
            f"{cli} {FLAG} admits loaders {sorted(CLI_LOADERS[cli])}; "
            f"spec declares {', '.join(foreign)} (use scripts/eval_policy.py)"
        )
    out = [args.task] if args.task else []
    out += ["--operation", args.eval_operation, "--spec", args.eval_spec]
    for cell in args.cell:
        out += ["--cell", cell]
    for index in args.cell_index:
        out += ["--cell-index", str(index)]
    if args.all:
        out.append("--all")
    if args.output:
        out += ["--output", args.output]
    if args.runtime_evidence:
        out += ["--runtime-evidence", args.runtime_evidence]
    return out + ["--device", args.device]


def main(cli: str, argv=None) -> int:
    """Run the new-spec branch of `cli`; returns the unified CLI's exit code."""
    argv = sys.argv[1:] if argv is None else list(argv)
    try:
        forwarded = unified_argv(cli, argv)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print(f"{cli}: {exc}", file=sys.stderr)
        return 2
    from .cli import main as unified_main

    return unified_main(forwarded)
