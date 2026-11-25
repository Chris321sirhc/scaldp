#!/usr/bin/env python
"""Enumerate the benchmark's evaluation cells from the contract.

One cell is one (policy, terrain, training seed) triple, and one Slurm array index.
The cell list comes from the contract and nowhere else -- in particular the mjlab
task is READ from the contract and passed to the evaluator explicitly, because
neither evaluator can infer it and `eval_ppo_reference.py` would otherwise fall
back to the clean terrain. See docs/current/eval-suite-gaps.md G1.

Two contract shapes are enumerated by the same code (W4 item E5,
docs/stale/W4-measurement.md 4.2):

- the RATIFIED G12 shape (`configs/eval_benchmark.yaml`): `terrain:` keys, a
  `transfer_conditions:` block, per-policy `evaluator:` scripts;
- the W4 draft shape: `family:` keys (same meaning, same directory layout), a
  `conditions:` list whose `headline` entry is the primary table and whose
  `excluded`/`optional` statuses never run by default, `policies: all` as the
  STRING "all" (every declared policy), per-arm `evaluator_mode:`, and arms that
  carry `loader:` but no `evaluator:` -- those dispatch to the generic E2 path
  (`eval_ppo_reference.py --arm`, backed by the trudi.evaluation.policy_adapters registry).

The array size is DERIVED from the contract in both shapes; it is never typed.

Used two ways:

    benchmark_cells.py --count            # array size for sbatch
    benchmark_cells.py --index 7          # the shell fragment for one cell
    benchmark_cells.py --list             # all cells, human-readable

A cell whose run directory is still `null` in the contract is reported as pending and
excluded from the count, so a partially-trained campaign yields a runnable subset
rather than a sweep that dies halfway through on a missing path.
"""

from __future__ import annotations

import argparse
import os
import shlex
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

TERRAIN_TO_FAMILY = {"stairs": "stairs", "slopes": "slopes", "rough": "rough", "waves": "waves"}

# The W4 draft's primary condition is a NAMED entry (`headline`) where the G12 shape
# has the implicit nameless one. Both mean "the headline table": no transfer output
# directory, and no --transfer opt-in past a task-equality guard.
PRIMARY_CONDITIONS = (None, "headline")

# Arms with `loader:` but no `evaluator:` are measured through the generic E2 path.
GENERIC_EVALUATOR = "scripts/eval_ppo_reference.py"


def load_contract(path: Path) -> dict[str, Any]:
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _condition_policies(name: str, policies: Any) -> Any:
    """Normalize a condition's `policies:` field, refusing shapes that would guess.

    The W4 draft uses the STRING "all" for every declared policy. A different
    non-list value is refused rather than reaching the membership check, because
    `policy in "all"` is a substring test that would silently drop every arm.
    """
    if policies is None or policies == "all":
        return policies
    if isinstance(policies, list):
        return policies
    raise ValueError(
        f"condition {name!r}: policies must be the string 'all' or a list of arm "
        f"names, got {policies!r}"
    )


def conditions(
    contract: dict[str, Any], *, include_optional: bool = False
) -> list[dict[str, Any]]:
    """The declared conditions as one normalized list, old shape and new alike.

    New shape (`conditions:`): every entry with status absent or `active` runs;
    `excluded` never runs; `optional` runs only under --include-optional. An
    unrecognized status is refused rather than silently run or skipped.

    Old shape: the nameless primary condition plus each `transfer_conditions` entry.
    """
    if contract.get("conditions") is not None:
        declared: list[dict[str, Any]] = []
        for entry in contract["conditions"]:
            name = entry["name"]
            status = entry.get("status")
            if status not in (None, "active", "excluded", "optional"):
                raise ValueError(f"condition {name!r} has unknown status {status!r}")
            if status == "excluded" or (status == "optional" and not include_optional):
                continue
            declared.append(
                {
                    "name": name,
                    "task_key": entry["task_key"],
                    "policies": _condition_policies(name, entry.get("policies")),
                }
            )
        return declared
    result: list[dict[str, Any]] = [{"name": None, "task_key": "task", "policies": None}]
    for transfer in contract.get("transfer_conditions") or []:
        name = transfer["name"]
        result.append(
            {
                "name": name,
                "task_key": transfer["task_key"],
                "policies": _condition_policies(name, transfer.get("policies")),
            }
        )
    return result


# Run naming for evaluation cells. Two versions, selected by the contract, because
# `configs/eval_benchmark.yaml` and `configs/eval_t5_finals.yaml` are RATIFIED and a
# ratified contract's commands must stay reproducible byte for byte. v1 is what
# every cell run before 2026-08-20 emitted; v2 is
# docs/current/run-naming-convention.md. A contract opts in with
# `evidence.run_naming: v2`; absent the key, nothing changes.
#
# What v2 buys: the policy moves ahead of the terrain (a truncated name still says
# which arm it is), the observation mode becomes explicit rather than hiding inside
# the condition, and the array task id disambiguates a repeat of the same cell from
# the cell it repeats.
def _cell_run_name(contract, cell, condition, transfer, seed_tag: str) -> str:
    version = str(contract.get("evidence", {}).get("run_naming", "v1"))
    if version == "v1":
        suffix = f"-{condition}" if transfer else ""
        return f"eval{suffix}-{cell['terrain']}-{cell['policy']}-{seed_tag}"
    if version == "v2":
        task = str(cell["task"])
        if task.endswith("-Clean"):
            mode = "clean"
        elif task.endswith("-Noisy2"):
            mode = "noisy2"
        elif task.endswith("-Noisy"):
            mode = "noisy1"
        else:
            mode = "unoise"
        algo = _ALGO_SLUGS.get(cell["policy"], str(cell["policy"]).replace("_", "-"))
        uid = _run_uid()
        contract_tag = contract.get("evidence", {}).get("run_contract", "cmdv1")
        return f"ev.{algo}-{cell['terrain']}-{mode}-{contract_tag}-{seed_tag}-{uid}"
    if version == "v3":
        # The §4.1 shape, rendered by the ONE Python implementation of the
        # grammar (H-E31): `eval.<algo>-<terrain>-<noise>-s<seed>-<uid>`. v1/v2
        # stay byte-identical because ratified contracts pin their name spellings.
        repo_root = Path(__file__).resolve().parents[1]
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
            sys.path.insert(0, str(repo_root / "src"))
        from scaldp.runs import naming as kit_naming  # noqa: PLC0415

        return kit_naming.run_name(
            str(cell["task"]),
            algo=_ALGO_SLUGS.get(cell["policy"], str(cell["policy"]).replace("_", "-")),
            kind="eval",
            seed=("none" if cell["seed"] is None else int(cell["seed"])),
            uid=_run_uid(),
        )
    raise ValueError(f"unknown evidence.run_naming {version!r} (expected v1, v2 or v3)")


# Contract policy key -> algorithm token. The keys are the arm names of
# `configs/eval_benchmark.yaml`; the tokens are the run-naming vocabulary. An arm
# with no entry falls back to its own key with underscores hyphenated, so adding an
# arm to a contract never needs an edit here first.
_ALGO_SLUGS = {
    "ppo_baseline": "ppo",
    "ppo_corrected": "ppo",
    "inherited_expert": "expert",
    "ctrudi": "ctrudi",
    "trudi_student": "student",
    "moe_teacher": "moe",
    "dppo": "dppo",
    "lerobot_bc": "bc",
}


def _run_uid() -> str:
    """Scheduler-derived uid; see containers/kit-naming.sh::kit_run_uid for why."""
    array_job = os.environ.get("SLURM_ARRAY_JOB_ID")
    array_task = os.environ.get("SLURM_ARRAY_TASK_ID")
    if array_job and array_task:
        return f"job{array_job}-{array_task}"
    job = os.environ.get("SLURM_JOB_ID")
    return f"job{job}" if job else f"pid{os.getpid()}"


def _is_primary(condition_name: str | None) -> bool:
    return condition_name in PRIMARY_CONDITIONS


def cells(
    contract: dict[str, Any], *, include_optional: bool = False
) -> tuple[list[dict[str, Any]], list[str]]:
    """(runnable cells, pending descriptions). Order is stable: it is the array index."""
    runnable: list[dict[str, Any]] = []
    pending: list[str] = []
    runs = contract.get("runs") or {}
    # Conditions are resolved once; the terrain-major loop order below is the array
    # order and is unchanged from the ratified-contract behaviour.
    declared = conditions(contract, include_optional=include_optional)

    for entry in contract["terrains"]:
        # Old contracts key the family `terrain`; the W4 draft keys it `family`.
        # One variable either way: it names the runs: section, the output
        # directory, and (for the reference/generic evaluators) the env config.
        terrain = entry.get("terrain") or entry.get("family")
        if not terrain:
            raise ValueError(f"terrain entry has neither terrain nor family key: {entry!r}")
        for condition in declared:
            task = entry.get(condition["task_key"])
            if not task:
                continue
            primary = _is_primary(condition["name"])
            for policy, spec in contract["policies"].items():
                allowed = condition["policies"]
                if allowed is not None and allowed != "all" and policy not in allowed:
                    continue
                policy_runs = (runs.get(policy) or {}).get(terrain) or {}
                for seed in spec["training_seeds"]:
                    # A null seed means the arm has no seed dimension: one checkpoint
                    # per family, named directly under runs[arm][family].checkpoint.
                    # That was inherited_expert's rule; it is now any such arm's.
                    if seed is None:
                        checkpoint = policy_runs.get("checkpoint")
                        run_dir = None
                    else:
                        run_dir = policy_runs.get(seed)
                        checkpoint = f"{run_dir}/{spec['checkpoint']}" if run_dir else None
                    if not checkpoint:
                        # Checkpoint existence does not depend on the condition, so a
                        # missing run is reported once, under its condition's primary
                        # name, never once per condition.
                        if primary:
                            pending.append(f"{policy}/{terrain}/s{seed}")
                        continue
                    runnable.append(
                        {
                            "policy": policy,
                            "terrain": terrain,
                            "task": task,
                            "seed": seed,
                            "run_dir": run_dir,
                            "checkpoint": checkpoint,
                            "evaluator": spec.get("evaluator"),
                            "clip": spec.get("clip"),
                            "condition": condition["name"],
                        }
                    )
    return runnable, pending


def command(
    cell: dict[str, Any],
    contract: dict[str, Any],
    out_root: str,
    logs_prefix: str,
    contract_path: str | Path | None = None,
) -> str:
    """The evaluator invocation for one cell, as a shell command.

    Dispatch is SPEC-DRIVEN (W4 E5), never an if/elif over arm names beyond the one
    backward-compatibility inference: a policy spec may declare `evaluator` plus
    `evaluator_mode` (`trudi` = today's ctrudi CLI shape, `reference` = today's PPO
    shape); an arm with `loader:` but no `evaluator:` goes through the generic E2
    path. When `evaluator_mode` is absent the mode is inferred exactly as the
    pre-E5 code did, so the ratified contract's commands are byte-identical.

    `runs:` paths are relative to $LOGS (the workspace log root on the cluster,
    `logs/` on the workstation), so they need the prefix prepended to become valid
    from the working directory. The inherited expert is the exception: its path is
    resolved by the evaluator itself out of the artifact manifest, so this never
    passes --checkpoint for it and the manifest's SHA-256 check stays in force.
    """
    protocol = contract["protocol"]
    spec = contract["policies"][cell["policy"]]
    evaluator = spec.get("evaluator")
    mode = spec.get("evaluator_mode")
    if evaluator is None:
        mode = "generic"
    elif mode is None:
        # Pre-E5 inference, kept so the ratified contract's dispatch is unchanged.
        mode = "trudi" if cell["policy"] == "ctrudi" else "reference"
    if mode not in ("trudi", "reference", "generic"):
        raise ValueError(
            f"policy {cell['policy']!r}: unknown evaluator_mode {mode!r} "
            "(expected 'trudi', 'reference' or no key)"
        )
    checkpoint = f"{logs_prefix}/{cell['checkpoint']}" if logs_prefix else cell["checkpoint"]
    seed_tag = "s" + ("none" if cell["seed"] is None else str(cell["seed"]))
    # A non-primary condition writes into a SIBLING directory of the terrain dirs,
    # never alongside the primary cells. The summarizer globs
    # <root>/<terrain>/<policy>-s*.json, so a same-directory suffix would be picked
    # up as a duplicate seed and silently corrupt the headline cell.
    condition = cell.get("condition")
    transfer = not _is_primary(condition)
    root = f"{out_root}/transfer-{condition}" if transfer else out_root
    output = f"{root}/{cell['terrain']}/{cell['policy']}-{seed_tag}.json"
    name = _cell_run_name(contract, cell, condition, transfer, seed_tag)
    common = [
        "--episodes", str(protocol["episodes"]),
        "--output", output,
        "--wandb", "--wandb-project", contract["evidence"]["wandb_project"],
        "--wandb-name", name,
    ]
    if mode == "trudi":
        argv = ["python", "-u", evaluator, cell["task"],
                "--checkpoint", checkpoint,
                "--sampler", protocol["sampler"], *common]
        if transfer:
            # Explicit opt-in past the evaluator's task-equality guard. Only a
            # declared non-primary condition ever gets it.
            argv.append("--transfer")
    elif mode == "reference":
        # --task is passed ALWAYS, never defaulted. This is the G1 fix in practice.
        argv = ["python", "-u", evaluator, cell["terrain"],
                "--task", cell["task"], *common]
        if cell["policy"] != "inherited_expert":
            argv += ["--checkpoint", checkpoint]
            if cell["seed"] is not None:
                argv += ["--training-seed", str(cell["seed"])]
        if cell["clip"] is not None:
            argv += ["--clip", str(cell["clip"])]
    else:
        # The generic E2 path: the sweep resolved runs: to a concrete checkpoint,
        # and the evaluator loads the arm through the trudi.evaluation.policy_adapters
        # registry, whose gate enforces the contract's 285/29/50.
        argv = ["python", "-u", GENERIC_EVALUATOR, cell["terrain"],
                "--arm", cell["policy"],
                "--contract", str(contract_path or REPO_ROOT / "configs/eval_benchmark.yaml"),
                "--task", cell["task"],
                # The primary condition is named too: "headline" by construction.
                "--condition", condition if condition is not None else "headline",
                "--checkpoint", checkpoint,
                *common]
        if cell["seed"] is not None:
            argv += ["--training-seed", str(cell["seed"])]
        if cell["clip"] is not None:
            argv += ["--clip", str(cell["clip"])]
    return " ".join(shlex.quote(part) for part in argv)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, default=REPO_ROOT / "configs/eval_benchmark.yaml")
    parser.add_argument("--out-root", default="logs/trudi/benchmark")
    parser.add_argument("--logs-prefix", default="logs",
                        help="prepended to `runs:` paths, which are $LOGS-relative")
    parser.add_argument("--include-optional", action="store_true",
                        help="also enumerate conditions whose status is `optional`")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--count", action="store_true", help="runnable cell count")
    group.add_argument("--index", type=int, help="emit the command for one cell")
    group.add_argument("--list", action="store_true", help="all cells, human-readable")
    args = parser.parse_args()

    contract = load_contract(args.contract)
    runnable, pending = cells(contract, include_optional=args.include_optional)

    if args.count:
        print(len(runnable))
        return
    if args.list:
        # The condition column appears only when some cell carries one, so a
        # single-condition contract keeps the narrow legacy layout.
        show_condition = any(cell["condition"] for cell in runnable)
        for index, cell in enumerate(runnable):
            line = f"{index:3d}  {cell['policy']:28s} {cell['terrain']:12s} "
            if show_condition:
                line += f"{cell['condition'] or '-':19s} "
            line += f"s{str(cell['seed']):4s} {cell['task']:28s} {cell['checkpoint']}"
            print(line)
        for description in pending:
            print(f"  -  PENDING (no run directory in the contract): {description}")
        print(f"\n{len(runnable)} runnable, {len(pending)} pending", file=sys.stderr)
        return

    if not 0 <= args.index < len(runnable):
        raise SystemExit(f"index {args.index} out of range: {len(runnable)} runnable cells")
    print(command(runnable[args.index], contract, args.out_root, args.logs_prefix, args.contract))


if __name__ == "__main__":
    main()
