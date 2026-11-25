"""Score saved checkpoint grids through the managed evaluator.

The recipe owns checkpoint cadence and the pinned intent. This command runs after
training and refuses missing grid points. It changes neither the suite nor its
episode counts. Each grid point scores its recipe's primary condition; final
mixed recipes add all families, while H1a can add mixed transfer at final only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import yaml


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def grid_points(config):
    grid = config.get("managed_checkpoint_grid") or {}
    allowed = {"mixed", "stairs", "slopes", "rough", "waves"}
    if grid.get("enabled") is not True or grid.get("condition") not in allowed:
        raise ValueError("recipe must enable a managed checkpoint grid with a known condition")
    if grid.get("intent") != config.get("eval_preflight"):
        raise ValueError("checkpoint grid and training intent differ")
    training = config["training"]
    interval = training["checkpoint_interval_transitions"]
    total = training["total_transitions"]
    if (
        type(interval) is not int
        or type(total) is not int
        or interval <= 0
        or total <= 0
    ):
        raise ValueError(
            "checkpoint grid interval and budget must be positive integers"
        )
    envs = config.get("resolved_num_envs")
    targets = (*range(interval, total, interval), total)
    points = targets
    if envs is not None:
        rollout = int(envs) * int(training["rollout_steps"])
        if interval < rollout:
            raise ValueError("checkpoint grid interval must cover at least one rollout")
        points = tuple(
            ((target + rollout - 1) // rollout) * rollout for target in targets
        )
    return tuple(dict.fromkeys(points))


def prepare_checkpoint(checkpoint, output, *, root, pins, final_suite=False,
                       inference_manifest=None, source_sha256=None, accept_stripped=False):
    """Write a pinned spec for one exact checkpoint; preview performs declaration checks."""
    import torch
    from scaldp.eval.spec import load_spec, load_suite, expand_cells
    from scaldp.eval.cli import preview

    checkpoint, output, root = (
        Path(checkpoint).resolve(),
        Path(output).resolve(),
        Path(root).resolve(),
    )
    export_ref = None
    if inference_manifest is not None:
        if not accept_stripped:
            raise ValueError("inference-only checkpoint requires --accept-stripped")
        if source_sha256 is None:
            raise ValueError("export requires independently expected source SHA from original grid")
        from scaldp.checkpoints.strip import read_export
        export_ref = {"path": str(Path(inference_manifest).resolve()), "sha256": digest(inference_manifest)}
        payload, _ = read_export(export_ref, source_sha256)
    else:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if "inference_only" in payload:
            raise ValueError("inference-only checkpoint requires --accept-stripped and a pinned manifest")
        source_sha256 = digest(checkpoint)
    config = payload["resolved_config"]
    points = grid_points(config)
    transitions = payload["global_transitions"]
    if transitions not in points or checkpoint.name != f"model_{transitions}.pt":
        raise ValueError("checkpoint is not an exact numbered grid point")
    if final_suite and transitions != points[-1]:
        raise ValueError("full suite is permitted only at the final checkpoint")
    final_suite = final_suite or (
        config["managed_checkpoint_grid"].get("final_suite") is True
        and transitions == points[-1]
    )
    intent_path = Path(config["managed_checkpoint_grid"]["intent"])
    intent_path = intent_path if intent_path.is_absolute() else root / intent_path
    intent = yaml.safe_load(intent_path.read_text())
    suite = (intent_path.parent / intent["suite"]["path"]).resolve()
    if digest(suite) != intent["suite"]["sha256"]:
        raise ValueError("managed checkpoint grid suite hash mismatch")
    grid = config["managed_checkpoint_grid"]
    primary = grid["condition"]
    if primary not in intent["conditions"]:
        raise ValueError("managed checkpoint grid requires its primary condition in the pinned intent")
    conditions = list(intent["conditions"]) if final_suite else [primary]
    if transitions == points[-1]:
        for condition in grid.get("final_transfer_conditions", ()):
            if condition not in intent["conditions"]:
                raise ValueError("final transfer condition is absent from the pinned intent")
            if condition not in conditions:
                conditions.append(condition)
    output.mkdir(parents=True, exist_ok=False)
    source = output / "producer.json"
    source.write_text(
        json.dumps(
            {"checkpoint_sha256": source_sha256, "resolved_config": config},
            indent=2,
        )
        + "\n"
    )
    ref = lambda path: {"path": str(path), "sha256": digest(path)}
    spec_data = {
        "schema": "eval-spec/v1",
        "id": "go2-depth-checkpoint-grid",
        "suite": ref(suite),
        "policies": {
            "student": {
                "loader": "go2_depth_gaussian"
                if config["algorithm_profile"] == "gaussian_reverse_base"
                else "go2_depth_trudi",
                "observation_profile": "depth",
                "checkpoint": {"path": str(checkpoint), "sha256": source_sha256},
                "sampling": "ode",
                "provenance": {
                    "training_task_id": config["task_id"],
                    "training_seed": config["seed"],
                    "transitions": transitions,
                    "source": ref(source),
                    **({"inference_export": export_ref} if export_ref else {}),
                },
            }
        },
        "cells": [{"policies": ["student"], "conditions": conditions}],
        "comparisons": [],
        "runtime": pins,
        "publication": {"mode": "disk_only"},
    }
    path = output / "spec.yaml"
    path.write_text(yaml.safe_dump(spec_data, sort_keys=False))
    spec = load_spec(path)
    loaded_suite = load_suite(spec.suite.path)
    cells = expand_cells(spec, loaded_suite)
    (output / "preview.json").write_text(
        json.dumps(preview(spec, loaded_suite, cells), indent=2) + "\n"
    )
    return path, cells


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[3]
    )
    parser.add_argument("--parent-commit", required=True)
    parser.add_argument("--env-commit", required=True)
    parser.add_argument("--image-digest", required=True)
    parser.add_argument(
        "--campaign",
        default=os.environ.get("RUN_CAMPAIGN") or "",
        help="campaign slug for the cells' campaign: tag; defaults to RUN_CAMPAIGN",
    )
    parser.add_argument("--runtime-evidence")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--final-suite", action="store_true")
    args = parser.parse_args(argv)
    if not args.preview and not args.runtime_evidence:
        parser.error("scoring requires --runtime-evidence")
    config = yaml.safe_load((args.run_dir / "resolved_config.yaml").read_text())
    points = grid_points(config)
    checkpoints = [args.run_dir / f"model_{step}.pt" for step in points]
    missing = [str(path) for path in checkpoints if not path.is_file()]
    if missing:
        raise ValueError(
            "missing regular checkpoint grid points: " + ", ".join(missing)
        )
    pins = {
        "parent_commit": args.parent_commit,
        "env_commit": args.env_commit,
        "image_digest": args.image_digest,
    }
    from scaldp.eval.cli import main as managed_main

    records = []
    for step, checkpoint in zip(points, checkpoints):
        output = args.output / str(step)
        path, cells = prepare_checkpoint(
            checkpoint,
            output,
            root=args.root,
            pins=pins,
            final_suite=args.final_suite and step == points[-1],
        )
        if not args.preview:
            status = managed_main(
                [
                    "--operation",
                    "run",
                    "--spec",
                    str(path),
                    "--all",
                    "--device",
                    args.device,
                    "--output",
                    str(output / "out"),
                    "--runtime-evidence",
                    args.runtime_evidence,
                    "--campaign",
                    args.campaign,
                ]
            )
            if status:
                raise RuntimeError(
                    f"managed evaluation failed at checkpoint {step}: {status}"
                )
            for cell in cells:
                directory = output / "out" / cell.id
                summary = json.loads((directory / "summary.json").read_text())
                verified = json.loads(
                    (directory / "runtime-verification.json").read_text()
                )
                if (
                    summary["state"] != "complete"
                    or summary["episodes_actual"] != cell.episodes
                    or not verified["verified"]
                    or summary["metrics"]["task_return_v1"]["valid_count"]
                    != cell.episodes
                ):
                    raise RuntimeError(
                        f"incomplete/unverified checkpoint grid cell: {cell.id}"
                    )
        records.append(
            {
                "transitions": step,
                "checkpoint_sha256": digest(checkpoint),
                "cells": [c.id for c in cells],
            }
        )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "grid.json").write_text(
        json.dumps(
            {
                "state": "preview" if args.preview else "complete",
                "checkpoints": records,
                "requested_interval_transitions": config["training"][
                    "checkpoint_interval_transitions"
                ],
                "requested_total_transitions": config["training"]["total_transitions"],
            },
            indent=2,
        )
        + "\n"
    )
    return 0


# The H-E157 re-score. Chris, 2026-10-22: every waves and mixed row, so each
# waves/mixed number comes from one spawn rule; stairs/slopes/rough keep theirs.
# Later that day: every grid checkpoint, not only the final one, so the learning
# curves do not jump at the last point.
RESCORE_CONDITIONS = ("waves", "mixed")
RESCORE_ROWS = (0, 3, 6, 9)
RESCORE_REASON = (
    "H-E157: mjlab wave tiles put the origin at z = 0, so on waves rows 6/9 the "
    "Go2 spawned inside the crest and illegal_contact ended 69-112 of 200 waves "
    "episodes (16-25 of 50 mixed waves-tile episodes) at step 1. All waves and "
    "mixed rows (0/3/6/9) are re-run under the evaluator spawn rule, so every "
    "waves/mixed number comes from one rule (Chris, 2026-10-22); stairs, slopes "
    "and rough keep their managed-grid numbers. The earlier grid checkpoints score "
    "mixed only and are re-run too, so learning curves do not jump at the final "
    "point (Chris, 2026-10-22)."
)
# Concurrent jobs re-score different checkpoints of one run; grid.json merges
# under an exclusive lock file (O_CREAT | O_EXCL, atomic on the cluster file system).
LOCK_FILE = ".grid.lock"
LOCK_WAIT_S = 600


def rescore_dir_name():
    from scaldp.eval.protocols.spawn import SPAWN_RULE

    return f"rescore-{SPAWN_RULE['id']}"


def select_checkpoints(points, spec):
    """Grid points named by `spec`: final, earlier, all, or comma-separated transitions."""
    points = tuple(points)
    if spec == "final":
        return points[-1:]
    if spec == "earlier":
        return points[:-1]
    if spec == "all":
        return points
    try:
        chosen = tuple(int(item) for item in str(spec).split(","))
    except ValueError:
        raise ValueError(f"checkpoint set {spec!r}: use final, earlier, all or transitions") from None
    unknown = sorted(set(chosen) - set(points))
    if unknown or len(set(chosen)) != len(chosen):
        raise ValueError(f"checkpoint set {spec!r}: not distinct grid points {unknown or ''} of {points}")
    return tuple(point for point in points if point in chosen)


def rescore_checkpoints(
    run_dir,
    *,
    root,
    pins,
    checkpoints="final",
    runtime_evidence=None,
    device="cuda:0",
    campaign="",
    conditions=RESCORE_CONDITIONS,
    rows=RESCORE_ROWS,
    construct_only=False,
    stripped_directory=None,
    accept_stripped=False,
):
    """Re-run the waves/mixed cells of chosen grid checkpoints under the spawn rule.

    Each checkpoint goes to `<run_dir>/rescore-<rule id>/<transitions>/`, the
    managed-grid layout. Per checkpoint the target is every row of each
    re-scored condition that checkpoint's managed grid scores: waves and mixed
    at the final point (full suite), mixed alone before it. grid.json names the
    scope, the rule and the reason, so a reader never mistakes it for the full
    managed grid; jobs that re-score other checkpoints of the same run merge into
    it. A checkpoint already re-scored refuses. `construct_only` stops after the
    first selected cell's runtime is built and reset: the local-start check
    before a cluster submit.
    """
    run_dir = Path(run_dir)
    config = yaml.safe_load((run_dir / "resolved_config.yaml").read_text())
    points = grid_points(config)
    chosen = select_checkpoints(points, checkpoints)
    base = run_dir / rescore_dir_name()
    done = {entry["transitions"] for entry in _read_record(base).get("checkpoints", ())}
    if stripped_directory is not None and not accept_stripped:
        raise ValueError("--stripped-directory requires --accept-stripped")
    original = _read_record(run_dir / "managed-grid") if stripped_directory is not None else {}
    source_hashes = {e["transitions"]: e["checkpoint_sha256"] for e in original.get("checkpoints", ())}
    plans = []
    for transitions in chosen:
        checkpoint = run_dir / f"model_{transitions}.pt"
        if stripped_directory is None and not checkpoint.is_file():
            raise ValueError(f"missing checkpoint {checkpoint}")
        if stripped_directory is not None and transitions not in source_hashes:
            raise ValueError(f"original managed grid has no source SHA for {transitions}")
        if transitions in done or (base / str(transitions)).exists():
            raise ValueError(f"checkpoint {transitions} is already re-scored in {base}")
        plans.append((transitions, checkpoint))
    record, all_selected = None, []
    for transitions, checkpoint in plans:
        output = base / str(transitions)
        export_options = {}
        if stripped_directory is not None:
            export_options = {
                "inference_manifest": Path(stripped_directory) / f"model_{transitions}.inference.pt.json",
                "source_sha256": source_hashes[transitions],
                "accept_stripped": accept_stripped,
            }
        path, cells = prepare_checkpoint(
            checkpoint, output, root=root, pins=pins,
            final_suite=transitions == points[-1], **export_options,
        )
        if stripped_directory is not None:
            from scaldp.eval.spec import load_spec
            from scaldp.checkpoints.source import read_payload, plain_recipe
            prepared = load_spec(path)
            exported = read_payload(prepared.policies["student"], accept_stripped=True)
            if plain_recipe(exported["resolved_config"]) != plain_recipe(config):
                raise ValueError("export config differs from run resolved_config")
        scored = [c for c in conditions if any(cell.condition.id == c for cell in cells)]
        selected = [
            cell for cell in cells if cell.condition.id in scored and cell.row in rows
        ]
        missing = {(c, r) for c in scored for r in rows} - {
            (cell.condition.id, cell.row) for cell in selected
        }
        if missing or not selected:
            raise ValueError(
                f"checkpoint {transitions}: grid has no cell for {sorted(missing) or list(conditions)}"
            )
        if construct_only:
            return _construct_first(path, selected[0], device), selected
        if not runtime_evidence:
            raise ValueError("scoring requires runtime evidence")
        _score_rescore(path, output, selected, transitions, device, runtime_evidence, campaign, **({"accept_stripped": True} if accept_stripped else {}))
        # Merge each checkpoint as it finishes, so a wall-time kill keeps the done ones.
        entry = {
            "transitions": transitions,
            "checkpoint_sha256": source_hashes[transitions] if stripped_directory is not None else digest(checkpoint),
            "conditions": scored,
            "cells": [cell.id for cell in selected],
        }
        record = _merge_record(base, [entry], config, conditions, rows)
        all_selected.extend(selected)
    return record, all_selected


def rescore_final(run_dir, **kwargs):
    """The final checkpoint only (the first H-E157 re-score)."""
    return rescore_checkpoints(run_dir, checkpoints="final", **kwargs)


def _score_rescore(path, output, selected, transitions, device, runtime_evidence, campaign, *, accept_stripped=False, purpose="repair"):
    from scaldp.eval.cli import main as managed_main

    command = ["--operation", "run", "--spec", str(path)]
    for cell in selected:
        command += ["--cell", cell.id]
    command += [
        "--device", device,
        "--output", str(output / "out"),
        "--runtime-evidence", str(runtime_evidence),
        "--campaign", campaign,
        "--purpose", purpose,
    ]
    if accept_stripped:
        command.append("--accept-stripped")
    status = managed_main(command)
    if status:
        raise RuntimeError(f"managed re-score failed at checkpoint {transitions}: {status}")
    for cell in selected:
        directory = output / "out" / cell.id
        summary = json.loads((directory / "summary.json").read_text())
        verified = json.loads((directory / "runtime-verification.json").read_text())
        episodes = [
            json.loads(line)
            for line in (directory / "episodes.jsonl").read_text().splitlines()
        ]
        step1 = [e["trial_id"] for e in episodes if e["terminated"] and e["steps"] == 1]
        if (
            summary["state"] != "complete"
            or summary["episodes_actual"] != cell.episodes
            or not verified["verified"]
            or summary["metrics"]["task_return_v1"]["valid_count"] != cell.episodes
        ):
            raise RuntimeError(f"incomplete/unverified re-score cell: {cell.id}")
        if step1:
            raise RuntimeError(
                f"re-score cell {cell.id} still has {len(step1)} step-1 terminations"
            )


def _read_record(base):
    path = Path(base) / "grid.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def _merge_record(base, entries, config, conditions, rows, *, kind="rescore", reason=RESCORE_REASON, replaces="managed-grid/<transitions>/out cells of the same ids"):
    """Add checkpoint entries to grid.json under the lock; refuse a clash."""
    import time

    from scaldp.eval.protocols.spawn import SPAWN_RULE

    base = Path(base)
    base.mkdir(parents=True, exist_ok=True)
    lock = base / LOCK_FILE
    deadline = time.monotonic() + LOCK_WAIT_S
    while True:
        try:
            handle = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            if time.monotonic() > deadline:
                raise RuntimeError(f"{lock} held for {LOCK_WAIT_S} s; grid.json not merged")
            time.sleep(1)
    try:
        os.write(handle, f"{os.getpid()}\n".encode())
        old = _read_record(base)
        if old and (old.get("kind") != kind or old.get("spawn_rule", {}).get("id") != SPAWN_RULE["id"]):
            raise RuntimeError(f"{base}/grid.json is not a {SPAWN_RULE['id']} {kind} record")
        kept = list(old.get("checkpoints", ()))
        clash = {e["transitions"] for e in kept} & {e["transitions"] for e in entries}
        if clash:
            raise RuntimeError(f"checkpoints {sorted(clash)} are already in {base}/grid.json")
        merged = sorted(kept + entries, key=lambda entry: entry["transitions"])
        scope_conditions = [
            c for c in conditions
            if c in (old.get("scope") or {}).get("conditions", ())
            or any(c in e.get("conditions", ()) for e in entries)
        ]
        record = {
            "state": "complete",
            "kind": kind,
            "reason": reason,
            "spawn_rule": SPAWN_RULE,
            "scope": {"conditions": scope_conditions, "rows": list(rows)},
            "checkpoints": merged,
            "requested_interval_transitions": config["training"][
                "checkpoint_interval_transitions"
            ],
            "requested_total_transitions": config["training"]["total_transitions"],
        }
        if replaces is not None:
            record["replaces"] = replaces
        temporary = base / f".grid.json.{os.getpid()}"
        temporary.write_text(json.dumps(record, indent=2) + "\n")
        os.replace(temporary, base / "grid.json")
        return record
    finally:
        os.close(handle)
        lock.unlink()


def _construct_first(spec_path, cell, device):
    """Build and reset the first selected cell's first batch, then close it."""
    from scaldp.eval.adapters import describe_policy
    from scaldp.eval.interfaces import RuntimeOptions
    from scaldp.eval.resolve import resolve_cell
    from scaldp.eval.spec import load_spec

    spec = load_spec(spec_path)
    trial = resolve_cell(
        cell,
        describe_policy(cell.policy),
        spec.runtime,
        runtime_options=RuntimeOptions(device),
    )
    batch = trial.batches[0]
    runtime = trial.runtime_factory(batch.num_envs, batch.env_seed)
    try:
        runtime.reset(batch.env_seed)
        lifts = list(runtime.snapshot().values.get("start_spawn_lift_m", ()))
    finally:
        runtime.close()
    return {
        "state": "constructed",
        "cell": cell.id,
        "num_envs": batch.num_envs,
        "lifted_envs": sum(1 for lift in lifts if lift > 0),
        "max_lift_m": max(lifts) if lifts else None,
    }


def rescore_main(argv=None):
    """Cluster entry for the H-E157 re-score; pins come from the deployed tree."""
    parser = argparse.ArgumentParser(description=rescore_final.__doc__)
    parser.add_argument("task", help="positional task id from the eval launcher")
    parser.add_argument("--run-dir", type=Path, action="append", required=True)
    parser.add_argument(
        "--checkpoints",
        action="append",
        help="final (default), earlier, all, or comma-separated transitions; once for "
        "every run, or once per --run-dir in the same order",
    )
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--campaign", default=os.environ.get("RUN_CAMPAIGN") or ""
    )
    parser.add_argument(
        "--construct-only",
        action="store_true",
        help="local start: build and reset the first selected cell, score nothing",
    )
    parser.add_argument("--stripped-directory", type=Path, help="per-run exports; requires original managed-grid source hashes")
    parser.add_argument("--accept-stripped", action="store_true")
    args = parser.parse_args(argv)
    if args.stripped_directory and len(args.run_dir) != 1:
        parser.error("--stripped-directory accepts exactly one run directory")
    if args.construct_only and args.stripped_directory:
        parser.error("stripped construct-only is unsupported; use managed evaluator admission")
    root = args.root.resolve()
    receipts = root / ".scaldp-receipts"
    if not (receipts / "runtime-evidence.json").is_file():
        receipts = root / "logs" / "receipts"
    pins = {
        "parent_commit": _pin(root / ".scaldp-commit", "SCALDP_COMMIT"),
        "env_commit": _pin(root / ".scaldp-mjlab-commit", "SCALDP_MJLAB_COMMIT"),
        "image_digest": _pin(receipts / "image-digest", "SCALDP_IMAGE_DIGEST"),
    }
    sets = args.checkpoints or ["final"]
    if len(sets) == 1:
        sets = sets * len(args.run_dir)
    if len(sets) != len(args.run_dir):
        parser.error("give --checkpoints once, or once per --run-dir")
    results = []
    for run_dir, checkpoints in zip(args.run_dir, sets):
        config = yaml.safe_load((run_dir / "resolved_config.yaml").read_text())
        if config["task_id"] != args.task:
            raise ValueError(f"{run_dir}: task {config['task_id']} is not {args.task}")
        record, cells = rescore_checkpoints(
            run_dir,
            checkpoints=checkpoints,
            root=root,
            pins=pins,
            runtime_evidence=receipts / "runtime-evidence.json",
            device=args.device,
            campaign=args.campaign,
            construct_only=args.construct_only,
            **({"stripped_directory": args.stripped_directory, "accept_stripped": args.accept_stripped} if args.stripped_directory else {}),
        )
        results.append({"run_dir": str(run_dir), "cells": [c.id for c in cells], **record})
        print(json.dumps(results[-1], default=str), flush=True)
    return 0


# The H-R3 no-slopes evaluation. Chris, 2026-10-30: "Re-evaluate (short cluster
# jobs likely) the respective policies on a 'new' mixed but without slopes
# terrain … This should make the evaluation sensible and defensible", at all
# eval points: "this is meant to be used as results after all, that is the
# entire purpose." The condition, its suite and the terrain token are pinned
# in eval/configs/suites/go2-depth-noslopes-v1.yaml and
# src/scaldp/eval/publish.py; the resolved terrain hashes differently from
# four-family mixed, so the fingerprints can never pool.
NOSLOPES_CONDITION = "mixed-noslopes"
NOSLOPES_ROWS = (0, 3, 6, 9)
NOSLOPES_SUITE_PATH = "eval/configs/suites/go2-depth-noslopes-v1.yaml"
NOSLOPES_SUITE_SHA256 = "e2b4641d0c1cc3e32d95c561091d1647465da9c6c07458ed546d7969e6fe401b"
# The twin is defined against the ratified four-family final suite's mixed
# recipe; a checkpoint trained against any other suite is not an existing
# mixed-condition record and refuses.
DEPTH_FINAL_SUITE_SHA256 = (
    "603dcfb83a48dea6b700c3351e89f928145999a3d1c5322895b042ddd7af864c"
)
NOSLOPES_REASON = (
    "H-R3: the mixed grid without slopes (stairs/rough/waves) re-scores the "
    "existing mixed-condition records so the evaluation is defensible without "
    "slopes tiles (Chris, 2026-10-30). Same rows, columns, seeds, protocol and "
    "evaluator spawn rule as the corrected mixed condition; the three-family "
    "grid splits the 20 columns over three families, so per-family tile counts "
    "differ from four-family mixed. Condition fingerprints cannot pool with "
    "four-family mixed."
)


def noslopes_dir_name():
    return "eval-mixed-noslopes"


def prepare_noslopes_checkpoint(checkpoint, output, *, root, pins):
    """Write a pinned spec for one exact checkpoint under the no-slopes suite.

    The grid-point and checkpoint verification is the managed-grid path's own
    (`prepare_checkpoint`); the differences are the suite the spec references
    and the single scored condition. The checkpoint's pinned intent suite must
    still be the ratified depth final suite, unchanged.
    """
    import torch
    from scaldp.eval.spec import load_spec, load_suite, expand_cells
    from scaldp.eval.cli import preview

    checkpoint, output, root = (
        Path(checkpoint).resolve(),
        Path(output).resolve(),
        Path(root).resolve(),
    )
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if "inference_only" in payload:
        raise ValueError("the no-slopes evaluation scores the original checkpoint bytes")
    config = payload["resolved_config"]
    points = grid_points(config)
    transitions = payload["global_transitions"]
    if transitions not in points or checkpoint.name != f"model_{transitions}.pt":
        raise ValueError("checkpoint is not an exact numbered grid point")
    intent_path = Path(config["managed_checkpoint_grid"]["intent"])
    intent_path = intent_path if intent_path.is_absolute() else root / intent_path
    intent = yaml.safe_load(intent_path.read_text())
    suite = (intent_path.parent / intent["suite"]["path"]).resolve()
    if intent["suite"]["sha256"] != DEPTH_FINAL_SUITE_SHA256:
        raise ValueError(
            "the no-slopes twin is defined against the ratified depth final "
            f"suite; {intent_path} pins something else"
        )
    if digest(suite) != intent["suite"]["sha256"]:
        raise ValueError("managed checkpoint grid suite hash mismatch")
    noslopes_suite = (root / NOSLOPES_SUITE_PATH).resolve()
    if digest(noslopes_suite) != NOSLOPES_SUITE_SHA256:
        raise ValueError("no-slopes suite hash mismatch")
    output.mkdir(parents=True, exist_ok=False)
    source = output / "producer.json"
    source.write_text(
        json.dumps(
            {"checkpoint_sha256": digest(checkpoint), "resolved_config": config},
            indent=2,
        )
        + "\n"
    )
    ref = lambda path: {"path": str(path), "sha256": digest(path)}
    spec_data = {
        "schema": "eval-spec/v1",
        "id": "go2-depth-noslopes",
        "suite": ref(noslopes_suite),
        "policies": {
            "student": {
                "loader": "go2_depth_gaussian"
                if config["algorithm_profile"] == "gaussian_reverse_base"
                else "go2_depth_trudi",
                "observation_profile": "depth",
                "checkpoint": {"path": str(checkpoint), "sha256": digest(checkpoint)},
                "sampling": "ode",
                "provenance": {
                    "training_task_id": config["task_id"],
                    "training_seed": config["seed"],
                    "transitions": transitions,
                    "source": ref(source),
                },
            }
        },
        "cells": [{"policies": ["student"], "conditions": [NOSLOPES_CONDITION]}],
        "comparisons": [],
        "runtime": pins,
        "publication": {"mode": "disk_only"},
    }
    path = output / "spec.yaml"
    path.write_text(yaml.safe_dump(spec_data, sort_keys=False))
    spec = load_spec(path)
    loaded_suite = load_suite(spec.suite.path)
    cells = expand_cells(spec, loaded_suite)
    (output / "preview.json").write_text(
        json.dumps(preview(spec, loaded_suite, cells), indent=2) + "\n"
    )
    return path, cells


def noslopes_checkpoints(
    run_dir,
    *,
    root,
    pins,
    checkpoints="final",
    runtime_evidence=None,
    device="cuda:0",
    campaign="",
    rows=NOSLOPES_ROWS,
    construct_only=False,
):
    """Re-run the mixed rows of chosen grid checkpoints without slopes tiles.

    Each checkpoint goes to `<run_dir>/eval-mixed-noslopes/<transitions>/`, the
    managed-grid layout. Per checkpoint the target is every row of the
    `mixed-noslopes` condition. grid.json names the scope, the suite and the
    reason, so a reader never mistakes it for the four-family mixed grid or a
    spawn-rule re-score; jobs that score other checkpoints of the same run
    merge into it. A checkpoint already scored refuses. `construct_only` stops
    after the first selected cell's runtime is built and reset: the local-start
    check before a cluster submit.
    """
    run_dir = Path(run_dir)
    config = yaml.safe_load((run_dir / "resolved_config.yaml").read_text())
    points = grid_points(config)
    chosen = select_checkpoints(points, checkpoints)
    base = run_dir / noslopes_dir_name()
    done = {entry["transitions"] for entry in _read_record(base).get("checkpoints", ())}
    plans = []
    for transitions in chosen:
        checkpoint = run_dir / f"model_{transitions}.pt"
        if not checkpoint.is_file():
            raise ValueError(f"missing checkpoint {checkpoint}")
        if transitions in done or (base / str(transitions)).exists():
            raise ValueError(f"checkpoint {transitions} is already scored in {base}")
        plans.append((transitions, checkpoint))
    record, all_selected = None, []
    for transitions, checkpoint in plans:
        output = base / str(transitions)
        path, cells = prepare_noslopes_checkpoint(
            checkpoint, output, root=root, pins=pins
        )
        selected = [
            cell for cell in cells if cell.condition.id == NOSLOPES_CONDITION
            and cell.row in rows
        ]
        missing = {(NOSLOPES_CONDITION, r) for r in rows} - {
            (cell.condition.id, cell.row) for cell in selected
        }
        if missing or not selected:
            raise ValueError(
                f"checkpoint {transitions}: suite has no cell for {sorted(missing)}"
            )
        if construct_only:
            return _construct_first(path, selected[0], device), selected
        if not runtime_evidence:
            raise ValueError("scoring requires runtime evidence")
        _score_rescore(
            path, output, selected, transitions, device, runtime_evidence, campaign,
            purpose="ablation-noslopes",
        )
        # Merge each checkpoint as it finishes, so a wall-time kill keeps the done ones.
        entry = {
            "transitions": transitions,
            "checkpoint_sha256": digest(checkpoint),
            "conditions": [NOSLOPES_CONDITION],
            "cells": [cell.id for cell in selected],
        }
        record = _merge_record(
            base, [entry], config, [NOSLOPES_CONDITION], rows,
            kind="noslopes-eval", reason=NOSLOPES_REASON, replaces=None,
        )
        all_selected.extend(selected)
    return record, all_selected


def noslopes_main(argv=None):
    """Cluster entry for the H-R3 no-slopes evaluation; pins come from the deployed tree."""
    parser = argparse.ArgumentParser(description=noslopes_checkpoints.__doc__)
    parser.add_argument("task", help="positional task id from the eval launcher")
    parser.add_argument("--run-dir", type=Path, action="append", required=True)
    parser.add_argument(
        "--checkpoints",
        action="append",
        help="final (default), earlier, all, or comma-separated transitions; once for "
        "every run, or once per --run-dir in the same order",
    )
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--campaign", default=os.environ.get("RUN_CAMPAIGN") or ""
    )
    parser.add_argument(
        "--construct-only",
        action="store_true",
        help="local start: build and reset the first selected cell, score nothing",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()
    receipts = root / ".scaldp-receipts"
    if not (receipts / "runtime-evidence.json").is_file():
        receipts = root / "logs" / "receipts"
    pins = {
        "parent_commit": _pin(root / ".scaldp-commit", "SCALDP_COMMIT"),
        "env_commit": _pin(root / ".scaldp-mjlab-commit", "SCALDP_MJLAB_COMMIT"),
        "image_digest": _pin(receipts / "image-digest", "SCALDP_IMAGE_DIGEST"),
    }
    sets = args.checkpoints or ["final"]
    if len(sets) == 1:
        sets = sets * len(args.run_dir)
    if len(sets) != len(args.run_dir):
        parser.error("give --checkpoints once, or once per --run-dir")
    results = []
    for run_dir, checkpoints in zip(args.run_dir, sets):
        config = yaml.safe_load((run_dir / "resolved_config.yaml").read_text())
        if config["task_id"] != args.task:
            raise ValueError(f"{run_dir}: task {config['task_id']} is not {args.task}")
        record, cells = noslopes_checkpoints(
            run_dir,
            checkpoints=checkpoints,
            root=root,
            pins=pins,
            runtime_evidence=receipts / "runtime-evidence.json",
            device=args.device,
            campaign=args.campaign,
            construct_only=args.construct_only,
        )
        results.append({"run_dir": str(run_dir), "cells": [c.id for c in cells], **record})
        print(json.dumps(results[-1], default=str), flush=True)
    return 0


def _pin(path, variable):
    if path.is_file():
        return path.read_text().strip()
    value = os.environ.get(variable)
    if not value:
        raise ValueError(f"no {path} and no {variable}: cannot pin the re-score")
    return value
