"""Guarded prune path. NOT to be run without Chris's explicit sign-off.

Three safety properties are structural, not advisory:

1. There is no "prune everything over N bytes" mode. Runs come either from an
   explicit --run-id list or from a --plan file that names every run by id.
2. Without --confirm the tool resolves the full selection against the live
   account, prints exactly what it would do, and exits having issued no mutating
   call.
3. `--mode files` deletes only files matching --glob and leaves metrics, config
   and summary intact. `--mode run` deletes the run itself.

Clip retention
--------------
Which clips survive is not an afterthought — a run that keeps only early clips
still satisfies "metrics and video" on paper while being useless as evidence.
Files are ordered by the training step parsed out of the filename
(`video_<step>_<hash>.mp4`), not lexically, and the strategies are:

- ``evenly-spaced``   k clips spread across training, endpoints included, so the
                      newest kept clip is the last one the run recorded.
- ``first-mid-last``  evenly-spaced with k=3.
- ``newest``          the k highest-step clips.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import re
import sys
from typing import Any

from .wbapi import get_api

STEP_RE = re.compile(r"_(\d+)_")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Guarded wandb prune (requires --confirm).")
    ap.add_argument("--entity", default="christopher-gabrian")
    ap.add_argument("--project", help="project for --run-id selections")
    ap.add_argument("--run-id", action="append", default=[],
                    help="explicit wandb run id (repeatable)")
    ap.add_argument("--run-id-file",
                    help="file with one wandb run id per line; blank lines and # ignored")
    ap.add_argument("--plan",
                    help="tiers.json — expands to every run named in its tier blocks")
    ap.add_argument("--mode", choices=("files", "run"),
                    help="files: delete matching files only. run: delete the whole run.")
    ap.add_argument("--glob", default="media/videos/*", help="file glob for --mode files")
    ap.add_argument("--keep", type=int, default=0,
                    help="for --mode files: how many matched files to retain per run")
    ap.add_argument("--keep-strategy", default="evenly-spaced",
                    choices=("evenly-spaced", "first-mid-last", "newest"))
    ap.add_argument("--manifest-json", help="write the resolved dry-run manifest here")
    ap.add_argument("--confirm", action="store_true",
                    help="actually perform the deletion. Without it, dry run.")
    return ap.parse_args()


def step_of(name: str) -> int:
    m = STEP_RE.search(name.rsplit("/", 1)[-1])
    return int(m.group(1)) if m else -1


def choose_kept(files: list, keep: int, strategy: str) -> set[str]:
    """Return the names of the files to RETAIN."""
    if keep <= 0 or not files:
        return set()
    ordered = sorted(files, key=lambda f: (step_of(f.name), f.name))
    if keep >= len(ordered):
        return {f.name for f in ordered}
    if strategy == "newest":
        return {f.name for f in ordered[-keep:]}
    k = 3 if strategy == "first-mid-last" else keep
    k = min(k, len(ordered))
    if k == 1:
        return {ordered[-1].name}
    last = len(ordered) - 1
    # Endpoints included, so the newest retained clip is the run's final clip.
    idx = sorted({round(i * last / (k - 1)) for i in range(k)})
    return {ordered[i].name for i in idx}


def load_selection(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Expand the CLI into a list of {project, run_id, mode, glob, keep, strategy, tier}."""
    jobs: list[dict[str, Any]] = []

    if args.plan:
        plan = json.load(open(args.plan))
        entity = plan.get("entity", args.entity)
        if entity != args.entity:
            raise SystemExit(f"plan entity {entity!r} != --entity {args.entity!r}")
        for tier, block in plan["tiers"].items():
            spec = block.get("prune") or {}
            mode = spec.get("mode", "none")
            if mode == "none":
                continue
            for key in (block.get("runs") or {}):
                project, _, run_id = key.partition("/")
                jobs.append({
                    "tier": tier, "project": project, "run_id": run_id, "mode": mode,
                    "glob": spec.get("glob", "media/videos/*"),
                    "keep": int(spec.get("keep", 0)),
                    "strategy": spec.get("strategy", "evenly-spaced"),
                })

    ids = list(args.run_id)
    if args.run_id_file:
        with open(args.run_id_file) as fh:
            for line in fh:
                line = line.split("#", 1)[0].strip()
                if line:
                    ids.append(line)
    if ids:
        if not args.project or not args.mode:
            raise SystemExit("--run-id selections need --project and --mode.")
        for run_id in ids:
            jobs.append({
                "tier": "cli", "project": args.project, "run_id": run_id,
                "mode": args.mode, "glob": args.glob, "keep": args.keep,
                "strategy": args.keep_strategy,
            })

    if not jobs:
        raise SystemExit("Refusing to run: no runs selected. This tool never selects "
                         "runs on its own — pass --run-id or --plan.")
    return jobs


def main() -> None:
    args = parse_args()
    jobs = load_selection(args)
    api = get_api()

    if not args.confirm:
        print("DRY RUN — no mutating call will be issued. Add --confirm to act.\n")

    manifest: list[dict[str, Any]] = []
    unresolved: list[dict[str, str]] = []

    for job in jobs:
        path = f"{args.entity}/{job['project']}/{job['run_id']}"
        try:
            run = api.run(path)
        except Exception as exc:
            unresolved.append({"run": path, "error": f"{type(exc).__name__}: {exc}"})
            print(f"  ! {path}: could not resolve ({type(exc).__name__})", file=sys.stderr)
            continue

        record: dict[str, Any] = {
            "tier": job["tier"], "project": job["project"], "run_id": job["run_id"],
            "display_name": run.display_name, "state": run.state, "mode": job["mode"],
        }

        if job["mode"] == "run":
            files = list(run.files(per_page=200))
            record.update(
                delete_run=True,
                file_count=len(files),
                bytes=sum(int(getattr(f, "size", 0) or 0) for f in files),
            )
            print(f"[{job['tier']}] {job['run_id']} {run.display_name!r}: DELETE RUN "
                  f"({record['file_count']} files, {record['bytes'] / 2**20:.1f} MiB)")
            if args.confirm:
                run.delete(delete_artifacts=True)
        else:
            matched = [f for f in run.files(per_page=200)
                       if fnmatch.fnmatch(f.name, job["glob"])]
            kept = choose_kept(matched, job["keep"], job["strategy"])
            doomed = [f for f in matched if f.name not in kept]
            freed = sum(int(getattr(f, "size", 0) or 0) for f in doomed)
            kept_files = sorted((f for f in matched if f.name in kept),
                                key=lambda f: step_of(f.name))
            record.update(
                delete_run=False,
                matched=len(matched),
                deleting=len(doomed),
                keeping=len(kept),
                bytes=freed,
                bytes_kept=sum(int(getattr(f, "size", 0) or 0) for f in kept_files),
                kept_steps=[step_of(f.name) for f in kept_files],
                last_matched_step=max((step_of(f.name) for f in matched), default=None),
                strategy=job["strategy"],
            )
            steps = record["kept_steps"]
            shown = steps if len(steps) <= 6 else steps[:3] + ["…"] + steps[-2:]
            print(f"[{job['tier']}] {job['run_id']} {run.display_name!r}: "
                  f"delete {len(doomed)} of {len(matched)} clips "
                  f"({freed / 2**20:.1f} MiB), keep {len(kept)} at steps {shown}")
            if args.confirm:
                for f in doomed:
                    f.delete()

        manifest.append(record)

    if args.manifest_json:
        with open(args.manifest_json, "w") as fh:
            json.dump({
                "entity": args.entity, "confirmed": bool(args.confirm),
                "runs": manifest, "unresolved": unresolved,
            }, fh, indent=2)
        print(f"\nmanifest -> {args.manifest_json}")

    if not args.confirm:
        print("\nNothing was deleted.", file=sys.stderr)


if __name__ == "__main__":
    main()
