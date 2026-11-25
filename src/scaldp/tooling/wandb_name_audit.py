#!/usr/bin/env python3
"""W&B run-name audit, retag planning, and the guarded retag apply (H-E31, H-E35).

Read-only audit by default. Lists runs in one entity/project since a date with
their name shape, and fails when a run created after the lane's merge date
violates the §4.1 grammar (docs/reference/run-naming-convention.md). Historical
names are immutable (§4.2.1): before the merge date they are counted, never
flagged.

    python scripts/wandb_name_audit.py --since 2026-09-26 \\
        [--entity chrismitschmiss] [--project mjlab] [--all] [--retag-plan CSV]

--retag-plan writes, without applying anything, the tags and group each
existing run WOULD get under the §4.5 rule, rendered by the Python twin
(trudi.runs.naming.wandb_fields) exactly as kit_export_wandb_fields renders
them for a new run of the same family today. The algorithm is derived from
the run's own record -- config keys first (run_algorithm et al., with the
loader token `ctrudi` mapped to its §4.2.1 algorithm label `trudi-base`),
then trainer class, job type, entry point, and the §4.1 name last -- never
from the environment and never defaulted. The profile slot exists only for
trudi-base (the one family whose launcher sets RUN_PROFILE). Runs created at
or after the wandb-authority merge (b17ef4d) already carry launcher-built
identity and are excluded from the plan entirely. A run whose algorithm or
terrain cannot be derived is marked `unresolved` with the reason: it gets no
group change and no planned tags. (H-E35: the first plan version let RUN_ALGO
leak in from the generating environment and planned `-rough-uniformnoise`
groups with a bare `algo:` tag on 93 runs.)

Applying is a separate, deliberate step:

    python scripts/wandb_name_audit.py --apply-retag CSV             # dry run
    python scripts/wandb_name_audit.py --apply-retag CSV --execute   # writes
    python scripts/wandb_name_audit.py --restore BACKUP.json [--execute]

--execute writes group and tags of the planned runs only, after saving every
targeted run's current group and tags to a backup JSON. Tags merge: planned
key:value tags are added, an existing tag is dropped only where the same key
is planned with a different value, and every other existing tag is kept; each
removed tag is printed. --restore puts the backup's group and tags back.
Names are never touched (§4.2.1), and no metric key or summary value is
touched (logging-authority.md).

The wandb API is reached only inside collect_runs() and the WandbApi seam;
everything else is pure and testable offline
(tests/scripts/test_wandb_name_audit.py). Run it where the key lives: inside
the container with kit-env.sh sourced, or with WANDB_API_KEY already in the
environment. The script reads the key from the environment and never prints
it.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]

from scaldp.runs import naming as kit_naming  # noqa: E402

try:  # wandb exists only in the image; the offline tests never touch the API
    import wandb  # noqa: E402
except ImportError:  # pragma: no cover
    wandb = None

MERGE_DATE = "2026-09-26"  # lane merge date; runs after this must conform
DEFAULT_ENTITY = "chrismitschmiss"
DEFAULT_PROJECT = "mjlab"

# The wandb-authority lane's merge commit: identity built by the launchers is
# authoritative from that instant on, so the retag plan excludes every run
# created at or after it (control-plane review, 2026-09-26).
MERGE_COMMIT = "b17ef4d"
MERGE_CUTOFF_UTC = "2026-09-25T23:08:31Z"  # b17ef4d: 2026-09-26T01:08:31+02:00

# train_trudi_four.sh pins the Base TruDi profile: canonical_reverse_base by
# default, forward_trajectory_kl_base when --profile asks for it. No other
# family's launcher sets RUN_PROFILE, so no other family's identity carries a
# profile slot - the action-matching student's config records an
# algorithm_profile, but its live group and tags have none (control-plane
# review, 2026-09-26).
CANONICAL_PROFILE = "canonical_reverse_base"
FORWARD_PROFILE = "forward_trajectory_kl_base"

RESOLVED = "resolved"
UNRESOLVED = "unresolved"


def collect_runs(
    entity: str, project: str, since: str, all_runs: bool = False
) -> list[dict[str, Any]]:
    """Read-only API fetch of every run, windowed client-side.

    No server-side window and no server-side ordering: both proved unreliable
    (the window silently matched nothing, the order flag was ignored). The
    project holds ~100 runs, so fetch everything read-only and window here.
    wandb is imported at module level: the deferred import inside this
    function produced an empty iterator against the same project, the same
    key and the same container, while a module-level import listed every run
    (wandb's Api client is import-order sensitive in ways its own docs do not
    describe -- do not move this import back down).
    """
    if wandb is None:
        raise RuntimeError(
            "wandb is required for the live audit (run inside the image)"
        )
    api = wandb.Api()
    path = f"{entity}/{project}"
    rows: list[dict[str, Any]] = []
    for run in api.runs(path):
        rows.append(
            {
                "id": run.id,
                "name": run.name,
                "created_at": str(run.created_at),
                "group": run.group or "",
                "tags": list(run.tags or []),
                "task_id": (run.config or {}).get("task_id", ""),
                "url": run.url,
                # H-E35: the retag planner derives the algorithm from the
                # run's own record before it may fall back to the name.
                "config": dict(run.config or {}),
                "job_type": run.job_type or "",
                "program": (getattr(run, "metadata", None) or {}).get("program", ""),
            }
        )
    if not all_runs:
        all_rows = list(rows)
        rows = [row for row in all_rows if row["created_at"][: len(since)] >= since]
        print(f"  fetched {len(all_rows)} runs, {len(rows)} in window", file=sys.stderr)
    return rows


def classify(name: str) -> str:
    """The shape of one run name, in the vocabulary of the convention's audit."""
    if kit_naming.parse_name(name) is not None:
        return "conforming"
    if name[:4].isdigit() and name[4:5] == "-":
        return "timestamp-prefix"
    if "-cell" in name and name.startswith(("trudi", "ctrudi", "ppo")):
        return "campaign-dialect"
    return "ad-hoc"


def audit(rows: list[dict[str, Any]], since: str) -> tuple[list[dict[str, Any]], int]:
    """Attach a shape to each row; return rows and the post-since violation count."""
    violations = 0
    for row in rows:
        row["shape"] = classify(row["name"])
        row["conforming"] = row["shape"] == "conforming"
        row["enforced"] = str(row["created_at"])[: len(since)] >= since
        if row["enforced"] and not row["conforming"]:
            violations += 1
    return rows, violations


# --- retag planning (pure; H-E35) ----------------------------------------------
#
# Rule order for the algorithm, per the brief: the run's recorded config
# first, then the other recorded identity fields, and the §4.1 name last.
# Nothing reads the environment: the v1 plan was generated with RUN_ALGO set
# but empty, and the env fallback in trudi.runs.naming.wandb_fields turned that
# into `-rough-uniformnoise` groups on 93 runs.

ALGO_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*\Z")
PROFILE_TOKEN_RE = re.compile(r"[a-z0-9_]+(?:-[a-z0-9_]+)*\Z")

# Recorded config paths, most specific first (2026-09-26 probe of the live
# project: the runs carry the algorithm under `run_algorithm`, the profile
# under `algorithm_profile`; `run_labels.*` appears on the action-matching
# runs).
ALGO_CONFIG_PATHS = (
    "run_algorithm",
    "run_labels.algorithm",
    "algo",
    "run_algo",
    "algorithm",
)
PROFILE_CONFIG_PATHS = (
    "algorithm_profile",
    "profile",
    "run_profile",
    "run_labels.profile",
)

# Recorded config values that are not themselves §4.5 algorithm tokens.
# §4.2.2: `ctrudi` is the loader identity; §4.2.1: the algorithm label for the
# Base TruDi arm is trudi-base and campaign envs set RUN_ALGO=trudi-base,
# never the legacy token. The immutable names keep `ctrudi`; the retagged
# groups and tags take the label, so old runs land in the new runs' groups.
CONFIG_ALGO_VALUE_MAP = {"ctrudi": "trudi-base"}

# Grounding for each entry, for the control plane's review:
# - train.py: mjlab/rsl_rl PPO. The convention's §2 table says this launcher
#   chain produced the T3/T5 baselines whose only defect is the missing
#   algorithm token; the algorithm it trains is ppo.
# - train_trudi_mjlab.py: §4.2.1's additive label for the Base TruDi arm is
#   algorithm trudi-base; `ctrudi` stays the loader/name compatibility token.
# - train_trudi_student.py / train_trudi_action_matching.py: the legend's
#   trudi-student and trudi-action-matching tokens.
# - train_ppo_safe_rl_mjlab.py: unconstrained PPO by construction -- the file
#   hardcodes `class_name: "PPO"` (its own docstring, 2026-09-26).
ENTRY_POINT_ALGO = {
    "train.py": "ppo",
    "train_trudi_mjlab.py": "trudi-base",
    "train_trudi_student.py": "trudi-student",
    "train_trudi_action_matching.py": "trudi-action-matching",
    "train_ppo_safe_rl_mjlab.py": "ppo",
}
# §4.2.1: the retained MultiTeacherStudent candidate is multi-head-kd.
TRAINER_CLASS_ALGO = {
    "MultiTeacherStudent": "multi-head-kd",
}

# Last-resort name fallback for ad-hoc names that fail the §4.1 parse but
# carry an unambiguous algorithm token as a delimiter-bounded segment
# (e.g. `w0d-c1-ppo-slopes-bare-unoise-seed0-iter256`). Short ambiguous
# legend tokens (bc, moe, student, expert) are deliberately absent.
NAME_SEGMENT_ALGOS = ("ppo", "ctrudi", "dppo", "p3o", "reppo", "fastsac", "fasttd3")

KNOWN_ALGO_TOKENS = frozenset(kit_naming.KNOWN_ALGOS)


def _flatten_config(config: Any) -> dict[str, str]:
    """Scalar leaves of a run config as {dotted.path: str}; drops None/bool."""
    flat: dict[str, str] = {}

    def walk(prefix: str, node: dict[str, Any]) -> None:
        for key, value in node.items():
            path = f"{prefix}{key}"
            if isinstance(value, dict):
                walk(f"{path}.", value)
            elif value is None or isinstance(value, bool):
                continue
            elif isinstance(value, (str, int, float)):
                text = str(value).strip()
                if text:
                    flat[path] = text

    if isinstance(config, dict):
        walk("", config)
    return flat


def _config_value(flat: dict[str, str], paths: tuple[str, ...]) -> str:
    """First non-empty value at one of the exact config paths, priority order."""
    for path in paths:
        value = flat.get(path, "")
        if value:
            return value
    return ""


def _config_leaf_value(flat: dict[str, str], leaves: tuple[str, ...]) -> str:
    """First non-empty value whose config leaf key matches, insertion order."""
    for path, value in flat.items():
        if path.rsplit(".", 1)[-1].lower() in leaves:
            return value
    return ""


def derive_algo(row: dict[str, Any], parsed: dict | None) -> tuple[str, str]:
    """The (algorithm token, source), config first and the name last."""
    flat = _flatten_config(row.get("config") or {})
    for path in ALGO_CONFIG_PATHS:
        value = flat.get(path, "")
        if not value:
            continue
        token = value.lower()
        token = CONFIG_ALGO_VALUE_MAP.get(token, token)
        if ALGO_TOKEN_RE.fullmatch(token):
            return token, "config"
    value = _config_leaf_value(
        flat, ("trainer_class", "trainer_cls", "trainer", "agent_class", "runner_class")
    )
    if value in TRAINER_CLASS_ALGO:
        return TRAINER_CLASS_ALGO[value], "trainer-class"
    job_type = (row.get("job_type") or "").strip().lower()
    if job_type in KNOWN_ALGO_TOKENS:
        return job_type, "job-type"
    program = (row.get("program") or "").strip()
    entry = program.rsplit("/", 1)[-1]
    if entry in ENTRY_POINT_ALGO:
        return ENTRY_POINT_ALGO[entry], "entry-point"
    if parsed:
        return parsed["algo"], "name"
    segments = re.split(r"[-._]", (row["name"] or "").lower())
    token = next((t for t in NAME_SEGMENT_ALGOS if t in segments), "")
    if token:
        return CONFIG_ALGO_VALUE_MAP.get(token, token), "name"
    return "", ""


def derive_profile(row: dict[str, Any]) -> str:
    """The recorded config profile value, if any. It only ever decides
    forward vs canonical for a trudi-base run; no other family's launcher
    sets RUN_PROFILE, so no other family's planned identity carries a
    profile slot."""
    flat = _flatten_config(row.get("config") or {})
    value = _config_value(flat, PROFILE_CONFIG_PATHS)
    if value and PROFILE_TOKEN_RE.fullmatch(value.lower()):
        return value.lower()
    return ""


def derive_seed(row: dict[str, Any], parsed: dict | None) -> str:
    flat = _flatten_config(row.get("config") or {})
    value = _config_leaf_value(flat, ("seed",))
    if value.isdigit():
        return value
    if parsed:
        return parsed["seed"]
    return "none"


def parse_name_lenient(name: str) -> dict | None:
    """§4.1 parse, tolerating the mjlab timestamp prefix that the pre-patch
    log-dir basename glued in front of an otherwise conforming name. A bare
    timestamp (nothing after it) still fails: it carries no algorithm."""
    parsed = kit_naming.parse_name(name)
    if parsed:
        return parsed
    match = re.match(r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_(.+)\Z", name)
    if match:
        return kit_naming.parse_name(match.group(1))
    return None


# Stand-in task ids let the twin resolve robot and recipe for runs whose only
# robot evidence is the parsed name. They never reach a tag: the task: tag is
# re-attached from the run's recorded task id, or dropped.
_STANDIN_TASKS = {
    ("", ""): "Unitree-G1-Stairs",
    ("go2", ""): "Unitree-Go2-Stairs",
    ("go2", "g1cmd"): "Unitree-Go2-Stairs-G1Cmd",
    ("ant", ""): "Ant-Flat",
}

_LAUNCHER_ENV_KEYS = (
    "RUN_ALGO",
    "RUN_TERRAIN",
    "RUN_MODE",
    "SEED",
    "RUN_PROFILE",
    "RUN_CAMPAIGN",
    "RUN_SITE",
    "RUN_PURPOSE",
    "RUN_ENV",
    "RUN_KIND",
    "RUN_GROUP",
    "RUN_TAG",
)


@contextmanager
def _launcher_env_scrubbed() -> Any:
    """wandb_fields mirrors the shell by reading RUN_* fallbacks; the v1 plan
    was poisoned exactly that way (RUN_ALGO set but empty). Pin the launcher
    inputs: every field is passed explicitly and these variables are emptied
    around the call."""
    saved = {key: os.environ.pop(key, None) for key in _LAUNCHER_ENV_KEYS}
    try:
        yield
    finally:
        os.environ.update(
            {key: value for key, value in saved.items() if value is not None}
        )


def launcher_fields(task: str, **kwargs: Any) -> dict:
    """The planned identity, rendered by trudi.runs.naming.wandb_fields -- the
    Python twin of kit_export_wandb_fields -- with every launcher input
    explicit. Nothing here is hand-composed; the twin owns the §4.5 rule."""
    with _launcher_env_scrubbed():
        return kit_naming.wandb_fields(task, **kwargs)


def empty_token_errors(group: str, tags: list[str]) -> list[str]:
    """Every planned string must carry a value in each token slot."""
    errors: list[str] = []
    if not group or any(part == "" for part in group.split("-")):
        errors.append(f"planned group {group!r} contains an empty token")
    for tag in tags:
        key, sep, value = tag.partition(":")
        if (
            not key
            or not sep
            or not value
            or key != key.strip()
            or value != value.strip()
        ):
            errors.append(f"planned tag {tag!r} has an empty or malformed token")
    return errors


def planned_identity(row: dict[str, Any]) -> tuple[dict | None, str, str]:
    """The §4.5 group and tags a historical run WOULD get under today's
    launcher: trudi.runs.naming.wandb_fields renders them, with the algorithm
    derived from the run's own record.

    Returns (identity, algo_source, reason). identity is None for an
    unresolved run: no derivable algorithm or terrain, so it gets no group
    change and no planned tags, and reason says why."""
    parsed = parse_name_lenient(row["name"])
    task_id = (row.get("task_id") or "").strip()
    algo, source = derive_algo(row, parsed)
    if not algo:
        job_type = (row.get("job_type") or "").strip()
        program = (row.get("program") or "").strip()
        return (
            None,
            "",
            f"no algorithm derivable: config carries none of {ALGO_CONFIG_PATHS}, "
            f"trainer class unmapped, job_type {job_type!r} is not an algo token, "
            f"entry point {program!r} unmapped, name carries no known algorithm token",
        )
    # The profile slot exists only where the live launcher sets RUN_PROFILE:
    # the Base TruDi campaign passes --profile (train_trudi_four.sh, canonical
    # by default, forward on request); every other family launches without
    # one, so their config's algorithm_profile must not leak into the plan.
    profile = ""
    if algo == "trudi-base":
        profile = (
            FORWARD_PROFILE if "forward" in derive_profile(row) else CANONICAL_PROFILE
        )
    if parsed:
        terrain, mode = parsed["terrain"], parsed["noise"]
    elif task_id:
        terrain, mode = kit_naming.terrain_slug(task_id), kit_naming.mode_slug(task_id)
    else:
        terrain, mode = "", ""
    if not terrain or not mode:
        return (
            None,
            source,
            f"terrain/noise not derivable (task_id {task_id!r}, name carries none); "
            "no planned change rather than a guessed terrain",
        )
    seed = derive_seed(row, parsed)

    # The twin needs a task id for the robot and recipe tags. The recorded
    # task id wins; the stand-in below only feeds the twin and never reaches
    # a tag.
    candidates: list[str] = [task_id] if task_id else []
    if parsed:
        standin = _STANDIN_TASKS.get((parsed["robot"] or "", parsed["recipe"] or ""))
        if standin and standin not in candidates:
            candidates.append(standin)
    if not candidates:
        return (
            None,
            source,
            f"no task id recorded and no known robot prefix in the name",
        )
    fields = None
    for candidate in candidates:
        try:
            fields = launcher_fields(
                candidate,
                algo=algo,
                terrain=terrain,
                mode=mode,
                seed=seed,
                profile=profile or None,
                campaign="",
                site="",
                purpose="",
                env="",
                kind="",
            )
            break
        except kit_naming.UnknownRobotError:
            continue
    if fields is None:
        return None, source, f"no robot rule for task {task_id!r}"

    # The twin emits the task tag from the task id it was given. Keep its
    # slot order, but only ever record the run's own task id: a stand-in must
    # not turn into a task: tag.
    tags = []
    for tag in fields["tags"]:
        if not tag.startswith("task:"):
            tags.append(tag)
        elif task_id:
            tags.append(f"task:{task_id}")
    if task_id and f"task:{task_id}" not in tags:
        tags.append(f"task:{task_id}")
    identity = {"group": fields["group"], "tags": tags}
    errors = empty_token_errors(identity["group"], tags)
    if errors:
        return None, source, "; ".join(errors)
    return identity, source, ""


PLAN_COLUMNS = (
    "run_id",
    "name",
    "created_at",
    "shape",
    "status",
    "algo_source",
    "unresolved_reason",
    "group_now",
    "group_planned",
    "tags_now",
    "tags_planned",
    "url",
)


def retag_plan(rows: list[dict[str, Any]], out_path: Path) -> int:
    """Write the plan; return how many runs it covers. Runs created at or
    after MERGE_CUTOFF_UTC (the wandb-authority merge, scaldp b17ef4d)
    already carry launcher-built identity and are excluded entirely
    (control-plane review, 2026-09-26)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    planned = 0
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(PLAN_COLUMNS)
        for row in sorted(rows, key=lambda r: str(r["created_at"])):
            if str(row["created_at"]) >= MERGE_CUTOFF_UTC:
                continue
            planned += 1
            identity, source, reason = planned_identity(row)
            resolved = identity is not None
            writer.writerow(
                [
                    row["id"],
                    row["name"],
                    row["created_at"],
                    row.get("shape", classify(row["name"])),
                    RESOLVED if resolved else UNRESOLVED,
                    source,
                    reason,
                    row.get("group", ""),
                    identity["group"] if resolved else row.get("group", ""),
                    ",".join(row.get("tags", [])),
                    ",".join(identity["tags"]) if resolved else "",
                    row.get("url", ""),
                ]
            )
    return planned


# --- the apply path (H-E35) ------------------------------------------------------

PLAN_REQUIRED_COLUMNS = ("run_id", "name", "shape", "status", "group_now", "tags_now")


def load_plan(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = [
            column
            for column in PLAN_REQUIRED_COLUMNS
            if column not in (reader.fieldnames or [])
        ]
        if missing:
            raise ValueError(
                f"{path}: plan is missing columns {missing}; regenerate it with --retag-plan"
            )
        rows = [dict(row) for row in reader]
    ids = [row["run_id"] for row in rows]
    duplicates = sorted({run_id for run_id in ids if ids.count(run_id) > 1})
    if duplicates:
        raise ValueError(f"{path}: duplicate run_ids {duplicates}")
    for row in rows:
        if row["status"] not in (RESOLVED, UNRESOLVED):
            raise ValueError(
                f"{path}: {row['run_id']}: unknown status {row['status']!r}"
            )
        row["tags_now_list"] = [tag for tag in row["tags_now"].split(",") if tag]
        planned = [tag for tag in row["tags_planned"].split(",") if tag]
        if row["status"] == RESOLVED:
            keys = [tag_key(tag) for tag in planned]
            duplicated = sorted({key for key in keys if keys.count(key) > 1})
            if duplicated:
                raise ValueError(
                    f"{path}: {row['run_id']}: planned tags repeat keys {duplicated}"
                )
            row["tags_planned_list"] = planned
        else:
            row["tags_planned_list"] = []
    return rows


def tag_key(tag: str) -> str:
    return tag.split(":", 1)[0]


def merge_tags(
    current: list[str], planned: list[str]
) -> tuple[list[str], list[str], list[str]]:
    """Add the planned tags; drop an existing tag only where its key is
    planned with a different value; keep every other existing tag. Returns
    (merged, added, removed) with each removed tag recorded."""
    planned_by_key = {tag_key(tag): tag for tag in planned}
    merged: list[str] = []
    removed: list[str] = []
    for tag in current:
        key = tag_key(tag)
        if key in planned_by_key and planned_by_key[key] != tag:
            removed.append(tag)
            continue
        if tag not in merged:
            merged.append(tag)
    added: list[str] = []
    for tag in planned:
        if tag not in merged:
            added.append(tag)
            merged.append(tag)
    return merged, added, removed


def row_change(
    row: dict[str, Any], current_group: str, current_tags: list[str]
) -> dict[str, Any]:
    """What one plan row means against the run's current server state."""
    if row["status"] == UNRESOLVED:
        return {
            "status": "unresolved",
            "group": current_group,
            "tags": list(current_tags),
            "added": [],
            "removed": [],
        }
    new_group = row["group_planned"] or current_group
    new_tags, added, removed = merge_tags(current_tags, row["tags_planned_list"])
    changed = new_group != current_group or bool(added) or bool(removed)
    return {
        "status": "changed" if changed else "already-conforming",
        "group": new_group,
        "tags": new_tags,
        "added": added,
        "removed": removed,
    }


class WandbApi:
    """The one seam over the wandb public API, so apply and restore can run
    against a fake in the offline tests."""

    def __init__(self) -> None:
        if wandb is None:
            raise RuntimeError(
                "wandb is required to apply a retag (run inside the image)"
            )
        self._api = wandb.Api()

    def run(self, entity: str, project: str, run_id: str) -> Any:
        return self._api.run(f"{entity}/{project}/runs/{run_id}")


def _fetch_all(
    api: Any, entity: str, project: str, run_ids: list[str]
) -> dict[str, Any]:
    """Fetch every run before anything else happens: a bad id aborts the
    whole command before a single write."""
    runs: dict[str, Any] = {}
    for run_id in run_ids:
        try:
            runs[run_id] = api.run(entity, project, run_id)
        except Exception as exc:  # noqa: BLE001 - abort message must carry the id
            raise RuntimeError(
                f"aborting before any write: cannot fetch run {run_id}: {exc}"
            ) from exc
    return runs


def _current_state(run: Any) -> tuple[str, list[str]]:
    return run.group or "", [str(tag) for tag in (run.tags or [])]


def apply_retag(
    rows: list[dict[str, Any]],
    api: Any,
    entity: str,
    project: str,
    backup_path: Path | None = None,
    execute: bool = False,
    out: Any = sys.stdout,
) -> dict[str, Any]:
    """Dry-run or apply the plan. Every targeted run's current group and tags
    land in the backup JSON before the first write.

    With --execute, a run whose live group or tags no longer match the plan's
    before-columns is skipped and listed: the plan was approved against the
    state it recorded, and a drifted run must not be written blind
    (control-plane go, 2026-09-26)."""
    runs = _fetch_all(api, entity, project, [row["run_id"] for row in rows])

    changes = []
    for row in rows:
        group_now, tags_now = _current_state(runs[row["run_id"]])
        change = row_change(row, group_now, tags_now)
        change["group_now"], change["tags_now"] = group_now, tags_now
        if execute:
            csv_group = row.get("group_now") or ""
            csv_tags = [tag for tag in (row.get("tags_now") or "").split(",") if tag]
            if group_now != csv_group or sorted(tags_now) != sorted(csv_tags):
                change = {
                    "status": "skipped-drift",
                    "group_now": group_now,
                    "tags_now": tags_now,
                    "group": group_now,
                    "tags": list(tags_now),
                    "added": [],
                    "removed": [],
                }
                print(
                    f"{row['run_id']}  SKIPPED (live state drifted from the plan's before-columns: "
                    f"group {group_now!r}, tags {tags_now})",
                    file=out,
                )
        changes.append(change)

    backup_file: Path | None = None
    if execute:
        if backup_path is None:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            backup_path = Path(f"backup-{stamp}.json")
        backup_file = backup_path
        backup = {
            "entity": entity,
            "project": project,
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "runs": [
                {
                    "run_id": row["run_id"],
                    "name": runs[row["run_id"]].name,
                    "group": change["group_now"],
                    "tags": list(change["tags_now"]),
                }
                for row, change in zip(rows, changes)
                if change["status"] != "skipped-drift"
            ],
        }
        backup_file.parent.mkdir(parents=True, exist_ok=True)
        backup_file.write_text(json.dumps(backup, indent=2) + "\n", encoding="utf-8")
        print(f"backup written before any write: {backup_file}", file=out)

    for row, change in zip(rows, changes):
        run = runs[row["run_id"]]
        if execute and change["status"] == "changed":
            # wandb 0.30.0: Run.group / Run.tags have no persisting setters;
            # Run.update() is the documented write path. It round-trips the
            # fetched config, summary and display name unchanged and sends
            # only the altered groupName and tags.
            if change["group"] != change["group_now"]:
                run.group = change["group"]
            if change["tags"] != change["tags_now"]:
                run.tags = list(change["tags"])
            run.update()

        if change["status"] == "unresolved":
            print(
                f"{row['run_id']}  {row['shape']}  UNRESOLVED: {row['unresolved_reason']}",
                file=out,
            )
            continue
        print(
            f"{row['run_id']}  {row['shape']}  group {change['group_now']} -> {change['group']}"
            f"  + [{', '.join(change['added']) or 'none'}]"
            f"  - [{', '.join(change['removed']) or 'none'}]",
            file=out,
        )

    shapes = Counter(row["shape"] for row in rows)
    counts = Counter(change["status"] for change in changes)
    skipped_ids = [
        row["run_id"]
        for row, change in zip(rows, changes)
        if change["status"] == "skipped-drift"
    ]
    print(
        "totals per shape: "
        + ", ".join(f"{shape} {count}" for shape, count in sorted(shapes.items())),
        file=out,
    )
    print(
        f"runs {len(rows)}: {counts.get('changed', 0)} changed, "
        f"{counts.get('already-conforming', 0)} already conforming, "
        f"{counts.get('unresolved', 0)} unresolved, "
        f"{counts.get('skipped-drift', 0)} skipped (drifted); "
        f"tags added {sum(len(change['added']) for change in changes)}, "
        f"tags removed {sum(len(change['removed']) for change in changes)}",
        file=out,
    )
    if skipped_ids:
        print("skipped, drifted from the plan: " + ", ".join(skipped_ids), file=out)
    if not execute:
        print("dry run: nothing was written", file=out)
    return {
        "changed": counts.get("changed", 0),
        "unchanged": counts.get("already-conforming", 0),
        "unresolved": counts.get("unresolved", 0),
        "skipped": skipped_ids,
        "tags_added": sum(len(change["added"]) for change in changes),
        "tags_removed": sum(len(change["removed"]) for change in changes),
        "backup": str(backup_file) if backup_file else None,
    }


def restore_backup(
    backup_path: Path,
    api: Any,
    execute: bool = False,
    out: Any = sys.stdout,
) -> int:
    """Put every backed-up run's group and tags back, exactly as recorded."""
    data = json.loads(backup_path.read_text(encoding="utf-8"))
    entity, project = data["entity"], data["project"]
    entries = data["runs"]
    runs = _fetch_all(api, entity, project, [entry["run_id"] for entry in entries])
    print(
        f"restore of {backup_path}: {len(entries)} runs in {entity}/{project}", file=out
    )
    for entry in entries:
        run = runs[entry["run_id"]]
        print(
            f"{entry['run_id']}  group {(run.group or '')!r} -> {entry['group']!r}"
            f"  tags {len(run.tags or [])} -> {len(entry['tags'])}",
            file=out,
        )
        if execute:
            run.group = entry["group"]
            run.tags = list(entry["tags"])
            run.update()
    print("restore executed" if execute else "dry run: nothing was written", file=out)
    return 0


# --- the command line ------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--since",
        default=MERGE_DATE,
        help="YYYY-MM-DD; runs from this day on must conform",
    )
    parser.add_argument(
        "--entity", default=os.environ.get("WANDB_ENTITY", DEFAULT_ENTITY)
    )
    parser.add_argument(
        "--project", default=os.environ.get("WANDB_PROJECT", DEFAULT_PROJECT)
    )
    parser.add_argument(
        "--all", action="store_true", help="audit every run, not only --since"
    )
    parser.add_argument(
        "--retag-plan",
        metavar="CSV",
        help="write the planned tags/group per run; applies nothing",
    )
    parser.add_argument(
        "--apply-retag",
        metavar="CSV",
        help="apply a retag plan (dry run unless --execute)",
    )
    parser.add_argument(
        "--restore",
        metavar="BACKUP_JSON",
        help="restore group and tags from a backup (dry run unless --execute)",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="write to W&B; without it apply/restore only print",
    )
    parser.add_argument(
        "--backup",
        metavar="JSON",
        help="backup path for --apply-retag --execute (default backup-<UTC>.json)",
    )
    return parser


def cmd_audit(args: argparse.Namespace) -> int:
    rows = collect_runs(args.entity, args.project, args.since, all_runs=args.all)
    rows, violations = audit(rows, args.since)

    shapes: dict[str, int] = {}
    for row in rows:
        shapes[row["shape"]] = shapes.get(row["shape"], 0) + 1
    print(
        f"{args.entity}/{args.project}: {len(rows)} runs since {args.since if not args.all else 'beginning'}"
    )
    for shape, count in sorted(shapes.items()):
        print(f"  {shape}: {count}")

    if args.retag_plan:
        planned = retag_plan(rows, Path(args.retag_plan))
        print(
            f"retag plan (not applied): {args.retag_plan} "
            f"({planned} runs planned, {len(rows) - planned} post-merge excluded)"
        )

    if violations:
        print(
            f"NON-CONFORMING runs created on or after {args.since}: {violations}",
            file=sys.stderr,
        )
        for row in rows:
            if row["enforced"] and not row["conforming"]:
                print(
                    f"  {row['created_at'][:10]} {row['id']} {row['name']}  {row['url']}",
                    file=sys.stderr,
                )
        return 1
    print(f"every run created on or after {args.since} conforms", file=sys.stderr)
    return 0


def cmd_apply(args: argparse.Namespace) -> int:
    rows = load_plan(Path(args.apply_retag))
    backup_path = Path(args.backup) if args.backup else None
    try:
        api = WandbApi()
        apply_retag(
            rows,
            api,
            args.entity,
            args.project,
            backup_path=backup_path,
            execute=args.execute,
        )
    except RuntimeError as exc:
        print(f"retag aborted: {exc}", file=sys.stderr)
        return 1
    return 0


def cmd_restore(args: argparse.Namespace) -> int:
    try:
        api = WandbApi()
        restore_backup(Path(args.restore), api, execute=args.execute)
    except RuntimeError as exc:
        print(f"restore aborted: {exc}", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.execute and not (args.apply_retag or args.restore):
        parser.error("--execute writes only with --apply-retag or --restore")
    if args.restore and args.apply_retag:
        parser.error("--restore and --apply-retag are separate steps")
    if (args.apply_retag or args.restore) and args.retag_plan:
        parser.error(
            "--retag-plan belongs to the read-only audit, not to apply/restore"
        )

    if args.restore:
        return cmd_restore(args)
    if args.apply_retag:
        return cmd_apply(args)
    return cmd_audit(args)


if __name__ == "__main__":
    raise SystemExit(main())
