"""Scope: kit_naming records and operations; composes the declared run owners.
Non-goals: No identity, clock, payload, algorithm or validation changes.
Shapes: Preserve existing record and tensor shapes.
Dtype/device: Preserve caller tensor dtype and device.
RNG: No new draws; preserve learner construction and restore order.
Gradients: Reporting adds no graph.
State identity: Existing checkpoint fields and names stay unchanged.
Configuration: Existing settings and validation contracts.

Python twin of containers/kit-naming.sh.

The shell file is the owner of the run-name grammar
(docs/reference/run-naming-convention.md §4.1); this module renders the same
strings for callers that live in Python: the trainer default names, the eval
scripts, the benchmark contracts, the tests and the W&B audit. A parity test
(tests/scripts/test_kit_naming_twin.py) fails the pair when they drift, so
change BOTH files together or not at all.

Nothing here touches the network or the filesystem. Every field is an explicit
argument with the same environment fallback the shell reads.
"""

from __future__ import annotations

import os
import re
import sys

# --- vocabularies (§4.1 table; keep in step with kit-naming.sh) ----------------

NOISE_TOKENS = ("nonoise", "uniformnoise", "reconnoise", "stickynoise")
PURPOSE_TOKENS = (
    "smoke",
    "probe",
    "capacity",
    "repair",
    "resume",
    "warmstart",
    "final",
)
# Robots with a name prefix. Absence of a prefix means G1 (mark-only-the-
# exception, §4.1); the tags spell `g1` out because an absent filter value
# cannot be filtered on.
ROBOT_PREFIXES = {
    "Unitree-G1": "",
    "Unitree-Go2-Rough-G1Cmd-Depth": "go2-depth",
    "Unitree-Go2-Stairs-G1Cmd-Depth": "go2-depth",
    "Unitree-Go2": "go2",
    "Ant-Flat": "ant",
}
# Tags spell the robot even when the name does not.
TAG_ROBOT = {"": "g1", "go2": "go2", "go2-depth": "go2-depth", "ant": "ant"}

_ALGO_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_SEED_RE = re.compile(r"s(?:\d+|none)\Z")
# The scheduler core (job<id>, job<id>-<arraytask>, pid<n>) may carry the
# checkpoint-grid extensions (§4.1 uid row): the scored checkpoint point
# (-t150M) and the stratified row (-r3). Only the managed evaluator renders
# them; every other producer stops at the core.
_UID_RE = re.compile(
    r"(?:job\d+(?:-\d+)?|pid\d+)(?:-t\d+M?)?(?:-r\d+)?\Z"
)
_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9-]*\Z")


def transitions_token(transitions: int) -> str:
    """Checkpoint point for the eval-grid uid suffix: exact millions as `150M`.

    `128` stays `128`; `150_000_000` becomes `150M`. Whole millions are the
    only abbreviated form, so a token reads back to exactly one transition
    count.
    """
    if type(transitions) is not int or transitions <= 0:
        raise ValueError("checkpoint point must be a positive transition count")
    if transitions >= 1_000_000 and transitions % 1_000_000 == 0:
        return f"{transitions // 1_000_000}M"
    return str(transitions)


class UnknownRobotError(ValueError):
    """Raised for a task id with no robot rule, mirroring the shell's loud fail."""


# --- field renderers -----------------------------------------------------------


def robot_prefix(task: str) -> str:
    for prefix, token in ROBOT_PREFIXES.items():
        if task == prefix or task.startswith(prefix + "-"):
            return token
    raise UnknownRobotError(
        f"no robot prefix rule for task {task!r}; add one to kit_robot_prefix "
        "(containers/kit-naming.sh) and trudi.kit_naming.ROBOT_PREFIXES "
        "(docs/reference/run-naming-convention.md §4.1)"
    )


def recipe_prefix(task: str) -> str:
    # -G1Cmd anywhere in the id marks recipe A: as a suffix (plain and -Clean
    # ids) or as an infix when an action-variant follows (…-G1Cmd-TeacherBox).
    # The recipe prefix must come out the same way for every variant of one
    # recipe, or the token jumps between the prefix and the terrain slug.
    return "g1cmd" if "-G1Cmd" in task else ""


def run_uid() -> str:
    array_job = os.environ.get("SLURM_ARRAY_JOB_ID")
    array_task = os.environ.get("SLURM_ARRAY_TASK_ID")
    if array_job and array_task:
        return f"job{array_job}-{array_task}"
    job = os.environ.get("SLURM_JOB_ID")
    return f"job{job}" if job else f"pid{os.getpid()}"


def terrain_slug(task: str) -> str:
    bare = re.sub(r"^Unitree-[^-]+-", "", task)
    for suffix in ("-Clean", "-Noisy2", "-Noisy"):
        if bare.endswith(suffix):
            bare = bare[: -len(suffix)]
            break
    # The recipe infix is prefix material, not terrain (mirror of the shell).
    bare = bare.replace("-G1Cmd", "")
    families = {
        "Stairs": "stairs",
        "Stairs-G1Cmd": "stairs",
        "Stairs-Depth": "stairs",
        "Slopes": "slopes",
        "RandomRough": "rough",
        "RoughOnly": "rough",
        "Waves": "waves",
        "Rough": "mixed",
        "Rough-Depth": "mixed",
        "Flat": "flat",
        "Pyramid": "pyramid",
        "Inverted-Pyramid": "invpyr",
        # The privileged-teacher route variants (docs/reference/
        # run-naming-convention.md §4.1/§4.2, twin of kit-naming.sh): the
        # terrain slug carries the family word and the variant, the
        # Stairs-TeacherBox treatment, pinned so the 500M teacher run's terrain
        # token cannot drift with a future map edit.
        "Stairs-Depth-Privileged": "stairs-depth-privileged",
        "Rough-Depth-Privileged": "rough-depth-privileged",
    }
    if bare in families:
        return families[bare]
    return re.sub(r"[^a-z0-9-]", "-", bare.lower())


def mode_slug(task: str) -> str:
    if task.endswith("-Clean"):
        return "nonoise"
    if task.endswith("-Noisy2"):
        return "stickynoise"
    if task.endswith("-Noisy"):
        return "reconnoise"
    return "uniformnoise"


def recipe_terrain(config: dict) -> str | None:
    """Name an H1a world by its explicit family, including filtered task reuse.

    A run trained with the waves spawn lift appends the ``-spawnlift`` variant
    to its terrain token (the Stairs-TeacherBox treatment, run-naming-convention
    §4.1): a lifted run shares neither name nor directory with an unlifted one.
    """
    from scaldp.envs.spawn_lift import spawn_lift_requested

    parameters = config.get("recipe_parameters") or {}
    if parameters.get("scope") == "h1a":
        family = parameters.get("family")
        return f"{family}-spawnlift" if spawn_lift_requested(config) else family
    if spawn_lift_requested(config):
        # A flat waves task keeps its registry terrain slug and takes the variant.
        return f"{terrain_slug(config.get('task_id', ''))}-spawnlift"
    return None


def run_name(
    task: str,
    *,
    algo: str | None = None,
    mode: str | None = None,
    terrain: str | None = None,
    env: str | None = None,
    seed: str | int | None = None,
    purpose: str | None = None,
    kind: str | None = None,
    uid: str | None = None,
    tag: str | None = None,
    actor_reads_camera: bool | None = None,
) -> str:
    """Render `[<robot>.][<recipe>.][<env>.][<kind>.][<purpose>.]<body>`.

    `None` falls back to the environment variable the shell reads, then to the
    shell default. `tag` is the legacy RUN_TAG free text and lands in the
    purpose slot when no explicit purpose is set.
    """
    algo = algo if algo is not None else os.environ.get("RUN_ALGO", "ppo")
    env = env if env is not None else os.environ.get("RUN_ENV", "")
    terrain = (
        terrain
        if terrain is not None
        else os.environ.get("RUN_TERRAIN") or terrain_slug(task)
    )
    mode = mode if mode is not None else os.environ.get("RUN_MODE") or mode_slug(task)
    seed = seed if seed is not None else os.environ.get("SEED", "none")
    purpose = (
        purpose
        if purpose is not None
        else (
            os.environ.get("RUN_PURPOSE")
            or (tag if tag is not None else os.environ.get("RUN_TAG", ""))
        )
    )
    if actor_reads_camera is False or (actor_reads_camera is None and os.environ.get("RUN_ACTOR_READS_CAMERA") == "0"):
        purpose = "ablation-blind"
    kind = kind if kind is not None else os.environ.get("RUN_KIND", "")
    uid = uid if uid is not None else os.environ.get("RUN_UID") or run_uid()
    robot = robot_prefix(task)
    recipe = recipe_prefix(task)

    body = f"{algo}-{terrain}-{mode}-s{seed}-{uid}"
    out = body
    for prefix in (purpose, kind, env, recipe, robot):
        if prefix:
            out = f"{prefix}.{out}"
    return out


def wandb_fields(
    task: str,
    *,
    algo: str | None = None,
    mode: str | None = None,
    terrain: str | None = None,
    seed: str | int | None = None,
    profile: str | None = None,
    campaign: str | None = None,
    site: str | None = None,
    purpose: str | None = None,
    env: str | None = None,
    kind: str | None = None,
    group: str | None = None,
    extra_tags: list[str] | None = None,
) -> dict:
    """The structured fields: group, job_type, tags. Mirror of
    kit_export_wandb_fields; the shell file owns the rule."""
    algo = algo if algo is not None else os.environ.get("RUN_ALGO", "ppo")
    terrain = (
        terrain
        if terrain is not None
        else os.environ.get("RUN_TERRAIN") or terrain_slug(task)
    )
    mode = mode if mode is not None else os.environ.get("RUN_MODE") or mode_slug(task)
    seed = seed if seed is not None else os.environ.get("SEED", "none")
    profile = profile if profile is not None else os.environ.get("RUN_PROFILE", "")
    campaign = campaign if campaign is not None else os.environ.get("RUN_CAMPAIGN", "")
    site = site if site is not None else os.environ.get("RUN_SITE", "")
    purpose = (
        purpose
        if purpose is not None
        else (os.environ.get("RUN_PURPOSE") or os.environ.get("RUN_TAG", ""))
    )
    env = env if env is not None else os.environ.get("RUN_ENV", "")
    kind = kind if kind is not None else os.environ.get("RUN_KIND", "")
    robot = TAG_ROBOT[robot_prefix(task)]
    recipe = recipe_prefix(task)

    if group is None:
        group = os.environ.get("RUN_GROUP") or (
            f"{profile}-{algo}-{terrain}-{mode}"
            if profile
            else f"{algo}-{terrain}-{mode}"
        )
    tags = [
        f"algo:{algo}",
        f"terrain:{terrain}",
        f"noise:{mode}",
        f"seed:{seed}",
        f"task:{task}",
        f"robot:{robot}",
    ]
    if recipe:
        tags.append(f"recipe:{recipe}")
    if campaign:
        tags.append(f"campaign:{campaign}")
    if site:
        tags.append(f"site:{site}")
    if profile:
        tags.append(f"profile:{profile}")
    if purpose:
        tags.append(f"purpose:{purpose}")
    if env:
        tags.append(f"env:{env}")
    if extra_tags:
        tags.extend(extra_tags)
    return {
        "group": group,
        "job_type": kind or algo,
        "tags": tags,
    }


# --- the parser ----------------------------------------------------------------
# One implementation of the §4.1 grammar, shared by the grammar test and
# scripts/wandb_name_audit.py. Returns a dict of fields, or None when the
# string does not conform.
#
# The tail of the body is parsed with anchored regexes, not with split("-"):
# the uid itself contains a hyphen (job<id>-<arraytask>), so a naive split
# cannot see where the seed ends. The algo/terrain split is anchored on the
# known algorithm tokens; for an unknown algorithm it falls back to "the last
# middle token is the terrain", which is exact for single-token terrain slugs
# and best-effort for a future multi-token unknown-algo name -- shape validity
# stays strict either way.

KNOWN_ALGOS = (
    "trudi-action-matching",
    "trudi-base",
    "trudi-student",
    "dagger",
    "multi-head-kd",
    "karam-expert",
    "lerobot-bc",
    "moe-teacher",
    "fastsac",
    "fasttd3",
    "ctrudi",
    "dppo",
    "expert",
    "reppo",
    "student",
    "p3o",
    "moe",
    "bc",
    "ppo",
)

_UID_TAIL_RE = re.compile(r"(?:job\d+(?:-\d+)?|pid\d+)(?:-t\d+M?)?(?:-r\d+)?\Z")
_SEED_TAIL_RE = re.compile(r"-s(\d+|none)\Z")


def parse_name(name: str) -> dict | None:
    parts = name.split(".")
    if len(parts) > 5 or not parts[-1]:
        return None
    body = parts[-1]
    prefixes = parts[:-1]

    uid_match = _UID_TAIL_RE.search(body)
    if not uid_match:
        return None
    uid = uid_match.group(0)
    # The uid always follows the seed's separator hyphen; stripping the uid
    # leaves that hyphen behind, so drop one trailing "-" before anchoring the
    # seed the same way.
    rest = body[: -len(uid)].rstrip("-")
    seed_match = _SEED_TAIL_RE.search(rest)
    if not seed_match:
        return None
    seed = seed_match.group(1)
    rest = rest[: -len(seed_match.group(0))]
    if not rest:
        return None
    middle, _, noise = rest.rpartition("-")
    if not middle or noise not in NOISE_TOKENS:
        return None

    algo = next(
        (token for token in KNOWN_ALGOS if middle.startswith(token + "-")), None
    )
    if algo is not None:
        terrain = middle[len(algo) + 1 :]
    else:
        middle, _, terrain = middle.rpartition("-")
        algo = middle
    if not terrain or not _ALGO_RE.fullmatch(algo) or not _TOKEN_RE.fullmatch(terrain):
        return None

    seen: dict[str, str] = {}
    for prefix in prefixes:
        if prefix == "g1cmd":
            slot = "recipe"
        elif prefix == "brokenenv":
            slot = "env"
        elif prefix == "eval":
            slot = "kind"
        elif prefix in TAG_ROBOT:
            slot = "robot"
        elif _TOKEN_RE.fullmatch(prefix):
            slot = "purpose"
        else:
            return None
        if slot in seen:
            return None
        seen[slot] = prefix

    return {
        "robot": seen.get("robot"),
        "recipe": seen.get("recipe"),
        "env": seen.get("env"),
        "kind": seen.get("kind"),
        "purpose": seen.get("purpose"),
        "algo": algo,
        "terrain": terrain,
        "noise": noise,
        "seed": seed,
        "uid": uid,
    }


def main(argv: list[str]) -> int:
    args = list(argv[1:])
    as_json = "--json" in args
    args = [a for a in args if a != "--json"]
    if len(args) != 1:
        print("usage: python -m trudi.kit_naming <task-id> [--json]", file=sys.stderr)
        return 2
    task = args[0]
    try:
        fields = wandb_fields(task)
        name = run_name(task)
    except UnknownRobotError as exc:
        print(f"kit-naming: {exc}", file=sys.stderr)
        return 1
    if as_json:
        import json

        print(json.dumps({"name": name, **fields}, indent=2))
    else:
        print(name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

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
    "recipe_terrain",
    "robot_prefix",
    "run_name",
    "run_uid",
    "sys",
    "terrain_slug",
    "transitions_token",
    "wandb_fields",
]
