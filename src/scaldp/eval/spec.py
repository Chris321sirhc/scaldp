"""Strict checkpoint-free declarations. Preview checks pins, never reads weight bytes."""

from __future__ import annotations
import hashlib
import math
import re
from pathlib import Path
from collections.abc import Mapping
import yaml
from .interfaces import (
    Condition,
    EvalCell,
    FileRef,
    PolicyRef,
    RuntimePins,
    Spec,
    Suite,
)

# No dynamic YAML import strings. Runtime profiles are defined in protocols/native.py
# and protocols/mixed.py. The mixed profile names the registered recipe-A mixed grids;
# its terrain selection is suite-owned (EF6a), not a task-id swap.
PROFILES = {
    "go2-g1cmd-native-stairs-v1": (
        "go2",
        {"scan": "Unitree-Go2-Stairs-G1Cmd", "depth": "Unitree-Go2-Stairs-G1Cmd-Depth"},
        50,
        "native_go2_g1cmd_v1",
        True,
    ),
    "go2-g1cmd-mixed-v1": (
        "go2",
        {"scan": "Unitree-Go2-Rough-G1Cmd", "depth": "Unitree-Go2-Rough-G1Cmd-Depth"},
        50,
        "native_go2_g1cmd_v1",
        True,
    ),
    "go2-g1cmd-fwdscan-mixed-v1": (
        "go2",
        {"scan": "Unitree-Go2-Rough-G1Cmd-FwdScan", "depth": "Unitree-Go2-Rough-G1Cmd-Depth"},
        50, "native_go2_g1cmd_v1", True,
    ),
    "g1-mixed-v1": ("g1", {"scan": "Unitree-G1-Rough"}, 50, "native_g1_v1", True),
    "ant-flat-v1": ("ant", {"state": "Ant-Flat"}, 60, "native_ant_v1", False),
}
# Dedicated specialist factories: Rough names random rough only on this axis.
for _label, _family in (("Stairs", "stairs"), ("Slopes", "slopes"), ("Rough", "rough"), ("Waves", "waves")):
    PROFILES[f"go2-g1cmd-fwdscan-{_family}-v1"] = (
        "go2", {"scan": f"Unitree-Go2-{_label}-G1Cmd-FwdScan"},
        50, "native_go2_g1cmd_v1", True,
    )

NATIVE_PROTOCOLS = ("native_stratified_v2", "plain_episode_v1")
MIXED_PROTOCOLS = ("mixed_grid_v1", "terrain_subset_v1")
PROTOCOLS = NATIVE_PROTOCOLS + MIXED_PROTOCOLS
# Mirrors trudi.supervision.manifests.CANONICAL_FAMILIES; protocols/mixed.py cross-checks the live
# value at resolve time, so declaration and runtime cannot drift apart silently.
TERRAIN_FAMILIES = ("stairs", "slopes", "rough", "waves")
LOADERS = {
    "ppo_rsl_rl",
    "go2_depth_privileged_ppo",
    "go2_depth_ppo",
    "go2_depth_dagger",
    "go2_depth_trudi",
    "go2_depth_gaussian",
    "ctrudi",
    "ppo_safe_rl",
    "oracle_ppo",
}
METRICS = {
    "task_return_v1",
    "survival_v1",
    "fall_v1",
    "tracking_xy_v1",
    "tracking_yaw_v1",
    "travel_v1",
}
RULES = {
    "same_condition_policy_v1": (
        "policy",
        {"policy_identity", "sampler", "actor_seed"},
    ),
    "scan_depth_native_v1": (
        "perception",
        {"observation_profile", "sensor_schema", "sensor_seed", "policy_identity"},
    ),
    "environment_response_v1": ("terrain", {"terrain", "policy_identity"}),
    "inter_robot_command_v1": (
        "robot",
        {"robot", "action", "observation_profile", "scoring_reward", "policy_identity"},
    ),
}
_ID = re.compile(r"[a-z][a-z0-9_-]*\Z")
_HASH = re.compile(r"[0-9a-f]{64}\Z")


class DeclarationError(ValueError):
    pass


class _UniqueLoader(yaml.SafeLoader):
    pass


def _mapping(loader, node, deep=False):
    result = {}
    for k, v in node.value:
        key = loader.construct_object(k, deep=deep)
        if not isinstance(key, str) or key in result:
            raise DeclarationError("YAML mapping keys must be unique strings")
        result[key] = loader.construct_object(v, deep=deep)
    return result


_UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def _keys(obj, required, optional=()):
    if (
        not isinstance(obj, Mapping)
        or set(obj) - set(required) - set(optional)
        or set(required) - set(obj)
    ):
        raise DeclarationError(
            f"expected keys {sorted(required)}, optional {sorted(optional)}"
        )


def _id(value):
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise DeclarationError("ID must be a lowercase slug")
    return value


def _int(value, minimum=1):
    if type(value) is not int or value < minimum:
        raise DeclarationError(f"count/seed must be an integer >= {minimum}")
    return value


def _choice(value, choices):
    if not isinstance(value, str) or value not in choices:
        raise DeclarationError(f"unsupported selection: {value}")
    return value


def _list(value):
    if (
        not isinstance(value, list)
        or not value
        or any(type(x) not in (str, int) for x in value)
        or len(set(value)) != len(value)
    ):
        raise DeclarationError("expected a nonempty unique list")
    return value


def _resolved(value):
    if isinstance(value, str) and (not value.strip() or "<" in value or ">" in value):
        raise DeclarationError("unresolved required evidence")
    if isinstance(value, Mapping):
        for x in value.values():
            _resolved(x)
    if isinstance(value, list):
        for x in value:
            _resolved(x)


def _read(path):
    path = Path(path).resolve()
    data = path.read_bytes()
    try:
        obj = yaml.load(data, Loader=_UniqueLoader)
    except yaml.YAMLError as error:
        raise DeclarationError("invalid safe YAML") from error
    _resolved(obj)
    return path, obj, FileRef(path, hashlib.sha256(data).hexdigest())


def _ref(obj, base, *, verify_contents, source_identity_only=False):
    _keys(obj, {"path", "sha256"})
    if (
        not isinstance(obj["path"], str)
        or not obj["path"]
        or not isinstance(obj["sha256"], str)
        or not _HASH.fullmatch(obj["sha256"])
    ):
        raise DeclarationError("file reference requires path and SHA-256")
    path = (base / obj["path"]).resolve()
    if not source_identity_only and not path.is_file():
        raise DeclarationError(f"missing required reference: {path}")
    # EF2 verifies checkpoint bytes before deserialization. EF1 never opens payloads.
    if (
        verify_contents
        and hashlib.sha256(path.read_bytes()).hexdigest() != obj["sha256"]
    ):
        raise DeclarationError(f"SHA-256 mismatch: {path}")
    return FileRef(path, obj["sha256"])


def _terrain_recipe(protocol, terrain, rows):
    """Strict suite-owned terrain selection for the EF6a protocols.

    mixed_grid_v1 declares the whole grid recipe (the mixed builder's explicit
    parameter surface). terrain_subset_v1 declares only the family rebuild: the
    rest of the generator stays the registered task's own play recipe, and that
    is recorded, not re-declared.
    """
    if protocol not in MIXED_PROTOCOLS:
        if terrain is not None:
            raise DeclarationError("terrain recipe requires a mixed/subset protocol")
        return None
    if not isinstance(terrain, Mapping):
        raise DeclarationError("terrain recipe required")
    if protocol == "mixed_grid_v1":
        required = {
            "families",
            "num_rows",
            "num_cols",
            "difficulty_range",
            "family_allocation",
            "restrict_to_teacher_subterrains",
        }
        optional = {"start_family"}
    else:
        required = {"families"}
        optional = set()
    _keys(terrain, required, optional)
    families = terrain["families"]
    if (
        not isinstance(families, list)
        or not families
        or any(not isinstance(f, str) or f not in TERRAIN_FAMILIES for f in families)
        or len(set(families)) != len(families)
    ):
        raise DeclarationError("terrain families must be unique known family names")
    recipe: dict = {"families": [str(f) for f in families]}
    if protocol == "mixed_grid_v1":
        num_rows, num_cols = _int(terrain["num_rows"]), _int(terrain["num_cols"])
        if num_cols < len(families):
            raise DeclarationError("columns cannot serve every family")
        if any(type(r) is not int or not 0 <= r < num_rows for r in rows):
            raise DeclarationError("row outside declared terrain grid")
        span = terrain["difficulty_range"]
        if (
            not isinstance(span, list)
            or len(span) != 2
            or any(type(x) not in (int, float) or not math.isfinite(x) for x in span)
            or not 0 <= span[0] <= span[1] <= 1
        ):
            raise DeclarationError(
                "terrain difficulty_range must be a finite ascending pair in [0, 1]"
            )
        _choice(terrain["family_allocation"], {"proportional", "uniform"})
        if type(terrain["restrict_to_teacher_subterrains"]) is not bool:
            raise DeclarationError("restrict flag must be boolean")
        recipe = {
            "families": [str(f) for f in families],
            "num_rows": num_rows,
            "num_cols": num_cols,
            "difficulty_range": [float(span[0]), float(span[1])],
            "family_allocation": terrain["family_allocation"],
            "restrict_to_teacher_subterrains": terrain[
                "restrict_to_teacher_subterrains"
            ],
        }
        if "start_family" in terrain:
            if terrain["start_family"] not in families:
                raise DeclarationError("start_family must be a declared family")
            recipe["start_family"] = terrain["start_family"]
    return recipe


def load_suite(path: str | Path) -> Suite:
    path, obj, source = _read(path)
    _keys(obj, {"schema", "id", "conditions", "comparison_rules"})
    _choice(obj["schema"], {"eval-suite/v1"})
    _id(obj["id"])
    if not isinstance(obj["conditions"], Mapping) or not obj["conditions"]:
        raise DeclarationError("conditions required")
    conditions = {}
    for name, c in obj["conditions"].items():
        _id(name)
        _keys(
            c,
            {
                "robot",
                "factory_profile",
                "observation_profiles",
                "protocol",
                "batch_envs",
                "control_hz",
                "horizon_steps",
                "scoring_reward",
                "level_promotion",
                "terrain_seed",
                "command_seed",
                "sensor_seed",
                "actor_seed",
                "inclusion",
                "row_weights",
                "metrics",
            },
            {"rows", "episodes_per_row", "episodes", "terrain"},
        )
        profile = _choice(c["factory_profile"], PROFILES)
        robot, tasks, hz, reward, grid = PROFILES[profile]
        if (
            c["robot"] != robot
            or c["control_hz"] != hz
            or c["scoring_reward"] != reward
            or c["level_promotion"] is not False
        ):
            raise DeclarationError("profile robot/rate/reward/promotion mismatch")
        _int(c["control_hz"])
        _int(c["horizon_steps"])
        _int(c["batch_envs"])
        protocol = _choice(c["protocol"], PROTOCOLS)
        if protocol != "plain_episode_v1":
            if not grid or "episodes" in c:
                raise DeclarationError("rows require a native grid")
            rows = tuple(_list(c.get("rows")))
            row_limit = (
                c.get("terrain", {}).get("num_rows", 10)
                if protocol == "mixed_grid_v1" and isinstance(c.get("terrain"), Mapping)
                else 10
            )
            if type(row_limit) is not int or any(
                type(r) is not int or not 0 <= r < row_limit for r in rows
            ):
                raise DeclarationError("invalid row")
            episodes = _int(c.get("episodes_per_row"))
        else:
            if grid:
                raise DeclarationError("plain episodes require a gridless profile")
            if "rows" in c or "episodes_per_row" in c:
                raise DeclarationError("plain episodes forbid rows")
            rows = ()
            episodes = _int(c.get("episodes"))
        terrain = _terrain_recipe(protocol, c.get("terrain"), rows)
        if protocol in MIXED_PROTOCOLS and profile not in {
            "go2-g1cmd-mixed-v1",
            "go2-g1cmd-fwdscan-mixed-v1",
            "g1-mixed-v1",
        }:
            raise DeclarationError(
                "mixed/subset protocols require a mixed factory profile"
            )
        if protocol not in MIXED_PROTOCOLS and profile in {
            "go2-g1cmd-mixed-v1",
            "go2-g1cmd-fwdscan-mixed-v1",
            "g1-mixed-v1",
        }:
            raise DeclarationError(
                "mixed factory profiles require a mixed/subset protocol"
            )
        observations = c["observation_profiles"]
        if not isinstance(observations, Mapping) or not observations:
            raise DeclarationError("input profiles required")
        for key, obs in observations.items():
            _choice(key, tasks)
            _keys(
                obs,
                {"task_id", "schema"} if key == "depth" else {"task_id", "mode"},
                {"diagnostic_teacher"} if key == "depth" else set(),
            )
            if obs["task_id"] != tasks[key]:
                raise DeclarationError("task/profile mismatch")
            if key == "depth":
                if type(obs["schema"]) is not int or obs["schema"] != 2:
                    raise DeclarationError("depth requires schema 2")
                if "diagnostic_teacher" in obs and (
                    obs["diagnostic_teacher"] not in {"scan_actor", "fwdscan_actor"}
                    or obs["task_id"] != "Unitree-Go2-Rough-G1Cmd-Depth"
                    or protocol not in MIXED_PROTOCOLS
                ):
                    raise DeclarationError("diagnostic teacher requires mixed Go2 depth scan_actor")
            elif obs["mode"] != ("bare_unoise" if key == "scan" else "state"):
                raise DeclarationError("observation mode mismatch")
        seeds = {
            k: _int(c[k + "_seed"], 0)
            for k in ("terrain", "command", "sensor", "actor")
        }
        if any(v >= 2**32 for v in seeds.values()):
            raise DeclarationError("seed must fit uint32")
        # Native factories have one env RNG. Separate seed streams need a later reviewed owner.
        if len({seeds[k] for k in ("terrain", "command", "sensor")}) != 1:
            raise DeclarationError(
                "native env uses one RNG: terrain/command/sensor seeds must agree"
            )
        _choice(c["inclusion"], {"all_episodes"})
        n = len(rows) or 1
        w = c["row_weights"]
        if w == "equal":
            weights = tuple([1 / n] * n)
        elif (
            isinstance(w, list)
            and len(w) == n
            and all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in w)
            and math.isclose(sum(w), 1.0)
        ):
            weights = tuple(float(x) for x in w)
        else:
            raise DeclarationError("weights must be positive finite and sum to one")
        metrics = tuple(_list(c["metrics"]))
        for m in metrics:
            _choice(m, METRICS)
        conditions[name] = Condition(
            name,
            robot,
            profile,
            observations,
            protocol,
            rows,
            episodes,
            c["batch_envs"],
            hz,
            c["horizon_steps"],
            reward,
            seeds,
            weights,
            metrics,
            terrain,
        )
    if not isinstance(obj["comparison_rules"], Mapping):
        raise DeclarationError("comparison rules must be a mapping")
    for name, rule in obj["comparison_rules"].items():
        _choice(name, RULES)
        _keys(rule, {"axis", "conditions", "allowed_differences"})
        axis, allowed = RULES[name]
        if (
            rule["axis"] != axis
            or not isinstance(rule["allowed_differences"], list)
            or set(rule["allowed_differences"]) != allowed
            or len(rule["allowed_differences"]) != len(allowed)
        ):
            raise DeclarationError("rule differences must equal the finite rule")
        for c in _list(rule["conditions"]):
            _choice(c, conditions)
    return Suite(obj["id"], conditions, obj["comparison_rules"], source)


def load_spec(path: str | Path) -> Spec:
    path, obj, source = _read(path)
    _keys(
        obj,
        {
            "schema",
            "id",
            "suite",
            "policies",
            "cells",
            "comparisons",
            "runtime",
            "publication",
        },
    )
    _choice(obj["schema"], {"eval-spec/v1"})
    _id(obj["id"])
    suite_ref = _ref(obj["suite"], path.parent, verify_contents=True)
    suite = load_suite(suite_ref.path)
    if not isinstance(obj["policies"], Mapping) or not obj["policies"]:
        raise DeclarationError("policies required")
    policies = {}
    for name, p in obj["policies"].items():
        _id(name)
        _keys(
            p, {"loader", "observation_profile", "checkpoint", "sampling", "provenance"}
        )
        _choice(p["loader"], LOADERS)
        _choice(p["sampling"], {"deterministic_mean", "ode", "sde"})
        _choice(p["observation_profile"], {"scan", "depth", "state"})
        if p["loader"].startswith("go2_depth_") != (
            p["observation_profile"] == "depth"
        ):
            raise DeclarationError("loader/input profile mismatch")
        if (
            p["loader"]
            in {
                "ppo_rsl_rl",
                "ppo_safe_rl",
                "oracle_ppo",
                "go2_depth_privileged_ppo",
                "go2_depth_ppo",
                "go2_depth_dagger",
            }
            and p["sampling"] != "deterministic_mean"
        ):
            raise DeclarationError("PPO/DAgger requires mean deployment")
        _keys(
            p["provenance"],
            {"training_seed", "transitions", "source", "training_task_id"},
            {"inference_export"},
        )
        _int(p["provenance"]["training_seed"], 0)
        _int(p["provenance"]["transitions"], 0)
        if not isinstance(p["provenance"]["training_task_id"], str):
            raise DeclarationError("training task required")
        provenance = dict(p["provenance"])
        provenance["source"] = _ref(
            provenance["source"], path.parent, verify_contents=True
        )
        if "inference_export" in provenance:
            provenance["inference_export"] = _ref(
                provenance["inference_export"], path.parent, verify_contents=True
            )
        policies[name] = PolicyRef(
            name,
            p["loader"],
            p["observation_profile"],
            _ref(
                p["checkpoint"], path.parent, verify_contents=False,
                source_identity_only="inference_export" in provenance,
            ),
            p["sampling"],
            provenance,
        )
    _keys(obj["runtime"], {"parent_commit", "env_commit", "image_digest"})
    for k in ("parent_commit", "env_commit"):
        if not isinstance(obj["runtime"][k], str) or not re.fullmatch(
            "[0-9a-f]{40}", obj["runtime"][k]
        ):
            raise DeclarationError("runtime requires full commit pins")
    if not isinstance(obj["runtime"]["image_digest"], str) or not re.fullmatch(
        "sha256:[0-9a-f]{64}", obj["runtime"]["image_digest"]
    ):
        raise DeclarationError("image digest required")
    _keys(obj["publication"], {"mode"})
    _choice(obj["publication"]["mode"], {"disk_only"})
    if (
        not isinstance(obj["cells"], list)
        or not obj["cells"]
        or not isinstance(obj["comparisons"], list)
    ):
        raise DeclarationError("cells/comparisons must be lists")
    for c in obj["cells"]:
        _keys(c, {"policies", "conditions"})
        for p in _list(c["policies"]):
            _choice(p, policies)
        for s in _list(c["conditions"]):
            _choice(s, suite.conditions)
    for c in obj["comparisons"]:
        _keys(c, {"policies", "rule"})
        if len(_list(c["policies"])) < 2:
            raise DeclarationError("comparison requires at least two policies")
        for p in c["policies"]:
            _choice(p, policies)
        _choice(c["rule"], suite.comparison_rules)
    spec = Spec(
        obj["id"],
        suite_ref,
        policies,
        tuple(obj["cells"]),
        tuple(obj["comparisons"]),
        RuntimePins(**obj["runtime"]),
        source,
    )
    expand_cells(spec, suite)
    return spec


def expand_cells(spec: Spec, suite: Suite) -> tuple[EvalCell, ...]:
    if spec.suite != suite.source:
        raise DeclarationError("spec/suite pin mismatch")
    cells = []
    seen = set()
    for selection in spec.selections:
        for p in selection["policies"]:
            policy = spec.policies[p]
            for name in selection["conditions"]:
                c = suite.conditions[name]
                if policy.observation_profile not in c.observation_profiles:
                    raise DeclarationError(
                        "policy input not admitted by target condition"
                    )
                for i, row in enumerate(c.rows or (None,)):
                    seed_slug = "-".join(
                        f"{k}{c.seeds[k]}"
                        for k in ("terrain", "command", "sensor", "actor")
                    )
                    cid = f"{spec.id}--{p}--{name}--{('plain' if row is None else 'r' + str(row))}--{seed_slug}"
                    if cid in seen:
                        raise DeclarationError("duplicate cell")
                    seen.add(cid)
                    cells.append(
                        EvalCell(
                            cid,
                            spec.id,
                            suite.id,
                            policy,
                            c,
                            row,
                            c.episodes,
                            c.row_weights[i],
                        )
                    )
    for comparison in spec.comparisons:
        for condition in suite.comparison_rules[comparison["rule"]]["conditions"]:
            if any(
                not any(x.policy.id == p and x.condition.id == condition for x in cells)
                for p in comparison["policies"]
            ):
                raise DeclarationError("comparison refers to unselected cells")
    return tuple(sorted(cells, key=lambda c: c.id))
