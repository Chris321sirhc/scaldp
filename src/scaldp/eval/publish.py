"""Explicit publication through existing eval conventions; disk reads stay offline."""

from __future__ import annotations
from collections.abc import Mapping
import os
from scaldp.runs import naming as kit_naming
from .spec import TERRAIN_FAMILIES


# The one partial-subset token (H-R3, Chris 2026-10-30): the mixed grid
# without slopes scores under `mixed-noslopes`. Every other subset of the
# four families still has no §4.1 token and fails loudly, so a typo can
# never quietly name a new condition.
NOSLOPES_FAMILIES = frozenset({"stairs", "rough", "waves"})
NOSLOPES_TOKEN = "mixed-noslopes"


def _condition_terrain(task, condition):
    """The cell's real condition names the terrain, not the training world.

    A mixed/subset condition scores the task id's world filtered to
    ``terrain.families``; every such condition shares one training task id, so
    the task-id slug would call every cell of the grid `mixed`. One family is
    that family's token, all four are the unfiltered mixed grid, and the
    three-family grid without slopes is `mixed-noslopes`. Any other subset has
    no §4.1 token and fails loudly. Native protocols carry no terrain recipe
    and keep the task-id slug.
    """
    families = tuple((condition.terrain or {}).get("families") or ())
    if not families:
        return kit_naming.terrain_slug(task)
    if len(families) == 1:
        return families[0]
    if set(families) == set(TERRAIN_FAMILIES):
        return "mixed"
    if set(families) == NOSLOPES_FAMILIES:
        return NOSLOPES_TOKEN
    raise ValueError(
        "no terrain token for a part of the mixed grid: " + ", ".join(families)
    )


def checkpoint_uid(base, cell):
    """Extend the scheduler uid with the cell's checkpoint point and row.

    A checkpoint grid scores many cells of one training run under one job id;
    the §4.1 uid exists to keep same-grid names distinct, so the scored point
    (``-t150M``) and the stratified row (``-r3``) ride the uid. An
    already-extended uid passes through unchanged, so publication of a saved
    naming record re-derives it byte-identically.
    """
    uid = base if base is not None else kit_naming.run_uid()
    point = kit_naming.transitions_token(cell.policy.provenance["transitions"])
    suffix = f"-t{point}" + (f"-r{cell.row}" if cell.row is not None else "")
    return uid if uid.endswith(suffix) else uid + suffix


def policy_family(loader, architecture):
    """Use loaded producer markers; ctrudi alone does not identify the family."""
    if loader in {
        "ppo_rsl_rl",
        "ppo_safe_rl",
        "go2_depth_ppo",
        "go2_depth_privileged_ppo",
    }:
        return "ppo"
    if loader == "go2_depth_dagger":
        return "dagger"
    if loader == "oracle_ppo":
        return "moe-teacher"
    if (
        loader in {"go2_depth_trudi", "go2_depth_gaussian"}
        and architecture.get("training_mode") == "action_matching"
    ):
        return "trudi-action-matching"
    # PF7: the depth Gaussian student publishes under the family its training
    # campaigns already use (RUN_ALGO=trudi-base, profile gaussian_reverse_base);
    # algorithm_profile tells it apart. Flat trudi_gaussian is not mapped.
    if (
        loader == "go2_depth_gaussian"
        and architecture.get("profile") == "gaussian_reverse_base"
    ):
        return "trudi-base"
    if loader in {"ctrudi", "go2_depth_trudi"}:
        mode = architecture.get("training_mode")
        if mode == "action_matching":
            return "trudi-action-matching"
        if mode not in (None, "base"):
            raise ValueError("unrecognized loaded training mode")
        if architecture.get("profile"):
            return "trudi-base"
    raise ValueError("loaded policy family is unavailable")


def naming(cell, description=None, *, uid=None, campaign=None, site=None, purpose=None):
    task = cell.condition.observation_profiles[cell.policy.observation_profile][
        "task_id"
    ]
    architecture = description.architecture if description else {}
    family = (
        policy_family(cell.policy.loader, architecture)
        if description
        else (
            {
                "ppo_rsl_rl": "ppo",
                "ppo_safe_rl": "ppo",
                "go2_depth_ppo": "ppo",
                "go2_depth_privileged_ppo": "ppo",
                "go2_depth_dagger": "dagger",
                "oracle_ppo": "moe-teacher",
            }.get(cell.policy.loader)
        )
    )
    algorithm_profile = architecture.get("profile", "")
    profile = (
        "go2-depth" if cell.policy.observation_profile == "depth" else algorithm_profile
    )
    if family is None:
        return {
            "algorithm": None,
            "reason": "checkpoint-free preview cannot verify producer family",
            "name": None,
            "group": None,
            "tags": [],
        }
    seed = cell.policy.provenance["training_seed"]
    campaign = os.environ.get("RUN_CAMPAIGN", "") if campaign is None else campaign
    site = os.environ.get("RUN_SITE", "") if site is None else site
    purpose = (os.environ.get("RUN_PURPOSE") or "") if purpose is None else purpose
    if purpose and purpose != "smoke" and not campaign:
        # §4.5: the campaign is a tag, never part of the name, so a non-smoke
        # run without one cannot be told apart from its launch batch later.
        raise ValueError(
            f"purpose {purpose!r} requires a campaign; set RUN_CAMPAIGN or --campaign"
        )
    uid = checkpoint_uid(uid, cell)
    terrain = _condition_terrain(task, cell.condition)
    noise = kit_naming.mode_slug(task)
    fields = kit_naming.wandb_fields(
        task,
        algo=family,
        terrain=terrain,
        mode=noise,
        seed=seed,
        profile=profile,
        kind="eval",
        group=f"{profile + '-' if profile else ''}{family}-{terrain}-{noise}",
        campaign=campaign,
        site=site,
        purpose=purpose,
        env="",
        extra_tags=[f"suite:{cell.suite_id}", f"cell:{cell.id}"],
    )
    return {
        **fields,
        "algorithm": family,
        "profile": profile,
        "algorithm_profile": algorithm_profile,
        "name": kit_naming.run_name(
            task,
            algo=family,
            terrain=terrain,
            mode=noise,
            seed=seed,
            kind="eval",
            uid=uid,
            env="",
            purpose=purpose,
        ),
        "campaign": campaign,
        "site": site,
        "purpose": purpose,
        "uid": uid,
    }


def native_join(report, evaluation_run_id, source_run_id=None):
    """Frozen consumers join native evaluation wandb_run_id as wandb_run."""
    if not isinstance(evaluation_run_id, str) or not evaluation_run_id.strip():
        raise ValueError(
            "frozen evidence join requires an actual evaluation W&B run ID"
        )
    return {
        **report,
        "wandb_run_id": evaluation_run_id,
        "evaluation_wandb_run_id": evaluation_run_id,
        "wandb_run": evaluation_run_id,
        "source_wandb_run_id": source_run_id,
    }


def publish(report, logger, *, namespace, step, comparison_fingerprints=()):
    """Caller supplies an explicitly opened logger; never initialize W&B here."""
    fingerprints = list(comparison_fingerprints)
    if len(fingerprints) > 1 and (
        any(not x for x in fingerprints) or len(set(fingerprints)) != 1
    ):
        raise ValueError(
            "cross-fingerprint publication disabled: standards amendment unratified"
        )
    if not isinstance(report, Mapping) or not report.get("condition_fingerprint"):
        raise ValueError("publication requires a legacy condition fingerprint")
    if report.get("state") != "complete" or report.get("episodes") != report.get(
        "requested_count"
    ):
        raise ValueError("publication requires complete exact population")
    if type(step) is not int or step < 0:
        raise ValueError("publication requires checkpoint transitions")
    if not isinstance(getattr(logger, "run_id", None), str) or not logger.run_id:
        raise ValueError("publication requires an actual evaluation W&B run ID")
    from scaldp.runs.telemetry import evaluation_gate_view

    evaluation_gate_view(
        dict(report), twist_metrics_available=report.get("fall_rate") is not None
    )
    from scaldp.training_eval.publish import (
        publish_evaluation_condition,
        promote_condition_metadata,
    )

    publish_evaluation_condition(
        logger, dict(report), prefix=f"eval/{namespace}", step=step
    )
    promote_condition_metadata(getattr(logger, "note", None), namespace, dict(report))
    return native_join(report, logger.run_id, report.get("source_wandb_run_id"))


def legacy_condition(trial):
    """Use existing condition identity/hash functions; keep full sensor facts too."""
    from types import SimpleNamespace
    from .protocols.native import build_native_config
    from scaldp.training_eval.legacy_identity import (
        resolved_env_facts,
        base_condition_identity,
        condition_fingerprint,
    )

    cell, c = trial.cell, trial.cell.condition
    cfg = build_native_config(cell)  # CPU recipe, no simulator/checkpoint construction
    task = c.observation_profiles[cell.policy.observation_profile]["task_id"]
    facts, reasons = resolved_env_facts(
        SimpleNamespace(cfg=cfg, step_dt=1 / c.control_hz), task
    )
    block = base_condition_identity(
        task_id=task,
        condition="stratified" if cell.row is not None else c.id,
        sampler=cell.policy.sampling,
        episodes=cell.episodes,
        max_episode_steps=c.horizon_steps,
        metadata=None,
        facts=facts,
        reasons=reasons,
        command_seed=c.seeds["command"],
        terrain_seed=c.seeds["terrain"],
    )
    return {
        "condition_identity": block,
        "condition_fingerprint": condition_fingerprint(block),
        "condition_metadata": {
            "resolved_facts": facts,
            "full_sensor_identity": trial.observation,
        },
    }


def publication_report(trial, summary, records):
    """Translate existing finite reductions into the established per-condition gates."""
    if summary["state"] != "complete" or summary["actual_count"] != trial.cell.episodes:
        raise ValueError("publication requires complete exact population")
    metrics = summary["metrics"]
    n = summary["actual_count"]
    required = ("task_return_v1", "survival_v1") + (
        ("tracking_xy_v1", "tracking_yaw_v1", "fall_v1")
        if "twist" in trial.capabilities
        else ()
    )
    if any(metrics.get(m, {}).get("valid_count") != n for m in required):
        raise ValueError("publication gate metrics unavailable/incomplete")
    ret = metrics["task_return_v1"]
    report = {
        "state": "complete",
        "episodes": n,
        "requested_count": trial.cell.episodes,
        "return_mean": ret["mean"],
        "return_std": ret["population_sd"],
        "episode_length_mean": sum(r.steps for r in records) / n,
        "terminated_fraction": sum(r.terminated for r in records) / n,
        "transitions": trial.cell.policy.provenance["transitions"],
        "velocity_tracking_error_mean": metrics.get("tracking_xy_v1", {}).get("mean"),
        "velocity_tracking_error_yaw_mean": metrics.get("tracking_yaw_v1", {}).get(
            "mean"
        ),
        "fall_rate": metrics.get("fall_v1", {}).get("mean"),
        "source_wandb_run_id": trial.policy.provenance.get("wandb_run_id"),
        **legacy_condition(trial),
    }
    return report
