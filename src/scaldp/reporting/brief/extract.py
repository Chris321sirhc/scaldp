"""Build one ``brief-data.json`` for the supervisor-brief generator (BZ).

Reads explicit inputs only — training campaign dirs, a stratified eval campaign
dir, an optional clips dir — and never resolves the run set itself. Generalises
``logs/herdr-scratch/kd-rerun/analyze_bt.py`` (BT) and
``logs/herdr-scratch/he51-eval/analyze_bv.py`` (BV): any seed count, any number
of lambda arms, any families and rows. Chris's 2026-10-01 defaults: rough is one
row group, spawn exclusion (H-E59) drops episodes ending within ``--spawn-steps``
steps, and the expert-ceiling rule reads the spawn-excluded CPE.

Standards: logging authority v2 key names (``trudi/eta_bound/*``), run naming
§4.1 for run labels. One owner per fact: numbers stay in the JSON; the template
never hard-codes them.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path

import yaml

SAMPLERS = ("ode", "sde")
STRAT_PREFIX = "routed_stratified_v2/"
DEFAULT_FAMILIES = ("stairs", "slopes", "rough", "waves")
ETA_TREND_WINDOWS = (25, 25, 50)  # last-n mean, previous-n mean, slope window
REFERENCE_EXPERT = "unclipped"
KD_SHARE_KEY = "trudi/teacher/guided_kd/grad/kd_share_postclip"
KD_GRAD_KEYS = (
    "trudi/teacher/guided_kd/grad/kd_share_postclip",
    "trudi/teacher/guided_kd/grad/q_share_postclip",
    "trudi/teacher/guided_kd/grad/cosine_q_kd",
    "trudi/teacher/guided_kd/grad/cancellation_ratio",
    "trudi/teacher/guided_kd/grad/kd_norm_preclip",
    "trudi/teacher/guided_kd/grad/q_norm_preclip",
)


# ---------------------------------------------------------------- helpers


def arm_key(lambda_value: float) -> str:
    """Stable key for an arm: ``control`` at lambda 0, else ``kd<lambda>``."""
    return "control" if lambda_value == 0 else f"kd{lambda_value:g}"


def default_arm_label(lambda_value: float) -> str:
    return "control λ 0" if lambda_value == 0 else f"KD λ {lambda_value:g}"


def spread(values: list) -> dict:
    """Mean/sd/min/max over the defined values, with ``per_seed`` kept verbatim.

    Same shape and conventions as BV's ``spread``: sd is the sample sd (ddof 1),
    0.0 for a single value, ``None`` when nothing is defined.
    """
    usable = [
        v
        for v in values
        if v is not None and isinstance(v, (int, float)) and math.isfinite(v)
    ]
    out = {
        "mean": statistics.fmean(usable) if usable else None,
        "sd": statistics.stdev(usable)
        if len(usable) > 1
        else (0.0 if usable else None),
        "min": min(usable) if usable else None,
        "max": max(usable) if usable else None,
        "n": len(usable),
        "per_seed": list(values),
    }
    return out


def find_key(config, key):
    """First match of ``key`` anywhere in a nested config dict."""
    if isinstance(config, dict):
        if key in config and not isinstance(config[key], (dict, list)):
            return config[key]
        for value in config.values():
            found = find_key(value, key)
            if found is not None:
                return found
    return None


# ---------------------------------------------------------------- training side


def load_training_runs(
    campaign: Path, families: list[str], family_block: int
) -> list[dict]:
    """One entry per run dir with a resolved_config.yaml, grouped nothing."""
    runs = []
    for run_dir in sorted(p for p in campaign.iterdir() if p.is_dir()):
        config_path = run_dir / "resolved_config.yaml"
        if not config_path.exists():
            continue
        config = yaml.safe_load(config_path.read_text())
        lam = find_key(config, "kd_lambda")
        if lam is None:
            lam = find_key(config, "lambda") or 0.0
        evaluations = {}
        for path in run_dir.glob("evaluation_*.json"):
            t = int(path.stem.split("_")[-1])
            evaluations[t] = json.loads(path.read_text())
        eta_rows = []
        kd_rows = []
        metrics = run_dir / "metrics.jsonl"
        if metrics.exists():
            with metrics.open() as fh:
                for line in fh:
                    row = json.loads(line)
                    if "trudi/eta_bound/eta_max" in row:
                        eta_rows.append(row)
                    if KD_SHARE_KEY in row:
                        kd_rows.append(row)
        run_complete = {}
        if (run_dir / "run_complete.json").exists():
            run_complete = json.loads((run_dir / "run_complete.json").read_text())
        runs.append(
            {
                "dir": str(run_dir),
                "name": run_dir.name,
                "lambda": float(lam),
                "seed": config.get("seed"),
                "budget_transitions": find_key(config, "total_transitions"),
                "eta_min": find_key(config, "eta_min"),
                "eta_max_fraction": find_key(config, "eta_max_fraction"),
                "evaluations": evaluations,
                "eta_rows": eta_rows,
                "kd_rows": kd_rows,
                "run_complete": run_complete,
                "wandb_run_id": next(
                    (
                        e.get("wandb_run_id")
                        for e in evaluations.values()
                        if e.get("wandb_run_id")
                    ),
                    None,
                ),
            }
        )
    return runs


def family_of(env_id: int, families: list[str], family_block: int) -> str:
    return families[env_id // family_block]


def curve_entry(
    runs: list[dict],
    sampler: str,
    checkpoints: list[int],
    families: list[str],
    family_block: int,
    checkpoint_t: int,
) -> dict:
    """Per-checkpoint arm aggregates for one arm and sampler, plus families at T."""
    top = "sde_evaluation" if sampler == "sde" else None

    def metric(eva: dict, key: str):
        return eva[top][key] if top else eva[key]

    def family_mean(eva: dict, family: str) -> float:
        detail = (eva[top] if top else eva)["episodes_detail"]
        vals = [
            r
            for e, r in zip(detail["env_id"], detail["return"])
            if family_of(e, families, family_block) == family
        ]
        return statistics.fmean(vals)

    def family_falls(eva: dict, family: str) -> int:
        detail = (eva[top] if top else eva)["episodes_detail"]
        return sum(
            f
            for e, f in zip(detail["env_id"], detail["fell"])
            if family_of(e, families, family_block) == family
        )

    entry: dict = {"per_seed": {}, "mean": [], "sd": [], "fall": [], "velocity_xy": []}
    per_t: dict = {}
    for t in checkpoints:
        per_seed = [
            metric(r["evaluations"][t], "return_mean")
            for r in runs
            if t in r["evaluations"]
        ]
        per_t[t] = per_seed
        entry["per_seed"][str(t)] = per_seed
        entry["mean"].append(statistics.fmean(per_seed))
        entry["sd"].append(statistics.stdev(per_seed) if len(per_seed) > 1 else 0.0)
        entry["fall"].append(
            statistics.fmean(
                [
                    metric(r["evaluations"][t], "fall_rate")
                    for r in runs
                    if t in r["evaluations"]
                ]
            )
        )
        entry["velocity_xy"].append(
            statistics.fmean(
                [
                    metric(r["evaluations"][t], "velocity_tracking_error_mean")
                    for r in runs
                    if t in r["evaluations"]
                ]
            )
        )
    at_t = checkpoint_t in per_t and per_t[checkpoint_t]
    fam_block = {}
    if at_t:
        evals_t = [
            r["evaluations"][checkpoint_t]
            for r in runs
            if checkpoint_t in r["evaluations"]
        ]
        fam_block = {
            "episodes": evals_t[0].get("episodes") if evals_t else None,
            "all": {
                "mean": statistics.fmean(
                    [
                        metric(r["evaluations"][checkpoint_t], "return_mean")
                        for r in runs
                    ]
                ),
                "sd": (
                    statistics.stdev(vals)
                    if len(
                        vals := [
                            metric(r["evaluations"][checkpoint_t], "return_mean")
                            for r in runs
                        ]
                    )
                    > 1
                    else 0.0
                ),
                "falls": sum(
                    metric(r["evaluations"][checkpoint_t], "fall_rate") for r in runs
                ),
            },
        }
        for family in families:
            vals = [family_mean(r["evaluations"][checkpoint_t], family) for r in runs]
            fam_block[family] = {
                "mean": statistics.fmean(vals),
                "sd": statistics.stdev(vals) if len(vals) > 1 else 0.0,
                "falls": sum(
                    family_falls(r["evaluations"][checkpoint_t], family) for r in runs
                ),
            }
    entry["families_at_checkpoint"] = fam_block
    return entry


def eta_entry(runs: list[dict], key: str) -> dict:
    """Series and clamp statistics per seed, per logging-authority v2 key names."""
    per_seed = []
    for run in runs:
        rows = run["eta_rows"]
        series = {
            "run": run["name"],
            "seed": run["seed"],
            "iteration": [r["iteration"] for r in rows],
            "transitions": [r["transitions"] for r in rows],
            "values": [r[key] for r in rows],
        }
        if rows:
            series["final"] = rows[-1][key]
            series["max"] = max(r[key] for r in rows)
        series["max_at_max_fraction"] = (
            max((r.get("trudi/eta_bound/at_max_fraction") or 0.0) for r in rows)
            if rows
            else None
        )
        series["max_at_min_fraction"] = (
            max((r.get("trudi/eta_bound/at_min_fraction") or 0.0) for r in rows)
            if rows
            else None
        )
        series["max_raw_minus_bounded"] = (
            max(
                (
                    abs(
                        r.get("trudi/eta_bound/eta_raw_max", 0.0)
                        - r.get("trudi/eta_bound/eta_max", 0.0)
                    )
                    for r in rows
                ),
                default=None,
            )
            if rows
            else None
        )
        # clamp check per the BT analysis: the plain post-update extremum equals the
        # bounded one on every logged row, so the clamp never rewrote eta_max
        series["raw_equals_bounded"] = (
            all(
                r.get("trudi/eta_max") == r.get("trudi/eta_bound/eta_max") for r in rows
            )
            if rows
            else None
        )
        if len(rows) >= 2:
            last, prev, window = ETA_TREND_WINDOWS
            values = [r[key] for r in rows]
            series["trend"] = {
                "mean_last": statistics.fmean(values[-last:]),
                "mean_prev": statistics.fmean(values[-(last + prev) : -last])
                if len(values) >= last + prev
                else None,
                "slope_last": _slope(values[-window:])
                if len(values) >= window
                else None,
            }
        per_seed.append(series)
    finals = [s["final"] for s in per_seed if "final" in s]
    return {
        "per_seed": per_seed,
        "final_range": [min(finals), max(finals)] if finals else None,
        "max_at_max_fraction": max((s["max_at_max_fraction"] or 0.0) for s in per_seed),
        "clamped_ever": any((s["max_at_max_fraction"] or 0.0) > 0 for s in per_seed),
    }


def _slope(values: list[float]) -> float:
    n = len(values)
    xm = (n - 1) / 2
    ym = statistics.fmean(values)
    return sum((i - xm) * (x - ym) for i, x in enumerate(values)) / sum(
        (i - xm) ** 2 for i in range(n)
    )


def _window_means(rows: list[dict], key: str) -> tuple[float | None, float | None]:
    """Mean of the first and last 10% of a series (at least one row each)."""
    vals = [
        r[key]
        for r in rows
        if isinstance(r.get(key), (int, float)) and math.isfinite(r[key])
    ]
    if not vals:
        return None, None
    lo = max(1, len(vals) // 10)
    return statistics.fmean(vals[:lo]), statistics.fmean(vals[-lo:])


def build_kd_influence(arms: dict) -> dict | None:
    """KD-influence block per arm (gap C, ADR 2026-10-01).

    Per seed: median over training, early and late window means of the guided_kd
    grad keys (logging authority v2 names), the eta_max median, and the final
    ODE teacher_action_distance_mean with per-family values. Arms aggregate the
    per-seed values with ``spread``. The KD share is predicted linear in λ:
    the slope k = share/λ of the measured KD arms predicts share = k·λ.
    """
    kd_arms = [a for a in arms.values() if a["lambda"] > 0]
    if not kd_arms:
        return None

    def arm_block(arm: dict) -> dict:
        out: dict = {"lambda": arm["lambda"], "label": arm["label"]}
        for key in KD_GRAD_KEYS:
            per_seed = {"median": [], "early": [], "late": []}
            for run in arm["runs"]:
                med = None
                if run["kd_rows"]:
                    vals = [
                        r[key]
                        for r in run["kd_rows"]
                        if isinstance(r.get(key), (int, float))
                        and math.isfinite(r[key])
                    ]
                    med = statistics.median(vals) if vals else None
                early, late = _window_means(run["kd_rows"], key)
                per_seed["median"].append(med)
                per_seed["early"].append(early)
                per_seed["late"].append(late)
            out[key] = {stat: spread(vals) for stat, vals in per_seed.items()}
        eta_meds = []
        for run in arm["runs"]:
            vals = [r["trudi/eta_bound/eta_max"] for r in run["eta_rows"]]
            eta_meds.append(statistics.median(vals) if vals else None)
        out["trudi/eta_bound/eta_max"] = {"median": spread(eta_meds)}
        finals = {}
        for run in arm["runs"]:
            t = max(run["evaluations"], default=None)
            eva = run["evaluations"].get(t) if t is not None else None
            if eva is None or not isinstance(
                eva.get("teacher_action_distance_mean"), (int, float)
            ):
                finals[run["seed"]] = None
                continue
            row = {"mean": float(eva["teacher_action_distance_mean"]), "transitions": t}
            fams = [
                k.split("/", 1)[1]
                for k in eva
                if k.startswith("teacher_action_distance_mean/")
            ]
            for fam in fams:
                row[fam] = float(eva[f"teacher_action_distance_mean/{fam}"])
            finals[str(run["seed"])] = row
        out["teacher_action_distance_final"] = finals
        return out

    block = {key: arm_block(arm) for key, arm in arms.items()}
    slopes = [
        a[KD_SHARE_KEY]["median"]["mean"] / a["lambda"]
        for a in block.values()
        if a["lambda"] > 0 and a[KD_SHARE_KEY]["median"]["mean"] is not None
    ]
    slope = statistics.fmean(slopes) if slopes else None
    for key, arm in block.items():
        arm[KD_SHARE_KEY]["predicted_linear"] = (
            {"slope_per_lambda": slope, "value": slope * arm["lambda"]}
            if slope is not None
            else None
        )
    control = next((a for a in block.values() if a["lambda"] == 0), None)
    if control is not None:
        ctl = control["teacher_action_distance_final"]
        for arm in block.values():
            if arm is control:
                continue
            ratios = {}
            for seed, row in arm["teacher_action_distance_final"].items():
                cref = ctl.get(seed)
                if row is not None and cref is not None and cref.get("mean"):
                    ratios[str(seed)] = row["mean"] / cref["mean"]
            arm["teacher_action_distance_ratio_to_control"] = ratios or None
    return block


def build_training(
    campaigns: list[Path],
    families: list[str],
    family_block: int,
    checkpoint_t: int,
    eta_key: str,
    arm_labels: dict,
) -> dict | None:
    if not campaigns:
        return None
    runs = []
    for campaign in campaigns:
        runs.extend(load_training_runs(campaign, families, family_block))
    arms: dict[str, dict] = {}
    for run in runs:
        key = arm_key(run["lambda"])
        arm = arms.setdefault(
            key,
            {
                "key": key,
                "lambda": run["lambda"],
                "label": arm_labels.get(key, default_arm_label(run["lambda"])),
                "runs": [],
            },
        )
        arm["runs"].append(run)
    for arm in arms.values():
        arm["runs"].sort(key=lambda r: r["seed"])
    checkpoints = sorted({t for run in runs for t in run["evaluations"]})
    curves = {}
    for key, arm in arms.items():
        for sampler in SAMPLERS:
            curves.setdefault(sampler, {})[key] = curve_entry(
                arm["runs"], sampler, checkpoints, families, family_block, checkpoint_t
            )
    peaks = {}
    for sampler in SAMPLERS:
        peaks[sampler] = {}
        for key, arm in arms.items():
            means = curves[sampler][key]["mean"]
            best = max(range(len(checkpoints)), key=lambda i: means[i])
            peaks[sampler][key] = {
                "T": checkpoints[best],
                "mean": means[best],
                "sd": curves[sampler][key]["sd"][best],
            }
    # KD − control per sampler (the delta the brief headlines)
    deltas = {}
    for sampler in SAMPLERS:
        keys = [k for k in arms if k != "control"]
        if "control" in arms and keys:
            kd = keys[0]
            deltas[sampler] = {
                "kd": kd,
                "by_checkpoint": {
                    str(t): curves[sampler][kd]["mean"][i]
                    - curves[sampler]["control"]["mean"][i]
                    for i, t in enumerate(checkpoints)
                },
                "per_seed": {
                    str(t): [
                        a - b
                        for a, b in zip(
                            curves[sampler][kd]["per_seed"][str(t)],
                            curves[sampler]["control"]["per_seed"][str(t)],
                        )
                    ]
                    for t in checkpoints
                },
            }
    # ODE − SDE within an arm (the sampler gap the BT analysis reports)
    gap = {}
    for key in arms:
        by_t = {}
        for i, t in enumerate(checkpoints):
            per_seed = [
                a - b
                for a, b in zip(
                    curves["ode"][key]["per_seed"][str(t)],
                    curves["sde"][key]["per_seed"][str(t)],
                )
            ]
            by_t[str(t)] = {"per_seed": per_seed, "mean": statistics.fmean(per_seed)}
        gap[key] = by_t
    eta = {
        eta_key: {
            "bound": None,
            "arms": {k: eta_entry(a["runs"], eta_key) for k, a in arms.items()},
        }
    }
    return {
        "campaigns": [{"slug": c.name, "path": str(c)} for c in campaigns],
        "families": list(families),
        "family_block": family_block,
        "arms": {
            k: {
                "label": a["label"],
                "lambda": a["lambda"],
                "runs": [
                    {
                        "name": r["name"],
                        "seed": r["seed"],
                        "lambda": r["lambda"],
                        "budget_transitions": r["budget_transitions"],
                        "wandb_run_id": r["wandb_run_id"],
                        "run_complete": {
                            kk: r["run_complete"].get(kk)
                            for kk in (
                                "actual_iterations",
                                "actual_transitions",
                                "evaluations_expected",
                                "evaluations_written",
                                "evaluations_failed",
                            )
                        }
                        if r["run_complete"]
                        else {},
                    }
                    for r in a["runs"]
                ],
            }
            for k, a in arms.items()
        },
        "checkpoints": checkpoints,
        "checkpoint_T": checkpoint_t,
        "curves": curves,
        "peaks": peaks,
        "deltas": deltas,
        "ode_sde_gap": gap,
        "eta": eta,
        "kd_influence": build_kd_influence(arms),
    }


# ---------------------------------------------------------------- stratified side


def load_stratified_records(campaign: Path) -> dict:
    records = {}
    for path in sorted(campaign.glob("*.json")):
        if path.name.endswith(".provenance.json") or path.name.startswith(
            "clip-status"
        ):
            continue
        data = json.loads(path.read_text())
        if data.get("evaluation_config") != "routed_stratified_v2":
            continue
        records[path.stem] = data
    return records


def group_students(records: dict) -> dict:
    """Student records grouped by arm key (lambda), any seed count, any lambda set."""
    groups: dict[str, dict] = {}
    for name, record in records.items():
        if record.get("policy") != "student":
            continue
        lam = float(record.get("kd_lambda") or 0.0)
        key = arm_key(lam)
        groups.setdefault(key, {"lambda": lam, "records": {}})
        groups[key]["records"][name] = record
    return groups


def group_experts(records: dict) -> dict:
    """Expert records keyed by action mode (unclipped / box)."""
    groups = {}
    for name, record in records.items():
        if record.get("policy") in ("student", "ppo"):
            continue
        mode = record.get("expert_action_mode") or name
        groups.setdefault(mode, record)
    return groups


def group_ppo(records: dict) -> dict:
    """Single-PPO records grouped by training seed, shaped like a student arm.

    The evaluator refuses to run `--policy ppo` without the run's
    params/agent.yaml seed, so every record here carries an integer
    `training_seed`; `spread` over the per-seed pooled cells then gives the
    same mean ± sd treatment the student arms get across their seeds.
    """
    groups: dict[str, dict] = {}
    for name, record in records.items():
        if record.get("policy") != "ppo":
            continue
        seed = record.get("training_seed")
        key = f"s{seed}" if seed is not None else name
        groups.setdefault(key, {"seed": seed, "records": {}})
        groups[key]["records"][name] = record
    return groups


def record_cell(
    record: dict, row: int, family: str, spawn_steps: int, min_commanded_path: float
) -> dict:
    """One family × row cell of a record, defined plus spawn-excluded (BV rules)."""
    base = dict(record[f"{STRAT_PREFIX}row_{row}/by_family"][family])
    detail = record[f"{STRAT_PREFIX}row_{row}/episodes_detail"]
    picked = [i for i, value in enumerate(detail["family"]) if value == family]
    kept = [i for i in picked if detail["length"][i] > spawn_steps]
    ratios = [
        detail["command_progress"][i] / detail["commanded_path"][i]
        for i in kept
        if detail["commanded_path"][i] >= min_commanded_path
    ]
    base["spawn_terminated"] = len(picked) - len(kept)
    base["episodes"] = len(picked)
    base["command_progress_efficiency_excl_spawn"] = (
        statistics.fmean(ratios) if ratios else None
    )
    base["return_excl_spawn"] = (
        statistics.fmean(detail["return"][i] for i in kept) if kept else None
    )
    base["fall_rate_excl_spawn"] = (
        statistics.fmean(detail["fell"][i] for i in kept)
        if kept and detail.get("fell") is not None
        else None
    )
    return base


def pooled_cell(
    records: list[dict],
    rows: list[int],
    family: str,
    spawn_steps: int,
    min_commanded_path: float,
) -> dict:
    """One row group cell pooled over rows: episode-weighted defined metrics,
    spawn-excluded metrics recomputed from the merged episode detail."""
    out: dict = {"spawn_terminated": 0, "episodes": 0}
    defined = {
        "return_mean": [],
        "fall_rate": [],
        "command_progress_efficiency_mean": [],
        "velocity_tracking_error_mean": [],
        "episode_length_mean": [],
    }
    kept_returns, kept_fell, ratios = [], [], []
    for record in records:
        for row in rows:
            cell = record_cell(record, row, family, spawn_steps, min_commanded_path)
            weight = cell["episodes"]
            for key in defined:
                if cell.get(key) is not None:
                    defined[key].extend([cell[key]] * weight)
            out["spawn_terminated"] += cell["spawn_terminated"]
            out["episodes"] += weight
            detail = record[f"{STRAT_PREFIX}row_{row}/episodes_detail"]
            picked = [i for i, value in enumerate(detail["family"]) if value == family]
            kept = [i for i in picked if detail["length"][i] > spawn_steps]
            kept_returns.extend(detail["return"][i] for i in kept)
            if detail.get("fell") is not None:
                kept_fell.extend(detail["fell"][i] for i in kept)
            ratios.extend(
                detail["command_progress"][i] / detail["commanded_path"][i]
                for i in kept
                if detail["commanded_path"][i] >= min_commanded_path
            )
    out["return_mean"] = (
        statistics.fmean(defined["return_mean"]) if defined["return_mean"] else None
    )
    out["fall_rate"] = (
        statistics.fmean(defined["fall_rate"]) if defined["fall_rate"] else None
    )
    out["command_progress_efficiency_mean"] = (
        statistics.fmean(defined["command_progress_efficiency_mean"])
        if defined["command_progress_efficiency_mean"]
        else None
    )
    out["velocity_tracking_error_mean"] = (
        statistics.fmean(defined["velocity_tracking_error_mean"])
        if defined["velocity_tracking_error_mean"]
        else None
    )
    out["return_excl_spawn"] = statistics.fmean(kept_returns) if kept_returns else None
    out["fall_rate_excl_spawn"] = statistics.fmean(kept_fell) if kept_fell else None
    out["command_progress_efficiency_excl_spawn"] = (
        statistics.fmean(ratios) if ratios else None
    )
    return out


def expert_solving(
    expert_cell: dict, cpe_threshold: float, fall_threshold: float
) -> bool | None:
    value = expert_cell.get("command_progress_efficiency_excl_spawn")
    falls = expert_cell.get("fall_rate_excl_spawn")
    if value is None or falls is None:
        return None
    return value >= cpe_threshold and falls <= fall_threshold


def build_ceiling(
    students,
    experts,
    families,
    rows,
    cpe_threshold,
    fall_threshold,
    spawn_steps,
    min_commanded_path,
    ppo=None,
):
    """Highest solved *evaluated* row, independent of the chart's row pooling.

    Students use the mean of seed CPE/fall means, matching the chart aggregates.
    The single-policy ppo arm pools its seed groups the same way when supplied.
    Missing or wholly spawn-terminated data cannot count as solved. A ceiling is
    the highest solved row, not a claim that every easier row is solved.
    """
    ceiling = {}
    suggestions = {}
    for sampler in SAMPLERS:
        ceiling[sampler] = {}
        for family in families:
            policies = (
                {"expert": [experts[REFERENCE_EXPERT]]}
                if REFERENCE_EXPERT in experts
                else {}
            )
            policies.update(
                {
                    key: [
                        r
                        for r in group["records"].values()
                        if r.get("sampler") == sampler
                    ]
                    for key, group in students.items()
                }
            )
            if ppo:
                policies["ppo"] = [
                    r
                    for group in ppo.values()
                    for r in group["records"].values()
                    if r.get("sampler") == sampler
                ]
            family_ceiling = {}
            for policy, records in policies.items():
                states = {}
                for row in rows:
                    cells = [
                        record_cell(r, row, family, spawn_steps, min_commanded_path)
                        for r in records
                        if row in r.get("rows", [])
                    ]
                    cpe = spread(
                        [c["command_progress_efficiency_excl_spawn"] for c in cells]
                    )
                    fall = spread([c["fall_rate_excl_spawn"] for c in cells])
                    states[str(row)] = expert_solving(
                        {
                            "command_progress_efficiency_excl_spawn": cpe["mean"],
                            "fall_rate_excl_spawn": fall["mean"],
                        },
                        cpe_threshold,
                        fall_threshold,
                    )
                solved = [row for row in rows if states[str(row)] is True]
                highest = max(solved) if solved else None
                family_ceiling[policy] = {
                    "row": highest,
                    "solved_rows": solved,
                    "solving": states,
                }
                if highest is None:
                    continue
                past = next((row for row in rows if row > highest), None)
                for row, reason in ((highest, "ceiling"), (past, "one past")):
                    if row is None:
                        continue
                    tile = suggestions.setdefault(
                        (family, row),
                        {
                            "family": family,
                            "row": row,
                            "clip": f"{family}:{row}:<clip-dir>",
                            "reasons": [],
                        },
                    )
                    tile["reasons"].append(
                        {"sampler": sampler, "policy": policy, "reason": reason}
                    )
            ceiling[sampler][family] = family_ceiling
    return ceiling, list(suggestions.values())


def default_groups(
    families: list[str], rows: list[int], row_groups: dict
) -> list[dict]:
    """Row groups per family: rough pools all rows (Chris, 2026-10-01) unless overridden."""
    groups = []
    for family in families:
        spec = row_groups.get(family, "all" if family == "rough" else "rows")
        if spec == "all":
            groups.append(
                {
                    "family": family,
                    "rows": list(rows),
                    "key": f"{family}/all",
                    "label": "all rows",
                }
            )
        elif spec == "rows":
            for row in rows:
                groups.append(
                    {
                        "family": family,
                        "rows": [row],
                        "key": f"{family}/{row}",
                        "label": f"row {row}",
                    }
                )
        else:
            picked = [int(r) for r in re.split(r"[,+]", spec)]
            groups.append(
                {
                    "family": family,
                    "rows": picked,
                    "key": f"{family}/{'_'.join(map(str, picked))}",
                    "label": f"rows {','.join(map(str, picked))}",
                }
            )
    return groups


def arm_spread(per_run: list[dict], *, solving: bool, reference: dict | None) -> dict:
    """One arm's cell entry: mean ± sd across its per-run pooled cells."""
    entry: dict = {
        "defined": {
            "return": spread([c["return_mean"] for c in per_run]),
            "cpe": spread([c["command_progress_efficiency_mean"] for c in per_run]),
            "fall": spread([c["fall_rate"] for c in per_run]),
        },
        "excl": {
            "return": spread([c["return_excl_spawn"] for c in per_run]),
            "cpe": spread(
                [c["command_progress_efficiency_excl_spawn"] for c in per_run]
            ),
            "fall": spread([c["fall_rate_excl_spawn"] for c in per_run]),
        },
        "spawn_terminated": [c["spawn_terminated"] for c in per_run],
    }
    if solving and reference is not None:
        entry["fraction"] = {
            "return": spread(
                [
                    (c["return_excl_spawn"] / reference["return_excl_spawn"])
                    if c["return_excl_spawn"] is not None
                    else float("nan")
                    for c in per_run
                ]
            ),
            "cpe": spread(
                [
                    (
                        c["command_progress_efficiency_excl_spawn"]
                        / reference["command_progress_efficiency_excl_spawn"]
                    )
                    if c["command_progress_efficiency_excl_spawn"] is not None
                    else float("nan")
                    for c in per_run
                ]
            ),
        }
    return entry


def build_experts(
    campaign: Path,
    families: list[str],
    row_groups_spec: dict,
    cpe_threshold: float,
    fall_threshold: float,
    spawn_steps: int,
    min_commanded_path: float,
    arm_labels: dict,
    checkpoint_t: int | None,
) -> dict | None:
    if campaign is None:
        return None
    records = load_stratified_records(campaign)
    students = group_students(records)
    experts = group_experts(records)
    ppo = group_ppo(records)
    # the run set is an explicit input: a campaign can carry extra student records
    # scored at other checkpoints (e.g. a peak-checkpoint rerun), which are not seeds
    dropped = []
    if checkpoint_t is not None:
        for key, group in students.items():
            for name, record in sorted(group["records"].items()):
                if record.get("transitions") not in (None, checkpoint_t):
                    dropped.append(name)
                    del group["records"][name]
    reference = experts.get("unclipped")
    rows = sorted(
        {row for record in records.values() for row in record.get("rows", [])}
    )
    groups = default_groups(families, rows, row_groups_spec)
    arms = {}
    for key, group in students.items():
        arms[key] = {
            "label": arm_labels.get(key, default_arm_label(group["lambda"])),
            "lambda": group["lambda"],
        }
    if ppo:
        arms["ppo"] = {"label": "PPO (single policy)"}
    sensitivity_pairs = [
        (cpe, fall)
        for cpe in (0.4, cpe_threshold, 0.6)
        for fall in (0.1, fall_threshold, 0.3)
    ]
    cells = {}
    for sampler in SAMPLERS:
        sampler_records = {
            key: [
                r for name, r in group["records"].items() if r.get("sampler") == sampler
            ]
            for key, group in students.items()
        }
        for spec in groups:
            entry: dict = {
                "family": spec["family"],
                "rows": spec["rows"],
                "label": spec["label"],
                "arms": {},
                "experts": {},
            }
            for mode, record in experts.items():
                cell = pooled_cell(
                    [record],
                    spec["rows"],
                    spec["family"],
                    spawn_steps,
                    min_commanded_path,
                )
                entry["experts"][mode] = cell
            ref_cell = None
            if reference is not None:
                ref_cell = pooled_cell(
                    [reference],
                    spec["rows"],
                    spec["family"],
                    spawn_steps,
                    min_commanded_path,
                )
                entry["expert_solving"] = expert_solving(
                    ref_cell, cpe_threshold, fall_threshold
                )
            for key, recs in sampler_records.items():
                if not recs:
                    continue
                per_run = [
                    pooled_cell(
                        [r],
                        spec["rows"],
                        spec["family"],
                        spawn_steps,
                        min_commanded_path,
                    )
                    for r in recs
                ]
                entry["arms"][key] = arm_spread(
                    per_run,
                    solving=bool(entry.get("expert_solving")),
                    reference=ref_cell,
                )
            ppo_cells = [
                pooled_cell(
                    list(group["records"].values()),
                    spec["rows"],
                    spec["family"],
                    spawn_steps,
                    min_commanded_path,
                )
                for group in ppo.values()
                if any(r.get("sampler") == sampler for r in group["records"].values())
            ]
            if ppo_cells:
                entry["arms"]["ppo"] = arm_spread(
                    ppo_cells,
                    solving=bool(entry.get("expert_solving")),
                    reference=ref_cell,
                )
            cells[f"{sampler}/{spec['key']}"] = entry
    sensitivity = {}
    if reference is not None:
        for cpe, fall in sorted(set(sensitivity_pairs)):
            flagged = [
                f"{spec['family']}/{spec['label'].replace(' ', '_')}"
                for spec in groups
                if expert_solving(
                    pooled_cell(
                        [reference],
                        spec["rows"],
                        spec["family"],
                        spawn_steps,
                        min_commanded_path,
                    ),
                    cpe,
                    fall,
                )
                is False
            ]
            sensitivity[f"cpe>={cpe:g},fall<={fall:g}"] = flagged
    transitions = sorted(
        {
            r.get("transitions")
            for r in records.values()
            if r.get("policy") == "student" and r.get("transitions")
        }
    )
    # episodes per (family, row) straight from a by_family cell; the record's own
    # episodes_per_row field is a per-family total on this protocol
    episodes_per_row = None
    for record in records.values():
        row_key = f"{STRAT_PREFIX}row_{(record.get('rows') or [0])[0]}/by_family"
        by_family = record.get(row_key) or {}
        for cell in by_family.values():
            if cell.get("episodes") is not None:
                episodes_per_row = cell["episodes"]
                break
        if episodes_per_row is not None:
            break
    ceiling, suggested_clips = build_ceiling(
        students,
        experts,
        families,
        rows,
        cpe_threshold,
        fall_threshold,
        spawn_steps,
        min_commanded_path,
        ppo=ppo,
    )
    return {
        "ceiling": ceiling,
        "suggested_clips": suggested_clips,
        "campaign": {"slug": campaign.name, "path": str(campaign)},
        "arms": arms,
        "dropped_records": dropped,
        "experts": {
            mode: {"label": f"PPO experts (oracle router, {mode})"} for mode in experts
        },
        "reference_expert": REFERENCE_EXPERT if reference is not None else None,
        "families": list(families),
        "groups": groups,
        "rows": rows,
        "rule": {
            "expert_solving": (
                f"unclipped expert command_progress_efficiency >= {cpe_threshold:g} "
                f"and fall_rate <= {fall_threshold:g}, both over episodes longer than "
                f"{spawn_steps} steps"
            ),
            "cpe_threshold": cpe_threshold,
            "fall_threshold": fall_threshold,
            "spawn_steps": spawn_steps,
            "min_commanded_path_m": min_commanded_path,
        },
        "cells": cells,
        "sensitivity": sensitivity,
        "checkpoint_transitions": transitions,
        "episodes_per_row": episodes_per_row,
    }


# ---------------------------------------------------------------- clips


def build_clips(
    clip_specs: list[dict], experts: dict | None
) -> tuple[list[dict], list[str]]:
    """Explicit clip list (control-plane follow-up, 2026-10-01): every grid row comes
    from a ``--clip FAMILY:ROW:DIR`` input, in the order given. A cell needs all three
    student-facing policies; anything less is reported as skipped, never half-shown."""
    if not clip_specs:
        return [], []
    clip_cells, skipped = [], []

    def solved_for(family: str, row: int):
        if experts is None:
            return None
        if "ceiling" in experts:
            return (
                experts["ceiling"]
                .get("ode", {})
                .get(family, {})
                .get("expert", {})
                .get("solving", {})
                .get(str(row))
            )
        for spec in experts["groups"]:
            if spec["family"] == family and row in spec["rows"]:
                cell = experts["cells"].get(f"ode/{spec['key']}")
                if cell is not None:
                    return cell.get("expert_solving")
        return None

    for spec in clip_specs:
        family, row, clip_dir = spec["family"], spec["row"], spec["dir"]
        found = {}
        for token in ("expert", "expert-box", "control", "kd"):
            candidate = clip_dir / f"{family}-row{row}-{token}.mp4"
            if candidate.exists():
                found[token] = str(candidate)
        if not {"expert", "control", "kd"} <= set(found):
            skipped.append(f"{family} row {row} ({clip_dir})")
            continue
        clip_cells.append(
            {
                "family": family,
                "rows": [row],
                "label": f"{family} · row {row}",
                "solved": solved_for(family, row),
                "clips": found,
            }
        )
    return clip_cells, skipped


# ---------------------------------------------------------------- main


# EF6b: managed checkpoint grids enter the brief through the analysis reader,
# which verifies every cell (V001) and builds the same row/aggregate lines as
# the managed_grid_tables analysis. No second reduction lives here.
MANAGED_BRIEF_METRICS = (
    "task_return_v1",
    "survived_to_horizon_v1",
    "fall_v1",
    "tracking_xy_v1",
    "travel_v1/path_length",
    "travel_v1/command_progress_efficiency",
)


def build_managed(manifest: Path | None) -> dict | None:
    """Verified managed-grid tables for every managed_grid source in `manifest`."""
    if manifest is None:
        return None
    from scaldp.analysis.adapters import read_source
    from scaldp.analysis.analyses.managed_grid_tables import (
        aggregate_lines,
        row_lines,
    )
    from scaldp.analysis.selector import load_manifest, resolve_record

    selection = load_manifest(manifest)
    runs = []
    for record in selection.runs:
        resolve_record(record, selection.input_roots)
        for source in record.sources:
            if source.kind != "managed_grid":
                continue
            asset = read_source(source, record).typed_assets["managed_grid"]
            final = max(asset["grid"]["checkpoints"])
            runs.append(
                {
                    "run_id": record.run_id,
                    "label": record.label,
                    "source_id": source.source_id,
                    "policy_profile": record.policy_profile,
                    "env_profile": record.env_profile,
                    "training": asset["training"],
                    "grid": asset["grid"],
                    "final_transitions": final,
                    "aggregate": aggregate_lines(record, source, asset),
                    "rows": [
                        line
                        for line in row_lines(record, source, asset)
                        if line["transitions"] == final
                    ],
                }
            )
    if not runs:
        raise SystemExit(f"{manifest}: no managed_grid source")
    return {
        "manifest": str(manifest),
        "metrics": list(MANAGED_BRIEF_METRICS),
        "estimate": "declared row weights over the condition's declared rows",
        "uncertainty": "per-row evaluator trial CI; trial uncertainty only",
        "runs": runs,
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Build one brief-data.json for the supervisor-brief generator"
    )
    parser.add_argument(
        "--train-campaign",
        action="append",
        default=[],
        type=Path,
        help="training campaign dir under logs/kit (repeatable)",
    )
    parser.add_argument(
        "--eval-campaign",
        type=Path,
        default=None,
        help="stratified eval campaign dir under logs/kit",
    )
    parser.add_argument(
        "--clip",
        action="append",
        default=[],
        dest="clips",
        metavar="FAMILY:ROW:DIR",
        help="clip cell for the grid, in order (repeatable), e.g. "
        "stairs:3:logs/kit/<clip-campaign>/clips",
    )
    parser.add_argument(
        "--checkpoint-T",
        type=int,
        default=None,
        help="checkpoint transitions the brief headlines (e.g. 144179200)",
    )
    parser.add_argument(
        "--arm-label",
        action="append",
        default=[],
        help="ARM=LABEL, e.g. kd0.01=KD λ 0.01",
    )
    parser.add_argument("--families", default=",".join(DEFAULT_FAMILIES))
    parser.add_argument(
        "--family-block",
        type=int,
        default=25,
        help="envs per family in the training eval (family = env_id // block)",
    )
    parser.add_argument(
        "--row-group",
        action="append",
        default=[],
        help="FAMILY=all|rows|0,6 — row grouping per family; default: rough=all, others rows",
    )
    parser.add_argument("--cpe-threshold", type=float, default=0.5)
    parser.add_argument("--fall-threshold", type=float, default=0.2)
    parser.add_argument(
        "--spawn-steps",
        type=int,
        default=2,
        help="episodes ending at or before this step are spawn-terminated (H-E59)",
    )
    parser.add_argument("--min-commanded-path", type=float, default=1e-3)
    parser.add_argument("--eta-key", default="trudi/eta_bound/eta_max")
    parser.add_argument(
        "--eta-bound",
        type=float,
        default=1.25,
        help="eta clamp bound for the chart line (not in resolved_config)",
    )
    parser.add_argument(
        "--fraction-domain",
        default="0.6,1.1",
        help="x domain of the fraction-of-expert charts, expanded if data falls outside",
    )
    parser.add_argument(
        "--managed-runs",
        type=Path,
        default=None,
        help="analysis-runs/v1 manifest whose managed_grid sources add a verified "
        "managed-evaluation section (EF6b)",
    )
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    families = [f.strip() for f in args.families.split(",") if f.strip()]
    arm_labels = {}
    for item in args.arm_label:
        key, _, label = item.partition("=")
        arm_labels[key.strip()] = label.strip()
    row_groups = {}
    for item in args.row_group:
        family, _, spec = item.partition("=")
        row_groups[family.strip()] = spec.strip()
    if args.checkpoint_T is None and args.train_campaign:
        parser_error = (
            "--checkpoint-T is required with --train-campaign "
            "(choosing the run set is an explicit input, never resolved)"
        )
        print(parser_error, file=sys.stderr)
        return 2

    training = build_training(
        args.train_campaign,
        families,
        args.family_block,
        args.checkpoint_T,
        args.eta_key,
        arm_labels,
    )
    if training:
        training["eta"][args.eta_key]["bound"] = args.eta_bound
    experts = build_experts(
        args.eval_campaign,
        families,
        row_groups,
        args.cpe_threshold,
        args.fall_threshold,
        args.spawn_steps,
        args.min_commanded_path,
        arm_labels,
        args.checkpoint_T,
    )
    clip_specs = []
    for item in args.clips:
        family, _, row = item.partition(":")
        row_s, _, clip_dir = row.partition(":")
        if not (family and row_s and clip_dir):
            print(f"--clip expects FAMILY:ROW:DIR, got {item!r}", file=sys.stderr)
            return 2
        clip_specs.append(
            {"family": family.strip(), "row": int(row_s), "dir": Path(clip_dir.strip())}
        )
    clip_cells, clips_skipped = build_clips(clip_specs, experts)
    lo, hi = (float(x) for x in args.fraction_domain.split(","))
    data = {
        "meta": {
            "generated": __import__("datetime")
            .datetime.now()
            .astimezone()
            .isoformat(timespec="seconds"),
            "generator": "scripts/brief/extract.py",
            "standards": {
                "logging": "scaldp/docs/reference/logging-authority.md (v2 key names)",
                "run_naming": "scaldp/docs/reference/run-naming-convention.md §4.1",
            },
            "params": {
                "families": families,
                "family_block": args.family_block,
                "row_groups": {
                    g["family"]: ("all" if len(g["rows"]) > 1 else "rows")
                    for g in (experts or {}).get("groups", [])
                },
                "eta_key": args.eta_key,
                "eta_bound": args.eta_bound,
                "fraction_domain": [lo, hi],
                "clips": [f"{s['family']}:{s['row']}:{s['dir']}" for s in clip_specs],
            },
        },
        "training": training,
        "experts": experts,
        "clips": clip_cells,
        "clips_skipped": clips_skipped,
    }
    managed = build_managed(args.managed_runs)
    if managed is not None:
        data["managed"] = managed
    if experts and training:
        data["meta"]["params"]["checkpoint_T_matches_eval"] = (
            training["checkpoint_T"] in experts["checkpoint_transitions"]
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    n_arms = len((training or {}).get("arms", {})) or len(
        (experts or {}).get("arms", {})
    )
    print(
        f"wrote {args.out}: training={'yes' if training else 'no'} "
        f"experts={'yes' if experts else 'no'} clips={len(data['clips'])} arms={n_arms}"
        + (f" managed={len(managed['runs'])}" if managed else "")
    )
    if experts:
        for sampler, families_ceiling in experts["ceiling"].items():
            for family, policies in families_ceiling.items():
                values = ", ".join(
                    f"{policy}={value['row'] if value['row'] is not None else 'none'}"
                    for policy, value in policies.items()
                )
                print(f"ceiling {sampler}/{family}: {values}")
        clips = " ".join(
            f"--clip {tile['clip']}" for tile in experts["suggested_clips"]
        )
        print(f"suggested clips (replace <clip-dir>): {clips or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
