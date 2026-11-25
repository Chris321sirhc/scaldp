"""Shared fixture builders for the brief-generator tests.

Every scenario builds its own tiny campaign tree in a temp dir: the fixtures
mirror the real record shapes (evaluation JSON, metrics.jsonl with
trudi/eta_bound keys, routed_stratified_v2 records) at toy scale.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

FAMILIES = ("alpha", "beta")
ROWS = (0, 3)


def write_training_run(
    root: Path,
    name: str,
    lam: float,
    seed: int,
    checkpoints: list[int],
    returns: dict[int, float],
    eta_final: float,
    eta_rise: bool = True,
    kd_rows: bool = False,
    tad_final: float | None = None,
) -> Path:
    run = root / name
    run.mkdir(parents=True)
    config = {
        "seed": seed,
        "run_labels": {"kd_lambda": lam},
        "training": {"total_transitions": max(checkpoints) + 1_000_000},
        "diffusion": {"eta_min": 1e-4},
    }
    (run / "resolved_config.yaml").write_text(yaml.safe_dump(config))
    for i, t in enumerate(checkpoints):
        detail = {
            "env_id": list(range(4)),
            "fell": [0, 0, 0, 0],
            "length": [10, 10, 10, 10],
            "return": [returns[t], returns[t] - 1, returns[t] + 1, returns[t]],
            "terminated": [False] * 4,
            "truncated": [False] * 4,
            "velocity_error_xy": [0.1] * 4,
            "velocity_error_yaw": [0.2] * 4,
        }
        eva = {
            "evaluation_config": "play",
            "return_mean": returns[t],
            "return_std": 1.0,
            "fall_rate": 0.0,
            "velocity_tracking_error_mean": 0.1,
            "velocity_tracking_error_yaw_mean": 0.2,
            "episodes": 4,
            "episodes_detail": detail,
            "wandb_run_id": f"wandb-{name}-{t}",
        }
        if tad_final is not None:
            eva["teacher_action_distance_mean"] = tad_final
            eva["teacher_action_distance_mean/alpha"] = tad_final / 2
        sde_detail = dict(detail)
        sde_detail["return"] = [v - 5 for v in detail["return"]]
        sde = dict(eva)
        sde["return_mean"] = returns[t] - 5
        sde["episodes_detail"] = sde_detail
        eva["sde_evaluation"] = sde
        (run / f"evaluation_{t}.json").write_text(json.dumps(eva))
    rows = []
    for it in range(1, 4):
        row = {
            "iteration": it,
            "transitions": it * 1_000_000,
            "trudi/eta_max": eta_final,
            "trudi/eta_min": 1e-4,
            "trudi/eta_bound/eta_max": eta_final,
            "trudi/eta_bound/eta_raw_max": eta_final,
            "trudi/eta_bound/eta_min": 1e-4,
            "trudi/eta_bound/at_max_fraction": 1.0 if (eta_rise and it == 3) else 0.0,
            "trudi/eta_bound/at_min_fraction": 0.0,
        }
        if kd_rows:
            grad = "trudi/teacher/guided_kd/grad/"
            row.update(
                {
                    grad + "kd_share_postclip": 0.1 * it,
                    grad + "q_share_postclip": 0.2,
                    grad + "cosine_q_kd": -0.8,
                    grad + "cancellation_ratio": 0.1,
                    grad + "kd_norm_preclip": 3.0,
                    grad + "q_norm_preclip": 5.0,
                }
            )
        rows.append(row)
    (run / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return run


def stratified_record(
    root: Path,
    name: str,
    *,
    policy: str,
    sampler: str,
    lam: float,
    seed: int,
    rows: list[int],
    by_family: dict,
    detail_by_row: dict,
    transitions: int | None = None,
    mode: str | None = None,
) -> Path:
    record: dict = {
        "evaluation_config": "routed_stratified_v2",
        "policy": policy,
        "sampler": sampler,
        "kd_lambda": lam,
        "training_seed": seed,
        "rows": list(rows),
        "transitions": transitions,
    }
    if mode:
        record["expert_action_mode"] = mode
    for row in rows:
        record[f"routed_stratified_v2/row_{row}/by_family"] = by_family[row]
        record[f"routed_stratified_v2/row_{row}/episodes_detail"] = detail_by_row[row]
        record[f"routed_stratified_v2/row_{row}/condition_fingerprint"] = "fp"
    path = root / f"{name}.json"
    path.write_text(json.dumps(record))
    return path


def student_stratified(
    root: Path,
    name: str,
    sampler: str,
    lam: float,
    seed: int,
    returns: dict[int, dict[str, float]],
    spawn_row: int | None = None,
    transitions: int | None = 144_179_200,
) -> Path:
    """One student record: return and CPE per family at each row, optional spawn
    artifact (episodes ending at step 1 on ``spawn_row`` of family alpha)."""
    by_family, detail_by_row = {}, {}
    for row in ROWS:
        cells, detail = (
            {},
            {
                "family": [],
                "length": [],
                "return": [],
                "fell": [],
                "command_progress": [],
                "commanded_path": [],
            },
        )
        for fam in FAMILIES:
            ret = returns[row][fam]
            cells[fam] = {
                "return_mean": ret,
                "fall_rate": 0.0,
                "command_progress_efficiency_mean": ret / 100,
                "velocity_tracking_error_mean": 0.1,
                "episode_length_mean": 10.0,
                "episodes": 2,
            }
            # two episodes per family: env 0 progress = ret/100, env 1 progress = ret/100 - 0.02
            for env, (progress, path_m) in enumerate(
                [(ret / 100, 100.0), (ret / 100 - 0.02, 100.0)]
            ):
                length = 1 if (spawn_row == row and fam == "alpha" and env == 0) else 10
                detail["family"].append(fam)
                detail["length"].append(length)
                detail["return"].append(ret if env == 0 else ret - 0.5)
                detail["fell"].append(0)
                detail["command_progress"].append(progress * (1 if length > 1 else 0))
                detail["commanded_path"].append(path_m)
        by_family[row] = cells
        detail_by_row[row] = detail
    return stratified_record(
        root,
        name,
        policy="student",
        sampler=sampler,
        lam=lam,
        seed=seed,
        rows=list(ROWS),
        by_family=by_family,
        detail_by_row=detail_by_row,
        transitions=transitions,
    )


def expert_stratified(
    root: Path, mode: str, cpe: float, cpe_beta: float = 0.3, fall: float = 0.0
) -> Path:
    """One expert record solving alpha (CPE >= 0.5) and not solving beta (CPE < 0.5)."""
    by_family, detail_by_row = {}, {}
    for row in ROWS:
        cells, detail = (
            {},
            {
                "family": [],
                "length": [],
                "return": [],
                "fell": [],
                "command_progress": [],
                "commanded_path": [],
            },
        )
        for fam, fam_cpe in (("alpha", cpe), ("beta", cpe_beta)):
            cells[fam] = {
                "return_mean": 100 * fam_cpe,
                "fall_rate": fall,
                "command_progress_efficiency_mean": fam_cpe,
                "velocity_tracking_error_mean": 0.1,
                "episode_length_mean": 10.0,
                "episodes": 2,
            }
            for env in range(2):
                detail["family"].append(fam)
                detail["length"].append(10)
                detail["return"].append(100 * fam_cpe)
                detail["fell"].append(0)
                detail["command_progress"].append(fam_cpe * 100)
                detail["commanded_path"].append(100.0)
        by_family[row] = cells
        detail_by_row[row] = detail
    return stratified_record(
        root,
        f"experts-{mode}",
        policy="oracle_router_experts",
        sampler="ode",
        lam=0.0,
        seed=0,
        rows=list(ROWS),
        by_family=by_family,
        detail_by_row=detail_by_row,
        transitions=0,
        mode=mode,
    )


def ppo_stratified(
    root: Path, seed: int, alpha_cpe: float, cpe_beta: float = 0.3, fall: float = 0.0
) -> Path:
    """One single-PPO record (policy 'ppo'), same cell shapes as a student's.

    The evaluator records the run's params/agent.yaml seed in `training_seed`
    and refuses to run without it, so these fixtures always carry an integer.
    """
    by_family, detail_by_row = {}, {}
    for row in ROWS:
        cells, detail = (
            {},
            {
                "family": [],
                "length": [],
                "return": [],
                "fell": [],
                "command_progress": [],
                "commanded_path": [],
            },
        )
        for fam, fam_cpe in (("alpha", alpha_cpe), ("beta", cpe_beta)):
            cells[fam] = {
                "return_mean": 100 * fam_cpe,
                "fall_rate": fall,
                "command_progress_efficiency_mean": fam_cpe,
                "velocity_tracking_error_mean": 0.1,
                "episode_length_mean": 10.0,
                "episodes": 2,
            }
            for env in range(2):
                detail["family"].append(fam)
                detail["length"].append(10)
                detail["return"].append(100 * fam_cpe)
                detail["fell"].append(0)
                detail["command_progress"].append(fam_cpe * 100)
                detail["commanded_path"].append(100.0)
        by_family[row] = cells
        detail_by_row[row] = detail
    return stratified_record(
        root,
        f"ppo-s{seed}",
        policy="ppo",
        sampler="ode",
        lam=0.0,
        seed=seed,
        rows=list(ROWS),
        by_family=by_family,
        detail_by_row=detail_by_row,
        transitions=0,
    )


def build_brief_data(temp: Path) -> Path:
    """Full toy scenario: two training campaigns' worth of runs, a stratified eval
    campaign with a peak-checkout record and clips; writes brief-data.json."""
    import scripts.brief.extract as extract

    train = temp / "kit" / "2026-10-01-train"
    ev = temp / "kit" / "2026-10-01-eval"
    train.mkdir(parents=True)
    ev.mkdir(parents=True)
    checkpoints = [13_107_200, 144_179_200]
    write_training_run(
        train,
        "run.kd0p01-s0",
        0.01,
        0,
        checkpoints,
        {checkpoints[0]: 30.0, checkpoints[1]: 50.0},
        eta_final=1.0,
        kd_rows=True,
        tad_final=0.02,
    )
    write_training_run(
        train,
        "run.kd0p01-s1",
        0.01,
        1,
        checkpoints,
        {checkpoints[0]: 32.0, checkpoints[1]: 52.0},
        eta_final=1.1,
        kd_rows=True,
        tad_final=0.03,
    )
    write_training_run(
        train,
        "run.control-s0",
        0.0,
        0,
        checkpoints,
        {checkpoints[0]: 20.0, checkpoints[1]: 45.0},
        eta_final=0.5,
        tad_final=0.07,
    )
    student_stratified(
        ev,
        "kd-s0-ode",
        "ode",
        0.01,
        0,
        {0: {"alpha": 60.0, "beta": 40.0}, 3: {"alpha": 80.0, "beta": 30.0}},
        spawn_row=3,
    )
    student_stratified(
        ev,
        "kd-s0-sde",
        "sde",
        0.01,
        0,
        {0: {"alpha": 55.0, "beta": 35.0}, 3: {"alpha": 75.0, "beta": 25.0}},
    )
    student_stratified(
        ev,
        "control-s0-ode",
        "ode",
        0.0,
        0,
        {0: {"alpha": 50.0, "beta": 45.0}, 3: {"alpha": 70.0, "beta": 20.0}},
    )
    student_stratified(
        ev,
        "control-s0-ode-peak104857600",
        "ode",
        0.0,
        0,
        {0: {"alpha": 99.0, "beta": 99.0}, 3: {"alpha": 99.0, "beta": 99.0}},
        transitions=104_857_600,
    )
    expert_stratified(ev, "unclipped", cpe=0.7)
    expert_stratified(ev, "box", cpe=0.68)
    clips = ev / "clips"
    clips.mkdir()
    for token in ("expert", "control", "kd"):
        (clips / f"alpha-row0-{token}.mp4").write_bytes(b"0")
    out = temp / "brief-data.json"
    rc = extract.main(
        [
            "--train-campaign",
            str(train),
            "--eval-campaign",
            str(ev),
            "--checkpoint-T",
            "144179200",
            "--families",
            "alpha,beta",
            "--family-block",
            "2",
            "--row-group",
            "alpha=all",
            "--eta-bound",
            "1.25",
            "--clip",
            f"alpha:0:{clips}",
            "--out",
            str(out),
        ]
    )
    assert rc == 0, "fixture extraction failed"
    return out


def build_four_arm_data(temp: Path) -> Path:
    """Two campaigns, four shuffled lambdas, both samplers and pooled rough."""
    from scripts.brief.extract import main as extract_main

    train = temp / "train"
    extra = temp / "sweep"
    ev = temp / "eval"
    train.mkdir(parents=True)
    extra.mkdir()
    ev.mkdir()
    checkpoints = [13_107_200, 144_179_200]
    # Deliberately write in a different order from the colour ramp.
    for lam in (0.02, 0, 0.01, 0.005):
        root = train if lam in (0, 0.01) else extra
        ret = 45 + lam * 100
        write_training_run(
            root,
            f"run-{lam}",
            lam,
            0,
            checkpoints,
            {checkpoints[0]: ret - 10, checkpoints[1]: ret},
            0.5 + lam * 20,
        )
        for sampler in ("ode", "sde"):
            path = student_stratified(
                ev,
                f"{lam}-{sampler}",
                sampler,
                lam,
                0,
                {0: {"alpha": ret, "beta": ret}, 3: {"alpha": ret, "beta": ret}},
            )
            record = json.loads(path.read_text())
            for row in ROWS:
                prefix = f"routed_stratified_v2/row_{row}/"
                detail = record[prefix + "episodes_detail"]
                # Control solves row 0 only; high lambda solves both rows.
                cpe = 0.6 if (row == 0 or lam >= 0.01) else 0.3
                detail["command_progress"] = [100 * cpe] * 4
                detail["family"] = [
                    "rough" if f == "beta" else f for f in detail["family"]
                ]
                by_family = record[prefix + "by_family"]
                by_family["rough"] = by_family.pop("beta")
            path.write_text(json.dumps(record))
    path = expert_stratified(ev, "unclipped", 0.7, cpe_beta=0.7)
    record = json.loads(path.read_text())
    for row in ROWS:
        prefix = f"routed_stratified_v2/row_{row}/"
        detail = record[prefix + "episodes_detail"]
        detail["family"] = ["rough" if f == "beta" else f for f in detail["family"]]
        record[prefix + "by_family"]["rough"] = record[prefix + "by_family"].pop("beta")
        # Expert alpha ceiling 0; rough ceiling 3.
        if row == 3:
            detail["command_progress"][:2] = [30, 30]
    path.write_text(json.dumps(record))
    out = temp / "four-arm-data.json"
    assert (
        extract_main(
            [
                "--train-campaign",
                str(train),
                "--train-campaign",
                str(extra),
                "--eval-campaign",
                str(ev),
                "--checkpoint-T",
                str(checkpoints[-1]),
                "--families",
                "alpha,rough",
                "--family-block",
                "2",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    return out
