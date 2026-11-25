#!/usr/bin/env python3
"""Run bounded real-GPU logging smokes inside the offline mjlab container.

Mount the repository and teacher artifacts, set WANDB_MODE=offline, and run
with --network none. Outputs and generated overlays stay under --out.
"""

from __future__ import annotations
import argparse
import json
import shutil
import re
import subprocess
import sys
import uuid
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[3]

from scaldp.runs.logging_contract import Context, assert_keys, environment_keys


def check_run(
    directory: Path, family: str, profile: str = "g1", *, require_events: bool = True
) -> dict:
    """Check observed emission shapes against the finite checked-in manifests."""
    stamp = json.loads((directory / "logging.json").read_text())
    rows = [
        json.loads(line)
        for line in (directory / "metrics.jsonl").read_text().splitlines()
    ]
    manifest = {
        "ppo": "ppo",
        "base": "l1-trudi-base",
        "student": "l2-trudi-student",
        "candidate": "l2-candidate-a",
        "candidate-gaussian": "l2-candidate-a-gaussian",
    }[family]
    gaussian = family == "candidate-gaussian"
    if family == "ppo":
        updates = {}
        media = []
        for row in rows:
            if "video" in row:
                media.append(row)
            else:
                updates.setdefault((row["iteration"], row["transitions"]), {}).update(
                    row
                )
        rows = list(updates.values()) + media
    config = (
        yaml.safe_load((directory / "resolved_config.yaml").read_text())
        if (directory / "resolved_config.yaml").exists()
        else {}
    )
    parameters = ()
    if family in ("candidate", "candidate-gaussian"):
        from scaldp.trainers.base import create_base_trainer

        parameters = tuple(
            name
            for name, _ in create_base_trainer(
                config, 2, "cpu"
            ).actor.named_parameters()
        )
    events = {}
    for row in rows:
        assert isinstance(row["iteration"], int) and row["iteration"] >= 0, row
        assert isinstance(row["transitions"], int) and row["transitions"] >= 0, row
        if "Perf/total_fps" in row:
            families = (
                ("stairs", "slopes", "rough", "waves")
                if family in ("candidate", "candidate-gaussian")
                else ("stairs",)
            )
            valid = tuple(
                f for f in families if f"trudi/teacher/{f}/action_abs_mean" in row
            )
            # The config gives finite joint/timestep domains for guided diagnostics.
            config = (
                yaml.safe_load((directory / "resolved_config.yaml").read_text())
                if (directory / "resolved_config.yaml").exists()
                else {}
            )
            teacher = (config.get("guided_distillation") or {}).get("teacher", {})
            guided_enabled = (
                family in ("candidate", "candidate-gaussian")
                and float((config.get("guided_distillation") or {}).get("lambda", 0))
                > 0
            )
            ctx = Context(
                families=families,
                valid_families=valid,
                active_families=tuple(
                    f
                    for f in valid
                    if row.get(f"trudi/teacher/family/{f}/guided_kd/active_rows", 1) > 0
                ),
                visited_families=valid,
                joints=tuple(teacher.get("joint_order", ())),
                timesteps=tuple(
                    range(1, int(config.get("diffusion", {}).get("steps", 8)) + 1)
                ),
                actor_parameters=parameters,
                # H-E70: the Gaussian actor reports sigma extrema, never eta.
                actor_has_eta=not gaussian,
                actor_has_sigma=gaussian,
                # Completion rows require these keys in the manifest's
                # conditional groups; other rows may emit them sparsely.
                env_keys=tuple(
                    key
                    for key in environment_keys(
                        profile, support_bounded=family != "ppo"
                    )
                    if "Train/mean_reward" not in row
                    or key
                    not in {
                        "Episode_Metrics/action_abs_mean",
                        "Episode_Metrics/action_nominal_exceedance",
                        "Episode_Metrics/action_saturation",
                    }
                ),
                guided_kd_enabled=guided_enabled,
                support_bounded=family != "ppo",
                episode_history="Train/mean_reward" in row,
                rollout_completions="Train/mean_reward" in row,
                allow_empty=(
                    "actor_parameter",
                    "valid_family",
                    "active_family",
                    "visited_family",
                ),
            )
            if family == "candidate" and not guided_enabled:
                comparison_keys = {
                    "trudi/eta_min",
                    "trudi/eta_max",
                    "trudi/a_min",
                    "Train/mean_reward",
                    "trudi/eta_bound/at_max_fraction",
                    "trudi/eta_bound/at_min_fraction",
                    "trudi/eta_bound/eta_min",
                    "trudi/eta_bound/eta_max",
                    "trudi/eta_bound/eta_raw_max",
                }
                assert comparison_keys <= row.keys(), (
                    f"zero-KD comparison keys missing: {sorted(comparison_keys - row.keys())}"
                )
            assert_keys(
                row,
                manifest,
                context=ctx,
                diagnostics=("eta_bound", "guided")
                if guided_enabled
                else ("eta_bound",)
                if family != "ppo"
                else (),
            )
            event = "update"
        elif "video" in row:
            assert_keys(row, manifest, "video")
            event = "video"
        elif "media/clip" in row:
            assert_keys(row, manifest, "clip")
            event = "clip"
        elif "media/clip_perturbed" in row:
            assert_keys(row, manifest, "clip_perturbed")
            event = "clip_perturbed"
        elif "media/clip_attempts" in row:
            assert_keys(row, manifest, "clip_status")
            event = "clip_status"
        elif "trudi/diag/evaluation_status/attempts" in row:
            assert_keys(row, manifest, "evaluation_status")
            event = "evaluation_status"
        elif any(key.startswith("eval/") for key in row):
            if any(key.startswith("eval/slice/") for key in row):
                assert_keys(
                    row, manifest, "slice" if family == "student" else "eval_slice"
                )
                event = "evaluation"
            else:
                conditions = tuple(
                    c
                    for c in ("play", "bridge", "sde")
                    if any(key.startswith(f"eval/{c}/") for key in row)
                )
                zero = (
                    any(row.get(f"eval/{c}/episodes") == 0 for c in conditions)
                    if conditions
                    else row.get("eval/episodes") == 0
                )
                kind = ("eval_zero_" if zero else "eval_") + (
                    "multi" if conditions else "single"
                )
                assert_keys(row, manifest, kind, context=Context(conditions=conditions))
                event = "evaluation"
        elif family in ("candidate", "candidate-gaussian"):
            assert_keys(
                row,
                manifest,
                "eval_guided",
                context=Context(families=("stairs", "slopes", "rough", "waves")),
            )
            event = "guided_evaluation"
        else:
            raise AssertionError(f"unclassified emission: {row}")
        events[event] = events.get(event, 0) + 1
    assert events.get("update", 0) >= 2, events
    assert stamp["video"]["enabled"] == ("video" in events), events
    if family == "ppo":
        assert stamp["eval"]["enabled"] is False and stamp["eval"]["reason"]
        assert stamp["checkpoint"]["resolved_interval_iterations"] > 0
    if family != "ppo":
        if require_events:
            assert events.get("evaluation") and events.get("clip_status"), events
            assert events.get("clip") and events.get("clip_perturbed"), events
        if (
            family in ("candidate", "candidate-gaussian")
            and float((config.get("guided_distillation") or {}).get("lambda", 0)) == 0
        ):
            assert events.get("evaluation"), (
                "zero-KD arm has no registry evaluation rows"
            )
        assert (directory / "model_final.pt").exists()
    return {
        "family": family,
        "directory": str(directory),
        "events": events,
        "rows": len(rows),
        "logging": stamp,
    }


def check_history(work: Path, run: Path) -> dict:
    from wandb.sdk.internal.datastore import DataStore
    from wandb.proto import wandb_internal_pb2

    log = (work / "stdout.log").read_text()
    match = re.search(r"Run data is saved locally in (.+)", log)
    if not match:
        raise AssertionError("offline SDK store path absent from stdout")
    source = Path(match.group(1).strip())
    target = work / "wandb-store"
    if not target.exists():
        shutil.copytree(source, target, ignore_dangling_symlinks=True)
    store = DataStore()
    store.open_for_scan(str(next(target.glob("*.wandb"))))
    rows = []
    try:
        while (blob := store.scan_data()) is not None:
            record = wandb_internal_pb2.Record()
            record.ParseFromString(blob)
            if record.HasField("history"):
                rows.append(
                    {
                        item.key or ".".join(item.nested_key): json.loads(
                            item.value_json
                        )
                        for item in record.history.item
                    }
                )
    finally:
        store.close()
    assert rows and [row["_step"] for row in rows] == list(range(len(rows)))
    mirror = [
        json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()
    ]
    expected = {(row["iteration"], row["transitions"]) for row in mirror}
    for row in rows:
        assert (row["iteration"], row["transitions"]) in expected, row
    for key in ("video", "media/clip", "media/clip_perturbed"):
        sdk = [
            (row["iteration"], row["transitions"])
            for row in rows
            if key in row or any(field.startswith(key + ".") for field in row)
        ]
        disk = [(row["iteration"], row["transitions"]) for row in mirror if key in row]
        assert sdk == disk, (key, sdk, disk)
    # Preserve original binary plus readable axes/key evidence without copying NaNs.
    evidence = [
        {
            "step": row["_step"],
            "iteration": row["iteration"],
            "transitions": row["transitions"],
            "keys": sorted(row),
        }
        for row in rows
    ]
    (work / "history-axes-keys.json").write_text(json.dumps(evidence, indent=2))
    return {
        "history_rows": len(rows),
        "media_axes_match": True,
        "emission_counter": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--family",
        choices=("ppo", "base", "student", "candidate", "candidate-gaussian", "all"),
        default="all",
    )
    parser.add_argument("--check-only", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    families = (
        ("ppo", "base", "student", "candidate", "candidate-gaussian")
        if args.family == "all"
        else (args.family,)
    )
    results = []
    for family in families:
        if args.check_only:
            results.append(check_run(args.check_only, family))
            continue
        work = args.out / family
        work.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / "configs/trudi/shared.yaml", work / "shared.yaml")
        source = {
            "base": "configs/campaigns/2026-09-26-trudi-training-log-base-smoke.yaml",
            "student": "configs/trudi/action_matching_stairs.yaml",
            "candidate": "configs/trudi/candidate_a_g1_mixed_kd.yaml",
            "candidate-gaussian": "configs/trudi/candidate_a_g1_mixed_kd.yaml",
        }
        config = (
            yaml.safe_load((ROOT / source[family]).read_text())
            if family != "ppo"
            else {}
        )
        logging = {
            "checkpoint": {"interval_transitions": 32},
            "video": {"enabled": True, "interval_transitions": 32, "length_frames": 8},
            "clip": {
                "every_n_evaluations": 1,
                "perturbed": True,
                "seconds": 0.16,
                "fps": 30,
            },
        }
        if family != "ppo":
            config["training"] = {
                "total_transitions": 64,
                "rollout_steps": 16,
                "epochs": 1,
                "minibatches": 1,
            }
            config.setdefault("evaluation", {}).update(episodes=1)
            if family == "student":
                config["evaluation"]["stairs_slice"]["episodes"] = 1
            if family in ("candidate", "candidate-gaussian"):
                config["guided_distillation"]["diagnostics_every"] = 1
            logging["eval"] = {"interval_transitions": 32, "episodes": 1}
        if family == "candidate-gaussian":
            # The G1 candidate config repointed at the Gaussian profile; the
            # diffusion-only eta keys must go (the registry refuses them).
            config["algorithm_profile"] = "gaussian_reverse_base"
            config.get("diffusion", {}).pop("eta_max_fraction", None)
            config.get("diffusion", {}).pop("eta_min", None)
            config["guided_distillation"]["kd_sigma_stopgrad"] = False
        config["logging"] = logging
        cfg_path = work / "smoke.yaml"
        cfg_path.write_text(yaml.safe_dump(config))
        name = f"g1.{'trudi-action-matching' if family == 'student' else 'trudi-base'}-mixed-uniformnoise-s0-smoke-local-{family}"
        run = work / name if family != "ppo" else work / "run"
        if family == "ppo":
            cmd = [
                sys.executable,
                "unitree_rl_mjlab/scripts/train.py",
                "Unitree-G1-Stairs",
                "--logging-config",
                str(cfg_path),
                "--env.scene.num-envs",
                "2",
                "--agent.max-iterations",
                "2",
                "--agent.num-steps-per-env",
                "16",
                "--agent.logger",
                "wandb",
                "--agent.wandb-project",
                "mjlab",
                "--agent.experiment-name",
                "logging-v2-local-ppo",
                "--agent.run-name",
                f"g1.ppo-stairs-uniformnoise-s0-smoke-local-{uuid.uuid4().hex[:8]}",
                "--agent.seed",
                "0",
            ]
        else:
            entry = (
                "train_trudi_action_matching.py"
                if family == "student"
                else "train_trudi_mjlab.py"
            )
            cmd = [sys.executable, f"scripts/{entry}"]
            if family != "student":
                cmd.append(config["task_id"])
            cmd += [
                "--config",
                str(cfg_path),
                "--run-dir",
                str(run),
                "--run-name",
                name,
                "--num-envs",
                "2",
                "--max-iterations",
                "2",
                "--wandb",
                "--wandb-project",
                "mjlab",
                "--seed",
                "0",
                "--video-every-n-evaluations",
                "1",
                "--video-seconds",
                "0.16",
                "--training-video-interval",
                "32",
                "--training-video-length",
                "8",
            ]
        (work / "command.json").write_text(json.dumps(cmd, indent=2))
        with (work / "stdout.log").open("w") as stream:
            status = subprocess.run(
                cmd, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT
            ).returncode
        if family == "ppo":
            candidates = list(
                (ROOT / "logs/rsl_rl/logging-v2-local-ppo").glob("*/metrics.jsonl")
            )
            if candidates:
                shutil.copytree(
                    max(candidates, key=lambda p: p.stat().st_mtime).parent,
                    run,
                    dirs_exist_ok=True,
                )
        try:
            if status:
                raise RuntimeError(
                    f"trainer exited {status}; see {work / 'stdout.log'}"
                )
            result = check_run(run, family)
            result.update(check_history(work, run))
        except Exception as error:
            result = {"family": family, "error": repr(error), "exit": status}
        results.append(result)
        (args.out / "results.json").write_text(json.dumps(results, indent=2))
        print(json.dumps(result), flush=True)
    if any("error" in result for result in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
