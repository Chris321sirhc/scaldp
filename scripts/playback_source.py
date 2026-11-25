"""Playback entry-point composition: artifact records, optional W&B reads, registry."""

from pathlib import Path
from dataclasses import replace
import json
import re
import os


def resolve_run_ids(run_ids, table_path=None):
    """Resolve exact table IDs; checkpoint records still own policy/task identity.

    Run tables are trusted local pickle files, as in the results pipeline.
    Relative run_dir entries retain their normal working-directory meaning.
    """
    from scaldp.analysis.hashing import sha256_file
    from scaldp.analysis.results.table import load_run_table

    configured = table_path or os.environ.get("SCALDP_RUN_TABLE")
    if not configured:
        raise ValueError("--run-id/--pair requires --run-table or SCALDP_RUN_TABLE")
    path = Path(configured).expanduser()
    runs = load_run_table(path, sha256_file(path)[0])["runs"]
    directories = []
    for run_id in run_ids:
        matches = runs.loc[runs["run_id"].eq(run_id)]
        if matches.empty:
            raise ValueError(f"unknown run-table id: {run_id}")
        if len(matches) != 1:
            raise ValueError(f"ambiguous run-table id: {run_id} ({len(matches)} rows)")
        directory = matches.iloc[0]["run_dir"]
        if not isinstance(directory, str) or not directory:
            raise ValueError(f"run-table id {run_id} has no local run_dir")
        directories.append(str(Path(directory).expanduser().resolve()))
    return directories


def _manifest_metadata(checkpoint):
    from scaldp.resources import config_root, source_root
    from scaldp.checkpoints.source import sha256

    root = source_root()
    path = Path(checkpoint).resolve()
    for name in ("karam_specialists", "go2_teachers"):
        manifest = json.loads((config_root() / name / "artifacts.json").read_text())
        artifact_root = root / manifest["artifact_root"]
        for row in manifest.get("specialists", {}).values():
            ref = row["checkpoint"]
            candidate = (artifact_root / ref["path"]).resolve()
            if candidate == path:
                if sha256(path) != ref["sha256"]:
                    raise ValueError("manifest checkpoint SHA-256 mismatch")
                return row["task_id_as_trained"]
    return None


def _download(args):
    if len(args.wandb_run.split("/")) != 3:
        raise ValueError("remote W&B download requires entity/project/id")
    import wandb

    remote = wandb.Api().run(args.wandb_run)
    files = {f.name: f for f in remote.files()}
    candidates = [
        (int(m[1]), name)
        for name in files
        if (m := re.fullmatch(r"model_(\d+)\.pt", name))
    ]
    directory = Path(args.cache) / args.wandb_run
    directory.mkdir(parents=True, exist_ok=True)
    record_names = [
        "run_identity.json",
        "ppo_run_identity.json",
        "resolved_config.yaml",
        "run_complete.json",
        "params/agent.yaml",
        "params/env.yaml",
    ]
    for name in record_names:
        if name in files:
            files[name].download(root=str(directory), replace=True, exist_ok=True)
    complete = directory / "run_complete.json"
    if complete.exists():
        from scaldp.playback.sources import completion_checkpoint_name

        name = completion_checkpoint_name(
            json.loads(complete.read_text()),
            native_ppo=(directory / "ppo_run_identity.json").is_file(),
        )
        if name not in files:
            raise FileNotFoundError(
                "W&B run has no completion checkpoint artifact; supply its local run directory"
            )
    elif candidates:
        name = max(candidates)[1]
    else:
        raise FileNotFoundError(
            "W&B run publishes no checkpoint file; retrieve its recorded run directory"
        )
    files[name].download(root=str(directory), replace=True, exist_ok=True)
    return directory


def resolve_entry_source(args):
    from scaldp.playback.sources import resolve_source

    # Registry metadata is composed here, outside the playback concern.
    from scaldp.runs.family_registry import list_families

    run = _download(args) if args.download and args.wandb_run else args.run
    if args.run_id:
        run = resolve_run_ids([args.run_id], args.run_table)[0]
    task = args.task
    if args.checkpoint and task is None:
        task = _manifest_metadata(args.checkpoint)
    source = resolve_source(
        run=run,
        checkpoint=args.checkpoint,
        wandb_run=args.wandb_run if run is None else None,
        run_roots=args.run_root or ["logs"],
        task=task,
    )
    if args.profile is not None and source.payload.get("profile") != args.profile:
        raise ValueError("requested profile conflicts with recorded checkpoint profile")
    if (
        args.wandb_run
        and source.run_id is not None
        and source.run_id != args.wandb_run.split("/")[-1]
    ):
        raise ValueError("downloaded source run id differs from requested W&B identity")
    # A read-only navigation check; checkpoint profile/schema retain authority.
    families = {row.name: row for row in list_families()}
    family = {
        "ppo_rsl_rl": "scan_ppo",
        "go2_depth_ppo": "depth_ppo",
        "go2_depth_privileged_ppo": "privileged_depth_ppo",
        "trudi_student": "action_matching",
        "trudi_gaussian": "gaussian",
        "go2_depth_gaussian": "gaussian",
        "go2_depth_dagger": "depth_dagger",
        "go2_depth_trudi": "depth_student",
    }.get(source.loader, "trudi")
    if (
        source.loader == "ctrudi"
        and source.payload.get("profile") == "forward_trajectory_kl_base"
    ):
        family = "forward_trudi"
    if source.loader == "ctrudi" and source.config.get("guided_distillation"):
        family = "candidate_a"
    row = families[family]
    return replace(
        source,
        registry={
            "family": row.name,
            "status": row.status,
            "source_task_in_current_registry": source.task_id in row.tasks,
            "policy": row.policy.qualified_name,
        },
    )
