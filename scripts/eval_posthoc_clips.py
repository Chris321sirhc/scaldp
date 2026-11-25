#!/usr/bin/env python
"""Render deployment clips post hoc from a finished Go2 depth student checkpoint.

  python scripts/eval_posthoc_clips.py Unitree-Go2-Rough-G1Cmd-Depth \
      --run-dir logs/<run> [--checkpoint logs/<run>/model_final.pt] \
      [--clips-per-terrain 2] [--terrains stairs slopes] [--perturbed] [--wandb-upload]
      [--producer ppo [--teacher-manifest M] [--teacher-root R]] [--out-dir D]

Renders N clips per terrain (stairs, slopes, rough, waves) headless over EGL with the
checkpoint's deployment sampler and seed. Clips land in ``<run-dir>/videos/`` beside the
training clips, with a ``.metadata.json`` sidecar each and one
``posthoc_manifest_<transitions>.json``. The W&B key is ``media/clip`` (or
``media/clip_perturbed`` with ``--perturbed``), as docs/reference/logging-authority.md
names it. ``--wandb-upload`` resumes the training run by the id in the checkpoint
(``--wandb-run-id`` overrides) and logs each written clip at the checkpoint's transitions.

``--producer ppo`` renders the same tiles with the tile family's frozen forward-scan
expert from ``--teacher-manifest`` (the KD/AM manifest by default), reading the 388-D
scan teacher group; the student checkpoint still fixes the run's terrain, seed and tile
plan. Teacher clips carry ``_teacher`` in their names, are never uploaded, and sit in
``--out-dir`` (default ``<run-dir>/videos/``).

``--scored-attempt <saved mixed row-0 attempt> --fps 50 --rows 0 9``
uses the corrected evaluator world and frozen actor loaders, including AM.
It requires ``--variant-label``, ``--variant-lambda`` and ``--training-seed``.
This disk-only mode keeps scored disturbances and the waves spawn lift. Each
segment is one fresh single-env episode, capped by ``--seconds``; it is not a
replay of the original batched evaluation. Sidecars retain the scored world and
record the single-env/viewer presentation changes. It writes one frame per step
and labels the output SCORED-WORLD POSTHOC.

``--illustration-row 5 --rows 5 --columns 15`` explicitly resolves an unscored
start in that same mixed grid. It verifies the saved source before resolving the
new row, labels every frame POSTHOC ILLUSTRATION, and records the source hash,
fresh resolution and corrected spawn rule. It never writes a scoring attempt.
On an exact archived cluster tree, this mode requires SCALDP_WORKING_COMMIT.
Add ``--producer ppo`` to drive those same starts with the frozen forward-scan
expert for each selected family instead of the source student.
Use ``--no-burned-label`` to omit frame text without changing scan visuals or
the rollout. It applies to scored clips and standard deployment student clips.
Unlabeled outputs record ``label_mode: none``; without the flag output is unchanged.

In every scored mode the visual follows the driving actor's declared inputs. A depth
student (actor reads ``front_depth``) shows the mounted camera's grey Viser frustum
and no scan pins, and records ``depth_visual: frustum``, ``scan_vis: false`` and
``depth_inset: false``. Forward-scan experts keep their scan pins and their output is
unchanged. The depth inset is never drawn here; adding it needs Chris's decision.

For standard deployment clips, ``--student-frustum`` enables the same visualization
without changing the clean or perturbed disturbance profile. Without it, deployment
clips keep their historical appearance.

The script carries the ``eval_`` prefix so ``containers/kit/eval.sbatch`` accepts it
unchanged; ``containers/kit/make-posthoc-campaign.sh`` writes the batch campaign.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT / "src"), str(REPO_ROOT), str(REPO_ROOT / "unitree_rl_mjlab")]
os.environ.setdefault("MUJOCO_GL", "egl")

from scaldp.media import posthoc  # noqa: E402

TASK = "Unitree-Go2-Rough-G1Cmd-Depth"
TEACHER_MANIFEST = "configs/go2_teachers/fwdscan/artifacts.json"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("task", help=f"must be {TASK}")
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path, help="default: <run-dir>/model_final.pt")
    parser.add_argument("--clips-per-terrain", type=int, default=1)
    parser.add_argument("--terrains", nargs="+", default=list(posthoc.TERRAIN_FAMILIES))
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--device", default=None, help="default: cuda if available")
    parser.add_argument("--perturbed", action="store_true")
    parser.add_argument("--student-frustum", action="store_true",
                        help="show the depth actor's Viser frustum in deployment clips")
    parser.add_argument("--wandb-upload", action="store_true")
    parser.add_argument("--wandb-run-id")
    parser.add_argument("--wandb-project", default="mjlab")
    parser.add_argument("--producer", choices=posthoc.PRODUCERS, default="student")
    parser.add_argument("--teacher-manifest", type=Path, default=REPO_ROOT / TEACHER_MANIFEST)
    parser.add_argument(
        "--teacher-root", type=Path, default=REPO_ROOT,
        help="root the manifest's artifact paths resolve against (default: this checkout)",
    )
    parser.add_argument("--out-dir", type=Path, help="default: <run-dir>/videos")
    parser.add_argument("--scored-attempt", type=Path, help="saved corrected mixed row-0 attempt; use scored runtime")
    parser.add_argument("--rows", nargs="+", type=int, default=[0, 9])
    parser.add_argument("--illustration-row", type=int,
                        help="explicit unscored row of the saved mixed grid; requires matching --rows")
    parser.add_argument("--no-burned-label", action="store_true",
                        help="omit frame text in scored-mode clips (student or expert)")
    parser.add_argument("--columns", nargs="+", type=int, help="scored terrain columns; default: first per family")
    parser.add_argument("--variant-label")
    parser.add_argument("--variant-lambda", type=float)
    parser.add_argument("--training-seed", type=int)
    return parser


def load_teacher(manifest: Path, root: Path, families: list[str], device: str):
    """The routed experts as `act(observation, family)`, plus their identity record."""
    import hashlib

    import torch

    from scaldp.supervision.manifests import load_teacher_records, student_family_records
    from scaldp.supervision.ppo import load_teacher_manifest

    router = load_teacher_manifest(manifest, root, device, families=families)
    records = student_family_records(load_teacher_records(manifest, require_all_families=False))

    def act(observation, family):
        labels = torch.full(
            (observation.shape[0],), router.label_of(family), dtype=torch.long,
            device=observation.device,
        )
        return router.deterministic_targets(observation, labels)

    identity = {
        "manifest": str(manifest),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "experts": {
            family: {"task_id": records[family].task_id, "sha256": records[family].sha256,
                     "checkpoint": str(records[family].resolve(root))}
            for family in router.families
        },
    }
    return act, identity


def _configure_student_frustum(env):
    if not (env.actor_reads_camera and env.task_spec.camera_shape):
        return None

    from scaldp.playback.visuals import (
        draw_viser_frustum,
        hide_sensor_vis,
        viser_frustum_facts,
    )

    native = env.env
    hide_sensor_vis(native.cfg)
    draw_native = native.update_visualizers

    def draw_with_frustum(visualizer):
        draw_native(visualizer)
        draw_viser_frustum(native, visualizer)

    native.update_visualizers = draw_with_frustum
    return {
        "depth_visual": "frustum",
        "scan_vis": False,
        "depth_inset": False,
        "depth_frustum": viser_frustum_facts(),
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.task != TASK:
        raise SystemExit(f"post-hoc clips support {TASK} only, got {args.task!r}")
    unknown = sorted(set(args.terrains) - set(posthoc.TERRAIN_FAMILIES))
    if unknown:
        raise SystemExit(f"unknown terrain(s) {unknown}; choose from {posthoc.TERRAIN_FAMILIES}")
    if args.illustration_row is not None and not args.scored_attempt:
        raise SystemExit("--illustration-row requires a verified --scored-attempt source")
    if args.no_burned_label and not args.scored_attempt and args.producer == "ppo":
        raise SystemExit("--no-burned-label for experts requires --scored-attempt")
    if args.student_frustum and (args.scored_attempt or args.producer != "student"):
        raise SystemExit("--student-frustum applies only to standard student clips")
    checkpoint = args.checkpoint or args.run_dir / "model_final.pt"
    if not checkpoint.is_file():
        raise SystemExit(f"checkpoint not found: {checkpoint}")
    if args.scored_attempt:
        if args.wandb_upload or args.perturbed:
            raise SystemExit("scored mode uses the saved disturbances and disk-only media")
        if args.producer == "ppo":
            if args.illustration_row is None:
                raise SystemExit("scored teacher media requires --illustration-row")
            if any(v is not None for v in (args.variant_label, args.variant_lambda, args.training_seed)):
                raise SystemExit("teacher identity comes from the teacher manifest, not student variant flags")
        elif any(v is None for v in (args.variant_label, args.variant_lambda, args.training_seed)):
            raise SystemExit("scored student mode needs variant label, lambda and training seed")
        from scored_posthoc import render_scored
        if args.producer == "ppo":
            return render_scored(args, teacher=load_teacher(
                args.teacher_manifest, args.teacher_root, args.terrains, args.device or "cuda:0"
            ), burn_label=not args.no_burned_label)
        return render_scored(args, burn_label=not args.no_burned_label)
    import torch

    # An explicit index: the env compares device strings with tensors' "cuda:0".
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    teacher = identity = None
    if args.producer == "ppo":
        if args.wandb_upload:
            raise SystemExit("--wandb-upload takes student clips only")
        teacher, identity = load_teacher(
            args.teacher_manifest, args.teacher_root, list(args.terrains), device
        )
    records, manifest = posthoc.render_posthoc_clips(
        checkpoint,
        args.run_dir,
        device=device,
        clips_per_terrain=args.clips_per_terrain,
        families=args.terrains,
        seconds=args.seconds,
        fps=args.fps,
        perturbed=args.perturbed,
        wandb_run_id=args.wandb_run_id,
        producer=args.producer,
        teacher=teacher,
        teacher_identity=identity,
        out_dir=args.out_dir,
        configure_student_visual=_configure_student_frustum if args.student_frustum else None,
        burn_label=not args.no_burned_label,
    )
    for record in records:
        print(
            f"[posthoc] {record['family']} r{record['row']}c{record['column']} "
            f"{record['status']} {record['path']}"
            + (f" error={record['error']}" if record["status"] != "ok" else ""),
            flush=True,
        )
    failed = [r for r in records if r["status"] != "ok"]
    problems = posthoc.verify_clips(manifest)
    for problem in problems:
        print(f"[posthoc] VERIFY FAIL {problem}", flush=True)
    # A clip can fail several checks; count clips, not problems.
    failing = {problem.split(": ", 1)[0] for problem in problems}
    print(f"[posthoc] verify: {len(records) - len(failing)}/{len(records)} clean", flush=True)
    if args.wandb_upload:
        from scaldp.checkpoints.io import load_checkpoint

        payload = load_checkpoint(checkpoint, map_location="cpu")
        run_id = args.wandb_run_id or (payload.get("metadata") or {}).get("wandb_run_id")
        if not run_id:
            raise SystemExit("--wandb-upload needs a run id: none in the checkpoint, pass --wandb-run-id")
        sent = posthoc.upload_clips(
            records,
            args.run_dir,
            project=args.wandb_project,
            wandb_run_id=run_id,
            transitions=int(payload["global_transitions"]),
            config=payload["resolved_config"],
        )
        print(f"[posthoc] uploaded {sent} clip(s) to run {run_id}", flush=True)
    return 1 if failed or problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
