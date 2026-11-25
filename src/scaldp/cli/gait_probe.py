"""Gait recorder: per-step robot state during the stratified_v2 evaluation.

``record`` (now in ``scaldp.eval.diagnostics.gait``; this module delegates with the
same flags) runs ``CTrudiMjlabRunner.evaluate`` with exactly one condition,
``stratified_v2`` at the requested rows, and taps two points without changing
either: the actor's output (the env-space action, the thing the box bounds) and
the evaluation environment's ``step`` (the robot state the action produced). The
protocol therefore stays the one ``run-details.md`` records for the stratified
re-evaluation: 100 episodes, one per env, deterministic sampler, curriculum off,
terrain seed and command seed from the checkpoint config.

Policies are wrapped the way the two maintained evaluators wrap them: a PPO
teacher through ``scripts/eval_ppo_reference.py``'s ``_TeacherTrainer`` (unclipped,
identity normalizer), a C-TruDi checkpoint through its own trainer.

``summarize`` turns one or more recordings into the gait metrics and figures of
the teacherbox-vs-PPO report (spine ``S-T-TEACHERBOX-VS-PPO``). Not registered with
``analysis.runner`` yet: a simulator rollout has no adapter there, and wiring one
in belongs to ``S-T-RUNNER-IMPL``.

Usage (inside the ``unitree-rl-mjlab`` container, repo mounted at /workspace):

    python -m analysis.gait_probe record --policy teacher:stairs --tag ppo --out DIR
    python -m analysis.gait_probe record --policy ctrudi:PATH.pt --tag tbx500 --out DIR
    python -m analysis.gait_probe summarize --out DIR ppo tbx250 tbx500 ...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from scaldp.tasks import get_robot_spec
from scaldp.analysis.gait_metrics import (
    _G1_ROBOT,
    LEG_JOINTS,
    FOOT_BODIES,
    STEP_DT,
    STRAIGHT_VX,
    SOLE_HEEL,
    SOLE_TOE,
    SOLE_FLAT_M,
    STRAIGHT_WZ,
    _quat_to_rpy,
    _quat_rotate,
    _valid_mask,
    load,
    step_mask,
    gait_metrics,
    box_metrics,
    summarize,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def record(args: argparse.Namespace) -> None:
    """Delegate: live collection lives in ``scaldp.eval.diagnostics.gait``."""
    from scaldp.eval.diagnostics.gait import record as _record

    _record(args)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    rec = sub.add_parser("record")
    rec.add_argument(
        "--policy", required=True, help="teacher:<family> | ctrudi:<path> | ppo:<path>"
    )
    rec.add_argument("--tag", required=True)
    rec.add_argument("--out", required=True)
    rec.add_argument("--rows", nargs="+", type=int, default=[0])
    rec.add_argument("--episodes", type=int, default=100)
    rec.add_argument("--device", default="cuda:0")
    rec.add_argument("--family")
    rec.add_argument("--task")
    summ = sub.add_parser("summarize")
    summ.add_argument("--out", required=True)
    summ.add_argument(
        "--box-from", required=True, help="tag whose meta carries the box vectors"
    )
    summ.add_argument("--row", type=int, default=0)
    summ.add_argument("--warmup", type=int, default=50)
    summ.add_argument("tags", nargs="+")
    args = parser.parse_args()
    {"record": record, "summarize": summarize}[args.mode](args)


# Keep historical function lookup paths for serialized references.
record.__module__ = "scaldp.analysis.gait_probe"
main.__module__ = "scaldp.analysis.gait_probe"


if __name__ == "__main__":
    main()
