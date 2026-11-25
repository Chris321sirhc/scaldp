#!/usr/bin/env python3
"""PF4b post-run check: print a privileged PPO checkpoint's teacher stamp.

The privileged teacher smoke (containers/kit/campaigns/2026-10-12-go2-privileged-teacher-smoke.env)
trains Unitree-Go2-Stairs-G1Cmd-Depth-Privileged through unitree_rl_mjlab
scripts/train.py main(), which stamps every numbered checkpoint's ``infos``
with ``privileged_teacher`` (train.py `_immutable_runner_class` /
`_privileged_teacher_stamp`, kind privileged_critic). This is the campaign's
post-run check line: it loads each checkpoint and prints that stamp.

    python scripts/check_privileged_teacher_stamp.py <model_*.pt> [...]

Prints one JSON object per file: {"path": ..., "privileged_teacher": {...}}.
Exits 1 when a file is missing the stamp or unreadable, 0 otherwise. Needs only
torch, so it runs in the training image or any venv with torch installed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch


def stamp_of(path: Path):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    infos = payload.get("infos") if isinstance(payload, dict) else None
    return (infos or {}).get("privileged_teacher") if isinstance(infos, dict) else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="print a privileged PPO checkpoint's infos.privileged_teacher stamp"
    )
    parser.add_argument(
        "checkpoints", nargs="+", type=Path, help="privileged PPO model_*.pt files"
    )
    args = parser.parse_args(argv)
    failures = 0
    for path in args.checkpoints:
        try:
            stamp = stamp_of(path)
        except Exception as error:  # noqa: BLE001 - report and continue over the file list
            print(
                json.dumps(
                    {"path": str(path), "error": f"load failed: {error}"},
                    sort_keys=True,
                )
            )
            failures += 1
            continue
        if stamp is None:
            print(
                json.dumps(
                    {"path": str(path), "error": "no infos.privileged_teacher stamp"},
                    sort_keys=True,
                )
            )
            failures += 1
            continue
        print(
            json.dumps({"path": str(path), "privileged_teacher": stamp}, sort_keys=True)
        )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
