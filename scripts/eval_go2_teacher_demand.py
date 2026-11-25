#!/usr/bin/env python
"""KIT entry point for scripts/go2_teacher_demand.py (O6M, H-E68): kit/eval.sbatch runs only
``scripts/eval_*.py`` with the task id as first positional argument; this maps it onto ``--task``."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scripts.go2_teacher_demand import main  # noqa: E402


def run(argv: list[str]) -> None:
    if not argv or argv[0].startswith("-"):
        raise SystemExit("usage: eval_go2_teacher_demand.py <task-id> [go2_teacher_demand options]")
    main(["--task", argv[0], *argv[1:]])


if __name__ == "__main__":
    run(sys.argv[1:])
