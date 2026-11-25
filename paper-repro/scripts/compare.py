#!/usr/bin/env python3
"""Compare both arms on one task.

    uv run python scripts/compare.py --task CartpoleBalance
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from repro.compare import main
from repro.registry import load_tasks

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=sorted(load_tasks()))
    raise SystemExit(main(parser.parse_args().task))
