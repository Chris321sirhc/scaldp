#!/usr/bin/env python
"""Collect real final-cell action marginals through the managed evaluator."""
from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from scripts.tools.action_distribution import run_managed_probe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task")
    parser.add_argument("--spec", required=True)
    parser.add_argument("--policy-id", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--samples-per-joint", type=int, default=1000)
    parser.add_argument("--purpose", choices=("smoke", "probe"), default="probe")
    args = parser.parse_args()
    if args.samples_per_joint < 1:
        parser.error("--samples-per-joint must be positive")
    run_managed_probe(args)


if __name__ == "__main__":
    main()
