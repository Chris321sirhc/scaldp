#!/usr/bin/env python
"""Train a policy with --family trudi, action_matching, multihead, or depth_dagger."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scaldp.runs.launch import main

if __name__ == '__main__':
    raise SystemExit(main())
