#!/usr/bin/env python
"""Static Go2 expert disagreement on first episodes of the routed protocol grid."""
from __future__ import annotations
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / 'unitree_rl_mjlab')]
os.environ.setdefault('MUJOCO_GL', 'egl')
# containers/kit-expert-disagreement.sbatch runs this file by path; the body lives in
# scaldp.eval.diagnostics (collector) and its disagreement_metrics kernel.
from scaldp.eval.diagnostics.disagreement_metrics import distances, summarize  # noqa: E402,F401
from scaldp.eval.diagnostics.expert_disagreement import main, write_report  # noqa: E402,F401

if __name__ == '__main__':
    main()
