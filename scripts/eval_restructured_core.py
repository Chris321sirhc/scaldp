#!/usr/bin/env python3
"""KIT eval-shaped delegate to the bounded restructure core probes.

The existing eval launcher supplies a positional task. Verify it against the
case manifest, then pass the remaining flags to the shared local/GPU harness.
"""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from scripts.probes.smoke_restructured_gate import main
if __name__=='__main__':
 task=sys.argv[1];argv=sys.argv[2:]
 case=argv[argv.index('--case')+1]
 cases=json.loads((ROOT/'configs/architecture/gate_smokes.json').read_text())
 if cases[case]['task']!=task:raise SystemExit('task/case mismatch')
 main(argv)
