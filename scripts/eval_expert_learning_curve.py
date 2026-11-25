#!/usr/bin/env python
"""Execute one bounded CT package 3 cell from an explicit checkpoint manifest."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_SHA = '21436a5849daffa0bc8ce00d2223af15e5a3b8bb64d341a07d536a02a0b237ce'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1048576), b''): h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--cell', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--protocol-checkpoint', type=Path, required=True)
    args = parser.parse_args()
    if digest(args.protocol_checkpoint) != PROTOCOL_SHA:
        raise SystemExit('protocol checkpoint SHA mismatch')
    manifest = json.loads(args.manifest.read_text())
    cell = manifest['cells'][args.cell]
    args.output.mkdir(parents=True, exist_ok=True)
    for checkpoint in cell['checkpoints']:
        path = Path(checkpoint['container_path'])
        if digest(path) != checkpoint['sha256']:
            raise SystemExit(f'checkpoint SHA mismatch: {path}')
        iteration = checkpoint['iteration']
        out = args.output / f"{cell['family']}-it{iteration}.json"
        command = [sys.executable, '-u', str(ROOT/'scripts/eval_routed_stratified.py'),
                   'Unitree-Go2-Rough-G1Cmd', '--policy','experts', '--fixed-expert',cell['family'],
                   '--fixed-expert-checkpoint',str(path), '--fixed-expert-sha256',checkpoint['sha256'],
                   '--fixed-expert-iteration',str(iteration), '--protocol-checkpoint',str(args.protocol_checkpoint),
                   '--rows','0','3','6','9','--episodes','200','--output',str(out)]
        print(f"[CT package 3] Go2 Unitree-Go2-Rough-G1Cmd cell={args.cell} family={cell['family']} iteration={iteration} sha={checkpoint['sha256']}",flush=True)
        subprocess.run(command,check=True)
        record=json.loads(out.read_text())
        assert record['fixed_expert_iteration']==iteration
        assert record['fixed_expert_checkpoint_sha256']==checkpoint['sha256']
        assert record['fixed_expert_transitions']==(iteration+1)*98304
    (args.output/f'cell-{args.cell}-complete.json').write_text(json.dumps(cell,indent=2)+'\n')

if __name__=='__main__': main()
