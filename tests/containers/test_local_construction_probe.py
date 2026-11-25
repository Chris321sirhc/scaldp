"""Workstation probe isolation, using real shell dispatch and a fake Podman runtime."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SLUG = '2026-10-16-go2-depth-stairs-smoke'


class LocalConstructionProbeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.repo = self.base / 'repo'
        paths = [
            'containers/local-probe/run.sh', 'containers/local-probe/apptainer',
            'containers/local-probe/env-start.py', 'containers/site-profile.sh',
            'containers/managed-ppo.sh', 'containers/kit-run.sh',
            'containers/kit-launch-common.sh', 'containers/kit-env.sh',
            'containers/kisski-env.sh', 'containers/kit-preflight.sh',
            'containers/kit-naming.sh', 'containers/kit-go2-depth-stairs-common.sh',
            'containers/kit/train.sbatch', f'containers/kit/campaigns/{SLUG}.env',
            'configs/trudi/managed_go2_depth_ppo_intent.yaml',
        ]
        for rel in paths:
            target = self.repo / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / rel, target)
        with (self.repo / 'containers/kit-go2-depth-stairs-common.sh').open('a') as f:
            f.write("\nkit_go2_depth_stairs_resolve_provenance() { printf '%s %s %s\\n' "
                    + 'a' * 40 + ' ' + 'b' * 40 + ' ' + 'c' * 64 + '; }\n')
        self.bin = self.base / 'bin'
        self.bin.mkdir()
        self.capture = self.base / 'runtime.jsonl'
        fake = self.bin / 'podman'
        fake.write_text("#!/usr/bin/env python3\nimport os,sys,json\n"
                        "if sys.argv[1:3] == ['image','inspect']: print('sha256:local-image'); sys.exit(0)\n"
                        "with open(os.environ['CAPTURE'],'a') as f: f.write(json.dumps(sys.argv[1:])+'\\n')\n")
        fake.chmod(0o755)
        self.env = dict(PATH=f'{self.bin}:{os.defpath}', HOME=str(self.base / 'home'),
                        CAPTURE=str(self.capture), TMPDIR='/tmp')

    def probe(self, site='kit', count=None, **extra):
        args = ['bash', str(self.repo / 'containers/local-probe/run.sh'), site, 'fake:image']
        if count is not None:
            args.append(str(count))
        return subprocess.run(args, env=self.env | extra, text=True, capture_output=True, timeout=30)

    def test_both_sites_use_offline_and_small_count_through_real_native_dispatch(self):
        for site, count in [('kit', None), ('kisski', 8)]:
            with self.subTest(site=site):
                self.capture.unlink(missing_ok=True)
                result = self.probe(site, count, NUM_ENVS='4096', WANDB_MODE='online')
                self.assertEqual(result.returncode, 0, result.stderr)
                expected = 16 if count is None else count
                calls = [json.loads(line) for line in self.capture.read_text().splitlines()]
                native = next(args for args in calls if '/launch-probe/env-start.py' in args)
                self.assertIn(f'--env.scene.num-envs={expected}', native)
                self.assertIn('WANDB_MODE=offline', native)
                self.assertIn(f'LOCAL_PROBE_NUM_ENVS={expected}', native)
                self.assertIn('LOCAL_PROBE_ACTIVE=1', native)
                self.assertIn('SCALDP_COMMIT=' + 'a' * 40, native)
                self.assertIn('Unitree-Go2-Stairs-G1Cmd-Depth', native)
                self.assertNotIn('scripts/train.py', native)
                self.assertIn('image_id=sha256:local-image', result.stdout)
                self.assertIn(f'num_envs={expected} wandb=offline', result.stdout)
                self.assertFalse(any(a.startswith('WANDB_API_KEY=') for a in native))

    def test_probe_rejects_slurm_and_out_of_bounds_counts_before_runtime(self):
        for extra in ({'SLURM_JOB_ID': '1'}, {'SLURM_ARRAY_JOB_ID': '1'}, {'SLURM_JOBID': '1'}):
            result = self.probe(**extra)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('refuses Slurm', result.stderr)
        for count in (0, 65, 'junk'):
            self.assertNotEqual(self.probe(count=count).returncode, 0)
        self.assertFalse(self.capture.exists())

    def test_cluster_route_ignores_probe_count_and_keeps_online_gate(self):
        apptainer = self.bin / 'apptainer'
        apptainer.write_text("#!/bin/bash\nprintf '%s %s %s\\n' \"$NUM_ENVS\" \"$WANDB_MODE\" \"$DEPTH_STAIRS_PROVENANCE\" > \"$CAPTURE\"\n")
        apptainer.chmod(0o755)
        result = subprocess.run(
            ['bash', str(self.repo / 'containers/kit/train.sbatch'), 'kit', SLUG, str(self.repo)],
            env=self.env | dict(BASE=str(self.base), NUM_ENVS='16', LOCAL_PROBE_ACTIVE='1',
                                LOCAL_PROBE_NUM_ENVS='16', WANDB_MODE='offline'),
            text=True, capture_output=True, timeout=30)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('online W&B credentials', result.stderr)
        self.assertEqual(self.capture.read_text().strip(), '4096 online 1')

    def test_local_runtime_adapter_refuses_direct_or_slurm_use(self):
        adapter = self.repo / 'containers/local-probe/apptainer'
        for extra in ({}, {'LOCAL_PROBE_ACTIVE': '1', 'SLURM_JOB_ID': '1'}):
            result = subprocess.run(['bash', str(adapter), 'exec'], env=self.env | extra,
                                    capture_output=True, text=True, timeout=30)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('refuses non-probe or Slurm use', result.stderr)


if __name__ == '__main__':
    unittest.main()
