"""The actual grid command uses receipts belonging to its deployed source."""
from pathlib import Path
import os
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class GridReceiptRouteTests(unittest.TestCase):
    def command(self, *, local, explicit=False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repo, logs, binaries = root / 'repo', root / 'logs', root / 'bin'
            for p in (repo, logs / 'receipts', binaries):
                p.mkdir(parents=True)
            old = logs / 'receipts/runtime-evidence.json'
            old.write_text('{"source":"older deployment"}')
            (old.parent / 'image-digest').write_text('sha256:' + 'a' * 64 + '\n')
            if local:
                current = repo / '.scaldp-receipts'
                current.mkdir()
                (current / 'runtime-evidence.json').write_text('{"source":"this deployment"}')
                (current / 'image-digest').write_text('sha256:' + 'b' * 64 + '\n')
            (repo / '.scaldp-commit').write_text('c' * 40)
            (repo / '.scaldp-mjlab-commit').write_text('d' * 40)
            capture = root / 'argv'
            stub = binaries / 'apptainer'
            stub.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$CAPTURE"\n')
            stub.chmod(0o755)
            source = (ROOT / 'containers/kit/train.sbatch').read_text()
            function = 'run_grid() {' + source.split('run_grid() {', 1)[1].split('\n}\n', 1)[0] + '\n}\n'
            env = {**os.environ, 'PATH': f'{binaries}:{os.defpath}', 'REPO': str(repo),
                   'LOGS': str(logs), 'SIF': '/fixture/image.sif', 'CACHE': str(root / 'cache'),
                   'CAPTURE': str(capture), 'run_dir_container': '/workspace/logs/campaign/run'}
            env.pop('RUNTIME_EVIDENCE', None)
            env.pop('IMAGE_DIGEST', None)
            if explicit:
                env.update(RUNTIME_EVIDENCE='/workspace/custom/receipt.json', IMAGE_DIGEST='sha256:' + 'e' * 64)
            result = subprocess.run(['bash', '-c', 'set -eu; source "$1";\n' + function + '\nrun_grid',
                                     'grid', str(ROOT / 'containers/site-profile.sh')], env=env,
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(old.read_text(), '{"source":"older deployment"}')
            return capture.read_text().splitlines()

    def test_existing_deployment_keeps_global_receipt_fallback(self):
        args = self.command(local=False)
        self.assertEqual(args[args.index('--runtime-evidence') + 1], '/workspace/logs/receipts/runtime-evidence.json')
        self.assertEqual(args[args.index('--image-digest') + 1], 'sha256:' + 'a' * 64)

    def test_fresh_deployment_uses_its_own_receipt_and_image_digest(self):
        args = self.command(local=True)
        self.assertEqual(args[args.index('--runtime-evidence') + 1], '/workspace/.scaldp-receipts/runtime-evidence.json')
        self.assertEqual(args[args.index('--image-digest') + 1], 'sha256:' + 'b' * 64)

    def test_explicit_evidence_and_image_digest_still_take_precedence(self):
        args = self.command(local=True, explicit=True)
        self.assertEqual(args[args.index('--runtime-evidence') + 1], '/workspace/custom/receipt.json')
        self.assertEqual(args[args.index('--image-digest') + 1], 'sha256:' + 'e' * 64)
