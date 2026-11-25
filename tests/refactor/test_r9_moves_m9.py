"""M9 gait CLI alias, lazy dispatch, and offline recording readers."""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import importlib
import importlib.util
import io
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LEGACY = "scaldp.analysis.gait_probe"
OWNER = "scaldp.cli.gait_probe"


def recording():
    from scaldp.analysis import gait_metrics as metrics

    steps, envs = 180, 2
    names = [
        f"{side}_{joint}_joint"
        for side in ("left", "right")
        for joint in metrics.LEG_JOINTS
    ]
    phase = np.arange(steps)[:, None, None]
    contact = np.broadcast_to((phase // 15 + np.arange(2)) % 2, (steps, envs, 2)).copy()
    quat = np.zeros((steps, envs, 4))
    quat[..., 0] = 1
    foot_quat = np.zeros((steps, envs, 2, 4))
    foot_quat[..., 0] = 1
    pos = np.zeros((steps, envs, 3))
    pos[..., 2] = 0.75
    feet = np.zeros((steps, envs, 2, 3))
    feet[..., 0] = np.arange(steps)[:, None, None] * 0.01
    command = np.zeros((steps, envs, 3))
    command[..., 0] = 0.6
    done = np.zeros((steps, envs), dtype=bool)
    done[170, 1] = True
    arrays = dict(
        done=done,
        command=command,
        contact_found=contact,
        contact_force=np.broadcast_to(
            np.array([0.0, 0.0, 10.0]), (steps, envs, 2, 3)
        ).copy(),
        root_quat=quat,
        foot_quat=foot_quat,
        foot_pos=feet,
        root_pos=pos,
        root_lin_vel_b=command.copy(),
        joint_pos=np.zeros((steps, envs, len(names))),
        joint_vel=np.zeros((steps, envs, len(names))),
        action=np.zeros((steps, envs, len(names))),
    )
    meta = dict(
        action_names=names,
        checkpoint="fixture.pt",
        checkpoint_sha256="fixture-digest",
        box=dict(joints=names, b=[0.0] * len(names), c=[1.0] * len(names)),
    )
    return arrays, meta


class GaitAliasTests(unittest.TestCase):
    def test_fresh_identity_both_import_orders_and_global_replacement(self):
        for first, second in ((LEGACY, OWNER), (OWNER, LEGACY)):
            code = f"""import importlib, sys
first = importlib.import_module({first!r})
second = importlib.import_module({second!r})
assert first is second
from scaldp.analysis import gait_probe as old
from scaldp.cli import gait_probe as owner
assert old is owner
assert old.main.__globals__ is vars(owner)
assert old.record.__globals__ is vars(owner)
seen = []
old.record = seen.append
sys.argv = ['gait_probe', 'record', '--policy', 'teacher:stairs', '--tag', 'p', '--out', 'D']
owner.main()
assert len(seen) == 1 and seen[0].episodes == 100
old.summarize = seen.append
sys.argv = ['gait_probe', 'summarize', '--out', 'D', '--box-from', 'p', 'p']
owner.main()
assert len(seen) == 2 and seen[1].warmup == 50
"""
            with self.subTest(first=first):
                proc = subprocess.run(
                    [sys.executable, "-B", "-c", code],
                    cwd=ROOT,
                    env=dict(
                        os.environ,
                        PYTHONPATH=os.pathsep.join((str(ROOT / "src"), str(ROOT))),
                    ),
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_file_location_loader_has_exact_exports(self):
        owner = importlib.import_module(OWNER)
        spec = importlib.util.spec_from_file_location(
            "m9_gait_delegate", ROOT / "src/scaldp/analysis/gait_probe.py"
        )
        delegate = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(delegate)
            self.assertIs(sys.modules[spec.name], owner)
            for name in (
                "main",
                "record",
                "summarize",
                "_quat_rotate",
                "load",
                "LEG_JOINTS",
            ):
                self.assertIs(getattr(delegate, name), getattr(owner, name))
        finally:
            sys.modules.pop(spec.name, None)

    def test_offline_reexports_and_historical_pickle_lookup(self):
        owner = importlib.import_module(OWNER)
        metrics = importlib.import_module("scaldp.analysis.gait_metrics")
        for name in (
            "_quat_to_rpy",
            "_quat_rotate",
            "_valid_mask",
            "load",
            "step_mask",
            "gait_metrics",
            "box_metrics",
            "summarize",
        ):
            value = getattr(metrics, name)
            self.assertIs(getattr(owner, name), value)
            self.assertIs(value.__globals__, vars(metrics))
            self.assertEqual(value.__module__, LEGACY)
            self.assertIs(pickle.loads(pickle.dumps(value, protocol=4)), value)
        self.assertEqual(owner.REPO_ROOT, ROOT)
        self.assertEqual(metrics.REPO_ROOT, ROOT)
        for name in ("_G1_ROBOT", "LEG_JOINTS", "FOOT_BODIES", "SOLE_HEEL", "SOLE_TOE"):
            self.assertIs(getattr(owner, name), getattr(metrics, name))
        figures = importlib.import_module("scaldp.analysis.gait_figures")
        self.assertIs(figures.load, metrics.load)
        self.assertIs(figures._quat_rotate, metrics._quat_rotate)

    def test_record_namespace_reaches_stub_without_live_import(self):
        owner = importlib.import_module(LEGACY)
        collector = ModuleType("scaldp.eval.diagnostics.gait")
        seen = []
        collector.record = seen.append
        argv = [
            "gait_probe",
            "record",
            "--policy",
            "ppo:model.pt",
            "--tag",
            "p",
            "--out",
            "D",
            "--rows",
            "0",
            "3",
            "--episodes",
            "7",
            "--device",
            "cpu",
            "--family",
            "stairs",
            "--task",
            "task",
        ]
        with (
            patch.dict(sys.modules, {"scaldp.eval.diagnostics.gait": collector}),
            patch.object(sys, "argv", argv),
        ):
            owner.main()
        self.assertEqual(
            vars(seen[0]),
            dict(
                mode="record",
                policy="ppo:model.pt",
                tag="p",
                out="D",
                rows=[0, 3],
                episodes=7,
                device="cpu",
                family="stairs",
                task="task",
            ),
        )


class OfflineGaitTests(unittest.TestCase):
    def test_masks_quaternions_and_summary_payload(self):
        from scaldp.analysis import gait_metrics as metrics

        arrays, meta = recording()
        mask = metrics.step_mask(arrays)
        self.assertEqual(int(mask.sum()), 250)
        self.assertFalse(mask[:50].any())
        self.assertFalse(mask[170:, 1].any())
        np.testing.assert_array_equal(metrics.step_mask(arrays, straight=True), mask)
        arrays["command"][60, 0, 2] = 0.4
        self.assertFalse(metrics.step_mask(arrays, straight=True)[60, 0])
        np.testing.assert_array_equal(metrics._quat_to_rpy(arrays["root_quat"]), 0)
        np.testing.assert_allclose(
            metrics._quat_rotate(arrays["foot_quat"], np.array([1.0, 2.0, 3.0])),
            np.broadcast_to([1.0, 2.0, 3.0], (180, 2, 2, 3)),
        )
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            np.savez(out / "p-row0.npz", **arrays)
            (out / "p-meta.json").write_text(json.dumps(meta))
            with redirect_stdout(io.StringIO()) as stdout:
                metrics.summarize(
                    argparse.Namespace(
                        out=temp, box_from="p", row=0, warmup=50, tags=["p"]
                    )
                )
            report = json.loads((out / "gait-summary.json").read_text())
            self.assertEqual(
                stdout.getvalue(), f"[gait_probe] wrote {out / 'gait-summary.json'}\n"
            )
            self.assertEqual(report["straight_mask"], dict(vx_min=0.5, abs_wz_max=0.3))
            self.assertEqual(
                report["policies"]["p"]["gait_straight"]["valid_steps"], 249
            )
            self.assertEqual(report["policies"]["p"]["gait_all"]["valid_steps"], 250)
            self.assertEqual(
                report["policies"]["p"]["checkpoint_sha256"], "fixture-digest"
            )
            for joint in meta["action_names"]:
                self.assertEqual(
                    report["policies"]["p"]["box"][joint]["frac_above_box"], 0
                )
        with self.assertRaisesRegex(
            ValueError, "box joint order differs from the action order"
        ):
            metrics.box_metrics(arrays, meta, dict(meta["box"], joints=[]), mask)

    def test_fresh_summary_and_readers_import_no_live_modules(self):
        code = """import argparse, json, os, sys, tempfile
from pathlib import Path
before = list(sys.path)
gl = os.environ.get('MUJOCO_GL')
from scaldp.analysis import gait_probe, gait_figures
from tests.refactor.test_r9_moves_m9 import recording
import numpy as np
arrays, meta = recording()
with tempfile.TemporaryDirectory() as temp:
    out = Path(temp)
    np.savez(out / 'p-row0.npz', **arrays)
    (out / 'p-meta.json').write_text(json.dumps(meta))
    sys.argv = ['gait_probe', 'summarize', '--out', temp, '--box-from', 'p', 'p']
    gait_probe.main()
assert sys.path == before
assert os.environ.get('MUJOCO_GL') == gl
for root in ('torch', 'mjlab', 'mujoco', 'wandb', 'scaldp.envs', 'scaldp.runs', 'scaldp.trainers', 'scaldp.eval.diagnostics'):
    assert not any(name == root or name.startswith(root + '.') for name in sys.modules), root
"""
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=ROOT,
            env=dict(
                os.environ, PYTHONPATH=os.pathsep.join((str(ROOT / "src"), str(ROOT)))
            ),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)


if __name__ == "__main__":
    unittest.main()
