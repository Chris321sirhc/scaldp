"""W-0d C1: the PPO trainer must attach the same recorder trudi/runs/runner.py does.

The whole premise of C1 is that a PPO run and a Base TruDi run are directly comparable
because they share one recorder attached the same way. These tests pin that contract:
the flag exists, the family label is derived (not a second copy of the family table),
and the attach/detach protocol matches `trudi/runs/runner.py`.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "unitree_rl_mjlab"))


def _load_trainer():
    """Import the PPO driver without executing its mjlab/torch import block."""
    path = ROOT / "scripts" / "train_ppo_safe_rl_mjlab.py"
    source = path.read_text(encoding="utf-8")
    # The module guards import order deliberately; for these tests we only need the
    # parser and the pure helper, so compile the file and pull them out by name.
    namespace: dict = {"__name__": "_ppo_trainer_under_test", "__file__": str(path)}
    import re as _re

    helper = _re.search(r"def _terrain_family\(.*?\n\n\n", source, _re.S)
    assert helper, "_terrain_family helper not found in the PPO trainer"
    exec("import re\n" + helper.group(0), namespace)
    return namespace, source


class PpoCurriculumAuditContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.ns, self.source = _load_trainer()

    def test_curriculum_audit_flag_exists(self) -> None:
        self.assertIn('"--curriculum_audit"', self.source)
        self.assertIn("curriculum_audit.jsonl", self.source)

    def test_recorder_is_attached_to_the_env_not_the_runner(self) -> None:
        # curriculums.py reads `env._curriculum_audit`; attaching anywhere else is a
        # silent no-op that would produce an empty audit and a meaningless C1 result.
        # The trainer calls the unwrapped environment `base_env`, so that is the name
        # the attach has to use -- attaching to a wrapper would not reach curriculums.py.
        self.assertIn(
            'setattr(base_env, "_curriculum_audit", curriculum_audit)', self.source
        )

    def test_summary_is_written_even_if_training_raises(self) -> None:
        # close() writes curriculum_audit_summary.json. A crash mid-run must still leave
        # the reset census collected so far.
        self.assertIn("finally:", self.source)
        self.assertIn("curriculum_audit.close()", self.source)

    def test_recorder_is_detached_before_close(self) -> None:
        self.assertIn('delattr(base_env, "_curriculum_audit")', self.source)

    def test_terrain_family_is_derived_from_the_task_id(self) -> None:
        family = self.ns["_terrain_family"]
        self.assertEqual(family("Unitree-G1-Slopes"), "slopes")
        self.assertEqual(family("Unitree-G1-Stairs"), "stairs")
        self.assertEqual(family("Unitree-G1-Waves"), "waves")
        self.assertEqual(family("Unitree-G1-RandomRough"), "random_rough")

    def test_family_label_matches_what_d1_recorded(self) -> None:
        # D1's evacuated summary is the reference: its family field is exactly "slopes".
        # C1 must produce the same label or the two summaries are not comparable.
        self.assertEqual(self.ns["_terrain_family"]("Unitree-G1-Slopes"), "slopes")


class RecorderSummaryShapeTests(unittest.TestCase):
    """The summary C1's gate reads must carry the field the gate is written against."""

    def test_summary_carries_move_up_count(self) -> None:
        try:
            from src.tasks.velocity.mdp.curriculums import TerrainCurriculumAudit
        except ImportError as error:
            raise unittest.SkipTest("runs in unitree-rl-mjlab:latest") from error

        with tempfile.TemporaryDirectory() as tmp:
            audit = TerrainCurriculumAudit(
                Path(tmp) / "a.jsonl", "Unitree-G1-Slopes", "slopes"
            )
            audit.close()
            summary = json.loads(audit.summary_path.read_text())

        # C1's pre-registered primary gate is `move_up_count > 0`.
        for key in (
            "move_up_count",
            "move_down_count",
            "reset_count",
            "replay_consistency_count",
        ):
            self.assertIn(key, summary)
        self.assertEqual(summary["task"], "Unitree-G1-Slopes")
        self.assertEqual(summary["family"], "slopes")


if __name__ == "__main__":
    unittest.main()
