from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from verify_wandb_evidence import (  # noqa: E402
    CLIP_KEY_ALIASES,
    EvidenceError,
    check_cell,
    clip_key_aliases,
    load_contract,
    metric_key_aliases,
    METRIC_PREFIX_MAP,
)


CONTRACT = {
    "metrics": [
        {"name": "return_mean", "required": True},
        {"name": "fall_rate", "required": False},
    ],
    "evidence": {
        "metrics_prefix": "evaluation",
        "clip_key": "evaluation/clip",
        "video_per_cell": True,
    },
}
CELL = {"task": "Unitree-G1-Stairs", "run_uid": "uid-1", "expected_step": 99}
GOOD_RUN = {
    "state": "finished",
    "summaryMetrics": {
        "evaluation/return_mean": 1.0,
        "evaluation/clip": {"_type": "video-file"},
        "_step": 99,
    },
    "lastHistoryStep": 99,
    "config": {
        "task_id": {"value": "Unitree-G1-Stairs"},
        "run_uid": {"value": "uid-1"},
    },
}


class VerifyWandbEvidenceTests(unittest.TestCase):
    def test_a_complete_cell_passes(self) -> None:
        self.assertEqual(check_cell(CELL, GOOD_RUN, CONTRACT), [])

    def test_a_missing_run_is_a_failure_not_a_skip(self) -> None:
        self.assertEqual(len(check_cell(CELL, None, CONTRACT)), 1)

    def test_metrics_without_video_counts_as_unfinished(self) -> None:
        # The whole point of the rule: "metrics only" is not a lesser pass, it is a fail.
        run = {
            **GOOD_RUN,
            "summaryMetrics": {"evaluation/return_mean": 1.0, "_step": 99},
        }
        failures = check_cell(CELL, run, CONTRACT)
        self.assertEqual(len(failures), 1)
        self.assertIn("UNFINISHED", failures[0])

    def test_clip_rename_aliases_are_exactly_the_two_keys(self) -> None:
        self.assertEqual(CLIP_KEY_ALIASES, ("evaluation/clip", "media/clip"))
        self.assertEqual(
            clip_key_aliases("evaluation/clip"), ("evaluation/clip", "media/clip")
        )
        self.assertEqual(
            clip_key_aliases("media/clip"), ("media/clip", "evaluation/clip")
        )

    def test_a_post_retirement_run_with_only_media_clip_passes_the_ratified_contract(
        self,
    ) -> None:
        run = {
            **GOOD_RUN,
            "summaryMetrics": {
                "evaluation/return_mean": 1.0,
                "media/clip": {"_type": "video-file"},
                "_step": 99,
            },
        }
        self.assertEqual(check_cell(CELL, run, CONTRACT), [])

    def test_a_historical_run_with_only_evaluation_clip_still_passes(self) -> None:
        self.assertEqual(check_cell(CELL, GOOD_RUN, CONTRACT), [])

    def test_a_scalar_at_the_media_clip_key_does_not_count_as_video(self) -> None:
        run = {
            **GOOD_RUN,
            "summaryMetrics": {
                "evaluation/return_mean": 1.0,
                "media/clip": 0.5,
                "_step": 99,
            },
        }
        self.assertTrue(
            any("video-file" in failure for failure in check_cell(CELL, run, CONTRACT))
        )

    def test_a_scalar_at_the_clip_key_does_not_count_as_video(self) -> None:
        run = {
            **GOOD_RUN,
            "summaryMetrics": {
                "evaluation/return_mean": 1.0,
                "evaluation/clip": 0.5,
                "_step": 99,
            },
        }
        self.assertTrue(
            any("video-file" in failure for failure in check_cell(CELL, run, CONTRACT))
        )

    def test_required_metric_absent_is_caught_with_and_without_prefix(self) -> None:
        run = {
            **GOOD_RUN,
            "summaryMetrics": {"evaluation/clip": {"_type": "video-file"}, "_step": 99},
        }
        self.assertTrue(
            any("return_mean" in failure for failure in check_cell(CELL, run, CONTRACT))
        )
        unprefixed = {
            **GOOD_RUN,
            "summaryMetrics": {**GOOD_RUN["summaryMetrics"], "return_mean": 1.0},
        }
        del unprefixed["summaryMetrics"]["evaluation/return_mean"]
        self.assertEqual(check_cell(CELL, unprefixed, CONTRACT), [])

    def test_the_prefix_map_carries_exactly_the_ratified_renames(self) -> None:
        self.assertEqual(
            METRIC_PREFIX_MAP,
            {
                "play_headline": "eval/play",
                "training_bridge": "eval/bridge",
                "sde_headline": "eval/sde",
                "monitor_current": "diag/monitor_current",
            },
        )

    def test_aliases_join_an_old_name_record_and_a_new_name_record(self) -> None:
        """The four recorded 200M runs carry play_headline/*; dual-emitting future
        runs carry eval/play/* too. Both must read as evidence, and an old name must
        never be rejected."""
        clip = GOOD_RUN["summaryMetrics"]["evaluation/clip"]
        old_name_run = {
            **GOOD_RUN,
            "summaryMetrics": {
                "play_headline/return_mean": 49.1,
                "evaluation/clip": clip,
                "_step": 99,
            },
        }
        self.assertEqual(check_cell(CELL, old_name_run, CONTRACT), [])
        new_name_run = {
            **GOOD_RUN,
            "summaryMetrics": {
                "eval/play/return_mean": 49.1,
                "evaluation/clip": clip,
                "_step": 99,
            },
        }
        self.assertEqual(check_cell(CELL, new_name_run, CONTRACT), [])

    def test_alias_set_contains_both_sides_of_every_pair(self) -> None:
        keys = set(metric_key_aliases("return_mean", "evaluation"))
        self.assertIn("return_mean", keys)
        self.assertIn("evaluation/return_mean", keys)
        for old, new in METRIC_PREFIX_MAP.items():
            self.assertIn(f"{old}/return_mean", keys)
            self.assertIn(f"{new}/return_mean", keys)

    def test_a_metric_under_no_known_name_is_still_a_failure(self) -> None:
        clip = GOOD_RUN["summaryMetrics"]["evaluation/clip"]
        # monitor_current/ IS a mapped old prefix, so it passes -- the point of the
        # map. A truly unknown name must still fail.
        mapped = {
            **GOOD_RUN,
            "summaryMetrics": {
                "monitor_current/return_mean": 1.0,
                "evaluation/clip": clip,
                "_step": 99,
            },
        }
        self.assertEqual(check_cell(CELL, mapped, CONTRACT), [])
        unmapped = {
            **GOOD_RUN,
            "summaryMetrics": {
                "random_section/return_mean": 1.0,
                "evaluation/clip": clip,
                "_step": 99,
            },
        }
        self.assertTrue(
            any(
                "absent from the panel" in failure
                for failure in check_cell(CELL, unmapped, CONTRACT)
            )
        )

    def test_task_id_mismatch_is_caught_at_the_evidence_layer(self) -> None:
        run = {
            **GOOD_RUN,
            "config": {
                "task_id": {"value": "Unitree-G1-Waves"},
                "run_uid": {"value": "uid-1"},
            },
        }
        self.assertTrue(
            any(failure.startswith("5:") for failure in check_cell(CELL, run, CONTRACT))
        )

    def test_unfinished_state_and_wrong_step_are_both_reported(self) -> None:
        run = {
            **GOOD_RUN,
            "state": "running",
            "summaryMetrics": {**GOOD_RUN["summaryMetrics"], "_step": 12},
            "lastHistoryStep": 12,
        }
        failures = check_cell(CELL, run, CONTRACT)
        self.assertEqual(len(failures), 2, failures)

    def test_a_truncated_history_fails_even_when_the_summary_is_right(self) -> None:
        """The 2026-09-04 failure: summary at 200M, charts frozen at 100M, every other
        assertion green. A plain `wandb sync` into a populated run id does exactly this."""
        run = {**GOOD_RUN, "lastHistoryStep": 40}
        failures = check_cell(CELL, run, CONTRACT)
        self.assertTrue(
            any("history ends at 40" in failure for failure in failures), failures
        )

    def test_an_absent_lastHistoryStep_does_not_invent_a_failure(self) -> None:
        """Older runs and API responses without the field stay verifiable on the rest."""
        run = {
            key: value for key, value in GOOD_RUN.items() if key != "lastHistoryStep"
        }
        self.assertEqual(check_cell(CELL, run, CONTRACT), [])

    def test_missing_run_uid_is_a_failure(self) -> None:
        run = {**GOOD_RUN, "config": {"task_id": {"value": "Unitree-G1-Stairs"}}}
        self.assertTrue(
            any(failure.startswith("6:") for failure in check_cell(CELL, run, CONTRACT))
        )

    def test_an_unratified_contract_is_refused(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "draft.yaml"
            path.write_text("ratified: false\n", encoding="utf-8")
            with self.assertRaises(EvidenceError):
                load_contract(path)


if __name__ == "__main__":
    unittest.main()
