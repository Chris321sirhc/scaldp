"""Checkpoint identity does not depend on a training recipe being admitted."""

import unittest
from unittest.mock import patch

from scaldp.training_eval.depth_adapters import (
    ROOT,
    depth_policy_schema,
    native_depth_checkpoint_stamp,
)
from scaldp.tasks import TASK_SPECS


class DepthSchemaSourceTests(unittest.TestCase):
    def test_all_depth_stamps_work_without_training_validation(self):
        with patch(
            "scaldp.config.validate_config",
            side_effect=AssertionError(
                "schema construction must not validate training"
            ),
        ) as validate:
            for task_id, spec in TASK_SPECS.items():
                if spec.camera_shape is None:
                    continue
                with self.subTest(task_id=task_id):
                    for version in (None, 1, 2):
                        schema = depth_policy_schema(
                            task_id=task_id, schema_version=version
                        )
                        self.assertEqual(schema["task_id"], task_id)
                        self.assertEqual(schema["observation"]["camera"], [1, 58, 87])
                    stamp = native_depth_checkpoint_stamp(task_id)
                    self.assertEqual(stamp["observation"], schema["observation"])
            validate.assert_not_called()

    def test_mixed_kd_recipe_still_refuses_training(self):
        from scaldp.config import load_config

        with self.assertRaisesRegex(
            ValueError, "teacher-free mixed runs require terrain.families"
        ):
            load_config(ROOT / "configs/trudi/candidate_a_go2_depth_smoke_schema2.yaml")
