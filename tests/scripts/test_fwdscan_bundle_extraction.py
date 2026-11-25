"""The forward bundle retains exactly the inference state and output behavior."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError as error:  # pragma: no cover - run in the simulator environment
    raise unittest.SkipTest("PyTorch tests run in the simulator environment") from error

from scaldp.inference.adapters.ppo import load_ppo_actor
from scaldp.observations.contracts import facts
from scripts.extract_fwdscan_teacher_bundle import (
    FAMILIES,
    _plain_observation_spec,
    extract_actor,
    prove_actor_equivalence,
)


def full_checkpoint(path: Path) -> None:
    actor = {
        "obs_normalizer._mean": torch.randn(1, 388),
        "obs_normalizer._var": torch.rand(1, 388) + 1,
        "obs_normalizer._std": torch.rand(1, 388) + 1,
        "obs_normalizer.count": torch.tensor(1000),
    }
    dims = (388, 512, 256, 128, 12)
    for layer, (source, target) in enumerate(zip(dims, dims[1:])):
        index = layer * 2
        actor[f"mlp.{index}.weight"] = torch.randn(target, source)
        actor[f"mlp.{index}.bias"] = torch.randn(target)
    actor["distribution.std_param"] = torch.ones(12)
    torch.save({
        "actor_state_dict": actor,
        "critic_state_dict": {"not_in_bundle": torch.ones(1)},
        "optimizer_state_dict": {"moments": torch.ones(1_000_000)},
        "iter": 5086,
        "infos": {"training_metadata": "not shipped"},
    }, path)


class ForwardBundleExtractionTests(unittest.TestCase):
    @staticmethod
    def _snapshot_for_native_task(cfg):
        native_group = facts(cfg.observations["actor"])
        preflight = {
            "input_schema": {
                "profile": "scan",
                "groups": {"actor": [388]},
                "manager": {"actor": native_group},
            },
            "history": {"actor": {"flatten_history_dim": True, "history_length": 1}},
            "normalization": {"kind": "EmpiricalNormalization", "eps": 0.01},
        }
        sensor = next(
            item
            for item in cfg.scene.sensors
            if item.name == "forward_terrain_scan"
        )
        identity = {
            "baseline_config": {
                "env": {
                    "scene": {
                        "sensors": [
                            {
                                "name": sensor.name,
                                "frame": {},
                                "pattern": {},
                                "ray_alignment": "yaw",
                                "max_distance": 5.0,
                                "exclude_parent_body": True,
                                "include_geom_groups": [0, 1, 2],
                            }
                        ]
                    }
                }
            }
        }
        # Production preflight/identity snapshots pass through sorted JSON.
        return (
            json.loads(json.dumps(preflight, sort_keys=True)),
            json.loads(json.dumps(identity, sort_keys=True)),
        )

    def test_manifest_actor_term_order_comes_from_all_pinned_native_factories(self):
        import mjlab.tasks  # noqa: F401
        import src.tasks  # noqa: F401
        from mjlab.tasks.registry import load_env_cfg

        expected = [
            "base_ang_vel",
            "projected_gravity",
            "command",
            "phase",
            "joint_pos",
            "joint_vel",
            "actions",
            "height_scan",
        ]
        for family, (_, _, task_id) in FAMILIES.items():
            with self.subTest(family=family):
                cfg = load_env_cfg(task_id, play=False)
                native_order = list(cfg.observations["actor"].terms)
                self.assertEqual(native_order, expected)
                preflight, identity = self._snapshot_for_native_task(cfg)
                snapshot_terms = (
                    preflight["input_schema"]["manager"]["actor"]["fields"]["terms"]
                )
                self.assertEqual(list(snapshot_terms), sorted(expected))

                exported = _plain_observation_spec(preflight, identity, task_id)
                self.assertEqual(exported["term_order"], native_order)
                self.assertEqual(
                    [term["name"] for term in exported["terms"]], native_order
                )

    def test_native_actor_term_keys_must_match_sorted_snapshot(self):
        import mjlab.tasks  # noqa: F401
        import src.tasks  # noqa: F401
        from mjlab.tasks.registry import load_env_cfg

        task_id = FAMILIES["stairs"][2]
        cfg = load_env_cfg(task_id, play=False)
        preflight, identity = self._snapshot_for_native_task(cfg)
        terms = preflight["input_schema"]["manager"]["actor"]["fields"]["terms"]
        terms.pop("height_scan")
        with self.assertRaisesRegex(ValueError, "native actor terms differ"):
            _plain_observation_spec(preflight, identity, task_id)

    def test_extraction_keeps_actor_and_normalizer_only_with_equal_outputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, bundle = root / "full.pt", root / "actor.pt"
            full_checkpoint(source)
            extract_actor(source, bundle)
            prove_actor_equivalence(source, bundle)
            original = torch.load(source, map_location="cpu", weights_only=False)
            extracted = torch.load(bundle, map_location="cpu", weights_only=False)
            self.assertEqual(set(extracted), {"actor_state_dict"})
            self.assertEqual(set(extracted["actor_state_dict"]), {
                key for key in original["actor_state_dict"]
                if key.startswith("mlp.") or key.startswith("obs_normalizer.") or key == "distribution.std_param"
            })
            self.assertTrue(torch.equal(
                extracted["actor_state_dict"]["distribution.std_param"],
                original["actor_state_dict"]["distribution.std_param"],
            ))
            self.assertLess(bundle.stat().st_size, source.stat().st_size)
            loaded = load_ppo_actor(
                bundle, "cpu", expected_contract=(388, 12), normalizer_epsilon=0.01
            )
            self.assertEqual(loaded.obs_normalizer.eps, 0.01)


if __name__ == "__main__":
    unittest.main()
