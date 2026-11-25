"""Local source resolution for playback; fixtures stay small and offline."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import torch

from scaldp.playback.sources import resolve_source


class PlaybackSourceResolverTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(dir="/tmp")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    @staticmethod
    def base_payload(task_id: str = "Unitree-G1-Stairs") -> dict:
        return {
            "format_version": 3,
            "profile": "canonical_reverse_base",
            "resolved_config": {"task_id": task_id},
            "actor": {},
        }

    @staticmethod
    def depth_ppo_payload(task_id: str = "Unitree-Go2-Stairs-G1Cmd-Depth") -> dict:
        return {
            "format_version": 1,
            "infos": {"depth_schema": {"task_id": task_id}},
            "actor_state_dict": {},
        }

    def save(self, path: Path, payload: dict) -> bytes:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, path)
        return path.read_bytes()

    def write_json(self, path: Path, value: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")

    def test_explicit_base_checkpoint_returns_source_and_hash_of_selected_bytes(self):
        checkpoint = self.root / "model_123.pt"
        payload = self.base_payload()
        raw = self.save(checkpoint, payload)

        source = resolve_source(checkpoint=checkpoint)

        self.assertEqual(source.checkpoint, checkpoint)
        self.assertEqual(source.task_id, "Unitree-G1-Stairs")
        self.assertEqual(source.config, payload["resolved_config"])
        self.assertEqual(source.payload["resolved_config"]["task_id"], source.task_id)
        self.assertEqual(source.sha256, hashlib.sha256(raw).hexdigest())
        self.assertIsInstance(source.loader, str)
        self.assertTrue(source.loader)
        self.assertIsNone(source.run_id)

    def test_run_prefers_existing_run_complete_final_checkpoint(self):
        run = self.root / "run"
        final = run / "model_final.pt"
        self.save(run / "model_900.pt", self.base_payload("wrong-numbered-task"))
        self.save(final, self.base_payload("Unitree-G1-Waves"))
        self.write_json(run / "run_complete.json", {"final_checkpoint": str(final)})

        source = resolve_source(run=run)

        self.assertEqual(source.checkpoint, final)
        self.assertEqual(source.task_id, "Unitree-G1-Waves")

    def test_run_completion_absolute_checkpoint_path_uses_selected_run_basename(self):
        run = self.root / "selected-run"
        local_final = run / "model_final.pt"
        old_final = self.root / "workspace/logs/old-run/model_final.pt"
        self.save(local_final, self.base_payload("Unitree-G1-Waves"))
        self.save(old_final, self.base_payload("wrong-old-run-task"))
        self.write_json(run / "run_complete.json", {"final_checkpoint": str(old_final)})

        source = resolve_source(run=run)

        self.assertEqual(source.checkpoint, local_final)
        self.assertEqual(source.task_id, "Unitree-G1-Waves")

    def test_run_completion_nested_relative_checkpoint_path_uses_local_basename(self):
        run = self.root / "selected-run"
        local_final = run / "model_final.pt"
        self.save(local_final, self.base_payload("Unitree-G1-Waves"))
        self.write_json(
            run / "run_complete.json",
            {"final_checkpoint": "logs/old-run/model_final.pt"},
        )

        source = resolve_source(run=run)

        self.assertEqual(source.checkpoint, local_final)
        self.assertEqual(source.task_id, "Unitree-G1-Waves")

    def test_run_uses_greatest_numeric_checkpoint_without_completion_marker(self):
        run = self.root / "run"
        expected = run / "model_120.pt"
        self.save(run / "model_9.pt", self.base_payload("wrong-small"))
        self.save(run / "model_40.pt", self.base_payload("wrong-middle"))
        self.save(expected, self.base_payload("Unitree-G1-Rough"))
        self.save(run / "model_final.pt", self.base_payload("wrong-final-alias"))

        source = resolve_source(run=run)

        self.assertEqual(source.checkpoint, expected)
        self.assertEqual(source.task_id, "Unitree-G1-Rough")

    def test_run_uses_final_alias_when_it_is_the_only_historical_checkpoint(self):
        run = self.root / "historical-export"
        final = run / "model_final.pt"
        self.save(final, self.base_payload("Unitree-G1-Waves"))

        source = resolve_source(run=run)

        self.assertEqual(source.checkpoint, final)
        self.assertEqual(source.task_id, "Unitree-G1-Waves")

    def test_run_does_not_guess_arbitrary_pt_alias_without_completion_marker(self):
        run = self.root / "arbitrary-export"
        self.save(run / "best.pt", self.base_payload("Unitree-G1-Waves"))

        with self.assertRaises(FileNotFoundError):
            resolve_source(run=run)

    def test_run_refuses_missing_checkpoint_named_by_completion_marker(self):
        run = self.root / "run"
        self.save(run / "model_120.pt", self.base_payload("Unitree-G1-Rough"))
        self.write_json(
            run / "run_complete.json",
            {"final_checkpoint": str(run / "missing-final.pt")},
        )

        with self.assertRaises(FileNotFoundError):
            resolve_source(run=run)

    def test_depth_ppo_task_comes_from_checkpoint_depth_schema(self):
        checkpoint = self.root / "depth-ppo.pt"
        self.save(checkpoint, self.depth_ppo_payload())

        source = resolve_source(checkpoint=checkpoint)

        self.assertEqual(source.task_id, "Unitree-Go2-Stairs-G1Cmd-Depth")
        self.assertEqual(source.checkpoint, checkpoint)
        self.assertEqual(
            source.payload["infos"]["depth_schema"]["task_id"], source.task_id
        )

    def test_privileged_ppo_task_comes_from_eval_preflight_training_task_id(self):
        checkpoint = self.root / "privileged-ppo.pt"
        task_id = "Unitree-Go2-Stairs-G1Cmd-Depth-Privileged"
        self.save(
            checkpoint,
            {
                "format_version": 1,
                "infos": {
                    "privileged_teacher": {},
                    "eval_preflight": {
                        "training_task_id": task_id,
                        "actor_family": "go2_depth_privileged_ppo",
                    },
                },
                "actor_state_dict": {},
            },
        )

        source = resolve_source(checkpoint=checkpoint)

        self.assertEqual(source.task_id, task_id)
        self.assertEqual(source.loader, "go2_depth_privileged_ppo")

    def test_run_sidecar_can_supply_ppo_task_when_checkpoint_metadata_omits_it(self):
        run = self.root / "ppo-run"
        checkpoint = run / "model_20.pt"
        self.save(checkpoint, {"format_version": 1, "actor_state_dict": {}})
        self.write_json(
            run / "ppo_run_identity.json", {"task": "Unitree-Go2-Rough-G1Cmd-Depth"}
        )

        source = resolve_source(run=run)

        self.assertEqual(source.checkpoint, checkpoint)
        self.assertEqual(source.task_id, "Unitree-Go2-Rough-G1Cmd-Depth")

    def test_explicit_task_must_match_checkpoint_task(self):
        checkpoint = self.root / "model_10.pt"
        self.save(checkpoint, self.base_payload("Unitree-G1-Stairs"))

        with self.assertRaises(ValueError):
            resolve_source(checkpoint=checkpoint, task="Unitree-G1-Slopes")

    def test_exactly_one_source_selector_is_required(self):
        checkpoint = self.root / "model_10.pt"
        self.save(checkpoint, self.base_payload())

        with self.assertRaises(ValueError):
            resolve_source()
        with self.assertRaises(ValueError):
            resolve_source(
                run=self.root,
                checkpoint=checkpoint,
                wandb_run="entity/project/run-id",
            )

    def test_missing_checkpoint_and_empty_run_are_refused(self):
        with self.assertRaises((FileNotFoundError, ValueError)):
            resolve_source(checkpoint=self.root / "absent.pt")
        empty_run = self.root / "empty-run"
        empty_run.mkdir()
        with self.assertRaises((FileNotFoundError, ValueError)):
            resolve_source(run=empty_run)

    def test_unknown_multihead_and_dppo_payloads_are_refused(self):
        cases = {
            "unknown": {
                "unrecognized": True,
                "resolved_config": {"task_id": "Unitree-G1-Stairs"},
            },
            "multihead": {
                "format_version": 1,
                "algorithm": "multihead",
                "resolved_config": {"task_id": "Unitree-G1-Stairs"},
                "student_checkpoint": {"metadata": {"families": ["stairs", "rough"]}},
            },
            "dppo": {
                "format_version": 1,
                "algorithm": "dppo",
                "actor": {},
                "resolved_config": {"task_id": "Unitree-G1-Stairs"},
            },
        }
        for name, payload in cases.items():
            with self.subTest(name=name):
                checkpoint = self.root / f"{name}.pt"
                self.save(checkpoint, payload)
                with self.assertRaises(ValueError):
                    resolve_source(checkpoint=checkpoint)

    def test_full_wandb_identity_resolves_local_run_identity_sidecar(self):
        runs = self.root / "runs"
        run = runs / "base-run"
        checkpoint = run / "model_50.pt"
        self.save(checkpoint, self.base_payload("Unitree-G1-Stairs"))
        self.write_json(
            run / "run_identity.json",
            {
                "wandb_run_id": "abc123",
                "entity": "research-group",
                "project": "scaldp",
            },
        )

        source = resolve_source(
            wandb_run="research-group/scaldp/abc123", run_roots=(runs,)
        )

        self.assertEqual(source.checkpoint, checkpoint)
        self.assertEqual(source.task_id, "Unitree-G1-Stairs")
        self.assertEqual(source.run_id, "abc123")

    def test_full_wandb_identity_resolves_local_ppo_identity_sidecar(self):
        runs = self.root / "runs"
        run = runs / "depth-run"
        checkpoint = run / "model_70.pt"
        self.save(checkpoint, self.depth_ppo_payload("Unitree-Go2-Rough-G1Cmd-Depth"))
        self.write_json(
            run / "ppo_run_identity.json",
            {
                "wandb_run_id": "ppo789",
                "entity": "research-group",
                "project": "go2-depth",
            },
        )

        source = resolve_source(
            wandb_run="research-group/go2-depth/ppo789", run_roots=(runs,)
        )

        self.assertEqual(source.checkpoint, checkpoint)
        self.assertEqual(source.task_id, "Unitree-Go2-Rough-G1Cmd-Depth")
        self.assertEqual(source.run_id, "ppo789")

    def test_ambiguous_local_wandb_identity_is_refused(self):
        runs = self.root / "runs"
        identity = {
            "wandb_run_id": "same-id",
            "entity": "entity",
            "project": "project",
        }
        for name in ("first", "second"):
            run = runs / name
            self.save(run / "model_1.pt", self.base_payload())
            self.write_json(run / "run_identity.json", identity)

        with self.assertRaises(ValueError):
            resolve_source(wandb_run="entity/project/same-id", run_roots=(runs,))


if __name__ == "__main__":
    unittest.main()


def test_conflicting_observation_contract_sidecar_refuses(tmp_path):
    import pytest
    import yaml

    checkpoint = tmp_path / "model_1.pt"
    config = {"task_id": "Ant-Flat", "contract": {"action_dim": 8}}
    torch.save({"actor": {}, "resolved_config": config}, checkpoint)
    (tmp_path / "resolved_config.yaml").write_text(
        yaml.safe_dump({**config, "contract": {"action_dim": 12}})
    )
    with pytest.raises(ValueError, match="contract conflicts"):
        resolve_source(checkpoint=checkpoint)


def test_native_ppo_completion_selects_zero_based_checkpoint(tmp_path):
    checkpoint = tmp_path / "model_5086.pt"
    torch.save(
        {
            "actor_state_dict": {},
            "infos": {"depth_schema": {"task_id": "Unitree-Go2-Stairs-G1Cmd-Depth"}},
        },
        checkpoint,
    )
    (tmp_path / "ppo_run_identity.json").write_text("{}")
    (tmp_path / "run_complete.json").write_text(
        json.dumps(
            {
                "end_iterations": 5087,
                "end_transitions": 500072448,
                "target_iterations": 5087,
                "target_transitions": 500072448,
            }
        )
    )
    source = resolve_source(run=tmp_path)
    assert source.checkpoint == checkpoint


def test_sidecar_uniform_bounds_accepts_producer_scalar_codec(tmp_path):
    import yaml

    checkpoint = tmp_path / "model_final.pt"
    config = {"task_id": "Ant-Flat", "diffusion": {"action_bounds": 1.0, "steps": 8}}
    torch.save({"actor": {}, "resolved_config": config}, checkpoint)
    sidecar = {
        **config,
        "diffusion": {
            "action_bounds": {"b": [0] * 8, "c": [1] * 8, "joints": list("abcdefgh")},
            "steps": 8,
        },
    }
    (tmp_path / "resolved_config.yaml").write_text(yaml.safe_dump(sidecar))
    assert resolve_source(run=tmp_path).config == config


def test_sidecar_bounds_or_sampler_changes_still_refuse(tmp_path):
    import pytest
    import yaml

    checkpoint = tmp_path / "model_final.pt"
    config = {"task_id": "Ant-Flat", "diffusion": {"action_bounds": 1.0, "steps": 8}}
    torch.save({"actor": {}, "resolved_config": config}, checkpoint)
    for change in (
        {"action_bounds": 2.0, "steps": 8},
        {"action_bounds": {"b": [0.1] * 8, "c": [1] * 8}, "steps": 8},
        {"action_bounds": 1.0, "steps": 4},
    ):
        (tmp_path / "resolved_config.yaml").write_text(
            yaml.safe_dump({**config, "diffusion": change})
        )
        with pytest.raises(ValueError, match="diffusion conflicts"):
            resolve_source(run=tmp_path)


def test_sidecar_nonuniform_bounds_joint_order_still_refuses(tmp_path):
    import pytest
    import yaml

    bounds = {"b": [0] * 8, "c": list(range(1, 9)), "joints": list("abcdefgh")}
    config = {"task_id": "Ant-Flat", "diffusion": {"action_bounds": bounds}}
    torch.save({"actor": {}, "resolved_config": config}, tmp_path / "model_final.pt")
    swapped = {**bounds, "joints": list("bacdefgh")}
    (tmp_path / "resolved_config.yaml").write_text(
        yaml.safe_dump({**config, "diffusion": {"action_bounds": swapped}})
    )
    with pytest.raises(ValueError, match="diffusion conflicts"):
        resolve_source(run=tmp_path)
