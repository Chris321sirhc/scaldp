from __future__ import annotations

import json
import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from scripts import ppo_router_demo
from scripts.ppo_router_demo import (
    ALL_ALIASES,
    FAMILIES,
    LEGACY_ALIASES,
    SPECIALIST_ALIASES,
    ManifestError,
    OraclePpoDispatcher,
    OutOfGridError,
    build_column_map,
    family_for_subterrain,
    load_manifest,
    resolve_ppo_alias,
    terrain_fingerprint,
    Tile,
    tile_from_world_position,
    verify_alias_checkpoint,
)


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "configs/karam_specialists/artifacts.json"
RETIRED_MANIFEST = ROOT / "configs/trudi/artifacts.json"


class PpoRouterManifestTests(unittest.TestCase):
    def test_all_aliases_match_manifest_task_and_checkpoint(self) -> None:
        manifest = load_manifest(MANIFEST)
        # The LIVE specialist set (D27, 2026-08-18). These were trained on the bare Unoise
        # ids, which is the headline contract, so no -Noisy suffix appears here.
        expected = {
            "stairs-spec": ("Unitree-G1-Stairs", "stairs/model_1999.pt"),
            "slopes-spec": ("Unitree-G1-Slopes", "slopes/model_1999.pt"),
            "rough-spec": ("Unitree-G1-RandomRough", "random_rough/model_1999.pt"),
            "waves-spec": ("Unitree-G1-Waves", "waves/model_1999.pt"),
        }
        self.assertEqual(set(SPECIALIST_ALIASES), set(expected))
        for alias, (task, checkpoint) in expected.items():
            resolved = resolve_ppo_alias(alias, manifest)
            self.assertEqual(
                (resolved.task_id, resolved.checkpoint), (task, checkpoint)
            )
            self.assertEqual(
                verify_alias_checkpoint(MANIFEST, ROOT, alias).sha256,
                resolved.sha256,
            )

    def test_retired_manifest_is_refused_unless_asked_for(self) -> None:
        # Fail-closed: the retired set still parses and still hash-verifies, so nothing
        # else would notice that its checkpoints are the superseded ones.
        with self.assertRaises(ManifestError):
            load_manifest(RETIRED_MANIFEST, allow_retired=False)
        retired = load_manifest(
            RETIRED_MANIFEST
        )  # path-derived default honours the ask
        self.assertEqual(retired["status"]["state"], "retired")

    def test_retired_aliases_still_resolve_against_the_retired_manifest(self) -> None:
        # The -Noisy ids are correct: these checkpoints were fine-tuned on the v1 FFS scan.
        # Pinned so the historical PV1-PV3 recordings stay reproducible.
        retired = load_manifest(RETIRED_MANIFEST)
        expected = {
            "stairs-ft": (
                "Unitree-G1-Stairs-Noisy",
                "wave_transfer/ckpt_stairs_ft_v1/model_17400.pt",
            ),
            "slopes-ft": (
                "Unitree-G1-Slopes-Noisy",
                "wave_transfer/ckpt_slopes_ft_v1/model_16998.pt",
            ),
            "roughonly-ft": (
                "Unitree-G1-RandomRough-Noisy",
                "wave_transfer/ckpt_roughonly_ft_v1/model_19998.pt",
            ),
            "waves-ft": (
                "Unitree-G1-Waves-Noisy",
                "wave_transfer/ckpt_waves_ft_v1/model_19998.pt",
            ),
            "teacher-v2": (
                "Unitree-G1-Rough",
                "wave_transfer/ckpt_teacher_v2/model_9999.pt",
            ),
        }
        self.assertEqual(set(LEGACY_ALIASES), set(expected))
        for alias, (task, checkpoint) in expected.items():
            resolved = resolve_ppo_alias(alias, retired)
            self.assertEqual(
                (resolved.task_id, resolved.checkpoint), (task, checkpoint)
            )

    def test_generalist_reference_is_absent_from_the_live_set(self) -> None:
        with self.assertRaises(ManifestError):
            resolve_ppo_alias("teacher-v2", load_manifest(MANIFEST))

    def test_corrupt_manifest_owned_copy_fails_closed(self) -> None:
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "configs/karam_specialists").mkdir(parents=True)
            (root / "artifacts/karam_specialists/stairs").mkdir(parents=True)
            (root / "configs/karam_specialists/artifacts.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )
            target = root / "artifacts/karam_specialists/stairs/model_1999.pt"
            target.write_bytes(b"corrupted checkpoint")
            with self.assertRaises(ManifestError):
                verify_alias_checkpoint(
                    root / "configs/karam_specialists/artifacts.json",
                    root,
                    "stairs-spec",
                )

    def test_shell_aliases_resolve_against_the_same_manifest(self) -> None:
        expected_tasks = {
            "stairs-spec": "Unitree-G1-Stairs",
            "slopes-spec": "Unitree-G1-Slopes",
            "rough-spec": "Unitree-G1-RandomRough",
            "waves-spec": "Unitree-G1-Waves",
            # the retired set, reachable only by naming its manifest
            "stairs-ft": "Unitree-G1-Stairs-Noisy",
            "teacher-v2": "Unitree-G1-Rough",
        }
        for alias, task in expected_tasks.items():
            environment = dict(os.environ, DRY_RUN="1")
            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/view.py"),
                    "--family",
                    "rsl",
                    "--alias",
                    alias,
                    "--host-port",
                    "18081",
                    "--dry-run",
                ],
                cwd=ROOT,
                env=environment,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(f"Task:       {task}", result.stdout)
            self.assertIn("Container checkpoint: artifacts/", result.stdout)


class PpoRouterExtractionTests(unittest.TestCase):
    """The grid math is one implementation, imported, not a copy in two places."""

    def test_grid_helpers_are_the_library_objects(self) -> None:
        from scaldp.envs import terrain as terrain_grid

        for name in (
            "OutOfGridError",
            "Tile",
            "TerrainColumn",
            "build_column_map",
            "family_for_subterrain",
            "tile_from_world_position",
        ):
            self.assertIs(
                getattr(ppo_router_demo, name),
                getattr(terrain_grid, name),
                f"{name} is a second copy, not the library object",
            )

    def test_the_library_module_stays_importable_without_torch(self) -> None:
        # scripts/ppo_router_demo.py is host-importable on purpose and imports
        # scaldp.envs.terrain (the implementation the trudi.envs.terrain
        # forwarder re-exports), so that module may not pull in torch, yaml,
        # mjlab or numpy.
        source = (
            Path(__file__).resolve().parents[2]
            / "src"
            / "scaldp"
            / "envs"
            / "terrain.py"
        ).read_text(encoding="utf-8")
        for forbidden in (
            "import torch",
            "import yaml",
            "import mjlab",
            "import numpy",
        ):
            self.assertNotIn(forbidden, source)


class PpoRouterMappingTests(unittest.TestCase):
    def test_family_mapping_is_explicit_and_fail_closed(self) -> None:
        self.assertEqual(family_for_subterrain("flat"), "rough")
        self.assertEqual(family_for_subterrain("random_rough"), "rough")
        self.assertEqual(family_for_subterrain("pyramid_stairs_inv"), "stairs")
        self.assertEqual(family_for_subterrain("hf_pyramid_slope"), "slopes")
        self.assertEqual(family_for_subterrain("wave"), "waves")
        with self.assertRaises(ValueError):
            family_for_subterrain("boxes")

    def test_curriculum_columns_mirror_mjlab_rule(self) -> None:
        values = {
            "flat": SimpleNamespace(proportion=0.2),
            "pyramid_stairs": SimpleNamespace(proportion=0.2),
            "hf_pyramid_slope": SimpleNamespace(proportion=0.2),
            "random_rough": SimpleNamespace(proportion=0.1),
            "wave": SimpleNamespace(proportion=0.3),
        }
        columns = build_column_map(values, 10)
        self.assertEqual(
            [item.sub_terrain for item in columns],
            [
                "flat",
                "flat",
                "pyramid_stairs",
                "pyramid_stairs",
                "hf_pyramid_slope",
                "hf_pyramid_slope",
                "random_rough",
                "wave",
                "wave",
                "wave",
            ],
        )
        self.assertEqual({item.family for item in columns}, set(FAMILIES))

    def test_world_position_mapping_centers_boundaries_and_out_of_grid(self) -> None:
        kwargs = dict(num_rows=5, num_cols=10, size_x=8.0, size_y=8.0)
        self.assertEqual(
            tile_from_world_position(-16.0, -36.0, **kwargs), Tile(row=0, col=0)
        )
        self.assertEqual(
            tile_from_world_position(0.0, 0.0, **kwargs), Tile(row=2, col=5)
        )
        self.assertEqual(
            tile_from_world_position(19.999, 39.999, **kwargs), Tile(row=4, col=9)
        )
        self.assertEqual(
            tile_from_world_position(-19.999, -39.999, **kwargs), Tile(row=0, col=0)
        )
        self.assertEqual(
            tile_from_world_position(-12.001, -32.001, **kwargs), Tile(row=0, col=0)
        )
        self.assertEqual(
            tile_from_world_position(-12.0, -32.0, **kwargs), Tile(row=1, col=1)
        )
        with self.assertRaises(OutOfGridError):
            tile_from_world_position(-20.001, 40.0, **kwargs)
        with self.assertRaises(OutOfGridError):
            tile_from_world_position(20.0, 0.0, **kwargs)

    def test_fingerprint_is_stable_and_contains_mapping_inputs(self) -> None:
        first = terrain_fingerprint(
            size=(8.0, 8.0),
            border_width=10.0,
            num_rows=5,
            num_cols=10,
            curriculum=True,
            seed=0,
            sub_terrains={"flat": 0.5, "wave": 0.5},
        )
        second = terrain_fingerprint(
            size=(8.0, 8.0),
            border_width=10.0,
            num_rows=5,
            num_cols=10,
            curriculum=True,
            seed=0,
            sub_terrains={"flat": 0.5, "wave": 0.5},
        )
        self.assertEqual(first, second)
        self.assertEqual(first[1]["num_cols"], 10)


@unittest.skipUnless(
    importlib.util.find_spec("torch"), "dispatcher tests require the sim container"
)
class PpoRouterDispatcherTests(unittest.TestCase):
    def test_hard_switch_uses_expected_actor_without_reload(self) -> None:
        import torch

        class Actor:
            def __init__(self, value: float) -> None:
                self.value = value
                self.calls = 0

            def __call__(self, observation):
                self.calls += 1
                return torch.full((observation.shape[0], 29), self.value)

        actors = {
            family: Actor(float(index + 1)) for index, family in enumerate(FAMILIES)
        }
        router = SimpleNamespace(teachers=actors)
        columns = tuple(
            # one column per family, then repeat the last family for a 4-column grid
            type(
                "Column", (), {"column": index, "sub_terrain": family, "family": family}
            )()
            for index, family in enumerate(FAMILIES)
        )
        dispatcher = OraclePpoDispatcher(
            router,
            columns,
            num_rows=1,
            num_cols=4,
            size_x=8.0,
            size_y=8.0,
        )
        observation = torch.zeros(1, 285)
        action = dispatcher(observation, torch.tensor([[0.0, -12.0]]))
        self.assertTrue(torch.all(action == 1.0))
        self.assertEqual(dispatcher.route_alias, ["stairs-spec"])
        action = dispatcher(observation, torch.tensor([[0.0, -4.0]]))
        self.assertTrue(torch.all(action == 2.0))
        self.assertEqual(dispatcher.switch_count, 1)
        self.assertEqual(actors["stairs"].calls, 1)
        self.assertEqual(actors["slopes"].calls, 1)
        self.assertEqual(sum(actor.calls for actor in actors.values()), 2)

    def test_out_of_grid_returns_zero_and_requests_stop(self) -> None:
        import torch

        class Actor:
            def __call__(self, observation):
                return torch.ones((observation.shape[0], 29))

        router = SimpleNamespace(teachers={family: Actor() for family in FAMILIES})
        columns = tuple(
            type(
                "Column",
                (),
                {"column": index, "sub_terrain": "flat", "family": "rough"},
            )()
            for index in range(2)
        )
        dispatcher = OraclePpoDispatcher(
            router,
            columns,
            num_rows=1,
            num_cols=2,
            size_x=8.0,
            size_y=8.0,
        )
        action = dispatcher(torch.zeros(1, 285), torch.tensor([[100.0, 0.0]]))
        self.assertTrue(torch.count_nonzero(action).item() == 0)
        self.assertTrue(dispatcher.stop_requested)
        self.assertIn("outside", dispatcher.stop_reason or "")


if __name__ == "__main__":
    unittest.main()
