"""Curriculum seeding for resume: helper behaviour, seed file contract, launcher wiring.

A resumed run must start from the recorded terrain-level occupancy instead of
mjlab's uniform build-time draw. These tests cover the seeding helper against a
stub terrain, the four seed JSONs under configs/trudi/curriculum-seed/, the
launcher's knob-and-file wiring per cell, and the trainer's application point:
after the runner's startup reset, before the first rollout.
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path

try:
    import torch

    REAL_TORCH = True
except ModuleNotFoundError:
    # Host-only run (/usr/bin/python3 has no torch): the seeding helper imports
    # torch at module level, so a shim keeps the import alive and the apply-path
    # tests skip. The occupancy, JSON-contract, and launcher classes stay runnable.
    REAL_TORCH = False
    torch = types.ModuleType("torch")  # type: ignore[assignment]
    torch.Tensor = object  # type: ignore[attr-defined]
    sys.modules["torch"] = torch

from scaldp.envs.curriculum_seed import (  # noqa: E402
    KNOB,
    SEED_SCHEMA_VERSION,
    SeedWithoutResumeError,
    apply_curriculum_seed,
    load_curriculum_seed,
    maybe_apply_from_environment,
    occupancy_assignments,
    refuse_seed_without_resume,
)
from scaldp.runs.startup import (  # noqa: E402
    InitialEpisodeClocksError,
    refuse_clocks_without_resume,
)

ROOT = Path(__file__).resolve().parents[2]
# Plan 06-code Batch C deleted the one-off 500M extension launcher; its seed
# wiring now lives in the campaign .env.
LAUNCHER_ENV = ROOT / "containers/kit/campaigns/2026-09-06-base500m-identity-extend.env"
PARENT_ENVS = (
    ROOT / "containers/kit/campaigns/2026-09-01-base100m-identity.env",
    ROOT / "containers/kit/campaigns/2026-09-02-base200m-identity-extend.env",
)
SEED_DIR = ROOT / "configs/trudi/curriculum-seed"

CELLS = (
    ("0", "Unitree-G1-Stairs", "stairs"),
    ("1", "Unitree-G1-Slopes", "slopes"),
    ("2", "Unitree-G1-RandomRough", "rough"),
    ("3", "Unitree-G1-Waves", "waves"),
)

# Row totals recorded at transition 200,278,016 (sidecar source_occupancy row
# sums; identical to the standing fallback row counts). Each cell sums to 4096.
RECORDED_ROW_COUNTS = {
    "stairs": [2153, 1242, 495, 195, 11],
    "slopes": [3032, 1006, 58],
    "rough": [4093, 3],
    "waves": [1341, 1318, 973, 392, 71, 1],
}


class StubTerrain:
    def __init__(
        self,
        num_envs: int = 6,
        rows: int = 3,
        columns: int = 4,
        with_origins: bool = True,
    ):
        self.terrain_levels = torch.zeros(num_envs, dtype=torch.long)
        self.terrain_types = torch.zeros(num_envs, dtype=torch.long)
        self.env_origins = torch.zeros(num_envs, 3)
        self.terrain_origins = (
            torch.arange(rows * columns * 3, dtype=torch.float).reshape(
                rows, columns, 3
            )
            if with_origins
            else None
        )


class StubScene:
    def __init__(self, terrain: StubTerrain) -> None:
        self.terrain = terrain


class StubEnv:
    def __init__(self, terrain: StubTerrain) -> None:
        self.scene = StubScene(terrain)


def cell_occupancy(
    rows: int = 3, columns: int = 4, num_envs: int = 6
) -> list[list[int]]:
    """A tiny occupancy with two envs on row 0 column 0, spread over the rest."""
    occupancy = [[0 for _ in range(columns)] for _ in range(rows)]
    occupancy[0][0] = 3
    occupancy[0][3] = 1
    occupancy[2][1] = 2
    assert sum(sum(row) for row in occupancy) == num_envs
    return occupancy


class OccupancyAssignmentTests(unittest.TestCase):
    def test_expands_row_major_deterministically(self) -> None:
        levels, types = occupancy_assignments(cell_occupancy(), num_envs=6)
        self.assertEqual(levels, [0, 0, 0, 0, 2, 2])
        self.assertEqual(types, [0, 0, 0, 3, 1, 1])
        again = occupancy_assignments(cell_occupancy(), num_envs=6)
        self.assertEqual((levels, types), again)

    def test_refuses_total_mismatch_instead_of_resampling(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "refusing to resample"):
            occupancy_assignments(cell_occupancy(), num_envs=5)

    def test_refuses_non_integer_cells_instead_of_coercing(self) -> None:
        for bad in (4.9, -0.9, 1.0, True, False, "2", None):
            with self.subTest(value=bad):
                occupancy = cell_occupancy()
                occupancy[1][1] = bad
                with self.assertRaisesRegex(ValueError, "must be integers"):
                    occupancy_assignments(occupancy, num_envs=6)

    def test_refuses_negative_cells(self) -> None:
        occupancy = cell_occupancy()
        occupancy[1][1] = -1
        occupancy[0][0] = 4
        with self.assertRaisesRegex(ValueError, "cannot be negative"):
            occupancy_assignments(occupancy, num_envs=6)

    def test_review_probe_no_longer_coerces_into_another_population(self) -> None:
        # Before the strict validator, int() turned this into four (0, 0) assignments.
        with self.assertRaisesRegex(ValueError, "must be integers"):
            occupancy_assignments([[4.9, -0.9, 0, 0]], 4)


@unittest.skipUnless(REAL_TORCH, "the apply path needs real torch tensors")
class ApplyCurriculumSeedTests(unittest.TestCase):
    def test_sets_levels_and_types_from_occupancy(self) -> None:
        terrain = StubTerrain()
        note = apply_curriculum_seed(
            StubEnv(terrain),
            {
                "schema_version": SEED_SCHEMA_VERSION,
                "source": {"kind": "clip_sidecar"},
                "occupancy": cell_occupancy(),
            },
        )
        levels, types = occupancy_assignments(cell_occupancy(), num_envs=6)
        self.assertEqual(terrain.terrain_levels.tolist(), levels)
        self.assertEqual(terrain.terrain_types.tolist(), types)
        self.assertIn("curriculum seed applied", note)

    def test_recomputes_env_origins_for_every_env_from_levels_and_types(self) -> None:
        terrain = StubTerrain()
        apply_curriculum_seed(
            StubEnv(terrain),
            {
                "schema_version": SEED_SCHEMA_VERSION,
                "source": {"kind": "clip_sidecar"},
                "occupancy": cell_occupancy(),
            },
        )
        expected = terrain.terrain_origins[
            terrain.terrain_levels, terrain.terrain_types
        ]
        self.assertTrue(torch.equal(terrain.env_origins, expected))

    def test_noop_when_terrain_origins_is_none(self) -> None:
        terrain = StubTerrain(with_origins=False)
        levels_before = terrain.terrain_levels.clone()
        types_before = terrain.terrain_types.clone()
        origins_before = terrain.env_origins.clone()
        note = apply_curriculum_seed(
            StubEnv(terrain),
            {
                "schema_version": SEED_SCHEMA_VERSION,
                "source": {"kind": "clip_sidecar"},
                "occupancy": cell_occupancy(),
            },
        )
        self.assertIn("not applied", note)
        self.assertTrue(torch.equal(terrain.terrain_levels, levels_before))
        self.assertTrue(torch.equal(terrain.terrain_types, types_before))
        self.assertTrue(torch.equal(terrain.env_origins, origins_before))

    def test_refuses_occupancy_total_mismatch(self) -> None:
        terrain = StubTerrain(num_envs=5)
        levels_before = terrain.terrain_levels.clone()
        with self.assertRaisesRegex(RuntimeError, "refusing to resample"):
            apply_curriculum_seed(
                StubEnv(terrain),
                {
                    "schema_version": SEED_SCHEMA_VERSION,
                    "source": {"kind": "clip_sidecar"},
                    "occupancy": cell_occupancy(),
                },
            )
        self.assertTrue(torch.equal(terrain.terrain_levels, levels_before))

    def test_refuses_assignment_outside_the_terrain_grid(self) -> None:
        terrain = StubTerrain(num_envs=6, rows=2)
        with self.assertRaisesRegex(RuntimeError, "rows"):
            apply_curriculum_seed(
                StubEnv(terrain),
                {
                    "schema_version": SEED_SCHEMA_VERSION,
                    "source": {"kind": "clip_sidecar"},
                    "occupancy": cell_occupancy(rows=3),
                },
            )


@unittest.skipUnless(REAL_TORCH, "the apply path needs real torch tensors")
class MaybeApplyFromEnvironmentTests(unittest.TestCase):
    def test_returns_none_when_knob_unset(self) -> None:
        terrain = StubTerrain()
        self.assertIsNone(maybe_apply_from_environment(StubEnv(terrain), environ={}))
        self.assertTrue(
            torch.equal(terrain.terrain_levels, torch.zeros(6, dtype=torch.long))
        )

    def test_applies_when_knob_points_at_a_seed_file(self) -> None:
        terrain = StubTerrain()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "seed.json"
            path.write_text(
                json.dumps(
                    {
                        "schema_version": SEED_SCHEMA_VERSION,
                        "source": {"kind": "clip_sidecar"},
                        "occupancy": cell_occupancy(),
                    }
                ),
                encoding="utf-8",
            )
            note = maybe_apply_from_environment(
                StubEnv(terrain), environ={KNOB: str(path)}
            )
        self.assertIsNotNone(note)
        self.assertIn("curriculum seed applied", note)

    def test_ignores_empty_knob(self) -> None:
        self.assertIsNone(
            maybe_apply_from_environment(StubEnv(StubTerrain()), environ={KNOB: ""})
        )


class SeedRequiresResumeTests(unittest.TestCase):
    """Decision 7: the trainer refuses a seed file unless the run resumes."""

    def test_seed_plus_no_resume_refuses(self) -> None:
        with self.assertRaises(SeedWithoutResumeError) as caught:
            refuse_seed_without_resume(None, environ={KNOB: "seed.json"})
        self.assertIn("--resume", str(caught.exception))
        self.assertIn(KNOB, str(caught.exception))

    def test_seed_plus_resume_proceeds(self) -> None:
        self.assertIsNone(
            refuse_seed_without_resume("model_final.pt", environ={KNOB: "seed.json"})
        )

    def test_no_seed_is_unchanged(self) -> None:
        self.assertIsNone(refuse_seed_without_resume(None, environ={}))
        self.assertIsNone(refuse_seed_without_resume("model_final.pt", environ={}))
        self.assertIsNone(refuse_seed_without_resume(None, environ={KNOB: ""}))


class ClocksRequireResumeTests(unittest.TestCase):
    """Decision 6: staggered episode timers are refused without --resume."""

    def test_randomized_plus_no_resume_refuses(self) -> None:
        with self.assertRaises(InitialEpisodeClocksError) as caught:
            refuse_clocks_without_resume("randomized", None)
        self.assertIn("--resume", str(caught.exception))

    def test_randomized_plus_resume_proceeds(self) -> None:
        self.assertIsNone(refuse_clocks_without_resume("randomized", "model_final.pt"))

    def test_off_and_absent_are_unchanged(self) -> None:
        self.assertIsNone(refuse_clocks_without_resume(None, None))
        self.assertIsNone(refuse_clocks_without_resume("off", None))
        self.assertIsNone(refuse_clocks_without_resume("off", "model_final.pt"))

    def test_unknown_mode_refuses(self) -> None:
        with self.assertRaisesRegex(InitialEpisodeClocksError, "unknown"):
            refuse_clocks_without_resume("chaotic", "model_final.pt")


class TrainerResumeOnlyWiringTests(unittest.TestCase):
    """The trainer refuses both resume-only options before any env work.

    Decision 7 refuses the seed file and Decision 6 refuses the clocks flag;
    both checks run directly after argument parsing, before the config load
    that precedes environment construction, so a refused invocation never
    builds or mutates an environment.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.source = (ROOT / "src/scaldp/runs/launch_base.py").read_text(
            encoding="utf-8"
        )

    def test_refusals_are_called_with_the_resume_flag(self) -> None:
        self.assertIn("refuse_seed_without_resume(args.resume)", self.source)
        self.assertIn(
            "refuse_clocks_without_resume(args.initial_episode_clocks, args.resume)",
            self.source,
        )

    def test_refusals_precede_config_load_and_environment_construction(self) -> None:
        parse_at = self.source.index("args = parser().parse_args()")
        main_at = self.source.index("def main() -> None:")
        seed_at = self.source.index("refuse_seed_without_resume(args.resume)")
        clocks_at = self.source.index(
            "refuse_clocks_without_resume(args.initial_episode_clocks, args.resume)"
        )
        config_at = self.source.index("config = load_profile_config(", main_at)
        # The BG merge wraps the Base env build in the BA training-video helper;
        # the first env construction is now the build_training_env call.
        build_at = self.source.index("env = build_training_env(", main_at)
        self.assertGreater(seed_at, parse_at)
        self.assertGreater(clocks_at, parse_at)
        self.assertLess(seed_at, config_at)
        self.assertLess(clocks_at, config_at)
        self.assertLess(seed_at, build_at)
        self.assertLess(clocks_at, build_at)

    def test_clocks_flag_exists_and_is_explicit_only(self) -> None:
        self.assertIn('"--initial-episode-clocks"', self.source)
        self.assertIn('choices=("off", "randomized")', self.source)
        # The resolved config gains the field only when explicitly given.
        self.assertIn("if args.initial_episode_clocks is not None:", self.source)
        self.assertIn(
            'config["initial_episode_clocks"] = args.initial_episode_clocks',
            self.source,
        )


class LauncherResumeWiringTests(unittest.TestCase):
    """Every launcher that passes a seed file also resumes (Decision 7 keeps
    them working unchanged): seed plus --resume proceeds."""

    # Plan 06-code Batch C migrated the 500M identity extension and the 500M
    # smoke off their one-off sbatch files into campaign .envs; their seed
    # wiring is asserted there.
    CAMPAIGN_ENVS = (
        ROOT / "containers/kit/campaigns/2026-09-06-base500m-identity-extend.env",
        ROOT / "containers/kit/campaigns/2026-09-06-base500m-smoke.env",
    )

    def test_every_seed_using_launcher_passes_resume(self) -> None:
        seed_launchers = []
        for sbatch in sorted((ROOT / "containers").glob("*.sbatch")):
            text = sbatch.read_text(encoding="utf-8")
            if '--env TRUDI_CURRICULUM_SEED="' in text:
                seed_launchers.append(sbatch.name)
                with self.subTest(launcher=sbatch.name):
                    self.assertRegex(text, r"--resume\b")
        # The remaining one-off seed users: the box-arms extension and the W-0j
        # extension. The 500M identity extension and the 500M smoke moved to
        # campaign .envs (plan 06-code Batch C) and are asserted below. The
        # fresh-only launchers (box-test, kneeankle, hiproll) refuse the knob
        # instead.
        self.assertEqual(
            seed_launchers,
            [
                "kit-trudi-box-arms-extend-500m.sbatch",
                "kit-trudi-w0j-extend-500m.sbatch",
            ],
        )

    def test_every_seed_using_campaign_env_passes_resume(self) -> None:
        extend = self.CAMPAIGN_ENVS[0].read_text(encoding="utf-8")
        for _cell, _task, family in CELLS:
            with self.subTest(family=family):
                self.assertIn(
                    f"configs/trudi/curriculum-seed/{family}_base500m_seed.json", extend
                )
        for cell, _task, _family in CELLS:
            with self.subTest(cell=cell):
                # The extension's seed knob is per-cell documented (train.sbatch
                # cannot resolve it per cell), so the resume pairing is asserted
                # on the cell args.
                args = re.search(
                    rf'^export CELL_{cell}_ARGS="(.*)"$', extend, flags=re.MULTILINE
                )
                assert args is not None
                self.assertRegex(args.group(1), r"--resume\b")
        smoke = self.CAMPAIGN_ENVS[1].read_text(encoding="utf-8")
        self.assertIn('export TRUDI_CURRICULUM_SEED="/workspace/', smoke)
        self.assertRegex(smoke, r"--resume\b")


class TrainerSeedPlacementTests(unittest.TestCase):
    """The seeded resume relocates robots after load, before the first rollout.

    Fix A (docs/stale/resume-seed-fix.md): the script applies the seed through
    ``trudi.runs.startup.maybe_seeded_startup``, which writes the recorded
    occupancy and then runs one curriculum-suppressed ``_reset_idx`` so the
    robots stand on the seeded tiles with fresh observations. History: smoke
    6817228 logged the placement spike from the construction resets, and the
    label-only W-0i 6931466 resume recorded 13.1/58.1 m tile-offset distances
    because the seed rewrites the assignment without moving anyone. The
    suppression is load-bearing: ``_reset_idx`` computes the curriculum term
    before placement, so an unsuppressed administrative reset would evaluate
    stale root positions against the seeded origins and could promote or
    demote erroneously. Without the knob the helper returns before touching
    anything.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.source = (ROOT / "src/scaldp/runs/launch_base.py").read_text(
            encoding="utf-8"
        )
        cls.training_start = (ROOT / "src/scaldp/runs/startup.py").read_text(
            encoding="utf-8"
        )

    def test_startup_relocation_is_unique_and_between_load_and_train(self) -> None:
        calls = re.findall(r"maybe_seeded_startup\(runner\)", self.source)
        self.assertEqual(
            len(calls), 1, "the startup relocation runs at exactly one point"
        )
        load_at = self.source.index("runner.load(args.resume)")
        startup_at = self.source.index("maybe_seeded_startup(runner)")
        constructor_at = self.source.index("runner = CTrudiMjlabRunner(")
        train_at = self.source.index("final = runner.train(")
        self.assertGreater(
            startup_at,
            constructor_at,
            "the relocation must follow the runner construction",
        )
        self.assertGreater(
            startup_at, load_at, "the relocation must follow the resume load"
        )
        self.assertLess(
            startup_at, train_at, "the relocation must precede the first rollout"
        )

    def test_knob_is_read_only_inside_trudi_and_result_is_announced(self) -> None:
        # The knob gate lives in trudi/ (curriculum_seed.KNOB, read by
        # training_start.maybe_seeded_startup): the script must not grow a
        # second os.environ read of the seed or diagnostics knobs.
        for knob in ("TRUDI_CURRICULUM_SEED", "TRUDI_STARTUP_DIAGNOSTICS"):
            self.assertNotIn(f'os.environ.get("{knob}"', self.source)
            self.assertNotIn(f'os.environ["{knob}"]', self.source)
        self.assertIn(
            'KNOB = "TRUDI_CURRICULUM_SEED"',
            (ROOT / "src/scaldp/envs/curriculum_seed.py").read_text(encoding="utf-8"),
        )
        block_at = self.source.index("maybe_seeded_startup(runner)")
        block = self.source[block_at : block_at + 400]
        self.assertIn("if startup is not None:", block)
        self.assertIn("startup relocation applied", block)

    def test_the_reset_suppression_and_rng_restore_exist_in_the_helper(self) -> None:
        # Behaviour load-bearing in the helper, pinned as source so a refactor
        # cannot silently drop them (the fake-based tests assert behaviour).
        self.assertIn(
            'with simulator_override(curriculum, "compute", _suppressed_compute):',
            self.training_start,
        )
        self.assertIn(
            "previous = target.__dict__.get(name, _ABSENT)",
            (ROOT / "src/scaldp/envs/instrumentation.py").read_text(),
        )
        self.assertIn("_reset_idx(all_env_ids)", self.training_start)
        self.assertIn("restore_rng_state(learner_rng", self.training_start)
        self.assertIn("_attach_curriculum_audit()", self.training_start)
        self.assertNotIn("redraws terrain levels uniformly", self.training_start)
        # The stale uniform-redraw explanation is corrected where it lived.
        seed_source = (ROOT / "src/scaldp/envs/curriculum_seed.py").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("redraws terrain levels uniformly", seed_source)
        self.assertIn("never\n    moves the robots", seed_source)
        # The superseded "zero displacement demotes everyone" explanation is gone.
        for source in (self.source, self.training_start, seed_source):
            self.assertNotIn("the displacement is zero", source)
            self.assertNotIn("demote nearly every", source)


class LoadCurriculumSeedTests(unittest.TestCase):
    def test_refuses_wrong_schema_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "seed.json"
            path.write_text(
                json.dumps(
                    {
                        "schema_version": "other/v9",
                        "source": {"kind": "x"},
                        "occupancy": [[1]],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "schema_version"):
                load_curriculum_seed(path)

    def test_refuses_occupancy_without_recorded_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "seed.json"
            path.write_text(
                json.dumps({"schema_version": SEED_SCHEMA_VERSION, "occupancy": [[1]]}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "source"):
                load_curriculum_seed(path)

    def test_refuses_fractional_occupancy_in_a_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "seed.json"
            path.write_text(
                json.dumps(
                    {
                        "schema_version": SEED_SCHEMA_VERSION,
                        "source": {"kind": "x"},
                        "occupancy": [[4.9, -0.9]],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "must be integers"):
                load_curriculum_seed(path)


class SeedFileContractTests(unittest.TestCase):
    """The four checked-in seed JSONs carry the recorded distributions."""

    def test_every_cell_file_matches_the_recorded_row_counts(self) -> None:
        for cell, task_id in ((cell, task) for _cell_id, task, cell in CELLS):
            with self.subTest(cell=cell):
                path = SEED_DIR / f"{cell}_base500m_seed.json"
                record = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(record["schema_version"], SEED_SCHEMA_VERSION)
                self.assertEqual(record["task_id"], task_id)
                self.assertEqual(record["grid_shape"], [10, 20])
                occupancy = record["occupancy"]
                self.assertEqual(len(occupancy), 10)
                self.assertEqual(all(len(row) == 20 for row in occupancy), True)
                row_counts = [sum(row) for row in occupancy]
                nonzero = [count for count in row_counts if count]
                self.assertEqual(nonzero, RECORDED_ROW_COUNTS[cell])
                self.assertEqual(sum(row_counts), 4096)
                # The file records which source produced it (sidecar or fallback).
                self.assertIn(
                    record["source"]["kind"], ("clip_sidecar", "fallback_row_counts")
                )

    def test_every_cell_file_loads_through_the_strict_validator(self) -> None:
        for _cell_id, _task, cell in CELLS:
            with self.subTest(cell=cell):
                loaded = load_curriculum_seed(SEED_DIR / f"{cell}_base500m_seed.json")
                levels, types = occupancy_assignments(
                    loaded["occupancy"], num_envs=4096
                )
                self.assertEqual((len(levels), len(types)), (4096, 4096))


class LauncherWiringTests(unittest.TestCase):
    """The 500M extension campaign records knob plus per-cell seed file.

    The old launcher passed `--env TRUDI_CURRICULUM_SEED` per cell; the shared
    train.sbatch cannot resolve an arbitrary env knob per cell, so the migrated
    campaign .env documents the mapping and the limitation instead (plan 06-code
    Batch C).
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.source = LAUNCHER_ENV.read_text(encoding="utf-8")

    def test_every_cell_sets_its_seed_file_and_the_knob_is_passed(self) -> None:
        for cell, _task, family in CELLS:
            with self.subTest(cell=cell):
                expected = f"configs/trudi/curriculum-seed/{family}_base500m_seed.json"
                self.assertIn(expected, self.source)
                self.assertTrue((ROOT / expected).is_file())
        # The knob cannot ride the per-cell mechanism (env var, not a flag, and
        # not a train.sbatch cell name); the .env header says so for the next
        # operator.
        self.assertIn("cannot ride", self.source)
        # The knob value rides the existing repo bind, so it points into /workspace.
        self.assertIn("TRUDI_CURRICULUM_SEED", self.source)
        self.assertIn("/workspace", self.source)

    def test_the_100m_and_200m_campaigns_do_not_pass_the_knob(self) -> None:
        for env in PARENT_ENVS:
            with self.subTest(env=env.name):
                self.assertNotIn(
                    "TRUDI_CURRICULUM_SEED", env.read_text(encoding="utf-8")
                )


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
