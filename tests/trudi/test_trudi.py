from __future__ import annotations

import copy
import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

try:
    import torch
except (
    ImportError
) as error:  # Host is intentionally torch-free; run this suite in the sim image.
    raise unittest.SkipTest("PyTorch tests run in unitree-rl-mjlab:latest") from error

from scaldp.trainers.base.reverse import (
    ReverseBaseTrainer as CTrudiTrainer,
)
from scaldp.checkpoints.contracts import (
    STUDENT_CHECKPOINT_FORMAT_VERSION,
)
from scaldp.checkpoints.io import (
    load_checkpoint,
    save_checkpoint,
)
from scaldp.config import (
    LEGACY_FAMILIES,
    MODE_SUFFIXES,
    TASKS,
    TERRAIN_FAMILIES,
    load_config,
    load_student_config,
    validate_config,
    validate_student_config,
    verify_artifacts,
)
from scaldp.policies.diffusion import (
    DiffusionActor,
    is_pre_repair_actor_state,
    merge_pre_repair_actor_state,
)
from scaldp.trainers.dppo import (
    DiffusionPPO,
)
from scaldp.supervision.manifests import (
    CANONICAL_FAMILIES,
    DEFAULT_TEACHER_MANIFEST,
    RETIRED_TEACHER_MANIFEST,
    ManifestError,
    load_family_set,
    ordered_families,
)
from scaldp.envs.mjlab import E3_TWIST_SNAPSHOT_KEY
from scaldp.envs.instrumentation import (
    _quat_inverse_rotate_wxyz,
    _raw_body_twist,
    make_e3_snapshot_env_class,
)
from scaldp.policies.critic import DistributionalCritic
from scaldp.supervision.oracle import OracleTerrainLabels, route_switches
from scaldp.envs.mixed_recipe import MIXED_FAMILY_TASK_ID
from scaldp.envs.oracle import OracleLabelEnv
from scaldp.envs.mixed_recipe import (
    configure_mixed_family_terrain,
    restrict_sub_terrains,
)
from scaldp.observations.perception import (
    MissingStereoReconstructor,
    PerceptionAdapter,
    TemporalObservationBuffer,
)
from scaldp.runs.runner import CTrudiMjlabRunner
from scaldp.runs.metadata import checkpoint_metadata
from scaldp.training_eval.common import _consume_e3_snapshot, _twist_errors
from scaldp.trainers.storage.rollout import (
    RolloutStorage,
    StudentRolloutBatch,
    StudentRolloutStorage,
)
from scaldp.envs.terrain import Tile, build_column_map, tile_from_world_position
from scaldp.policies.multihead import (
    MultiTeacherStudent,
    kd_weight,
)
from scaldp.runs.multihead_runner import (
    StudentMjlabRunner,
    oracle_metrics,
)
from scaldp.trainers.multihead import (
    STUDENT_TRAINER_CHECKPOINT_FORMAT_VERSION,
    MultiTeacherStudentTrainer,
)
from scaldp.supervision.ppo import (
    FrozenPpoTeacher,
    TeacherRouter,
    load_teacher_manifest,
)


ROOT = Path(__file__).resolve().parents[2]


def tiny_config() -> dict:
    config = load_config(ROOT / "configs/trudi/stairs.yaml")
    config["training"].update(rollout_steps=2, epochs=2, minibatches=2)
    config["network"].update(
        actor_width=32,
        actor_layers=1,
        critic_width=32,
        critic_atoms=11,
        critic_support=[-10.0, 10.0],
        auxiliary_feature_dim=16,
    )
    config["diffusion"].update(steps=2, initial_std=1.0)
    return config


class ConfigAndArtifactTests(unittest.TestCase):
    def test_configs_and_mapping(self) -> None:
        # TASKS is a cross product of terrain family x mode suffix, so several task ids
        # resolve to one campaign config -- the config carries the BARE (headline Unoise)
        # id and the modes are evaluation-time swaps of it. See
        # docs/current/task-mode-axis.md. Asserting config["task_id"] == task therefore
        # cannot hold; what must hold is that every family has a config, its declared
        # task_id is a known task, and both agree on the family. Ant-Flat is not part
        # of this cross product: its overlay is named for the task, and it carries no
        # `teacher` because Base never loads one -- both asserted below.
        g1_tasks = {
            f"{task}{suffix}": family
            for mapping in (TERRAIN_FAMILIES, LEGACY_FAMILIES)
            for task, family in mapping.items()
            for suffix in MODE_SUFFIXES
        }
        for task, family in g1_tasks.items():
            config = load_config(ROOT / f"configs/trudi/{family}.yaml")
            self.assertIn(config["task_id"], TASKS)
            self.assertEqual(TASKS[config["task_id"]], family)
            self.assertEqual(config["teacher"], family)

    def test_ant_flat_overlay_matches_its_task_mapping(self) -> None:
        config = load_config(ROOT / "configs/trudi/ant_flat.yaml")
        self.assertEqual(config["task_id"], "Ant-Flat")
        self.assertEqual(TASKS[config["task_id"]], "flat")
        self.assertEqual(config["terrain_family"], "flat")
        self.assertNotIn("teacher", config)

    def test_manifest_hashes(self) -> None:
        # The retired manifest still hash-verifies; it is the archives it names that are
        # stale, not the digests. Kept so the historical bundle stays checkable.
        manifest_path = ROOT / RETIRED_TEACHER_MANIFEST
        self.assertEqual(len(verify_artifacts(manifest_path, ROOT)), 7)

    def test_actual_teachers_share_contract(self) -> None:
        # The LIVE specialist set (D27, 2026-08-18). Loading it by default is the point:
        # if the default ever slid back to the retired manifest, this would still pass on
        # contract shape alone, so the guard below is what actually catches it.
        router = load_teacher_manifest(ROOT / DEFAULT_TEACHER_MANIFEST, ROOT)
        self.assertEqual(set(router.teachers), set(TeacherRouter.families))
        self.assertTrue(
            all(teacher.observation_dim == 285 for teacher in router.teachers.values())
        )
        self.assertTrue(
            all(teacher.action_dim == 29 for teacher in router.teachers.values())
        )

    def test_actual_manifest_can_load_only_stairs(self) -> None:
        router = load_teacher_manifest(
            ROOT / DEFAULT_TEACHER_MANIFEST, ROOT, families=("stairs",)
        )
        self.assertEqual(router.families, ("stairs",))
        self.assertEqual(set(router.teachers), {"stairs"})

    def test_requested_manifest_family_error_names_missing_family(self) -> None:
        with self.assertRaisesRegex(ValueError, r"gravel.*sand"):
            load_teacher_manifest(
                ROOT / DEFAULT_TEACHER_MANIFEST,
                ROOT,
                families=("stairs", "gravel", "sand"),
            )

    def test_filtered_load_does_not_require_unrequested_canonical_families(
        self,
    ) -> None:
        manifest = {
            "schema_version": 1,
            "artifact_root": "artifacts/partial",
            "specialists": {
                "stairs": {
                    "terrain_family": "stairs",
                    "task_id_as_trained": "Unitree-G1-Stairs",
                    "checkpoint": {"path": "stairs/model.pt", "sha256": "0" * 64},
                }
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "partial.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "slopes"):
                load_teacher_manifest(path, ROOT, families=("slopes",))

    def test_retired_manifest_needs_an_explicit_opt_in(self) -> None:
        with self.assertRaises(ManifestError):
            load_teacher_manifest(ROOT / RETIRED_TEACHER_MANIFEST, ROOT)
        router = load_teacher_manifest(
            ROOT / RETIRED_TEACHER_MANIFEST, ROOT, allow_retired=True
        )
        self.assertEqual(set(router.teachers), set(TeacherRouter.families))

    def test_checkpoint_metadata_contains_every_input_hash(self) -> None:
        config = load_config(ROOT / "configs/trudi/stairs.yaml")
        metadata = checkpoint_metadata(config, ROOT, "sde")
        # Repointed at the live specialist set (D27, 2026-08-18). The retired manifest's
        # `archives` and `references` sections have no counterpart there, so provenance is
        # now the four teacher hashes plus the manifest that named them.
        self.assertEqual(metadata["teacher_manifest"], DEFAULT_TEACHER_MANIFEST)
        hashes = metadata["input_artifact_hashes"]
        self.assertEqual(set(hashes), {"teachers"})
        self.assertEqual(len(hashes["teachers"]), 4)
        self.assertEqual(set(hashes["teachers"]), set(TeacherRouter.families))

    def test_checkpoint_metadata_names_the_task_robots_manifest(self) -> None:
        # H-E29: a Go2 run's provenance names the Go2 expert manifest and its row,
        # not the G1 specialist set. The key keeps its meaning; which manifest it
        # names is now the task's robot's.
        from scaldp.supervision.manifests import GO2_TEACHER_MANIFEST

        config = load_config(ROOT / "configs/trudi/go2/stairs_g1cmd.yaml")
        metadata = checkpoint_metadata(config, ROOT, "sde")
        self.assertEqual(metadata["teacher_manifest"], GO2_TEACHER_MANIFEST)
        # Every Go2 row, as G1 lists its four: slopes, rough and waves since H-E45.
        self.assertEqual(
            set(metadata["input_artifact_hashes"]["teachers"]),
            {
                "go2_stairs_g1cmd",
                "go2_slopes_g1cmd",
                "go2_rough_g1cmd",
                "go2_waves_g1cmd",
            },
        )


class ReleaseCachedMemoryTests(unittest.TestCase):
    """H-E29: a closed simulator is collected before torch's cache is emptied.

    Evaluation builds one simulator per condition. A closed mjlab environment is
    not freed by refcount alone -- it holds reference cycles -- so the collection
    has to happen before `torch.cuda.empty_cache`, or the next build's warp
    allocations still see the previous simulator's blocks (three conditions fill
    a 12 GB card, the fourth build fails).
    """

    def test_release_cached_memory_collects_cycles_then_empties_the_cache(self) -> None:
        import torch

        from scaldp.training_eval.common import release_cached_memory

        calls: list[str] = []
        with (
            patch(
                "scaldp.runs.runner.gc.collect", side_effect=lambda: calls.append("gc")
            ),
            patch.object(torch.cuda, "is_available", lambda: True),
            patch.object(
                torch.cuda, "empty_cache", side_effect=lambda: calls.append("empty")
            ),
        ):
            release_cached_memory()
        self.assertEqual(calls, ["gc", "empty"])


class FamilySetTests(unittest.TestCase):
    """I4: the terrain-family set is data-driven, and its ORDER is the label order."""

    def test_manifest_key_order_does_not_become_label_order(self) -> None:
        # The live manifest lists waves BEFORE random_rough. Taking its key order would
        # make waves label 2 and rough label 3 -- the reverse of the locked assignment,
        # silently relabelling two families. The canonical order must survive instead.
        with open(ROOT / DEFAULT_TEACHER_MANIFEST, encoding="utf-8") as stream:
            manifest_order = tuple(json.load(stream)["specialists"])
        self.assertNotEqual(manifest_order, CANONICAL_FAMILIES)
        self.assertEqual(
            load_family_set(ROOT / DEFAULT_TEACHER_MANIFEST), CANONICAL_FAMILIES
        )

    def test_aliases_normalize_and_duplicates_collapse(self) -> None:
        self.assertEqual(
            ordered_families(
                ["random_rough", "waves", "stairs", "roughonly", "slopes"]
            ),
            CANONICAL_FAMILIES,
        )

    def test_a_fifth_family_appends_and_renumbers_nothing(self) -> None:
        # This is the property that makes a new family a config edit: every existing
        # label keeps its index, so a checkpoint trained on four stays readable.
        extended = ordered_families([*CANONICAL_FAMILIES, "gravel"])
        self.assertEqual(extended[: len(CANONICAL_FAMILIES)], CANONICAL_FAMILIES)
        self.assertEqual(extended[-1], "gravel")

    def test_extra_families_keep_their_given_order(self) -> None:
        self.assertEqual(
            ordered_families(["gravel", "stairs", "sand"]),
            ("stairs", "gravel", "sand"),
        )

    def test_a_subset_keeps_canonical_relative_order(self) -> None:
        self.assertEqual(ordered_families(["waves", "stairs"]), ("stairs", "waves"))


class TeacherRouterFamilyTests(unittest.TestCase):
    """I4: TeacherRouter's family set comes from its teachers, not a literal 4-tuple."""

    @staticmethod
    def _teacher(bias: float) -> FrozenPpoTeacher:
        teacher = FrozenPpoTeacher(285, 29, [4], torch.nn.ELU)
        for parameter in teacher.parameters():
            parameter.data.zero_()
        teacher.mlp[-1].bias.data.fill_(bias)
        return teacher

    def _router(self, families: tuple[str, ...]) -> TeacherRouter:
        return TeacherRouter(
            {
                family: self._teacher(float(index))
                for index, family in enumerate(families)
            }
        )

    def test_five_families_route_without_a_schema_change(self) -> None:
        families = (*CANONICAL_FAMILIES, "gravel")
        router = self._router(families)
        self.assertEqual(router.families, families)
        labels = torch.tensor([4, 0, 3, 2, 1])
        targets = router.deterministic_targets(torch.zeros(5, 285), labels)
        # Each teacher's bias IS its label, so this asserts the routing, not just shapes.
        self.assertTrue(torch.equal(targets[:, 0], labels.float()))

    def test_family_set_is_reordered_into_label_order(self) -> None:
        # Constructed from a dict in manifest order; the router must not adopt it.
        router = TeacherRouter(
            {
                "stairs": self._teacher(0.0),
                "slopes": self._teacher(1.0),
                "waves": self._teacher(3.0),
                "rough": self._teacher(2.0),
            }
        )
        self.assertEqual(router.families, CANONICAL_FAMILIES)
        self.assertEqual(router.label_of("rough"), 2)
        targets = router.deterministic_targets(
            torch.zeros(2, 285), torch.tensor([2, 3])
        )
        self.assertTrue(torch.equal(targets[:, 0], torch.tensor([2.0, 3.0])))

    def test_a_subset_of_families_is_allowed(self) -> None:
        router = self._router(("stairs", "waves"))
        self.assertEqual(router.families, ("stairs", "waves"))
        targets = router.deterministic_targets(
            torch.zeros(2, 285), torch.tensor([1, 0])
        )
        self.assertTrue(torch.equal(targets[:, 0], torch.tensor([1.0, 0.0])))

    def test_out_of_range_label_fails_closed_rather_than_returning_garbage(
        self,
    ) -> None:
        # Before I4 this was checked AFTER the fill, so the offending row kept whatever
        # torch.empty returned. With a data-driven class count it is far easier to hit.
        router = self._router(CANONICAL_FAMILIES)
        with self.assertRaisesRegex(ValueError, "terrain label outside 0..3"):
            router.deterministic_targets(torch.zeros(2, 285), torch.tensor([0, 4]))

    def test_declared_families_must_match_the_teachers(self) -> None:
        with self.assertRaises(ValueError):
            TeacherRouter({"stairs": self._teacher(0.0)}, ["stairs", "waves"])

    def test_live_manifest_still_yields_the_locked_four(self) -> None:
        router = load_teacher_manifest(ROOT / DEFAULT_TEACHER_MANIFEST, ROOT)
        self.assertEqual(router.families, CANONICAL_FAMILIES)
        self.assertEqual(router.action_dim, 29)


class StudentFamilyTests(unittest.TestCase):
    """I4: the student's head set and router width come from the family set."""

    def test_default_is_still_the_locked_four(self) -> None:
        student = MultiTeacherStudent(encoded_dim=285)
        self.assertEqual(student.families, CANONICAL_FAMILIES)
        self.assertEqual(student.router.out_features, 4)
        self.assertEqual(set(student.heads), set(CANONICAL_FAMILIES))

    def test_a_fifth_family_adds_a_head_and_a_router_class(self) -> None:
        families = (*CANONICAL_FAMILIES, "gravel")
        student = MultiTeacherStudent(encoded_dim=64, families=families)
        self.assertEqual(student.families, families)
        self.assertEqual(student.router.out_features, 5)
        self.assertEqual(set(student.heads), set(families))
        # The existing four keep their labels, so a four-family checkpoint's heads
        # still line up by name and index.
        self.assertEqual(student.label_of("waves"), 3)
        self.assertEqual(student.label_of("gravel"), 4)
        logits = student.route_logits(torch.randn(3, 285))
        self.assertEqual(logits.shape, (3, 5))

    def test_the_fifth_family_trains_and_samples(self) -> None:
        families = (*CANONICAL_FAMILIES, "gravel")
        student = MultiTeacherStudent(encoded_dim=64, families=families)
        observation = torch.randn(5, 285)
        labels = torch.arange(5)
        loss = student.kd_loss(observation, labels, torch.tanh(torch.randn(5, 29)))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(
            any(p.grad is not None for p in student.heads["gravel"].parameters())
        )
        action = student.sample(observation, labels, sampler="ode")
        self.assertEqual(action.shape, (5, 29))
        self.assertTrue(torch.isfinite(action).all())

    def test_family_order_is_normalized_not_taken_as_given(self) -> None:
        student = MultiTeacherStudent(
            encoded_dim=64, families=["waves", "random_rough", "stairs", "slopes"]
        )
        self.assertEqual(student.families, CANONICAL_FAMILIES)

    def test_out_of_range_label_fails_closed_in_both_paths(self) -> None:
        student = MultiTeacherStudent(encoded_dim=64, families=("stairs", "waves"))
        self.assertEqual(student.router.out_features, 2)
        with self.assertRaisesRegex(ValueError, "terrain label outside 0..1"):
            student.sample(torch.randn(2, 285), torch.tensor([0, 2]))
        with self.assertRaisesRegex(ValueError, "terrain label outside 0..1"):
            student.kd_loss(
                torch.randn(2, 285), torch.tensor([0, 2]), torch.zeros(2, 29)
            )

    def test_student_and_teacher_labels_agree(self) -> None:
        # The property the KD path depends on: student head i and teacher i are the
        # same terrain, so oracle labels mean the same thing on both sides.
        families = (*CANONICAL_FAMILIES, "gravel")
        student = MultiTeacherStudent(encoded_dim=64, families=families)
        teachers = {}
        for family in families:
            teacher = FrozenPpoTeacher(285, 29, [4], torch.nn.ELU)
            teachers[family] = teacher
        router = TeacherRouter(teachers)
        self.assertEqual(student.families, router.families)


class StudentCheckpointContractTests(unittest.TestCase):
    def test_default_metadata_has_locked_order_and_dimensions(self) -> None:
        student = MultiTeacherStudent(encoded_dim=32)
        metadata = student.checkpoint_metadata("oracle")

        self.assertEqual(metadata["families"], list(CANONICAL_FAMILIES))
        self.assertEqual(metadata["observation_dim"], 285)
        self.assertEqual(metadata["action_dim"], 29)
        self.assertEqual(metadata["routing_mode"], "oracle")
        student.validate_checkpoint_metadata(metadata)

    def test_extended_metadata_preserves_order_and_both_routes_validate(self) -> None:
        families = (*CANONICAL_FAMILIES, "gravel")
        student = MultiTeacherStudent(encoded_dim=32, families=families)

        for routing_mode in ("oracle", "learned"):
            with self.subTest(routing_mode=routing_mode):
                metadata = student.checkpoint_metadata(routing_mode)
                self.assertEqual(metadata["families"], list(families))
                self.assertEqual(metadata["observation_dim"], 285)
                self.assertEqual(metadata["action_dim"], 29)
                student.validate_checkpoint_metadata(metadata)

    def test_metadata_round_trip_uses_generic_checkpoint_helpers(self) -> None:
        student = MultiTeacherStudent(encoded_dim=32)
        payload = {"metadata": student.checkpoint_metadata("learned")}

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "student-checkpoint.pt"
            save_checkpoint(path, payload)
            loaded = load_checkpoint(path)

        self.assertEqual(loaded["metadata"], payload["metadata"])
        student.validate_checkpoint_metadata(loaded["metadata"])

    def test_invalid_metadata_fails_closed(self) -> None:
        student = MultiTeacherStudent(encoded_dim=32)
        valid = student.checkpoint_metadata("oracle")

        for field in ("families", "observation_dim", "action_dim", "routing_mode"):
            with self.subTest(missing=field):
                metadata = copy.deepcopy(valid)
                del metadata[field]
                with self.assertRaisesRegex(ValueError, rf"missing field '{field}'"):
                    student.validate_checkpoint_metadata(metadata)

        invalid_cases = (
            ({**valid, "families": [*CANONICAL_FAMILIES[:3], "rough"]}, "duplicates"),
            (
                {**valid, "families": ["stairs", "slopes", "waves", "rough"]},
                "do not match",
            ),
            ({**valid, "observation_dim": "285"}, "observation_dim.*positive integer"),
            ({**valid, "action_dim": 0}, "action_dim.*positive integer"),
            ({**valid, "observation_dim": 284}, "observation_dim.*does not match"),
            ({**valid, "action_dim": 30}, "action_dim.*does not match"),
            ({**valid, "routing_mode": "automatic"}, "routing_mode.*exactly"),
        )
        for metadata, error in invalid_cases:
            with self.subTest(metadata=metadata):
                with self.assertRaisesRegex(ValueError, error):
                    student.validate_checkpoint_metadata(metadata)


class StudentCheckpointPayloadTests(unittest.TestCase):
    """I6 slice 2: the model-state payload on the metadata contract."""

    def test_payload_has_exact_keys_and_records_the_format_version(self) -> None:
        student = MultiTeacherStudent(encoded_dim=32)
        payload = student.checkpoint_payload("oracle")

        self.assertEqual(set(payload), {"format_version", "student", "metadata"})
        self.assertEqual(payload["format_version"], STUDENT_CHECKPOINT_FORMAT_VERSION)
        self.assertEqual(payload["format_version"], 1)
        self.assertEqual(payload["metadata"], student.checkpoint_metadata("oracle"))
        self.assertEqual(set(payload["student"]), set(student.state_dict()))

    def test_payload_metadata_is_validated_before_loading(self) -> None:
        # The contract gates the load: a consumer validates the payload's metadata
        # against its own student and fails closed there, before load_state_dict
        # could mismatch dimensions or family heads.
        source = MultiTeacherStudent(encoded_dim=32)
        payload = source.checkpoint_payload("learned")
        loaded = {"student": payload["student"], "metadata": dict(payload["metadata"])}

        fifth = MultiTeacherStudent(
            encoded_dim=32, families=(*CANONICAL_FAMILIES, "gravel")
        )
        with self.assertRaisesRegex(ValueError, "do not match"):
            fifth.validate_checkpoint_metadata(loaded["metadata"])
        # The matching student accepts the same metadata and every key loads.
        matching = MultiTeacherStudent(encoded_dim=32)
        matching.validate_checkpoint_metadata(loaded["metadata"])
        matching.load_state_dict(loaded["student"])

    def test_payload_round_trips_into_fresh_students(self) -> None:
        families_cases = (
            (CANONICAL_FAMILIES, None),
            ((*CANONICAL_FAMILIES, "gravel"), (*CANONICAL_FAMILIES, "gravel")),
        )
        for expected_families, families in families_cases:
            for routing_mode in ("oracle", "learned"):
                with self.subTest(families=families, routing_mode=routing_mode):
                    student = MultiTeacherStudent(encoded_dim=32, families=families)
                    payload = student.checkpoint_payload(routing_mode)

                    with tempfile.TemporaryDirectory() as directory:
                        path = Path(directory) / "student-payload.pt"
                        save_checkpoint(path, payload)
                        loaded = load_checkpoint(path)

                    self.assertEqual(
                        loaded["format_version"], STUDENT_CHECKPOINT_FORMAT_VERSION
                    )
                    fresh = MultiTeacherStudent(encoded_dim=32, families=families)
                    fresh.validate_checkpoint_metadata(loaded["metadata"])
                    fresh.load_state_dict(loaded["student"])
                    self.assertEqual(fresh.families, expected_families)
                    for key, value in student.state_dict().items():
                        self.assertTrue(
                            torch.equal(value, fresh.state_dict()[key]), key
                        )


class OracleLabelTests(unittest.TestCase):
    """D10 = oracle: the terrain label source, and where it refuses to guess."""

    GRID = {"num_rows": 5, "num_cols": 10, "size_x": 8.0, "size_y": 8.0}

    def _oracle(self, families=None) -> OracleTerrainLabels:
        sub_terrains = {
            "flat": SimpleNamespace(proportion=0.2),
            "pyramid_stairs": SimpleNamespace(proportion=0.2),
            "pyramid_stairs_inv": SimpleNamespace(proportion=0.2),
            "hf_pyramid_slope": SimpleNamespace(proportion=0.2),
            "wave_terrain": SimpleNamespace(proportion=0.2),
        }
        column_map = build_column_map(sub_terrains, self.GRID["num_cols"])
        return OracleTerrainLabels(
            column_map,
            families=families if families is not None else CANONICAL_FAMILIES,
            **self.GRID,
        )

    def test_labels_agree_with_the_scalar_grid_mapping_everywhere(self) -> None:
        # The batched form must be the same oracle as OraclePpoDispatcher's, not a
        # second rule that happens to agree near the middle of the grid.
        oracle = self._oracle()
        centers = []
        expected = []
        for row in range(self.GRID["num_rows"]):
            for col in range(self.GRID["num_cols"]):
                x = (row + 0.5) * self.GRID["size_x"] - self.GRID[
                    "num_rows"
                ] * self.GRID["size_x"] / 2
                y = (col + 0.5) * self.GRID["size_y"] - self.GRID[
                    "num_cols"
                ] * self.GRID["size_y"] / 2
                centers.append((x, y))
                tile = tile_from_world_position(x, y, **self.GRID)
                self.assertEqual(tile, Tile(row=row, col=col))
                expected.append(
                    CANONICAL_FAMILIES.index(oracle.column_map[tile.col].family)
                )
        batch = oracle.labels(torch.tensor(centers))
        self.assertTrue(torch.equal(batch.labels, torch.tensor(expected)))
        self.assertTrue(bool(batch.valid.all()))
        self.assertTrue(bool(batch.row_in_range.all()))

    def test_crossing_a_column_boundary_changes_the_label(self) -> None:
        oracle = self._oracle()
        half = self.GRID["num_cols"] * self.GRID["size_y"] / 2
        # Walk in world y across every column boundary; the label must be the column's.
        ys = [
            (col * self.GRID["size_y"]) - half + 0.001
            for col in range(self.GRID["num_cols"])
        ]
        batch = oracle.labels(torch.tensor([(0.0, y) for y in ys]))
        self.assertTrue(torch.equal(batch.columns, torch.arange(self.GRID["num_cols"])))
        self.assertEqual(
            [oracle.column_map[c].family for c in range(self.GRID["num_cols"])],
            [CANONICAL_FAMILIES[label] for label in batch.labels.tolist()],
        )
        self.assertGreater(route_switches(batch.labels[:-1], batch.labels[1:]), 0)

    def test_off_grid_column_invalidates_but_off_grid_row_does_not(self) -> None:
        # The family is a property of the COLUMN. A robot past the last row still has a
        # correct label, and dropping it from distillation would be its own silent error.
        oracle = self._oracle()
        half_x = self.GRID["num_rows"] * self.GRID["size_x"] / 2
        half_y = self.GRID["num_cols"] * self.GRID["size_y"] / 2
        batch = oracle.labels(
            torch.tensor(
                [(half_x + 5.0, 0.0), (0.0, half_y + 5.0), (0.0, -half_y - 5.0)]
            )
        )
        self.assertEqual(batch.row_in_range.tolist(), [False, True, True])
        self.assertEqual(batch.valid.tolist(), [True, False, False])
        # Every label is still a usable head index: acting must not fail on this.
        self.assertTrue(bool(((batch.labels >= 0) & (batch.labels < 4)).all()))
        self.assertEqual(batch.columns.tolist()[1], self.GRID["num_cols"])
        self.assertAlmostEqual(batch.valid_fraction, 1.0 / 3.0)

    def test_family_counts_ignore_invalid_labels(self) -> None:
        oracle = self._oracle()
        half_y = self.GRID["num_cols"] * self.GRID["size_y"] / 2
        batch = oracle.labels(torch.tensor([(0.0, 0.0), (0.0, half_y + 5.0)]))
        self.assertEqual(int(batch.family_counts(4).sum()), 1)

    def test_a_column_family_the_student_cannot_serve_fails_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "not in"):
            self._oracle(families=("stairs", "slopes"))

    def test_grid_and_column_map_disagreements_fail_closed(self) -> None:
        columns = build_column_map({"flat": SimpleNamespace(proportion=1.0)}, 4)
        with self.assertRaisesRegex(ValueError, "column map length"):
            OracleTerrainLabels(
                columns,
                families=("rough",),
                num_rows=2,
                num_cols=5,
                size_x=8.0,
                size_y=8.0,
            )
        with self.assertRaisesRegex(ValueError, "must contain every column in order"):
            OracleTerrainLabels(
                tuple(reversed(columns)),
                families=("rough",),
                num_rows=2,
                num_cols=4,
                size_x=8.0,
                size_y=8.0,
            )
        with self.assertRaisesRegex(ValueError, "dimensions must be positive"):
            OracleTerrainLabels(
                columns,
                families=("rough",),
                num_rows=0,
                num_cols=4,
                size_x=8.0,
                size_y=8.0,
            )
        with self.assertRaisesRegex(ValueError, "cell sizes must be positive"):
            OracleTerrainLabels(
                columns,
                families=("rough",),
                num_rows=2,
                num_cols=4,
                size_x=8.0,
                size_y=0.0,
            )

    def test_bad_positions_fail_closed(self) -> None:
        oracle = self._oracle()
        with self.assertRaisesRegex(ValueError, r"\(num_envs, 2\)"):
            oracle.labels(torch.zeros(3))
        with self.assertRaises(FloatingPointError):
            oracle.labels(torch.tensor([[float("nan"), 0.0]]))

    def test_labels_feed_the_student_and_teacher_heads_directly(self) -> None:
        # The point of the label order: the oracle's integer indexes the same terrain in
        # the student's heads and in TeacherRouter's teachers.
        oracle = self._oracle()
        student = MultiTeacherStudent(observation_dim=8, action_dim=3, encoded_dim=8)
        self.assertEqual(oracle.families, student.families)
        batch = oracle.labels(torch.tensor([(0.0, -30.0), (0.0, 30.0)]))
        action = student.sample(torch.randn(2, 8), batch.labels)
        self.assertEqual(action.shape, (2, 3))


def rough_generator() -> SimpleNamespace:
    """A stand-in for mjlab's ROUGH_TERRAINS_CFG generator, with its real sub-terrain set."""
    return SimpleNamespace(
        curriculum=False,
        num_rows=10,
        num_cols=20,
        seed=None,
        size=(8.0, 8.0),
        border_width=20.0,
        difficulty_range=(0.0, 0.6),
        sub_terrains={
            "flat": SimpleNamespace(proportion=0.2),
            "pyramid_stairs": SimpleNamespace(proportion=0.2),
            "pyramid_stairs_inv": SimpleNamespace(proportion=0.2),
            "hf_pyramid_slope": SimpleNamespace(proportion=0.1),
            "hf_pyramid_slope_inv": SimpleNamespace(proportion=0.1),
            "random_rough": SimpleNamespace(proportion=0.1),
            "wave_terrain": SimpleNamespace(proportion=0.1),
        },
    )


class MixedFamilyEnvironmentTests(unittest.TestCase):
    """The mixed grid is the unfiltered rough recipe, configured for the oracle."""

    def test_the_mixed_task_is_the_parent_of_the_specialist_tasks(self) -> None:
        # Not a per-family campaign task on purpose: TASKS is the specialist axis.
        self.assertEqual(MIXED_FAMILY_TASK_ID, "Unitree-G1-Rough")
        self.assertNotIn(MIXED_FAMILY_TASK_ID, TASKS)

    def test_configuration_enables_the_curriculum_and_maps_every_family(self) -> None:
        generator = rough_generator()
        column_map = configure_mixed_family_terrain(
            generator, families=CANONICAL_FAMILIES, num_rows=10, num_cols=20, seed=7
        )
        self.assertTrue(generator.curriculum)
        self.assertEqual(generator.seed, 7)
        self.assertEqual(generator.difficulty_range, (0.0, 1.0))
        self.assertEqual(len(column_map), 20)
        self.assertEqual(
            {column.family for column in column_map}, set(CANONICAL_FAMILIES)
        )
        # The returned map is exactly build_column_map's output for the mutated grid.
        self.assertEqual(column_map, build_column_map(generator.sub_terrains, 20))

    def test_the_default_restriction_drops_the_terrain_no_teacher_saw(self) -> None:
        generator = rough_generator()
        configure_mixed_family_terrain(
            generator, families=CANONICAL_FAMILIES, num_rows=10, num_cols=20, seed=0
        )
        self.assertNotIn("flat", generator.sub_terrains)
        self.assertIn("random_rough", generator.sub_terrains)

        kept = rough_generator()
        configure_mixed_family_terrain(
            kept,
            families=CANONICAL_FAMILIES,
            num_rows=10,
            num_cols=20,
            seed=0,
            restrict_to_teacher_subterrains=False,
        )
        self.assertIn("flat", kept.sub_terrains)

    def test_restriction_keeps_only_served_families_and_refuses_the_unknown(
        self,
    ) -> None:
        kept = restrict_sub_terrains(rough_generator().sub_terrains, ("stairs",))
        self.assertEqual(sorted(kept), ["pyramid_stairs", "pyramid_stairs_inv"])
        with self.assertRaisesRegex(ValueError, "unknown mixed-grid sub-terrain"):
            restrict_sub_terrains(
                {"boxes": SimpleNamespace(proportion=1.0)}, ("rough",)
            )
        with self.assertRaisesRegex(ValueError, "serves any of"):
            restrict_sub_terrains(
                {"flat": SimpleNamespace(proportion=1.0)}, ("stairs",)
            )
        with self.assertRaisesRegex(ValueError, "no specialist sub-terrain filter"):
            restrict_sub_terrains(rough_generator().sub_terrains, ("stairs", "gravel"))

    def test_a_grid_that_starves_a_head_fails_closed(self) -> None:
        # Four families in three columns leaves at least one head with no data at all.
        with self.assertRaisesRegex(ValueError, "cannot serve"):
            configure_mixed_family_terrain(
                rough_generator(),
                families=CANONICAL_FAMILIES,
                num_rows=10,
                num_cols=3,
                seed=0,
            )
        generator = rough_generator()
        generator.sub_terrains = {"wave_terrain": SimpleNamespace(proportion=1.0)}
        with self.assertRaisesRegex(ValueError, "without a single column"):
            configure_mixed_family_terrain(
                generator,
                families=CANONICAL_FAMILIES,
                num_rows=10,
                num_cols=20,
                seed=0,
                restrict_to_teacher_subterrains=False,
            )

    def test_an_environment_without_a_generator_fails_closed(self) -> None:
        with self.assertRaises(AttributeError):
            configure_mixed_family_terrain(
                None, families=CANONICAL_FAMILIES, num_rows=10, num_cols=20, seed=0
            )

    def test_the_adapter_labels_every_robot_from_its_root_position(self) -> None:
        generator = rough_generator()
        column_map = configure_mixed_family_terrain(
            generator, families=CANONICAL_FAMILIES, num_rows=5, num_cols=10, seed=0
        )
        oracle = OracleTerrainLabels(
            column_map,
            families=CANONICAL_FAMILIES,
            num_rows=5,
            num_cols=10,
            size_x=8.0,
            size_y=8.0,
        )
        positions = torch.tensor([[0.0, -36.0], [0.0, 36.0], [0.0, 200.0]])
        adapter = OracleLabelEnv(
            SimpleNamespace(root_xy=lambda: positions[:, :2]), oracle
        )
        self.assertTrue(torch.equal(adapter.root_xy(), positions[:, :2]))
        batch = adapter.terrain_labels()
        self.assertEqual(batch.labels.shape, (3,))
        self.assertEqual(batch.valid.tolist(), [True, True, False])


class StudentStorageTests(unittest.TestCase):
    """The student transition is the C-TruDi one plus the three oracle columns."""

    def _filled(self) -> StudentRolloutStorage:
        storage = StudentRolloutStorage(2, 3, 285, 300, 29, "cpu")
        for step in range(2):
            storage.add(
                actor_observations=torch.randn(3, 285),
                critic_observations=torch.randn(3, 300),
                next_actor_observations=torch.randn(3, 285),
                next_critic_observations=torch.randn(3, 300),
                actions=torch.randn(3, 29),
                rewards=torch.randn(3),
                terminated=torch.zeros(3, dtype=torch.bool),
                truncated=torch.zeros(3, dtype=torch.bool),
                values=torch.randn(3),
                bootstrap_values=torch.randn(3),
                episode_lengths=torch.arange(3),
                terrain_labels=torch.tensor([0, 1 + step, 3]),
                label_valid=torch.tensor([True, True, step == 0]),
                teacher_actions=torch.tanh(torch.randn(3, 29)),
            )
        return storage

    def test_the_ctrudi_transition_shape_is_unchanged(self) -> None:
        # The batch_class indirection must not alter what the per-family path accepts.
        storage = RolloutStorage(1, 2, 4, 5, 3, "cpu")
        self.assertEqual(
            storage.expected_transition_fields(),
            {
                "actor_observations",
                "critic_observations",
                "next_actor_observations",
                "next_critic_observations",
                "actions",
                "rewards",
                "terminated",
                "truncated",
                "values",
                "bootstrap_values",
                "episode_lengths",
            },
        )

    def test_the_student_transition_requires_the_oracle_columns(self) -> None:
        storage = StudentRolloutStorage(1, 2, 4, 5, 3, "cpu")
        self.assertEqual(
            storage.expected_transition_fields()
            - RolloutStorage(1, 2, 4, 5, 3, "cpu").expected_transition_fields(),
            {"terrain_labels", "label_valid", "teacher_actions"},
        )
        with self.assertRaisesRegex(ValueError, "transition keys differ"):
            storage.add(actor_observations=torch.zeros(2, 4))

    def test_batches_carry_the_oracle_columns_with_their_dtypes(self) -> None:
        storage = self._filled()
        storage.compute_returns(0.99, 0.95)
        seen = 0
        for batch in storage.batches(minibatches=2, epochs=1):
            self.assertIsInstance(batch, StudentRolloutBatch)
            self.assertEqual(batch.terrain_labels.dtype, torch.long)
            self.assertEqual(batch.label_valid.dtype, torch.bool)
            self.assertEqual(batch.teacher_actions.shape[-1], 29)
            seen += batch.terrain_labels.numel()
        self.assertEqual(seen, 6)

    def test_state_dict_round_trips_the_oracle_columns(self) -> None:
        storage = self._filled()
        clone = StudentRolloutStorage(2, 3, 285, 300, 29, "cpu")
        clone.load_state_dict(storage.state_dict())
        self.assertEqual(clone.cursor, storage.cursor)
        for name in ("terrain_labels", "label_valid", "teacher_actions"):
            self.assertTrue(torch.equal(getattr(clone, name), getattr(storage, name)))


def tiny_student_config() -> dict:
    config = tiny_config()
    config["task_id"] = MIXED_FAMILY_TASK_ID
    config["student"] = {"encoded_dim": 16}
    return config


def zero_teacher_router(families=CANONICAL_FAMILIES) -> TeacherRouter:
    """Teachers whose action is a constant equal to their own label, so a distilled
    target can be traced back to the head it was meant for."""
    teachers = {}
    for label, family in enumerate(ordered_families(families)):
        teacher = FrozenPpoTeacher(285, 29, [4], torch.nn.ELU)
        for parameter in teacher.parameters():
            parameter.data.zero_()
        teacher.mlp[-1].bias.data.fill_(0.1 * float(label))
        teachers[family] = teacher
    return TeacherRouter(teachers, families)


class StudentTrainerTests(unittest.TestCase):
    """The reward leg, the oracle-gated KD leg, and the resume payload."""

    def _filled(self, valid=None) -> MultiTeacherStudentTrainer:
        trainer = MultiTeacherStudentTrainer(
            tiny_student_config(), 4, "cpu", zero_teacher_router()
        )
        labels = torch.arange(4)
        for _ in range(2):
            actor_raw, critic_raw = torch.randn(4, 285), torch.randn(4, 300)
            next_actor_raw, next_critic_raw = torch.randn(4, 285), torch.randn(4, 300)
            actor, critic = trainer.normalize_collection(actor_raw, critic_raw)
            next_actor, next_critic = trainer.normalize_collection(
                next_actor_raw, next_critic_raw
            )
            action, value = trainer.action_and_value(actor, critic, labels)
            _, bootstrap = trainer.action_and_value(next_actor, next_critic, labels)
            trainer.add_transition(
                actor_observations=actor,
                critic_observations=critic,
                next_actor_observations=next_actor,
                next_critic_observations=next_critic,
                actions=action,
                rewards=torch.randn(4),
                terminated=torch.zeros(4, dtype=torch.bool),
                truncated=torch.zeros(4, dtype=torch.bool),
                values=value,
                bootstrap_values=bootstrap,
                episode_lengths=torch.arange(4),
                terrain_labels=labels,
                label_valid=torch.ones(4, dtype=torch.bool) if valid is None else valid,
                teacher_actions=trainer.teacher_targets(actor_raw, labels),
            )
        return trainer

    def test_collection_samples_the_student_not_a_teacher(self) -> None:
        trainer = MultiTeacherStudentTrainer(
            tiny_student_config(), 4, "cpu", zero_teacher_router()
        )
        labels = torch.arange(4)
        action, value = trainer.action_and_value(
            torch.randn(4, 285), torch.randn(4, 300), labels
        )
        self.assertEqual(action.shape, (4, 29))
        self.assertEqual(value.shape, (4,))
        # The teacher target for the same states is a different tensor entirely.
        targets = trainer.teacher_targets(torch.randn(4, 285), labels)
        self.assertTrue(torch.equal(targets[:, 0], torch.tensor([0.0, 0.1, 0.2, 0.3])))
        self.assertFalse(torch.allclose(action, targets))

    def test_update_produces_finite_losses_over_a_mixed_family_batch(self) -> None:
        trainer = self._filled()
        metrics = trainer.update(progress=0.0)
        for key in (
            "student_loss",
            "reward_loss",
            "kd_loss",
            "critic_loss",
            "reverse_kl",
        ):
            self.assertTrue(math.isfinite(metrics[key]), key)
        self.assertEqual(metrics["kd_weight"], 1.0)
        self.assertEqual(metrics["kd_minibatch_fraction"], 1.0)
        self.assertEqual(trainer.global_transitions, 2 * 4)

    def test_the_anneal_reaches_the_update(self) -> None:
        trainer = self._filled()
        self.assertAlmostEqual(
            trainer.update(progress=1.0)["kd_weight"], kd_weight(1.0)
        )

    def test_an_all_invalid_batch_drops_the_kd_leg_instead_of_ending_the_run(
        self,
    ) -> None:
        # Robots off the grid must not consume a guessed label, and must not kill a
        # multi-hour run either: the reward leg still trains.
        trainer = self._filled(valid=torch.zeros(4, dtype=torch.bool))
        metrics = trainer.update(progress=0.0)
        self.assertEqual(metrics["kd_minibatch_fraction"], 0.0)
        self.assertEqual(metrics["kd_loss"], 0.0)
        self.assertTrue(math.isfinite(metrics["reward_loss"]))

    def test_normalizers_are_frozen_during_the_update(self) -> None:
        trainer = self._filled()
        before = copy.deepcopy(trainer.actor_normalizer.state_dict())
        trainer.update(progress=0.0)
        for key, value in before.items():
            self.assertTrue(
                torch.equal(value, trainer.actor_normalizer.state_dict()[key])
            )

    def test_a_teacher_family_mismatch_fails_closed(self) -> None:
        config = tiny_student_config()
        config["student"] = {
            "encoded_dim": 16,
            "families": ("stairs", "slopes", "rough", "waves", "gravel"),
        }
        with self.assertRaisesRegex(ValueError, "do not match the student"):
            MultiTeacherStudentTrainer(config, 2, "cpu", zero_teacher_router())

    def test_the_resume_payload_nests_the_ratified_student_contract(self) -> None:
        trainer = self._filled()
        payload = trainer.checkpoint_payload("oracle")
        self.assertEqual(
            payload["format_version"], STUDENT_TRAINER_CHECKPOINT_FORMAT_VERSION
        )
        # Exactly the three-key contract landed in 82931e1, unchanged.
        self.assertEqual(
            sorted(payload["student_checkpoint"]),
            ["format_version", "metadata", "student"],
        )
        self.assertEqual(
            payload["student_checkpoint"]["format_version"],
            STUDENT_CHECKPOINT_FORMAT_VERSION,
        )
        self.assertEqual(
            payload["student_checkpoint"]["metadata"]["routing_mode"], "oracle"
        )

    def test_resume_round_trip_reproduces_the_student_action(self) -> None:
        trainer = self._filled()
        trainer.update(progress=0.0)
        labels = torch.arange(4)
        observation = torch.zeros(4, 285)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "student.pt"
            save_checkpoint(path, trainer.checkpoint_payload("oracle"))
            torch.manual_seed(0)
            expected = trainer.student.sample(observation, labels, sampler="ode")
            clone = MultiTeacherStudentTrainer(
                tiny_student_config(), 4, "cpu", zero_teacher_router()
            )
            clone.load_checkpoint_payload(load_checkpoint(path))
        torch.manual_seed(0)
        self.assertTrue(
            torch.equal(
                expected, clone.student.sample(observation, labels, sampler="ode")
            )
        )
        self.assertEqual(clone.global_transitions, trainer.global_transitions)

    def test_a_mismatched_student_is_refused_before_any_tensor_loads(self) -> None:
        trainer = self._filled()
        payload = trainer.checkpoint_payload("oracle")
        config = tiny_student_config()
        config["student"] = {
            "encoded_dim": 16,
            "families": ("stairs", "slopes", "rough", "waves", "gravel"),
        }
        other = MultiTeacherStudentTrainer(config, 4, "cpu")
        with self.assertRaisesRegex(ValueError, "families do not match"):
            other.load_checkpoint_payload(payload)


class TrustRegionFidelityTests(unittest.TestCase):
    """Locks in the 2026-08-23 trust-region fidelity repair.

    Every assertion here corresponds to a numbered divergence in
    `docs/reports/2026-08-23-trust-region-fidelity/README.md`. If one of these fails, the
    step-local objective has come back.
    """

    def _fixture(self, steps: int = 4):
        torch.manual_seed(0)
        actor = DiffusionActor(6, 3, steps=steps, width=16, layers=1)
        critic = DistributionalCritic(7, 3, 16, 11, (-10.0, 10.0), 8)
        return actor, critic, torch.randn(5, 6), torch.randn(5, 7)

    def test_the_trajectory_kl_is_summed_over_steps_not_averaged(self) -> None:
        # Audit 2.1. The reference ACCUMULATES `step_kl` across the chain
        # (torch_dime_integrators.py:145). Doubling the chain length must roughly double
        # the trajectory KL; a step-AVERAGED statistic would leave it flat, and that is
        # precisely how epsilon came to be inert.
        def trajectory_kl(steps: int) -> float:
            torch.manual_seed(0)
            actor = DiffusionActor(6, 3, steps=steps, width=16, layers=1)
            critic = DistributionalCritic(7, 3, 16, 11, (-10.0, 10.0), 8)
            drifted = actor.reference_copy()
            with torch.no_grad():
                drifted.raw_friction.add_(0.2)
            _, metrics = actor.trajectory_dime_loss(
                torch.randn(64, 6),
                torch.randn(64, 7),
                critic,
                drifted,
                1e9,
                generator=torch.Generator().manual_seed(11),
            )
            return float(metrics["reverse_kl"])

        short, long = trajectory_kl(2), trajectory_kl(4)
        self.assertGreater(short, 0.0)
        # Sum => ratio near 2.0. Mean => ratio near 1.0. 1.5 separates them cleanly.
        self.assertGreater(long / short, 1.5)

    def test_the_bound_gates_per_state_rather_than_on_a_batch_mean(self) -> None:
        # Audit 2.1/2.3. `kl_violation_fraction` can only be strictly between 0 and 1
        # if the comparison is per state.
        actor, critic, observation, critic_observation = self._fixture()
        drifted = actor.reference_copy()
        with torch.no_grad():
            for parameter in drifted.parameters():
                parameter.add_(torch.randn_like(parameter) * 0.05)
        fractions = set()
        for bound in (1e-9, 1e9):
            _, metrics = actor.trajectory_dime_loss(
                observation,
                critic_observation,
                critic,
                drifted,
                bound,
                generator=torch.Generator().manual_seed(5),
            )
            fractions.add(float(metrics["kl_violation_fraction"]))
        self.assertEqual(fractions, {0.0, 1.0})

    def test_an_identical_reference_yields_exactly_zero_trajectory_kl(self) -> None:
        actor, critic, observation, critic_observation = self._fixture()
        _, metrics = actor.trajectory_dime_loss(
            observation, critic_observation, critic, actor.reference_copy(), 0.1
        )
        self.assertEqual(float(metrics["reverse_kl_max"]), 0.0)

    def test_backward_kernel_is_analytic_and_current_friction_receives_gradient(
        self,
    ) -> None:
        # The canonical archive profile has learn_backward=false: no backward-score
        # parameters are allocated, but the zero-residual reverse Gaussian remains
        # part of the DIME ELBO and the current friction/trajectory stay differentiable.
        actor, critic, observation, critic_observation = self._fixture()
        loss, _ = actor.trajectory_dime_loss(
            observation, critic_observation, critic, actor.reference_copy(), 0.1
        )
        loss.backward()
        named = dict(actor.named_parameters())
        self.assertFalse(any(name.startswith("backward_score") for name in named))
        self.assertIsNotNone(named["raw_friction"].grad)
        self.assertTrue(bool(named["raw_friction"].grad.abs().sum() > 0))
        # Audit 2.5: the duals are actor parameters and are optimised with it.
        for name in ("log_temperature", "log_lagrangian"):
            self.assertIsNotNone(named[name].grad, f"{name} received no gradient")

    def test_the_dual_variables_start_at_the_reference_values(self) -> None:
        actor = DiffusionActor(6, 3, steps=2, width=16, layers=1)
        self.assertAlmostEqual(float(actor.temperature().detach()), 0.01, places=6)
        self.assertAlmostEqual(float(actor.lagrangian().detach()), 0.01, places=6)
        self.assertAlmostEqual(actor.entropy_target_mult, 4.0, places=6)

    def test_sampling_is_untouched_by_the_repair(self) -> None:
        # The evaluation path must not have moved: `sample()` never reads the duals.
        actor = DiffusionActor(6, 3, steps=3, width=16, layers=1)
        observation = torch.randn(5, 6)
        first = actor.sample(observation, generator=torch.Generator().manual_seed(7))
        second = actor.sample(observation, generator=torch.Generator().manual_seed(7))
        self.assertTrue(torch.equal(first, second))

    def test_a_pre_repair_actor_state_is_detected_and_migrated(self) -> None:
        actor = DiffusionActor(6, 3, steps=2, width=16, layers=1)
        pre_repair = {
            key: value
            for key, value in actor.state_dict().items()
            if key not in ("log_temperature", "log_lagrangian")
        }
        self.assertTrue(is_pre_repair_actor_state(pre_repair))
        self.assertFalse(is_pre_repair_actor_state(actor.state_dict()))
        fresh = DiffusionActor(6, 3, steps=2, width=16, layers=1)
        fresh.load_state_dict(merge_pre_repair_actor_state(fresh, pre_repair))
        observation = torch.randn(5, 6)
        self.assertTrue(
            torch.equal(
                actor.sample(observation, generator=torch.Generator().manual_seed(1)),
                fresh.sample(observation, generator=torch.Generator().manual_seed(1)),
            )
        )


class DimeReferenceObservationTests(unittest.TestCase):
    def test_the_default_is_bit_identical_to_the_previous_behaviour(self) -> None:
        # The student needed a reference conditioning input; the C-TruDi path must not
        # have moved by a single bit because of it.
        actor = DiffusionActor(6, 3, steps=2, width=16, layers=1)
        reference = actor.reference_copy()
        critic = DistributionalCritic(7, 3, 16, 11, (-10.0, 10.0), 8)
        observation, critic_observation = torch.randn(5, 6), torch.randn(5, 7)
        generator = torch.Generator().manual_seed(3)
        implicit, _ = actor.trajectory_dime_loss(
            observation, critic_observation, critic, reference, 0.1, generator=generator
        )
        generator = torch.Generator().manual_seed(3)
        explicit, _ = actor.trajectory_dime_loss(
            observation,
            critic_observation,
            critic,
            reference,
            0.1,
            generator=generator,
            reference_observation=observation,
        )
        self.assertTrue(torch.equal(implicit, explicit))


class StudentConfigTests(unittest.TestCase):
    def test_the_shipped_student_config_loads_and_names_the_mixed_grid(self) -> None:
        config = load_student_config(ROOT / "configs/trudi/student.yaml")
        self.assertEqual(config["task_id"], MIXED_FAMILY_TASK_ID)
        self.assertEqual(config["routing_mode"], "oracle")
        self.assertEqual(config["teacher_manifest"], DEFAULT_TEACHER_MANIFEST)
        # The environment contract/capacity remain shared, but the retained candidate
        # explicitly opts out of Base's canonical graph and auxiliary coefficient.
        shared = load_config(ROOT / "configs/trudi/stairs.yaml")
        for key in ("contract", "network", "capacity_preflight"):
            self.assertEqual(config[key], shared[key])
        self.assertEqual(config["algorithm_profile"], "retained_multiteacher_candidate")
        self.assertEqual(config["aux_loss_mult"], 0.1)
        self.assertEqual(config["diffusion"]["candidate_graph"], "legacy_pre_canonical")
        self.assertTrue(config["diffusion"]["learn_backward"])
        self.assertTrue(config["diffusion"]["learn_dt"])
        self.assertEqual(config["terrain"]["difficulty_range"], [0.0, 1.0])
        self.assertTrue(config["terrain"]["restrict_to_teacher_subterrains"])

    def test_the_student_config_is_not_validated_as_a_specialist_config(self) -> None:
        config = load_student_config(ROOT / "configs/trudi/student.yaml")
        with self.assertRaisesRegex(ValueError, "unsupported TruDi task"):
            validate_config(config)

    def test_validation_refuses_a_learned_router_and_the_wrong_task(self) -> None:
        base = load_student_config(ROOT / "configs/trudi/student.yaml")
        learned = copy.deepcopy(base)
        learned["routing_mode"] = "learned"
        with self.assertRaisesRegex(ValueError, "D10 is answered as 'oracle'"):
            validate_student_config(learned)
        specialist = copy.deepcopy(base)
        specialist["task_id"] = "Unitree-G1-Stairs"
        with self.assertRaisesRegex(ValueError, "the unfiltered"):
            validate_student_config(specialist)

    def test_validation_refuses_a_terrain_block_that_cannot_serve_the_families(
        self,
    ) -> None:
        base = load_student_config(ROOT / "configs/trudi/student.yaml")
        narrow = copy.deepcopy(base)
        narrow["terrain"]["num_cols"] = 3
        with self.assertRaisesRegex(ValueError, "cannot serve"):
            validate_student_config(narrow)
        capped = copy.deepcopy(base)
        capped["terrain"]["difficulty_range"] = [0.6, 0.6]
        with self.assertRaisesRegex(ValueError, "increasing within"):
            validate_student_config(capped)
        missing = copy.deepcopy(base)
        del missing["terrain"]
        with self.assertRaisesRegex(ValueError, "needs a `terrain` block"):
            validate_student_config(missing)


class StudentRunnerTests(unittest.TestCase):
    def test_progress_drives_the_anneal_and_saturates_at_one(self) -> None:
        runner = StudentMjlabRunner.__new__(StudentMjlabRunner)
        runner.config = {"training": {"total_transitions": 100}}
        runner.trainer = SimpleNamespace(global_transitions=0)
        self.assertEqual(runner.progress, 0.0)
        runner.trainer.global_transitions = 60
        self.assertAlmostEqual(kd_weight(runner.progress), 0.1)
        runner.trainer.global_transitions = 1000
        self.assertEqual(runner.progress, 1.0)

    def test_oracle_metrics_report_validity_shares_and_switches(self) -> None:
        oracle = OracleTerrainLabels(
            build_column_map(
                {
                    "pyramid_stairs": SimpleNamespace(proportion=0.5),
                    "wave_terrain": SimpleNamespace(proportion=0.5),
                },
                4,
            ),
            families=("stairs", "waves"),
            num_rows=2,
            num_cols=4,
            size_x=8.0,
            size_y=8.0,
        )
        # Two on-grid environments in different columns, one off the grid in y.
        batch = oracle.labels(torch.tensor([[0.0, -12.0], [0.0, 12.0], [0.0, 100.0]]))
        metrics = oracle_metrics(batch, ("stairs", "waves"), None)
        self.assertAlmostEqual(metrics["oracle/valid_fraction"], 2.0 / 3.0)
        self.assertEqual(metrics["oracle/switches"], 0.0)
        self.assertAlmostEqual(
            metrics["oracle/share_stairs"] + metrics["oracle/share_waves"], 1.0
        )
        moved = oracle.labels(torch.tensor([[0.0, 12.0], [0.0, 12.0], [0.0, 100.0]]))
        self.assertEqual(
            oracle_metrics(moved, ("stairs", "waves"), batch.labels)["oracle/switches"],
            1.0,
        )


class TwistErrorTests(unittest.TestCase):
    def _environment(
        self, num_envs: int = 2
    ) -> tuple[SimpleNamespace, SimpleNamespace]:
        twist = SimpleNamespace(
            command=torch.tensor([[3.0, 4.0, 2.0], [1.0, 1.0, -3.0]][:num_envs]),
            metrics={},
        )
        robot = SimpleNamespace(
            data=SimpleNamespace(
                root_link_lin_vel_b=torch.tensor(
                    [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]][:num_envs]
                ),
                root_link_ang_vel_b=torch.tensor(
                    [[0.5, 0.0, 0.5], [0.0, 0.0, -1.0]][:num_envs]
                ),
            )
        )
        manager = SimpleNamespace(
            command_manager=SimpleNamespace(get_term=lambda name: twist),
            scene={"robot": robot},
        )
        return manager, twist

    def test_constant_direct_error_mean_is_independent_of_episode_length(self) -> None:
        manager, twist = self._environment()
        expected_xy = torch.tensor([5.0, 2**0.5])
        expected_yaw = torch.tensor([1.5, 2.0])

        for episode_length in (1, 7):
            xy_steps = []
            yaw_steps = []
            for step in range(episode_length):
                # The command term's accumulator may grow without affecting the
                # instantaneous state-derived error.
                twist.metrics["error_vel_xy"] = torch.full((2,), 1000.0 * (step + 1))
                twist.metrics["error_vel_yaw"] = torch.full((2,), -500.0 * (step + 1))
                step_xy, step_yaw = _twist_errors(manager, 2, "cpu")
                xy_steps.append(step_xy)
                yaw_steps.append(step_yaw)

            self.assertTrue(
                torch.allclose(torch.stack(xy_steps).mean(dim=0), expected_xy)
            )
            self.assertTrue(
                torch.allclose(torch.stack(yaw_steps).mean(dim=0), expected_yaw)
            )
            self.assertEqual(xy_steps[0].shape, (2,))
            self.assertEqual(xy_steps[0].dtype, torch.float32)
            self.assertEqual(yaw_steps[0].dtype, torch.float32)
            self.assertEqual(yaw_steps[0].shape, (2,))

    def test_missing_twist_state_returns_nan_values(self) -> None:
        manager, _ = self._environment(num_envs=2)
        manager.scene = {}
        xy, yaw = _twist_errors(manager, 2, "cpu")
        self.assertTrue(torch.isnan(xy).all())
        self.assertTrue(torch.isnan(yaw).all())


class _SnapshotInfo(dict):
    def __init__(self, *args, owner=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.reads = 0
        self.owner = owner

    def get(self, key, default=None):
        self.reads += 1
        if self.owner is not None:
            self.owner.snapshot_gets += 1
        return super().get(key, default)


class ResetOnStepSnapshotAdapter:
    device = "cpu"

    def __init__(self, num_envs: int = 100) -> None:
        self.num_envs = num_envs
        env_ids = torch.arange(num_envs, dtype=torch.float32)
        self.pre_command = torch.stack(
            (300.0 + env_ids, torch.zeros_like(env_ids), 400.0 + env_ids), dim=1
        )
        self.pre_lin = torch.stack(
            (
                torch.ones_like(env_ids),
                torch.zeros_like(env_ids),
                torch.zeros_like(env_ids),
            ),
            dim=1,
        )
        self.pre_ang = torch.stack(
            (
                torch.zeros_like(env_ids),
                torch.zeros_like(env_ids),
                torch.ones_like(env_ids),
            ),
            dim=1,
        )
        self.command_t = torch.stack(
            (10.0 + env_ids, torch.zeros_like(env_ids), 200.0 + env_ids), dim=1
        )
        self.post_lin = torch.stack(
            (
                torch.full_like(env_ids, 9.0),
                torch.zeros_like(env_ids),
                torch.zeros_like(env_ids),
            ),
            dim=1,
        )
        self.post_ang = torch.stack(
            (
                torch.zeros_like(env_ids),
                torch.zeros_like(env_ids),
                torch.full_like(env_ids, 100.0),
            ),
            dim=1,
        )
        self.reset_command = torch.stack(
            (1000.0 + env_ids, torch.zeros_like(env_ids), 2000.0 + env_ids), dim=1
        )
        self.reset_lin = torch.stack(
            (
                torch.full_like(env_ids, 500.0),
                torch.zeros_like(env_ids),
                torch.zeros_like(env_ids),
            ),
            dim=1,
        )
        self.reset_ang = torch.stack(
            (
                torch.zeros_like(env_ids),
                torch.zeros_like(env_ids),
                torch.full_like(env_ids, 500.0),
            ),
            dim=1,
        )
        self.twist = SimpleNamespace(command=self.pre_command.clone(), metrics={})
        self.robot = SimpleNamespace(
            data=SimpleNamespace(
                root_link_lin_vel_b=self.pre_lin.clone(),
                root_link_ang_vel_b=self.pre_ang.clone(),
            )
        )
        self.command_manager = SimpleNamespace(get_term=lambda name: self.twist)
        self.scene = {"robot": self.robot}
        self.closed = False
        self.info_reads = 0
        self.snapshot_gets = 0
        self.step_count = 0
        self.current_labels = torch.arange(num_envs) % 2
        self.valid_labels = self.current_labels == 0
        self.last_labels = self.current_labels.clone()

    def reset(self):
        return torch.zeros(self.num_envs, 1), torch.zeros(self.num_envs, 1)

    def terrain_labels(self):
        self.last_labels = self.current_labels.clone()
        return SimpleNamespace(
            labels=self.last_labels,
            valid=self.valid_labels,
            valid_fraction=float(self.valid_labels.float().mean()),
        )

    def step(self, action):
        self.twist.command[:] = self.command_t
        self.robot.data.root_link_lin_vel_b[:] = self.post_lin
        self.robot.data.root_link_ang_vel_b[:] = self.post_ang
        terminated = torch.zeros(self.num_envs, dtype=torch.bool)
        truncated = torch.zeros(self.num_envs, dtype=torch.bool)
        if self.step_count == 0:
            terminated[0] = True
        elif self.step_count == 1:
            terminated[0] = True  # recycled slot: evaluators must ignore it
        else:
            terminated[1:] = True
            truncated[1] = True
            terminated[1] = False
        snapshot = _SnapshotInfo(
            {
                E3_TWIST_SNAPSHOT_KEY: {
                    "velocity_error_xy": torch.linalg.vector_norm(
                        self.command_t[:, :2] - self.post_lin[:, :2], dim=-1
                    ).clone(),
                    "velocity_error_yaw": torch.abs(
                        self.command_t[:, 2] - self.post_ang[:, 2]
                    ).clone(),
                    "fell_over": torch.arange(self.num_envs) == 0,
                }
            },
            owner=self,
        )
        self.info_reads += 1
        # These are the values a live pre-/post-step read would observe after reset.
        self.twist.command[:] = self.reset_command
        self.robot.data.root_link_lin_vel_b[:] = self.reset_lin
        self.robot.data.root_link_ang_vel_b[:] = self.reset_ang
        self.current_labels = 1 - self.current_labels
        self.info = snapshot
        self.step_count += 1
        return (
            torch.zeros(self.num_envs, 1),
            torch.zeros(self.num_envs, 1),
            torch.ones(self.num_envs),
            terminated,
            truncated,
            snapshot,
        )

    def close(self) -> None:
        self.closed = True


class RunnerEvaluationTests(unittest.TestCase):
    def _ctrudi_runner(self, log_dir: Path, num_envs: int) -> CTrudiMjlabRunner:
        runner = CTrudiMjlabRunner.__new__(CTrudiMjlabRunner)
        runner.env = SimpleNamespace(device="cpu")
        runner.config = {
            "task_id": "test-task",
            "evaluation": {"terrain_seed": 0, "command_seed": 0, "sampler": "ode"},
        }
        runner.log_dir = log_dir
        runner.logger = SimpleNamespace(run_id=None)
        runner.trainer = SimpleNamespace(
            actor=SimpleNamespace(
                sample=lambda observation, sampler, generator: torch.zeros(num_envs, 1)
            ),
            actor_normalizer=lambda observation: observation,
            global_transitions=7,
        )
        return runner

    def _student_runner(self, log_dir: Path, num_envs: int) -> StudentMjlabRunner:
        runner = StudentMjlabRunner.__new__(StudentMjlabRunner)
        runner.env = SimpleNamespace(device="cpu")
        runner.config = {
            "routing_mode": "oracle",
            "terrain": {
                "num_rows": 1,
                "num_cols": 2,
                "difficulty_range": [0.0, 1.0],
                "restrict_to_teacher_subterrains": True,
            },
            "evaluation": {
                "terrain_seed": 0,
                "command_seed": 0,
                "sampler": "ode",
                "terrain_levels_curriculum": False,
            },
        }
        runner.log_dir = log_dir
        runner.logger = SimpleNamespace(run_id=None)
        runner.routing_mode = "oracle"
        runner.trainer = SimpleNamespace(
            families=("stairs", "waves"),
            student=SimpleNamespace(
                sample=lambda observation, labels, sampler: torch.zeros(num_envs, 1)
            ),
            actor_normalizer=lambda observation: observation,
            global_transitions=7,
        )
        return runner

    def _assert_snapshot_report(self, report: dict, num_envs: int) -> None:
        detail = report["episodes_detail"]
        self.assertEqual(detail["env_id"], list(range(num_envs)))
        self.assertEqual(len(set(detail["env_id"])), num_envs)
        self.assertEqual(
            detail["velocity_error_xy"], [float(index + 1) for index in range(num_envs)]
        )
        self.assertEqual(
            detail["velocity_error_yaw"],
            [float(index + 100) for index in range(num_envs)],
        )
        self.assertEqual(detail["terminated"][0], 1)
        self.assertEqual(detail["terminated"][1], 0)
        self.assertEqual(detail["fell"], [1] + [0] * (num_envs - 1))
        self.assertEqual(
            report["episode_sampling"],
            {
                "rule": "one_episode_per_env",
                "num_envs": num_envs,
                "length_bias": "none",
            },
        )
        self.assertAlmostEqual(
            report["velocity_tracking_error_mean"], (num_envs + 1) / 2
        )
        self.assertAlmostEqual(
            report["velocity_tracking_error_yaw_mean"], (num_envs - 1) / 2 + 100
        )

    def test_ctrudi_uses_one_post_physics_snapshot_for_both_done_kinds(self) -> None:
        num_envs = 100
        eval_env = ResetOnStepSnapshotAdapter(num_envs)
        with tempfile.TemporaryDirectory() as directory:
            runner = self._ctrudi_runner(Path(directory), num_envs)
            with patch(
                "scaldp.envs.mjlab.build_mjlab_env", return_value=eval_env
            ) as build:
                report = runner.evaluate(num_envs)

        self._assert_snapshot_report(report, num_envs)
        self.assertTrue(eval_env.closed)
        self.assertEqual(eval_env.info_reads, 3)
        self.assertEqual(eval_env.snapshot_gets, 3)
        self.assertEqual(build.call_args.args[1], num_envs)
        self.assertTrue(build.call_args.kwargs["capture_twist_snapshot"])
        self.assertFalse(build.call_args.kwargs["play"])

    def test_student_uses_one_post_physics_snapshot_for_both_done_kinds(self) -> None:
        num_envs = 100
        eval_env = ResetOnStepSnapshotAdapter(num_envs)
        with tempfile.TemporaryDirectory() as directory:
            runner = self._student_runner(Path(directory), num_envs)
            with patch(
                "scaldp.runs.environments.build_mixed_family_env", return_value=eval_env
            ) as build:
                report = runner.evaluate(num_envs)

        self._assert_snapshot_report(report, num_envs)
        self.assertTrue(eval_env.closed)
        self.assertEqual(eval_env.info_reads, 3)
        self.assertEqual(eval_env.snapshot_gets, 3)
        self.assertTrue(build.call_args.kwargs["capture_twist_snapshot"])
        self.assertEqual(build.call_args.args[0], num_envs)
        self.assertEqual(
            report["episodes_detail"]["family"],
            [
                "stairs" if int(label) == 0 else "waves"
                for label in eval_env.last_labels.tolist()
            ],
        )
        self.assertAlmostEqual(
            report["oracle_valid_fraction"], (0.5 + 49 / 99 + 49 / 99) / 3
        )

    def test_missing_or_nonfinite_snapshot_fails_loudly(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "missing"):
            _consume_e3_snapshot({}, 2, "cpu")
        with self.assertRaisesRegex(RuntimeError, "nonfinite"):
            _consume_e3_snapshot(
                {
                    E3_TWIST_SNAPSHOT_KEY: {
                        "velocity_error_xy": torch.tensor([float("nan"), 1.0]),
                        "velocity_error_yaw": torch.ones(2),
                        "fell_over": torch.zeros(2, dtype=torch.bool),
                    }
                },
                2,
                "cpu",
            )


class TwistSnapshotEnvironmentTests(unittest.TestCase):
    def test_quaternion_inverse_rotation_and_body_angular_velocity(self) -> None:
        identity = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        yaw_90 = torch.tensor([[2**-0.5, 0.0, 0.0, 2**-0.5]])
        vector = torch.tensor([[1.0, 2.0, 3.0]])
        self.assertTrue(
            torch.allclose(_quat_inverse_rotate_wxyz(identity, vector), vector)
        )
        self.assertTrue(
            torch.allclose(
                _quat_inverse_rotate_wxyz(yaw_90, torch.tensor([[1.0, 0.0, 0.0]])),
                torch.tensor([[0.0, -1.0, 0.0]]),
                atol=1e-6,
            )
        )
        self.assertTrue(
            torch.allclose(
                _quat_inverse_rotate_wxyz(-yaw_90, vector),
                _quat_inverse_rotate_wxyz(yaw_90, vector),
            )
        )
        robot = SimpleNamespace(
            indexing=SimpleNamespace(
                free_joint_q_adr=torch.arange(7), free_joint_v_adr=torch.arange(6)
            ),
            data=SimpleNamespace(),
        )
        raw_env = SimpleNamespace(
            device="cpu",
            scene={"robot": robot},
            sim=SimpleNamespace(
                data=SimpleNamespace(
                    qpos=torch.tensor([[0.0, 0.0, 0.0, *yaw_90[0].tolist()]]),
                    qvel=torch.tensor([[1.0, 0.0, 0.0, 4.0, 5.0, 6.0]]),
                )
            ),
        )
        _, angular_body = _raw_body_twist(raw_env)
        self.assertTrue(torch.equal(angular_body, torch.tensor([[4.0, 5.0, 6.0]])))

    def test_snapshot_is_captured_before_reset_and_cloned_before_return(self) -> None:
        class FakeScene(dict):
            def write_data_to_sim(self):
                pass

            def update(self, dt):
                pass

        class FakeEnv:
            def __init__(self):
                self.device = "cpu"
                self.cfg = SimpleNamespace(decimation=1)
                self.physics_dt = 0.02
                self.step_dt = 0.02
                self.command = torch.tensor([[10.0, 0.0, 13.0], [20.0, 0.0, 24.0]])
                self.qpos = torch.zeros(2, 7)
                self.qvel = torch.zeros(2, 6)
                self.q_addresses = torch.arange(7)
                self.v_addresses = torch.arange(6)
                self.robot = SimpleNamespace(
                    data=SimpleNamespace(
                        root_link_lin_vel_b=torch.full((2, 3), 999.0),
                        root_link_ang_vel_b=torch.full((2, 3), 777.0),
                    ),
                    indexing=SimpleNamespace(
                        free_joint_q_adr=self.q_addresses,
                        free_joint_v_adr=self.v_addresses,
                    ),
                )
                self.scene = FakeScene(robot=self.robot)
                self.command_manager = SimpleNamespace(
                    get_term=lambda name: SimpleNamespace(command=self.command),
                    compute=self._resample,
                )
                self.action_manager = SimpleNamespace(
                    process_action=lambda action: None, apply_action=lambda: None
                )
                self.sim = SimpleNamespace(
                    step=self._physics,
                    forward=self._forward,
                    sense=lambda: None,
                    data=SimpleNamespace(qpos=self.qpos, qvel=self.qvel),
                )
                self.termination_manager = SimpleNamespace(
                    compute=self._termination,
                    terminated=torch.tensor([True, False]),
                    time_outs=torch.tensor([False, True]),
                )
                self.fell_over = torch.tensor([True, False])
                self.termination_manager.get_term = lambda name: self.fell_over
                self.reward_manager = SimpleNamespace(compute=lambda dt: torch.zeros(2))
                self.metrics_manager = SimpleNamespace(compute=lambda: None)
                self.event_manager = SimpleNamespace(available_modes=set())
                self.observation_manager = SimpleNamespace(
                    compute=lambda update_history: torch.zeros(2, 1)
                )
                self.extras = {}
                self.episode_length_buf = torch.zeros(2)
                self.common_step_counter = 0
                self._sim_step_counter = 0
                self.reset_done = False
                self.forward_after_reset = []

            def _physics(self):
                self.qpos[:] = torch.tensor(
                    [
                        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                    ]
                )
                self.qvel[:] = torch.tensor(
                    [[9.0, 0.0, 0.0, 0.0, 0.0, 10.0], [18.0, 0.0, 0.0, 0.0, 0.0, 20.0]]
                )
                self.robot.data.root_link_lin_vel_b[:] = -999.0
                self.robot.data.root_link_ang_vel_b[:] = -777.0

            def _forward(self):
                self.forward_after_reset.append(self.reset_done)

            def _termination(self):
                return torch.tensor([True, True])

            def _reset_idx(self, env_ids):
                self.reset_done = True
                self.command[:] = 999.0
                self.qpos[:] = -333.0
                self.qvel[:] = -444.0
                self.robot.data.root_link_lin_vel_b[:] = 888.0
                self.robot.data.root_link_ang_vel_b[:] = 777.0

            def _resample(self, dt):
                self.command[:] = 666.0

        env = make_e3_snapshot_env_class(FakeEnv)()
        _, _, _, _, info = env.step(torch.zeros(2, 1))
        snapshot = info[E3_TWIST_SNAPSHOT_KEY]
        self.assertTrue(
            torch.equal(snapshot["velocity_error_xy"], torch.tensor([1.0, 2.0]))
        )
        self.assertTrue(
            torch.equal(snapshot["velocity_error_yaw"], torch.tensor([3.0, 4.0]))
        )
        self.assertTrue(torch.equal(snapshot["fell_over"], torch.tensor([True, False])))
        self.assertEqual(env.forward_after_reset, [True])
        env.command[:] = -1.0
        env.robot.data.root_link_lin_vel_b[:] = -2.0
        env.fell_over[:] = False
        self.assertTrue(
            torch.equal(snapshot["velocity_error_xy"], torch.tensor([1.0, 2.0]))
        )
        self.assertTrue(torch.equal(snapshot["fell_over"], torch.tensor([True, False])))


class StudentLauncherTests(unittest.TestCase):
    def test_the_launcher_parses_and_defaults_to_the_student_config(self) -> None:
        spec = importlib.util.spec_from_file_location(
            "train_trudi_student", ROOT / "src/scaldp/runs/launch_multihead.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        args = module.parser().parse_args([])
        self.assertEqual(args.config, "configs/trudi/student.yaml")
        self.assertIsNone(args.resume)
        self.assertFalse(args.wandb)
        # No task argument: the student trains on the one mixed grid, so it is not a choice.
        self.assertFalse(hasattr(args, "task"))
        self.assertEqual(module.target_minibatches(128, 1024, 512), 256)
        with self.assertRaises(SystemExit):
            module.target_minibatches(128, 1000, 300)


class DiffusionAndReturnsTests(unittest.TestCase):
    def test_diffusion_shapes_bounds_and_finite_gradients(self) -> None:
        actor = DiffusionActor(7, 3, steps=3, initial_std=1.0, width=16, layers=1)
        critic = DistributionalCritic(
            9, 3, width=16, atoms=11, support=(-2, 2), feature_dim=8
        )
        reference = actor.reference_copy()
        observation = torch.randn(5, 7)
        critic_observation = torch.randn(5, 9)
        action = actor.sample(observation, sampler="sde")
        self.assertEqual(action.shape, (5, 3))
        self.assertTrue(torch.isfinite(action).all())
        self.assertLessEqual(float(action.detach().abs().max()), 1.0)
        loss, _ = actor.trajectory_dime_loss(
            observation, critic_observation, critic, reference, 0.1
        )
        loss.backward()
        gradients = [
            parameter.grad
            for parameter in actor.parameters()
            if parameter.grad is not None
        ]
        self.assertTrue(gradients)
        self.assertTrue(all(torch.isfinite(gradient).all() for gradient in gradients))

    def test_termination_and_truncation_returns(self) -> None:
        storage = RolloutStorage(2, 1, 1, 1, 1, "cpu")
        common = dict(
            actor_observations=torch.zeros(1, 1),
            critic_observations=torch.zeros(1, 1),
            next_actor_observations=torch.zeros(1, 1),
            next_critic_observations=torch.zeros(1, 1),
            actions=torch.zeros(1, 1),
            values=torch.zeros(1),
            episode_lengths=torch.zeros(1, dtype=torch.long),
        )
        storage.add(
            **common,
            rewards=torch.ones(1),
            terminated=torch.tensor([False]),
            truncated=torch.tensor([True]),
            bootstrap_values=torch.tensor([10.0]),
        )
        storage.add(
            **common,
            rewards=torch.tensor([2.0]),
            terminated=torch.tensor([True]),
            truncated=torch.tensor([False]),
            bootstrap_values=torch.tensor([99.0]),
        )
        storage.compute_returns(0.9, 0.95)
        self.assertAlmostEqual(float(storage.returns[0, 0]), 10.0)
        self.assertAlmostEqual(float(storage.returns[1, 0]), 2.0)


class LifecycleTests(unittest.TestCase):
    def _filled_trainer(self) -> CTrudiTrainer:
        trainer = CTrudiTrainer(tiny_config(), 2, "cpu")
        for _ in range(2):
            actor_raw = torch.randn(2, 285)
            critic_raw = torch.randn(2, 300)
            next_actor_raw = torch.randn(2, 285)
            next_critic_raw = torch.randn(2, 300)
            actor, critic = trainer.normalize_collection(actor_raw, critic_raw)
            next_actor, next_critic = trainer.normalize_collection(
                next_actor_raw, next_critic_raw
            )
            with torch.no_grad():
                action, value = trainer.action_and_value(actor, critic)
                _, bootstrap = trainer.action_and_value(next_actor, next_critic)
            trainer.add_transition(
                actor,
                critic,
                next_actor,
                next_critic,
                action,
                torch.randn(2),
                torch.zeros(2, dtype=torch.bool),
                torch.zeros(2, dtype=torch.bool),
                value,
                bootstrap,
                torch.arange(2),
            )
        return trainer

    def test_normalizers_immutable_during_update(self) -> None:
        trainer = self._filled_trainer()
        actor_state = copy.deepcopy(trainer.actor_normalizer.state_dict())
        critic_state = copy.deepcopy(trainer.critic_normalizer.state_dict())
        trainer.update()
        for key, value in actor_state.items():
            self.assertTrue(
                torch.equal(value, trainer.actor_normalizer.state_dict()[key])
            )
        for key, value in critic_state.items():
            self.assertTrue(
                torch.equal(value, trainer.critic_normalizer.state_dict()[key])
            )

    def test_exact_checkpoint_rng_and_parameters(self) -> None:
        trainer = CTrudiTrainer(tiny_config(), 2, "cpu")
        payload = trainer.checkpoint_payload({"task_id": "Unitree-G1-Stairs"})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            save_checkpoint(path, payload)
            expected = trainer.actor.sample(torch.zeros(2, 285))
            clone = CTrudiTrainer(tiny_config(), 2, "cpu")
            clone.load_checkpoint_payload(load_checkpoint(path))
            actual = clone.actor.sample(torch.zeros(2, 285))
        self.assertTrue(torch.equal(expected, actual))
        for left, right in zip(
            trainer.actor.parameters(), clone.actor.parameters(), strict=True
        ):
            self.assertTrue(torch.equal(left, right))

    def test_dppo_alignment_and_round_trip(self) -> None:
        algorithm = DiffusionPPO(6, 2, diffusion_steps=5)
        observation = torch.randn(8, 6)
        _, trace = algorithm.collect(observation)
        current = algorithm.log_prob(observation, trace)
        self.assertEqual(current.shape, (8, 5))
        self.assertTrue(
            torch.allclose(current, trace.log_prob_steps, atol=1e-6, rtol=1e-6)
        )
        _, ratio = algorithm.loss(observation, trace, torch.ones(8))
        self.assertTrue(torch.isfinite(ratio).all())
        self.assertFalse(algorithm.should_evaluate(5, 0))


class StudentAndPerceptionTests(unittest.TestCase):
    def test_teacher_routing(self) -> None:
        teachers = {}
        for label, family in enumerate(TeacherRouter.families):
            teacher = FrozenPpoTeacher(285, 29, [4], torch.nn.ELU)
            for parameter in teacher.parameters():
                parameter.data.zero_()
            teacher.mlp[-1].bias.data.fill_(float(label))
            teachers[family] = teacher
        router = TeacherRouter(teachers)
        labels = torch.tensor([3, 0, 2, 1])
        targets = router.deterministic_targets(torch.zeros(4, 285), labels)
        self.assertTrue(torch.equal(targets[:, 0], labels.float()))

    def test_student_kd_schedule_and_task_selection(self) -> None:
        self.assertEqual(kd_weight(0.0), 1.0)
        self.assertAlmostEqual(kd_weight(0.6), 0.1)
        self.assertEqual(kd_weight(1.0), 0.1)
        student = MultiTeacherStudent(encoded_dim=285)
        observation = torch.randn(4, 285)
        labels = torch.arange(4)
        targets = torch.tanh(torch.randn(4, 29))
        loss = student.kd_loss(observation, labels, targets)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

    def test_temporal_order_reset_and_shapes(self) -> None:
        for history in (20, 50):
            buffer = TemporalObservationBuffer(2, history)
            first_depth = torch.ones(2, 1, 58, 87)
            first_proprio = torch.ones(2, 98)
            buffer.append(first_depth, first_proprio)
            self.assertEqual(buffer.depth.shape, (2, 5, 1, 58, 87))
            self.assertEqual(buffer.proprioception.shape, (2, history, 98))
            self.assertTrue(torch.equal(buffer.depth[:, 0], first_depth))
            second_depth = first_depth * 2
            second_proprio = first_proprio * 2
            buffer.append(second_depth, second_proprio)
            self.assertTrue(torch.equal(buffer.depth[:, -1], second_depth))
            self.assertTrue(torch.equal(buffer.proprioception[:, -1], second_proprio))
            buffer.reset(torch.tensor([0]))
            self.assertFalse(buffer.initialized[0])
            self.assertTrue(buffer.initialized[1])
            self.assertEqual(float(buffer.depth[0].sum()), 0.0)

    def test_missing_reconstructor_fails_closed(self) -> None:
        buffer = TemporalObservationBuffer(1, 20)
        buffer.append(torch.zeros(1, 1, 58, 87), torch.zeros(1, 98))
        adapter = PerceptionAdapter(buffer, MissingStereoReconstructor())
        with self.assertRaisesRegex(
            RuntimeError, "stereo reconstruction is unavailable"
        ):
            adapter.observation()


if __name__ == "__main__":
    unittest.main()
