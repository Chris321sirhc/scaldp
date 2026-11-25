"""H-E54: the per-family Go2 boxes and the mixed-grid union box.

The 2026-09-30 brief (BS): measure every ratified expert on its own task, derive
one box per family with the unchanged ratified rule, and pool all four families
into the union box that routed Candidate A's mixed configs carry. The stairs
record keeps its 2026-09-25 measurement files; the union pools them with the
three new families'. The measurement rollouts are gitignored local evidence, so
the always-on pins re-derive from each record's pooled demand, and the raw-file
rederivation runs where the measurement files exist (skip otherwise).
"""

from __future__ import annotations

import hashlib
import json
import math
import unittest
from pathlib import Path

import yaml

from scripts.tools.teacher_box import derive, pooled_demand
from scaldp.actions.bounds import go2_bounds
from scaldp.tasks import get_robot_spec

ROOT = Path(__file__).resolve().parents[2]
DERIVED = ROOT / "configs/campaigns/derived"
FAMILY_RECORDS = {
    "stairs": DERIVED / "go2_stairs_g1cmd_teacher_box_2026-09-25.json",
    "slopes": DERIVED / "go2_slopes_g1cmd_teacher_box_2026-09-30.json",
    "rough": DERIVED / "go2_rough_g1cmd_teacher_box_2026-09-30.json",
    "waves": DERIVED / "go2_waves_g1cmd_teacher_box_2026-09-30.json",
}
UNION_RECORD = DERIVED / "go2_mixed_g1cmd_teacher_box_union_2026-09-30.json"
MIXED_CONFIGS = (
    ROOT / "configs/trudi/candidate_a_go2_mixed_kd.yaml",
    ROOT / "configs/trudi/candidate_a_go2_mixed_zero_kd.yaml",
)
MEASUREMENT_FILES = {
    "stairs": (
        "logs/action-distribution/2026-09-25-go2-stairs-teacher/play_headline.json",
        "logs/action-distribution/2026-09-25-go2-stairs-teacher/training_bridge.json",
    ),
    "slopes": (
        "logs/action-distribution/2026-09-30-go2-slopes-teacher/play_headline.json",
        "logs/action-distribution/2026-09-30-go2-slopes-teacher/training_bridge.json",
    ),
    "rough": (
        "logs/action-distribution/2026-09-30-go2-rough-teacher/play_headline.json",
        "logs/action-distribution/2026-09-30-go2-rough-teacher/training_bridge.json",
    ),
    "waves": (
        "logs/action-distribution/2026-09-30-go2-waves-teacher/play_headline.json",
        "logs/action-distribution/2026-09-30-go2-waves-teacher/training_bridge.json",
    ),
}


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _reports_from_demand(demand: dict, names: list) -> list:
    """One synthetic report carrying pooled p1/p99, what the derivation consumes."""
    return [
        {
            "action_statistics": {
                "per_joint": [
                    {"joint": name, "p1": demand[name][0], "p99": demand[name][1]}
                    for name in names
                ]
            }
        }
    ]


def _raw_reports(paths: tuple[str, ...]) -> list | None:
    """The measurement reports, or None when the gitignored files are absent."""
    files = [ROOT / path for path in paths]
    if not all(path.exists() for path in files):
        return None
    return [json.loads(path.read_text(encoding="utf-8")) for path in files]


class UnionRecordShapeTests(unittest.TestCase):
    """The union record: four families pooled under the ratified rule."""

    def setUp(self) -> None:
        self.union = _load(UNION_RECORD)
        self.names = list(self.union["action_bounds"]["joints"])
        self.ctrl = go2_bounds("ctrlrange")

    def test_joints_are_the_go2_mjcf_order(self) -> None:
        self.assertEqual(self.names, list(get_robot_spec("go2").leg_joints))

    def test_log_det_is_the_sum_of_log_half_widths(self) -> None:
        self.assertEqual(
            self.union["log_det"],
            math.fsum(math.log(value) for value in self.union["action_bounds"]["c"]),
        )

    def test_the_rule_parameters_are_the_ratified_ones(self) -> None:
        self.assertEqual(
            self.union["rule"],
            {
                "margin": 0.2,
                "floor": 1.0,
                "cap": "ctrlrange",
                "pool": "min p1, max p99",
            },
        )

    def test_measurements_are_the_four_families_two_conditions_each(self) -> None:
        expected = sorted(
            path for paths in MEASUREMENT_FILES.values() for path in paths
        )
        self.assertEqual(sorted(self.union["measurements"]), expected)
        for digest in self.union["measurements"].values():
            self.assertEqual(len(digest), 64)
            int(digest, 16)

    def test_the_union_box_contains_every_family_box(self) -> None:
        union_lo = [
            b - c
            for b, c in zip(
                self.union["action_bounds"]["b"], self.union["action_bounds"]["c"]
            )
        ]
        union_hi = [
            b + c
            for b, c in zip(
                self.union["action_bounds"]["b"], self.union["action_bounds"]["c"]
            )
        ]
        for name, path in FAMILY_RECORDS.items():
            record = _load(path)
            for index, (b, c) in enumerate(
                zip(record["action_bounds"]["b"], record["action_bounds"]["c"])
            ):
                with self.subTest(family=name, joint=self.names[index]):
                    self.assertGreaterEqual(b - c, union_lo[index] - 1e-12)
                    self.assertLessEqual(b + c, union_hi[index] + 1e-12)


class FamilyRecordTests(unittest.TestCase):
    """Each family record obeys the ratified rule exactly as re-derived."""

    def test_each_record_regenerates_from_its_pooled_demand(self) -> None:
        for name, path in FAMILY_RECORDS.items():
            with self.subTest(family=name):
                record = _load(path)
                names = list(record["action_bounds"]["joints"])
                regenerated = derive(
                    _reports_from_demand(record["demand"], names), robot="go2"
                )
                self.assertEqual(regenerated["action_bounds"], record["action_bounds"])
                self.assertEqual(regenerated["log_det"], record["log_det"])
                self.assertEqual(regenerated["demand"], record["demand"])

    def test_every_record_names_its_two_condition_rollouts_with_hashes(self) -> None:
        for name, path in FAMILY_RECORDS.items():
            with self.subTest(family=name):
                record = _load(path)
                self.assertEqual(
                    sorted(record["measurements"]), sorted(MEASUREMENT_FILES[name])
                )
                for digest in record["measurements"].values():
                    self.assertEqual(len(digest), 64)
                    int(digest, 16)

    def test_the_rule_parameters_are_the_ratified_ones(self) -> None:
        for name, path in FAMILY_RECORDS.items():
            with self.subTest(family=name):
                self.assertEqual(
                    _load(path)["rule"],
                    {
                        "margin": 0.2,
                        "floor": 1.0,
                        "cap": "ctrlrange",
                        "pool": "min p1, max p99",
                    },
                )


@unittest.skipIf(
    not all(
        (ROOT / path).exists() for paths in MEASUREMENT_FILES.values() for path in paths
    ),
    "raw measurement rollouts are gitignored local evidence",
)
class RawMeasurementRederivationTests(unittest.TestCase):
    """Where the rollout files exist, each record re-derives from them exactly."""

    def test_measurement_files_hash_to_their_recorded_digests(self) -> None:
        for name, paths in MEASUREMENT_FILES.items():
            record = _load(FAMILY_RECORDS[name])
            for path in paths:
                with self.subTest(family=name, file=path):
                    digest = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
                    self.assertEqual(record["measurements"][path], digest)

    def test_each_family_record_rederives_from_its_raw_measurements(self) -> None:
        for name, path in FAMILY_RECORDS.items():
            with self.subTest(family=name):
                record = _load(path)
                reports = _raw_reports(MEASUREMENT_FILES[name])
                self.assertIsNotNone(reports)
                assert (
                    reports is not None
                )  # narrowed for the checker; the skip guard holds
                regenerated = derive(reports, robot="go2")
                self.assertEqual(regenerated["action_bounds"], record["action_bounds"])
                self.assertEqual(regenerated["log_det"], record["log_det"])
                self.assertEqual(regenerated["demand"], record["demand"])

    def test_the_union_record_rederives_from_the_pooled_raw_measurements(self) -> None:
        union = _load(UNION_RECORD)
        reports = []
        for name in ("stairs", "slopes", "rough", "waves"):
            group = _raw_reports(MEASUREMENT_FILES[name])
            self.assertIsNotNone(group)
            assert group is not None  # narrowed for the checker; the skip guard holds
            reports.extend(group)
        regenerated = derive(reports, robot="go2")
        self.assertEqual(regenerated["action_bounds"], union["action_bounds"])
        self.assertEqual(regenerated["log_det"], union["log_det"])
        self.assertEqual(regenerated["demand"], union["demand"])


class UnionRederivationFromRecordsTests(unittest.TestCase):
    """The union record re-derives from the pooled four records alone."""

    def test_pooling_the_four_records_demand_reproduces_the_union(self) -> None:
        union = _load(UNION_RECORD)
        names = list(union["action_bounds"]["joints"])
        reports = [
            _reports_from_demand(_load(path)["demand"], names)
            for path in FAMILY_RECORDS.values()
        ]
        regenerated = derive(
            [report for group in reports for report in group], robot="go2"
        )
        self.assertEqual(regenerated["action_bounds"], union["action_bounds"])
        self.assertEqual(regenerated["log_det"], union["log_det"])
        self.assertEqual(regenerated["demand"], union["demand"])


class MixedConfigUnionBoxTests(unittest.TestCase):
    """Both routed Candidate A arms carry exactly the union box, both arms the same."""

    def test_both_configs_carry_exactly_the_union_box(self) -> None:
        union = _load(UNION_RECORD)
        for config_path in MIXED_CONFIGS:
            with self.subTest(config=config_path.name):
                config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
                self.assertEqual(
                    config["diffusion"]["action_bounds"], union["action_bounds"]
                )

    def test_the_two_arms_differ_only_in_lambda(self) -> None:
        kd = yaml.safe_load(MIXED_CONFIGS[0].read_text(encoding="utf-8"))
        zero = yaml.safe_load(MIXED_CONFIGS[1].read_text(encoding="utf-8"))
        self.assertNotEqual(
            kd["guided_distillation"]["lambda"], zero["guided_distillation"]["lambda"]
        )
        kd_only = {"guided_distillation", "diffusion"}
        for section, key in (
            ("diffusion", "action_bounds"),
            ("diffusion", "eta_max_fraction"),
            ("diffusion", "eta_min"),
        ):
            with self.subTest(section=section, key=key):
                self.assertEqual(kd[section][key], zero[section][key])


if __name__ == "__main__":
    unittest.main()
