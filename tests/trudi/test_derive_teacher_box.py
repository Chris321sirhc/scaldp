import math
import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts.tools.teacher_box import (
    cross_check_record,
    derive,
    load_record_subset,
    pooled_demand,
    record_subset,
    render_overlay,
    teacher_box,
)
from scaldp.actions.bounds import (
    g1_action_scale,
    g1_bounds,
    g1_default_joint_pos,
    g1_joint_order,
    g1_joint_table,
    resolve_action_bounds,
)


ROOT = Path(__file__).resolve().parents[2]
PRIMARY = [
    "left_knee_joint",
    "right_knee_joint",
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
]


def _report(values: dict[str, tuple[float, float]] | None = None, order=None):
    names = list(order or g1_joint_order())
    values = values or {}
    return {
        "action_statistics": {
            "per_joint": [
                {
                    "joint": name,
                    "p1": values.get(name, (-0.5, 0.5))[0],
                    "p99": values.get(name, (-0.5, 0.5))[1],
                }
                for name in names
            ]
        }
    }


class TeacherBoxTests(unittest.TestCase):
    def test_margin_widens_each_side_by_the_span(self) -> None:
        self.assertEqual(
            teacher_box(-1.0, 3.0, -10.0, 10.0, margin=0.2, floor=1.0), (-1.8, 3.8)
        )

    def test_narrow_teacher_range_floors_at_identity(self) -> None:
        self.assertEqual(
            teacher_box(-0.45, 0.39, -10.0, 10.0, margin=0.2, floor=1.0), (-1.0, 1.0)
        )

    def test_ctrlrange_caps_both_sides(self) -> None:
        self.assertEqual(
            teacher_box(-5.0, 5.0, -4.6, 4.6, margin=0.2, floor=1.0), (-4.6, 4.6)
        )

    def test_collapsed_box_refuses(self) -> None:
        # The +-1 floor keeps any real ctrlrange from collapsing a box; only a degenerate
        # cap range can.
        with self.assertRaises(ValueError):
            teacher_box(-0.5, 0.5, 0.5, 0.5, margin=0.2, floor=1.0)

    def test_pool_takes_min_p1_and_max_p99(self) -> None:
        names = g1_joint_order()
        first = _report({names[3]: (-1.0, 3.5)})
        second = _report({names[3]: (-1.2, 3.1)})
        self.assertEqual(pooled_demand([first, second], names)[names[3]], (-1.2, 3.5))

    def test_joint_order_mismatch_refuses(self) -> None:
        names = list(g1_joint_order())
        swapped = names[:]
        swapped[0], swapped[1] = swapped[1], swapped[0]
        with self.assertRaises(ValueError):
            pooled_demand([_report(order=swapped)], names)

    def test_derived_box_resolves_and_its_log_det_matches(self) -> None:
        names = g1_joint_order()
        knee = names.index("left_knee_joint")
        result = derive(
            [_report({"left_knee_joint": (-1.02, 3.70)})], margin=0.2, floor=1.0
        )
        bounds = resolve_action_bounds(result["action_bounds"], 29)
        self.assertAlmostEqual(bounds.lower[knee], -1.02 - 0.2 * 4.72, places=12)
        self.assertAlmostEqual(bounds.upper[knee], 3.70 + 0.2 * 4.72, places=12)
        self.assertEqual(bounds.log_det, result["log_det"])
        # Every default joint (-0.5 .. 0.5) floors to the identity box: log c = 0.
        self.assertAlmostEqual(result["log_det"], math.log(bounds.c[knee]), places=12)
        ctrl = g1_bounds("ctrlrange")
        for index in range(29):
            self.assertGreaterEqual(bounds.lower[index], ctrl.lower[index] - 1e-12)
            self.assertLessEqual(bounds.upper[index], ctrl.upper[index] + 1e-12)
            self.assertLessEqual(bounds.lower[index], -1.0 + 1e-12)
            self.assertGreaterEqual(bounds.upper[index], 1.0 - 1e-12)


class RatifiedArmConfigTests(unittest.TestCase):
    """The arm-0 config pins exactly what the committed derivation produced."""

    def test_config_vectors_equal_the_derived_record(self) -> None:
        import json
        from pathlib import Path

        from scaldp.config import load_config

        root = Path(__file__).resolve().parents[2]
        derived = json.loads(
            (
                root / "configs/campaigns/derived/stairs_teacher_box_2026-09-14.json"
            ).read_text()
        )
        config = load_config(
            root / "configs/campaigns/2026-09-14-box-arms-250m-teacherbox-tanhrate.yaml"
        )
        pinned = config["diffusion"]["action_bounds"]
        self.assertEqual(pinned["joints"], derived["action_bounds"]["joints"])
        self.assertEqual(pinned["b"], derived["action_bounds"]["b"])
        self.assertEqual(pinned["c"], derived["action_bounds"]["c"])
        self.assertEqual(resolve_action_bounds(pinned, 29).log_det, derived["log_det"])
        self.assertEqual(config["rewards"], {"action_rate_space": "tanh"})
        self.assertEqual(
            derived["rule"],
            {
                "margin": 0.2,
                "floor": 1.0,
                "cap": "ctrlrange",
                "pool": "min p1, max p99",
            },
        )

    def test_campaign_env_requires_completion_on_full_runs_only(self) -> None:
        # Batch E deleted the box-arms launcher; its full-run shape is the campaign's
        # export block and the smoke shape stays documented in the .env header.
        from pathlib import Path

        env = (
            Path(__file__).resolve().parents[2]
            / "containers/kit/campaigns/2026-09-14-box-arms-250m.env"
        ).read_text()
        exports = env.split("# Submit:", 1)[1]
        self.assertIn("--require-complete", exports)
        self.assertNotIn("--max-iterations", exports)
        self.assertIn("--max-iterations 24", env)

    def test_campaign_env_pins_the_derived_log_det(self) -> None:
        import json
        from pathlib import Path

        root = Path(__file__).resolve().parents[2]
        derived = json.loads(
            (
                root / "configs/campaigns/derived/stairs_teacher_box_2026-09-14.json"
            ).read_text()
        )
        env = (
            root / "containers/kit/campaigns/2026-09-14-box-arms-250m.env"
        ).read_text()
        self.assertIn(f'CELL_0_EXPECT_LOG_DET="{derived["log_det"]!r}"', env)
        self.assertIn(f'CELL_0_ENTROPY_TARGET="{116.0 - derived["log_det"]!r}"', env)
        self.assertIn(f"--expect-action-bounds-log-det {derived['log_det']!r}", env)


class KneeAnkleRecordSubsetTests(unittest.TestCase):
    """W-0j generation from the committed all-joint record."""

    def setUp(self) -> None:
        self.source_path = (
            ROOT / "configs/campaigns/derived/stairs_teacher_box_2026-09-14.json"
        )
        self.source = json.loads(self.source_path.read_text(encoding="utf-8"))
        self.result = load_record_subset(self.source_path, PRIMARY)

    def test_subset_pins_floor_identity_and_changed_coordinates(self) -> None:
        names = list(g1_joint_order())
        bounds = resolve_action_bounds(self.result["action_bounds"], 29)
        changed = [
            name
            for name, offset, width in zip(names, bounds.b, bounds.c, strict=True)
            if offset != 0.0 or width != 1.0
        ]
        self.assertEqual(
            changed,
            [
                "left_knee_joint",
                "left_ankle_pitch_joint",
                "left_ankle_roll_joint",
                "right_knee_joint",
                "right_ankle_pitch_joint",
            ],
        )
        self.assertEqual(
            sum(
                offset == 0.0 and width == 1.0
                for offset, width in zip(bounds.b, bounds.c, strict=True)
            ),
            24,
        )
        for name in PRIMARY:
            index = names.index(name)
            self.assertLessEqual(bounds.lower[index], -1.0)
            self.assertGreaterEqual(bounds.upper[index], 1.0)
        self.assertEqual(bounds.log_det, 4.507085541303505)
        self.assertEqual(self.result["entropy_target"], 111.49291445869649)
        self.assertEqual(self.result["selected_joints"], PRIMARY)
        self.assertEqual(self.result["measurements"], self.source["measurements"])
        self.assertEqual(self.result["source_log_det"], self.source["log_det"])
        self.assertEqual(len(self.result["action_bounds"]["joints"]), 29)

    def test_generated_record_and_overlay_are_canonical(self) -> None:
        generated_path = (
            ROOT / "configs/campaigns/derived/stairs_knee_ankle_box_2026-09-15.json"
        )
        generated = json.loads(generated_path.read_text(encoding="utf-8"))
        self.assertEqual(generated["action_bounds"], self.result["action_bounds"])
        self.assertEqual(generated["log_det"], self.result["log_det"])
        self.assertEqual(generated["entropy_target"], self.result["entropy_target"])
        self.assertEqual(generated["selected_joints"], PRIMARY)
        self.assertEqual(generated["measurements"], self.source["measurements"])
        self.assertEqual(
            generated["source_record_sha256"],
            hashlib.sha256(self.source_path.read_bytes()).hexdigest(),
        )

        from scaldp.config import load_config

        config_path = ROOT / "configs/campaigns/2026-09-15-kneeankle-250m.yaml"
        config = load_config(config_path)
        self.assertEqual(config["task_id"], "Unitree-G1-Stairs")
        self.assertEqual(config["training"]["total_transitions"], 250000000)
        self.assertEqual(
            config["evaluation"]["conditions"], ["play_headline", "training_bridge"]
        )
        self.assertEqual(
            config["diffusion"]["action_bounds"], generated["action_bounds"]
        )
        self.assertEqual(config["rewards"], {"action_rate_space": "tanh"})
        overlay = config_path.read_text(encoding="utf-8")
        self.assertIn("docs/plans/W0j-knee-ankle-arm.md", overlay)
        self.assertIn("455-535", overlay)
        self.assertIn(
            "DERIVED SUBSET RECORD: configs/trudi/derived/stairs_knee_ankle_box_2026-09-15.json",
            overlay,
        )
        self.assertIn(generated["source_record_sha256"], overlay)

    def test_optional_raw_report_cross_check(self) -> None:
        reports = [_report(), _report({"left_knee_joint": (-0.75, 2.25)})]
        with tempfile.TemporaryDirectory() as temporary:
            temporary_path = Path(temporary)
            measurement_paths = []
            for index, report in enumerate(reports):
                path = temporary_path / f"measurement_{index}.json"
                path.write_text(json.dumps(report), encoding="utf-8")
                measurement_paths.append(path)
            matching = derive(reports)
            record_path = temporary_path / "derived.json"
            record_path.write_text(json.dumps(matching), encoding="utf-8")
            cross_check_record(record_path, measurement_paths)

    def test_record_subset_rejects_bad_selection_and_vectors(self) -> None:
        digest = "0" * 64
        with self.assertRaises(ValueError):
            record_subset(
                self.source,
                PRIMARY + [PRIMARY[0]],
                source_record="record.json",
                source_record_sha256=digest,
            )
        with self.assertRaises(ValueError):
            record_subset(
                self.source,
                PRIMARY[:-1] + ["unknown_joint"],
                source_record="record.json",
                source_record_sha256=digest,
            )

        malformed = copy.deepcopy(self.source)
        malformed["action_bounds"]["c"][0] = 0.0
        with self.assertRaises(ValueError):
            record_subset(
                malformed,
                PRIMARY,
                source_record="record.json",
                source_record_sha256=digest,
            )

        malformed = copy.deepcopy(self.source)
        malformed["action_bounds"]["b"] = malformed["action_bounds"]["b"][:-1]
        with self.assertRaises(ValueError):
            record_subset(
                malformed,
                PRIMARY,
                source_record="record.json",
                source_record_sha256=digest,
            )

        malformed = copy.deepcopy(self.source)
        malformed["log_det"] = 0.0
        with self.assertRaises(ValueError):
            record_subset(
                malformed,
                PRIMARY,
                source_record="record.json",
                source_record_sha256=digest,
            )

    def test_knee_ankle_overlay_regenerates_byte_for_byte_with_its_original_arguments(
        self,
    ) -> None:
        # Original arguments: --from-record, the six PRIMARY joints, --output-record for the
        # 2026-09-15 subset record, and the default --plan-ref/--appendix-ref; no --title.
        digest = hashlib.sha256(self.source_path.read_bytes()).hexdigest()
        result = record_subset(
            self.source,
            PRIMARY,
            source_record="configs/trudi/derived/stairs_teacher_box_2026-09-14.json",
            source_record_sha256=digest,
        )
        overlay = render_overlay(
            result,
            plan_ref="docs/plans/W0j-knee-ankle-arm.md",
            appendix_ref="docs/plans/W0j-knee-ankle-arm.md:455-535",
            subset_record_ref="configs/trudi/derived/stairs_knee_ankle_box_2026-09-15.json",
        )
        committed = (
            ROOT / "configs/campaigns/2026-09-15-kneeankle-250m.yaml"
        ).read_bytes()
        self.assertEqual(overlay.encode("utf-8"), committed)


HIPROLL = PRIMARY + ["left_hip_roll_joint", "right_hip_roll_joint"]
HIPROLL_TITLE = "Knees, ankles and hip-roll Base TruDi arm"
# As-run strings embedded in the generated artifacts; plan 06-code Batch E moved the
# files byte-identical and the regen arguments keep naming the original paths.
HIPROLL_RECORD_REF = (
    "configs/trudi/derived/stairs_knee_ankle_hip_roll_box_2026-09-15.json"
)
HIPROLL_RECORD = (
    "configs/campaigns/derived/stairs_knee_ankle_hip_roll_box_2026-09-15.json"
)
HIPROLL_OVERLAY = "configs/campaigns/2026-09-15-kneeankle-hiproll-250m.yaml"
HIPROLL_EXPECTED_BC = {
    "left_knee_joint": (1.338108718395233, 3.3062296271324154),
    "right_knee_joint": (1.2628812193870544, 3.136540162563324),
    "left_ankle_pitch_joint": (0.7266412377357483, 2.908151590824127),
    "right_ankle_pitch_joint": (0.8294677734375, 2.9796509742736816),
    "left_ankle_roll_joint": (0.008872020244598433, 1.0088720202445984),
    "right_ankle_roll_joint": (0.0, 1.0),
    "left_hip_roll_joint": (1.5601475834846497, 2.937323820590973),
    "right_hip_roll_joint": (-0.5800903737545012, 1.6071241080760954),
}


class HipRollRecordSubsetTests(unittest.TestCase):
    """Knees, ankles and hip rolls from the committed all-joint record (docs/plans/hiproll-box.md)."""

    def setUp(self) -> None:
        self.source_path = (
            ROOT / "configs/campaigns/derived/stairs_teacher_box_2026-09-14.json"
        )
        self.source = json.loads(self.source_path.read_text(encoding="utf-8"))
        self.digest = hashlib.sha256(self.source_path.read_bytes()).hexdigest()
        self.result = record_subset(
            self.source,
            HIPROLL,
            source_record="configs/trudi/derived/stairs_teacher_box_2026-09-14.json",
            source_record_sha256=self.digest,
        )

    def test_selection_vectors_log_det_and_entropy_are_exact(self) -> None:
        names = list(g1_joint_order())
        bounds = resolve_action_bounds(self.result["action_bounds"], 29)
        self.assertEqual(list(self.result["action_bounds"]["joints"]), names)
        self.assertEqual(self.result["selected_joints"], HIPROLL)
        changed = [
            name
            for name, offset, width in zip(names, bounds.b, bounds.c, strict=True)
            if offset != 0.0 or width != 1.0
        ]
        self.assertEqual(
            changed,
            [
                "left_hip_roll_joint",
                "left_knee_joint",
                "left_ankle_pitch_joint",
                "left_ankle_roll_joint",
                "right_hip_roll_joint",
                "right_knee_joint",
                "right_ankle_pitch_joint",
            ],
        )
        self.assertEqual(
            sum(
                offset == 0.0 and width == 1.0
                for offset, width in zip(bounds.b, bounds.c, strict=True)
            ),
            22,
        )
        for name, (offset, width) in HIPROLL_EXPECTED_BC.items():
            index = names.index(name)
            with self.subTest(joint=name):
                self.assertEqual(bounds.b[index], offset)
                self.assertEqual(bounds.c[index], width)
                self.assertLessEqual(bounds.lower[index], -1.0)
                self.assertGreaterEqual(bounds.upper[index], 1.0)
        self.assertEqual(bounds.log_det, 6.0590307564472035)
        self.assertEqual(self.result["log_det"], 6.0590307564472035)
        self.assertEqual(self.result["entropy_target"], 109.9409692435528)
        self.assertEqual(self.result["measurements"], self.source["measurements"])

    def test_committed_record_and_overlay_regenerate_byte_for_byte(self) -> None:
        self.assertEqual(
            (ROOT / HIPROLL_RECORD).read_text(encoding="utf-8"),
            json.dumps(self.result, indent=2) + "\n",
        )
        overlay = render_overlay(
            self.result,
            plan_ref="docs/plans/hiproll-box.md",
            appendix_ref="docs/plans/hiproll-box.md#1-the-box",
            subset_record_ref=HIPROLL_RECORD_REF,
            title=HIPROLL_TITLE,
        )
        self.assertEqual((ROOT / HIPROLL_OVERLAY).read_text(encoding="utf-8"), overlay)
        for fragment in (
            f"# {HIPROLL_TITLE}, generated from a committed record.",
            "hip joints included: left_hip_roll_joint, right_hip_roll_joint.",
            "selects the eight named leg joints and sets the other 21 coordinates",
            "# SELECTED JOINTS: " + ", ".join(HIPROLL),
            f"# DERIVED SUBSET RECORD: {HIPROLL_RECORD_REF}",
            f"sha256 {self.digest}",
            "# Pinned log-det: 6.0590307564472035",
            "# Pinned entropy target: 109.9409692435528",
        ):
            with self.subTest(fragment=fragment):
                self.assertIn(fragment, overlay)
        self.assertNotIn("no hip alternatives", overlay)
        self.assertNotIn("W-0j", overlay)

        from scaldp.config import load_config

        config = load_config(ROOT / HIPROLL_OVERLAY)
        self.assertEqual(config["task_id"], "Unitree-G1-Stairs")
        self.assertEqual(config["training"]["total_transitions"], 250000000)
        self.assertEqual(
            config["evaluation"]["conditions"], ["play_headline", "training_bridge"]
        )
        self.assertEqual(
            config["diffusion"]["action_bounds"], self.result["action_bounds"]
        )
        self.assertEqual(config["rewards"], {"action_rate_space": "tanh"})

    def test_other_selections_need_an_explicit_title(self) -> None:
        with self.assertRaises(ValueError):
            render_overlay(
                self.result,
                plan_ref="plan",
                appendix_ref="appendix",
                subset_record_ref="record",
            )

    def test_hip_roll_boxes_lie_inside_float64_hard_stops(self) -> None:
        # Hard MJCF range in raw action units, float64, from trudi/action_bounds.py:
        # (q_limit - q0) / action_scale. Margins pinned in docs/plans/hiproll-box.md.
        table = {name: (lower, upper) for name, lower, upper in g1_joint_table()}
        names = tuple(table)
        q0 = g1_default_joint_pos(names)
        scale = g1_action_scale(names)
        bounds = resolve_action_bounds(self.result["action_bounds"], 29)
        stops = {}
        for name in ("left_hip_roll_joint", "right_hip_roll_joint"):
            lower, upper = table[name]
            stops[name] = (
                (lower - q0[name]) / scale[name],
                (upper - q0[name]) / scale[name],
            )
            index = names.index(name)
            with self.subTest(joint=name):
                self.assertGreater(bounds.lower[index], stops[name][0])
                self.assertLess(bounds.upper[index], stops[name][1])
        left = names.index("left_hip_roll_joint")
        right = names.index("right_hip_roll_joint")
        self.assertEqual(
            round(bounds.lower[left] - stops["left_hip_roll_joint"][0], 3), 0.116
        )
        self.assertEqual(
            round(stops["right_hip_roll_joint"][1] - bounds.upper[right], 3), 0.466
        )


if __name__ == "__main__":
    unittest.main()
