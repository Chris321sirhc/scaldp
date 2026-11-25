"""privfb PF1: observation specs, seconds-to-steps compiler, window index math."""

from __future__ import annotations

import copy
import hashlib
import json
import unittest
from pathlib import Path

try:
    import torch

    _TORCH = True
except ImportError:  # plain host runs skip the tensor tests; no install needed
    torch = None
    _TORCH = False

try:
    from scaldp.config import load_config, validate_config

    _CONFIG_IMPORTS = True
except ImportError:  # the host may lack pyyaml; the golden-config class skips
    load_config = validate_config = None
    _CONFIG_IMPORTS = False
from scaldp.observations.inputs import (
    episode_start,
    select_inputs,
    window_gather_indices,
    window_indices,
)
from scaldp.observations.specs import (
    HistorySpec,
    ObservationSpec,
    StreamSpec,
    parse_observation_block,
    resolve_history,
)

ROOT = Path(__file__).resolve().parents[2]
KD = ROOT / "configs/trudi/candidate_a_go2_depth_stairs_kd001.yaml"
ZERO = ROOT / "configs/trudi/candidate_a_go2_depth_stairs_kd0.yaml"
# Golden hashes of the canonical resolved config, computed on the UNMODIFIED
# parser before the config.py hook existed (PF1 report, 2026-10-11). Canonical
# form: json.dumps(load_config(path), sort_keys=True, default=str) -- the same
# form trudi/telemetry.py uses for resolved_config_sha256.
KD001_RESOLVED_SHA = "228f3f4944bf84e5b4d10f41123a5b7c263636088d44c554e47588a2132e06d5"
KD0_RESOLVED_SHA = "862f038d3444c2402d474f752ed67945baade2e9ce5d0945ec34c63071f236a7"


def _resolved_sha(config: dict) -> str:
    return hashlib.sha256(
        json.dumps(config, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()


def _valid_block() -> dict:
    return {
        "observations": {
            "streams": {
                "proprio": {
                    "group": "actor",
                    "history": {"window_seconds": 2.0, "stride": 5, "enabled": True},
                },
                "depth": {
                    "group": "camera",
                    "history": {"window_seconds": 2.0, "stride": 5, "enabled": False},
                },
                "privileged": {"group": "critic"},
            },
            "history_semantics": {
                "order": "oldest_first",
                "reset": "repeat_first",
                "side": "trainer",
            },
            "inputs": {
                "actor": ["proprio", "depth"],
                "critic": ["privileged"],
                "teacher_actor": ["privileged"],
            },
            "student_encoder": {"temporal": "tconv"},
        },
        "teacher": {"input": "teacher_actor", "loader": "privileged_ppo"},
    }


class ResolveHistoryTests(unittest.TestCase):
    def test_two_seconds_at_50hz(self) -> None:
        self.assertEqual(
            resolve_history(HistorySpec(2.0, 1, True), 50), (100, 100, 100)
        )
        self.assertEqual(resolve_history(HistorySpec(2.0, 5, True), 50), (100, 20, 96))

    def test_non_integral_window_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            resolve_history(HistorySpec(0.03, 1, True), 50)

    def test_stride_must_divide_the_window(self) -> None:
        with self.assertRaises(ValueError):
            resolve_history(HistorySpec(2.0, 3, True), 50)

    def test_stride_zero_and_negative_are_rejected(self) -> None:
        for stride in (0, -1):
            with self.subTest(stride=stride):
                with self.assertRaises(ValueError):
                    resolve_history(HistorySpec(2.0, stride, True), 50)

    def test_bad_window_seconds_are_rejected(self) -> None:
        for seconds in (0.0, -2.0, "2.0", True):
            with self.subTest(seconds=seconds):
                with self.assertRaises(ValueError):
                    resolve_history(HistorySpec(seconds, 1, True), 50)  # type: ignore[arg-type]

    def test_bad_control_hz_is_rejected(self) -> None:
        for hz in (0, -50, True, 50.0):
            with self.subTest(hz=hz):
                with self.assertRaises(ValueError):
                    resolve_history(HistorySpec(2.0, 1, True), hz)  # type: ignore[arg-type]

    def test_disabled_compiles_to_one_frame(self) -> None:
        self.assertEqual(resolve_history(HistorySpec(2.0, 5, False), 50), (1, 1, 1))

    def test_substep_window_is_rejected_when_enabled(self) -> None:
        # 1e-11 s * 50 Hz = 5e-10 steps: inside the integrality tolerance, so it
        # would round to a zero-step window without the explicit >= 1 rule
        for seconds in (1e-11, 5e-12):
            with self.subTest(seconds=seconds):
                with self.assertRaises(ValueError):
                    resolve_history(HistorySpec(seconds, 1, True), 50)
        block = _valid_block()
        block["observations"]["streams"]["proprio"]["history"]["window_seconds"] = 1e-11
        with self.assertRaises(ValueError):
            parse_observation_block(block, control_hz=50)

    def test_single_step_window_boundary_is_accepted(self) -> None:
        # the smallest legal enabled window: 0.02 s at 50 Hz is exactly one step
        self.assertEqual(resolve_history(HistorySpec(0.02, 1, True), 50), (1, 1, 1))


class ParseObservationBlockTests(unittest.TestCase):
    def test_absent_blocks_parse_to_none(self) -> None:
        self.assertIsNone(parse_observation_block({}, control_hz=50))
        self.assertIsNone(parse_observation_block({"task_id": "x"}, control_hz=50))

    def test_scalar_teacher_is_the_legacy_selector(self) -> None:
        # campaign overlays carry e.g. `teacher: slopes`; without an observations
        # block that is the pre-privfb shape and must parse to None
        self.assertIsNone(parse_observation_block({"teacher": "slopes"}, control_hz=50))
        block = _valid_block()
        block["teacher"] = "teacher_actor"
        with self.assertRaises(ValueError):
            parse_observation_block(block, control_hz=50)

    def test_valid_block_parses(self) -> None:
        spec = parse_observation_block(_valid_block(), control_hz=50)
        assert spec is not None
        self.assertEqual(select_inputs(spec, "actor"), ("proprio", "depth"))
        self.assertEqual(select_inputs(spec, "critic"), ("privileged",))
        self.assertEqual(select_inputs(spec, "teacher_actor"), ("privileged",))
        self.assertEqual(
            spec.teacher, {"input": "teacher_actor", "loader": "privileged_ppo"}
        )
        self.assertEqual(
            spec.streams["proprio"], StreamSpec("actor", HistorySpec(2.0, 5, True))
        )
        self.assertIsNone(spec.streams["privileged"].history)
        self.assertEqual(
            spec.student_encoder, {"history_storage": "embeddings", "temporal": "tconv"}
        )
        self.assertEqual(
            spec.history_semantics,
            {"order": "oldest_first", "reset": "repeat_first", "side": "trainer"},
        )

    def test_canonical_reports_compiled_windows(self) -> None:
        spec = parse_observation_block(_valid_block(), control_hz=50)
        assert spec is not None
        canonical = spec.canonical()
        self.assertEqual(
            canonical["streams"]["proprio"]["history"],
            {
                "enabled": True,
                "n_frames": 20,
                "span_steps": 96,
                "stride": 5,
                "window_seconds": 2.0,
                "window_steps": 100,
            },
        )
        self.assertEqual(
            canonical["streams"]["depth"]["history"],
            {
                "enabled": False,
                "n_frames": 1,
                "span_steps": 1,
                "stride": 1,
                "window_seconds": None,
                "window_steps": 1,
            },
        )
        self.assertEqual(canonical["streams"]["privileged"]["history"]["n_frames"], 1)
        # plain sorted dicts: keys sorted at every level, list order preserved
        self.assertEqual(
            list(canonical),
            ["history_semantics", "inputs", "student_encoder", "streams", "teacher"],
        )
        self.assertEqual(list(canonical["streams"]), ["depth", "privileged", "proprio"])
        self.assertEqual(canonical["inputs"]["actor"], ["proprio", "depth"])

    def test_absent_history_and_absent_encoder_get_defaults(self) -> None:
        block = {
            "observations": {
                "streams": {"proprio": {"group": "actor"}},
                "history_semantics": {
                    "order": "oldest_first",
                    "reset": "repeat_first",
                    "side": "trainer",
                },
                "inputs": {"actor": ["proprio"]},
            },
        }
        spec = parse_observation_block(block, control_hz=50)
        assert spec is not None
        self.assertIsNone(spec.streams["proprio"].history)
        self.assertEqual(
            spec.student_encoder, {"history_storage": "embeddings", "temporal": "none"}
        )
        self.assertIsNone(spec.teacher)

    def test_history_storage_mode_parses_and_validates(self) -> None:
        # 'embeddings' is the default even without history; 'frames' is explicit
        block = _valid_block()
        block["observations"]["student_encoder"]["history_storage"] = "frames"
        spec = parse_observation_block(block, control_hz=50)
        assert spec is not None
        self.assertEqual(
            spec.student_encoder, {"history_storage": "frames", "temporal": "tconv"}
        )
        canonical = spec.canonical()
        self.assertEqual(canonical["student_encoder"]["history_storage"], "frames")
        for bad in ("ring", "EMBEDDINGS", 1, None):
            block = _valid_block()
            block["observations"]["student_encoder"]["history_storage"] = bad
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_observation_block(block, control_hz=50)

    def test_unknown_keys_are_rejected_at_every_level(self) -> None:
        cases = []
        block = _valid_block()
        block["observations"]["unknown"] = 1
        cases.append(("observations", block))
        block = _valid_block()
        block["observations"]["streams"]["proprio"]["unknown"] = 1
        cases.append(("stream", block))
        block = _valid_block()
        block["observations"]["streams"]["proprio"]["history"]["unknown"] = 1
        cases.append(("history", block))
        block = _valid_block()
        block["observations"]["history_semantics"]["unknown"] = 1
        cases.append(("semantics", block))
        block = _valid_block()
        block["observations"]["student_encoder"]["unknown"] = 1
        cases.append(("encoder", block))
        block = _valid_block()
        block["teacher"]["unknown"] = 1
        cases.append(("teacher", block))
        for where, case in cases:
            with self.subTest(where=where):
                with self.assertRaises(ValueError):
                    parse_observation_block(case, control_hz=50)

    def test_semantics_are_fixed(self) -> None:
        for key, bad in (("order", "newest_first"), ("reset", "zero"), ("side", "env")):
            block = _valid_block()
            block["observations"]["history_semantics"][key] = bad
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    parse_observation_block(block, control_hz=50)
        for key in ("order", "reset", "side"):
            block = _valid_block()
            del block["observations"]["history_semantics"][key]
            with self.subTest(missing=key):
                with self.assertRaises(ValueError):
                    parse_observation_block(block, control_hz=50)

    def test_temporal_head_is_validated(self) -> None:
        block = _valid_block()
        block["observations"]["student_encoder"]["temporal"] = "lstm"
        with self.assertRaises(ValueError):
            parse_observation_block(block, control_hz=50)
        block = _valid_block()
        del block["observations"]["student_encoder"]["temporal"]
        with self.assertRaises(ValueError):
            parse_observation_block(block, control_hz=50)

    def test_input_references_and_consumers_are_validated(self) -> None:
        block = _valid_block()
        block["observations"]["inputs"]["actor"] = ["missing"]
        with self.assertRaises(ValueError):
            parse_observation_block(block, control_hz=50)
        block = _valid_block()
        block["observations"]["inputs"]["legs"] = ["proprio"]
        with self.assertRaises(ValueError):
            parse_observation_block(block, control_hz=50)

    def test_groups_are_validated(self) -> None:
        block = _valid_block()
        block["observations"]["streams"]["proprio"]["group"] = "scan"
        with self.assertRaises(ValueError):
            parse_observation_block(block, control_hz=50)

    def test_teacher_block_is_validated(self) -> None:
        block = _valid_block()
        del block["observations"]
        with self.assertRaises(ValueError):
            parse_observation_block(block, control_hz=50)
        block = _valid_block()
        block["teacher"]["input"] = "missing_consumer"
        with self.assertRaises(ValueError):
            parse_observation_block(block, control_hz=50)
        block = _valid_block()
        del block["teacher"]["loader"]
        with self.assertRaises(ValueError):
            parse_observation_block(block, control_hz=50)

    def test_bad_history_values_die_at_parse(self) -> None:
        for field, value in (("window_seconds", 0.03), ("stride", 3), ("stride", 0)):
            block = _valid_block()
            block["observations"]["streams"]["proprio"]["history"][field] = value
            with self.subTest(field=field, value=value):
                with self.assertRaises(ValueError):
                    parse_observation_block(block, control_hz=50)


class SelectInputsTests(unittest.TestCase):
    def test_dangling_stream_reference_raises(self) -> None:
        spec = ObservationSpec(
            streams={"proprio": StreamSpec("actor", None)},
            inputs={"actor": ("proprio", "ghost")},
            history_semantics={
                "order": "oldest_first",
                "reset": "repeat_first",
                "side": "trainer",
            },
            student_encoder={"temporal": "none"},
            teacher=None,
        )
        with self.assertRaises(ValueError):
            select_inputs(spec, "actor")
        with self.assertRaises(ValueError):
            select_inputs(spec, "teacher_actor")


def _brute_force_episode_start(
    dones: list[list[bool]], carry: list[int]
) -> list[list[int]]:
    """Python reference: a done at t means step t+1 starts a new episode."""
    out = []
    start = list(carry)
    for t in range(len(dones)):
        row = []
        for env in range(len(dones[0])):
            if t > 0 and dones[t - 1][env]:
                start[env] = t
            row.append(start[env])
        out.append(row)
    return out


def _brute_force_windows(
    dones: list[list[bool]], stride: int, n_frames: int, carry: list[int]
) -> list[list[list[int]]]:
    """Independent reference windows over index space (no window_indices call)."""
    ep = _brute_force_episode_start(dones, carry)
    out = []
    for t in range(len(dones)):
        row = []
        for env in range(len(dones[0])):
            window = []
            for j in range(n_frames):
                offset = (n_frames - 1 - j) * stride
                window.append(max(t - offset, ep[t][env]))
            row.append(window)
        out.append(row)
    return out


class WindowIndexTests(unittest.TestCase):
    def test_window_indices_layout_and_repeat_first(self) -> None:
        # stride 5, 4 frames: offsets 15, 10, 5, 0, oldest first
        self.assertEqual(window_indices(100, 0, 5, 4), (85, 90, 95, 100))
        # at the episode start every row repeats the first frame
        self.assertEqual(window_indices(3, 3, 1, 4), (3, 3, 3, 3))
        # stride 1, 2 frames: previous step then current step
        self.assertEqual(window_indices(7, 0, 1, 2), (6, 7))

    @unittest.skipUnless(_TORCH, "torch is not importable on this host")
    def test_toy_stream_matches_brute_force_with_resets_and_carry(self) -> None:
        carry_dones = [
            [False, False, True],
            [False, False, False],
            [True, False, False],
            [False, False, False],
        ]
        rollout_dones = [
            [False, True, False],
            [False, False, False],
            [True, False, False],
            [False, False, True],
            [False, False, False],
            [False, False, False],
            [False, True, False],
            [False, False, False],
        ]
        extended_dones = carry_dones + rollout_dones
        carry_len = len(carry_dones)
        dones = torch.tensor(extended_dones)
        steps, envs = dones.shape
        stride, n_frames = 2, 3

        # episode starts over the extended [carry, rollout] axis
        extended = episode_start(dones)
        reference = _brute_force_episode_start(extended_dones, [0, 0, 0])
        self.assertEqual(extended.tolist(), reference)

        # carry across the rollout boundary: the rollout alone, in its LOCAL
        # index space (rollout step i is extended step i + carry_len), seeded
        # with the last carry row's episode start, must reproduce the
        # extended-axis slice after shifting back
        rolled = episode_start(
            torch.tensor(rollout_dones), carry=extended[carry_len - 1] - carry_len
        )
        self.assertEqual((rolled + carry_len).tolist(), reference[carry_len:])

        # windows over the extended axis; known-value stream (value 1000 + step)
        time_idx = (
            torch.arange(steps, dtype=torch.long).unsqueeze(1).expand(steps, envs)
        )
        gathered = window_gather_indices(time_idx, extended, stride, n_frames)
        self.assertEqual(gathered.shape, (steps, envs, n_frames))
        want = _brute_force_windows(extended_dones, stride, n_frames, [0, 0, 0])
        self.assertEqual(gathered.tolist(), want)
        values = (
            (1000 + torch.arange(steps, dtype=torch.long))
            .unsqueeze(1)
            .expand(steps, envs)
        )
        window_values = torch.take_along_dim(
            values.unsqueeze(-1).expand(steps, envs, n_frames), gathered, dim=0
        )
        want_values = [
            [[1000 + idx for idx in window] for window in row] for row in want
        ]
        self.assertEqual(window_values.tolist(), want_values)
        # an explicit mid-episode window, oldest first: extended t=5, env 2
        # (episode started at t=1), stride 2, n=3
        self.assertEqual(gathered[5, 2].tolist(), [1, 3, 5])

        # the pure python path agrees with the tensor path row by row
        for t in range(steps):
            for env in range(envs):
                self.assertEqual(
                    window_indices(t, int(extended[t, env]), stride, n_frames),
                    tuple(int(v) for v in gathered[t, env]),
                )


@unittest.skipUnless(
    _CONFIG_IMPORTS, "trudi.config (pyyaml) is not importable on this host"
)
class ConfigIdentityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kd = load_config(KD)
        cls.zero = load_config(ZERO)

    def test_golden_resolved_hashes_unchanged(self) -> None:
        self.assertEqual(_resolved_sha(self.kd), KD001_RESOLVED_SHA)
        self.assertEqual(_resolved_sha(self.zero), KD0_RESOLVED_SHA)

    def test_absent_blocks_gain_no_keys(self) -> None:
        for name, config in (("kd001", self.kd), ("kd0", self.zero)):
            with self.subTest(config=name):
                self.assertNotIn("observations", config)
                self.assertNotIn("teacher", config)
                self.assertIsNone(parse_observation_block(config, control_hz=50))

    def test_present_block_changes_resolved_dict_and_validates(self) -> None:
        block = _valid_block()
        config = copy.deepcopy(self.kd)
        config.update(block)
        validate_config(config)
        self.assertEqual(config["observations"], block["observations"])
        self.assertEqual(config["teacher"], block["teacher"])
        self.assertNotEqual(_resolved_sha(config), KD001_RESOLVED_SHA)
        spec = parse_observation_block(config, control_hz=50)
        assert spec is not None
        canonical = spec.canonical()
        self.assertEqual(canonical["inputs"]["teacher_actor"], ["privileged"])
        self.assertEqual(canonical["streams"]["proprio"]["history"]["n_frames"], 20)
        self.assertEqual(canonical["streams"]["depth"]["history"]["n_frames"], 1)

    def test_malformed_blocks_die_at_config_time(self) -> None:
        config = copy.deepcopy(self.kd)
        block = _valid_block()
        block["observations"]["streams"]["proprio"]["typo"] = True
        config.update(block)
        with self.assertRaises(ValueError):
            validate_config(config)
        config = copy.deepcopy(self.kd)
        config["teacher"] = {"input": "teacher_actor", "loader": "privileged_ppo"}
        with self.assertRaises(ValueError):
            validate_config(config)
        config = copy.deepcopy(self.kd)
        config["observations"] = {
            "streams": {
                "proprio": {
                    "group": "actor",
                    "history": {"window_seconds": 0.03, "stride": 1, "enabled": True},
                }
            },
            "history_semantics": {
                "order": "oldest_first",
                "reset": "repeat_first",
                "side": "trainer",
            },
            "inputs": {"actor": ["proprio"]},
        }
        with self.assertRaises(ValueError):
            validate_config(config)


if __name__ == "__main__":
    unittest.main()
