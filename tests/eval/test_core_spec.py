"""Pure declarations and preview: synthetic empty checkpoints, never deserialized."""

import copy
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import yaml
from scaldp.eval.spec import DeclarationError, load_spec, load_suite, expand_cells

ROOT = Path(__file__).resolve().parents[2]


def suite_data():
    return yaml.safe_load(
        (ROOT / "eval/configs/suites/go2-native-stairs-v1.yaml").read_text()
    )


def pair_data():
    d = yaml.safe_load(
        (ROOT / "eval/configs/comparisons/native-pair-illustrative.yaml").read_text()
    )
    d["suite"] = {"path": "suite.yaml", "sha256": "0" * 64}
    for profile, p in d["policies"].items():
        p["checkpoint"] = {"path": profile + ".empty", "sha256": "1" * 64}
        p["provenance"]["training_seed"] = 0
        p["provenance"]["transitions"] = 100
        p["provenance"]["source"] = {
            "path": "evidence.json",
            "sha256": hashlib.sha256(b"{}").hexdigest(),
        }
    return d


def write_pair(root, suite=None, pair=None):
    root = Path(root)
    (root / "suite.yaml").write_text(yaml.safe_dump(suite or suite_data()))
    (root / "evidence.json").write_text("{}")
    for profile in ("scan", "depth"):
        (root / (profile + ".empty")).write_bytes(b"")
    pair = copy.deepcopy(pair or pair_data())
    pair["suite"]["sha256"] = hashlib.sha256(
        (root / "suite.yaml").read_bytes()
    ).hexdigest()
    (root / "pair.yaml").write_text(yaml.safe_dump(pair))
    return root / "pair.yaml"


class CoreSpecTests(unittest.TestCase):
    def test_preview_eight_cells_1600_episodes_stable_ids_relative_pins(self):
        with tempfile.TemporaryDirectory() as td:
            path = write_pair(td)
            spec = load_spec(path)
            suite = load_suite(spec.suite.path)
            cells = expand_cells(spec, suite)
            self.assertEqual((len(cells), sum(c.episodes for c in cells)), (8, 1600))
            self.assertEqual(
                cells, expand_cells(load_spec(path), load_suite(spec.suite.path))
            )
            self.assertEqual(cells[0].policy.checkpoint.path.parent, Path(td))
            # Deliberate wrong payload digest still previews: hash validation is EF2.
            self.assertEqual(cells[0].policy.checkpoint.sha256, "1" * 64)

    def test_preview_imports_no_runtime_stack(self):
        with tempfile.TemporaryDirectory() as td:
            path = write_pair(td)
            code = 'import sys; from scaldp.eval.spec import load_spec,load_suite,expand_cells; s=load_spec(sys.argv[1]); assert len(expand_cells(s,load_suite(s.suite.path)))==8; assert not any(k.split(".")[0] in {"torch","mjlab","wandb","trudi","src"} for k in sys.modules)'
            subprocess.run(
                [sys.executable, "-c", code, str(path)], cwd=ROOT, check=True
            )

    def test_bad_suite_declarations(self):
        cases = [
            lambda d: d.update(schema="eval-suite/v2"),
            lambda d: d.update(extra=1),
            lambda d: d.update(id="Bad ID"),
            lambda d: d["conditions"]["stairs"].update(batch_envs=True),
            lambda d: d["conditions"]["stairs"].update(episodes_per_row=0),
            lambda d: d["conditions"]["stairs"].update(rows=[0, 0]),
            lambda d: d["conditions"]["stairs"].update(rows=[10]),
            lambda d: d["conditions"]["stairs"].update(row_weights=[float("nan")] * 4),
            lambda d: d["conditions"]["stairs"].update(row_weights=[-1, 1, 1, 0]),
            lambda d: d["conditions"]["stairs"].update(factory_profile="import.module"),
            lambda d: d["conditions"]["stairs"].update(protocol="mixed"),
            lambda d: d["conditions"]["stairs"].update(metrics=["made_up"]),
            lambda d: d["conditions"]["stairs"].update(scoring_reward="kd"),
            lambda d: d["conditions"]["stairs"].update(sensor_seed=1),
            lambda d: d["conditions"]["stairs"]["observation_profiles"]["scan"].update(
                mode="clean"
            ),
            lambda d: d["conditions"]["stairs"]["observation_profiles"]["depth"].update(
                schema=True
            ),
            lambda d: d["comparison_rules"]["scan_depth_native_v1"].update(
                allowed_differences=["reward"]
            ),
        ]
        with tempfile.TemporaryDirectory() as td:
            for change in cases:
                with self.subTest(change=change):
                    data = suite_data()
                    change(data)
                    path = Path(td) / "s.yaml"
                    path.write_text(yaml.safe_dump(data))
                    with self.assertRaises((DeclarationError, TypeError)):
                        load_suite(path)

    def test_bad_pinned_specs(self):
        cases = [
            lambda d: d.update(extra=1),
            lambda d: d.update(schema="eval-spec/v2"),
            lambda d: d["cells"].append(copy.deepcopy(d["cells"][0])),
            lambda d: d["policies"]["depth"].update(loader="unimplemented"),
            lambda d: d["policies"]["depth"]["checkpoint"].update(path="missing"),
            lambda d: d["policies"]["depth"]["checkpoint"].update(sha256="<pin>"),
            lambda d: d["policies"]["depth"]["provenance"].update(transitions=None),
            lambda d: d["policies"]["depth"]["provenance"]["source"].update(
                sha256="2" * 64
            ),
            lambda d: d["runtime"].update(env_commit="short"),
            lambda d: d["publication"].update(mode="wandb"),
            lambda d: d["cells"][0].update(conditions=["missing"]),
        ]
        with tempfile.TemporaryDirectory() as td:
            for change in cases:
                data = pair_data()
                change(data)
                with self.subTest(change=change):
                    path = write_pair(td, pair=data)
                    with self.assertRaises(DeclarationError):
                        load_spec(path)

    def test_duplicate_yaml_keys_and_unsafe_tag(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "s.yaml"
            for text in ("id: a\nid: b", "!!python/object:os.system {}"):
                path.write_text(text)
                with self.assertRaises(DeclarationError):
                    load_suite(path)

    def test_suite_hash_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            path = write_pair(td)
            (Path(td) / "suite.yaml").write_text("modified")
            with self.assertRaises(DeclarationError):
                load_spec(path)

    def test_gridless_rows_refused_and_plain_accepted(self):
        d = yaml.safe_load((ROOT / "eval/configs/suites/ant-flat-v1.yaml").read_text())
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "s.yaml"
            path.write_text(yaml.safe_dump(d))
            self.assertEqual(load_suite(path).conditions["flat"].rows, ())
            d["conditions"]["flat"].update(
                protocol="native_stratified_v2", rows=[0], episodes_per_row=1
            )
            path.write_text(yaml.safe_dump(d))
            with self.assertRaises(DeclarationError):
                load_suite(path)

    def test_illustrative_comparison_refuses_execution(self):
        with self.assertRaises(DeclarationError):
            load_spec(ROOT / "eval/configs/comparisons/native-pair-illustrative.yaml")

    def test_one_policy_multiple_conditions_keeps_source_identity(self):
        d = suite_data()
        d["conditions"]["stairs_again"] = copy.deepcopy(d["conditions"]["stairs"])
        pair = pair_data()
        pair["cells"] = [
            {"policies": ["depth"], "conditions": ["stairs", "stairs_again"]}
        ]
        pair["comparisons"] = []
        with tempfile.TemporaryDirectory() as td:
            spec = load_spec(write_pair(td, d, pair))
            cells = expand_cells(spec, load_suite(spec.suite.path))
            self.assertEqual(len(cells), 8)
            self.assertTrue(all(c.policy is spec.policies["depth"] for c in cells))
            self.assertEqual(
                {c.policy.provenance["training_task_id"] for c in cells},
                {"Unitree-Go2-Stairs-G1Cmd-Depth"},
            )

    def test_grid_profile_plain_protocol_is_refused(self):
        data = suite_data()
        c = data["conditions"]["stairs"]
        c.update(protocol="plain_episode_v1", episodes=200)
        c.pop("rows")
        c.pop("episodes_per_row")
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "suite.yaml"
            path.write_text(yaml.safe_dump(data))
            with self.assertRaisesRegex(DeclarationError, "gridless profile"):
                load_suite(path)
