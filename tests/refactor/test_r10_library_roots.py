"""Typed library roots, lazy compatibility names and external wheel mounts."""

from __future__ import annotations

import ast
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from scaldp import resources

ROOT = Path(__file__).resolve().parents[2]
ENVIRONMENTS = {
    "config": "SCALDP_CONFIG_ROOT",
    "eval": "SCALDP_EVAL_ROOT",
    "native": "SCALDP_NATIVE_ROOT",
    "source": "SCALDP_SOURCE_ROOT",
}
MARKERS = {"config": "", "eval": "", "native": "src/assets", "source": "src/scaldp"}

# Exercise each migrated anchor, including files used by provenance hashing.
PARITY_SCRIPT = r"""
import hashlib, json
from pathlib import Path
from scaldp import resources
from scaldp.actions import bounds
from scaldp.checkpoints import depth
from scaldp.eval import resolve
from scaldp.training_eval import depth_adapters
from scaldp.reporting import run_report
from scaldp.analysis import provenance, runner
root = Path(depth.__file__).resolve().parents[3]
pairs = {
    "checkpoint ROOT": (root, depth.ROOT),
    "training evaluator ROOT": (root, depth_adapters.ROOT),
    "report ROOT": (root, run_report._REPO_ROOT),
    "provenance source": (root, provenance.source_root()),
    "runner source": (root, resources.source_root()),
    "g1 XML": (root / "unitree_rl_mjlab/src/assets/robots/unitree_g1/xmls/g1.xml", bounds._G1_XML),
    "go2 XML": (root / "unitree_rl_mjlab/src/assets/robots/unitree_go2/xmls/go2.xml", bounds._GO2_XML),
    "eval data": (root / "eval", resolve.EVAL_DATA_ROOT),
    "depth config": (root / "configs/trudi/candidate_a_go2_depth_smoke_schema2.yaml", resources.config_root() / "trudi/candidate_a_go2_depth_smoke_schema2.yaml"),
}
records = {}
for name, (old, new) in pairs.items():
    assert old == new, (name, old, new)
    records[name] = {"old": str(old), "new": str(new)}
files = [
    (root / "configs/trudi/shared.yaml", resources.config_root() / "trudi/shared.yaml"),
    (root / "configs/trudi/candidate_a_go2_depth_smoke_schema2.yaml", resources.config_root() / "trudi/candidate_a_go2_depth_smoke_schema2.yaml"),
    (root / "unitree_rl_mjlab/src/assets/robots/unitree_g1/xmls/g1.xml", bounds._G1_XML),
    (root / "unitree_rl_mjlab/src/assets/robots/unitree_go2/xmls/go2.xml", bounds._GO2_XML),
]
for rel in ("configs/native-facts-v1.json", "configs/suites/mixed-factory-facts-v1.json"):
    files.append((root / "eval" / rel, resolve.EVAL_DATA_ROOT / rel))
for path in sorted((root / "src/scaldp/analysis").glob("*.py")) + sorted((root / "src/scaldp/analysis/adapters").glob("*.py")) + [root / "src/scaldp/reporting/run_report.py"]:
    files.append((path, resources.source_root() / path.relative_to(root)))
records["files"] = []
for old, new in files:
    old_hash = hashlib.sha256(old.read_bytes()).hexdigest()
    new_hash = hashlib.sha256(new.read_bytes()).hexdigest()
    assert old == new and old_hash == new_hash
    records["files"].append({"old": str(old), "new": str(new), "old_sha256": old_hash, "new_sha256": new_hash})
generator, helpers = runner._generator_identity()
assert generator["entry_sha256"] == hashlib.sha256((root / "src/scaldp/reporting/run_report.py").read_bytes()).hexdigest()
assert helpers and provenance.code_state()["git_presence"]
assert depth.depth_policy_schema() == depth.depth_policy_schema(config_root=root)
print(json.dumps(records, sort_keys=True))
"""


class LibraryRootsTests(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(os.environ)
        self.environment.start()
        self.addCleanup(self.environment.stop)
        for name in ENVIRONMENTS.values():
            os.environ.pop(name, None)

    def test_precedence_and_refusal_for_each_root(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            for kind, environment in ENVIRONMENTS.items():
                with self.subTest(kind=kind):
                    resolver = getattr(resources, kind + "_root")
                    selected = base / kind
                    (selected / MARKERS[kind]).mkdir(parents=True)
                    os.environ[environment] = "/missing/environment"
                    self.assertEqual(resolver(selected), selected)
                    os.environ[environment] = str(selected)
                    self.assertEqual(resolver(), selected)
                    with self.assertRaisesRegex(FileNotFoundError, "do not fall back"):
                        resolver(base / "missing")
                    os.environ[environment] = ""
                    with self.assertRaises(FileNotFoundError):
                        resolver()
                    os.environ[environment] = "/missing/environment"
                    with self.assertRaisesRegex(FileNotFoundError, environment):
                        resolver()
                    del os.environ[environment]
                    fake = base / "installed/site/scaldp/resources.py"
                    with patch.object(resources, "__file__", str(fake)):
                        with self.assertRaisesRegex(FileNotFoundError, "checkout"):
                            resolver()

    def test_exact_alias_and_stdlib_leaf(self):
        self.assertIs(
            importlib.import_module("scaldp.config_logging.resources"), resources
        )
        tree = ast.parse(Path(resources.__file__).read_text())
        imports = [
            n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))
        ]
        for node in imports:
            names = (
                [node.module]
                if isinstance(node, ast.ImportFrom)
                else [a.name for a in node.names]
            )
            self.assertTrue(
                all(name.split(".")[0] in sys.stdlib_module_names for name in names)
            )

    def test_checkout_and_other_cwd_path_and_byte_parity(self):
        env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
        with tempfile.TemporaryDirectory() as directory:
            outputs = [
                subprocess.check_output(
                    [sys.executable, "-c", PARITY_SCRIPT],
                    cwd=cwd,
                    env=env,
                    stdin=subprocess.DEVNULL,
                )
                for cwd in (ROOT, directory)
            ]
        self.assertEqual(*outputs)
        self.assertGreater(len(json.loads(outputs[0])["files"]), 10)

    def test_offline_wheel_each_library_module(self):
        with tempfile.TemporaryDirectory() as directory:
            scratch = Path(directory)
            subprocess.run(
                [
                    "uv",
                    "build",
                    "--offline",
                    "--wheel",
                    "--cache-dir",
                    str(scratch / "cache"),
                    "--out-dir",
                    str(scratch / "build"),
                ],
                cwd=ROOT,
                check=True,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
            )
            wheel = next((scratch / "build").glob("*.whl"))
            with zipfile.ZipFile(wheel) as archive:
                self.assertFalse(
                    any(
                        n.endswith((".yaml", ".yml", ".xml")) or "/configs/" in n
                        for n in archive.namelist()
                    )
                )
                # Extracting models an installed layout without installing anything.
                archive.extractall(scratch / "site")
            env = dict(os.environ, PYTHONPATH=str(scratch / "site"))
            env.update(
                SCALDP_CONFIG_ROOT=str(ROOT / "configs"),
                SCALDP_EVAL_ROOT=str(ROOT / "eval"),
                SCALDP_NATIVE_ROOT=str(ROOT / "unitree_rl_mjlab"),
                SCALDP_SOURCE_ROOT=str(ROOT),
            )
            result = subprocess.run(
                [sys.executable, "-c", WHEEL_SCRIPT],
                cwd=scratch,
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("all library roots", result.stdout)


WHEEL_SCRIPT = r"""
import importlib, os
from pathlib import Path
names = ["scaldp.checkpoints.depth", "scaldp.actions.bounds", "scaldp.eval.resolve", "scaldp.analysis.provenance", "scaldp.analysis.runner", "scaldp.training_eval.depth_adapters", "scaldp.reporting.run_report"]
roots = {name: os.environ.pop(name) for name in ("SCALDP_CONFIG_ROOT", "SCALDP_EVAL_ROOT", "SCALDP_NATIVE_ROOT", "SCALDP_SOURCE_ROOT")}
modules = [importlib.import_module(name) for name in names]
assert all("/site/" in m.__file__ for m in modules)
from scaldp import resources
from scaldp.config_logging import resources as legacy
assert resources is legacy
for module, attribute in ((modules[0], "ROOT"), (modules[1], "_G1_XML"), (modules[2], "EVAL_DATA_ROOT"), (modules[5], "ROOT"), (modules[6], "_REPO_ROOT")):
    try:
        getattr(module, attribute)
    except FileNotFoundError:
        pass
    else:
        raise AssertionError((module, attribute, "found an unmounted root"))
os.environ.update(roots)
depth, bounds, resolve, provenance, runner, adapters, report = modules
assert depth.depth_policy_schema()["observation"]["camera"] == [1, 58, 87]
assert len(bounds.g1_joint_table()) == 29
assert len(bounds.go2_joint_table()) == 12
assert (resolve.EVAL_DATA_ROOT / "configs/native-facts-v1.json").is_file()
# v2-srcroot (Chris, 2026-10-16): code identity refuses a source root that is not
# the running package; the checkout is not the extracted wheel's code.
for identity in (provenance.code_state, runner._generator_identity):
    try:
        identity()
    except resources.SourceRootMismatchError:
        pass
    else:
        raise AssertionError((identity, "recorded a tree other than the running code"))
assert adapters.ROOT == report._REPO_ROOT == Path(roots["SCALDP_SOURCE_ROOT"])
from scaldp.config_logging import resolve_logging
assert resolve_logging({})["axis"] == "transitions"
print("all library roots: installed outside checkout")
"""
