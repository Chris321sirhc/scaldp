"""R9 owner moves retire exact allowances without admitting reverse edges."""

import copy
import json
from pathlib import Path
import tempfile
import unittest

from tests.architecture.test_concern_boundaries import guard

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = json.loads((ROOT / "configs/architecture/concerns.json").read_text())
FIXTURES = Path(__file__).parent / "fixtures/r9/contracts"


class MovesIntegrationTests(unittest.TestCase):
    def scan(self, module, source, *, manifest=None):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "src" / Path(*module.split(".")).with_suffix(".py")
            path.parent.mkdir(parents=True)
            path.write_text(source)
            cfg = copy.deepcopy(manifest or MANIFEST)
            cfg.update(
                scan=["src/**/*.py"],
                exceptions=[],
                reference_exception_keys=[],
                alias_scan=[],
                nested_source=None,
                documented=[],
            )
            return guard.check(root, cfg)

    def test_each_retired_allowance_has_an_admitted_owner_edge(self):
        cases = json.loads((FIXTURES / "retired-moves.json").read_text())
        self.assertEqual(len(cases), 28)
        self.assertEqual(len({case["id"] for case in cases}), 28)
        active = {row["id"] for row in MANIFEST["target_contract"]["carve_outs"]}
        for case in cases:
            self.assertNotIn(case["id"], active)
            # Scope remains part of each old obligation even though new owner edges
            # require no carve-out. Import statements exercise the real deny rules.
            for target in case["targets"]:
                for scope in case["scopes"]:
                    parts = [] if scope == "<module>" else scope.split(".")
                    source = "".join(
                        "    " * i + f"def {name}():\n" for i, name in enumerate(parts)
                    )
                    source += "    " * len(parts) + f"import {target}\n"
                    with self.subTest(site=case["id"], target=target, scope=scope):
                        self.assertEqual(self.scan(case["source"], source), [])

    def test_every_alias_and_direct_owner_reject_reverse_imports(self):
        # A low-level action module may consume none of these config/command/run/
        # environment implementations, either directly or behind the old spelling.
        for alias, cfg in MANIFEST["module_object_aliases"].items():
            for target in (alias, cfg["owner"]):
                for source in (
                    f"import {target}\n",
                    f'import importlib\nimportlib.import_module("{target}")\n',
                    f"from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import {target}\n",
                ):
                    with self.subTest(alias=alias, target=target, source=source):
                        errors = self.scan("scaldp.actions.fixture", source)
                        if alias == "scaldp.config_logging.resources":
                            self.assertEqual(errors, [])
                            # R10 admits the leaf from actions, not from playback.
                            self.assertIn(
                                "dependency",
                                {
                                    e["rule"]
                                    for e in self.scan(
                                        "scaldp.playback.fixture", source
                                    )
                                },
                            )
                        else:
                            self.assertIn("dependency", {e["rule"] for e in errors})

    def test_every_alias_body_is_exact_and_owners_remain_checked(self):
        for alias, cfg in MANIFEST["module_object_aliases"].items():
            path = ROOT / "src" / Path(*alias.split(".")).with_suffix(".py")
            source = path.read_text()
            with self.subTest(alias=alias):
                self.assertEqual(self.scan(alias, source), [])
                self.assertIn(
                    "alias-implementation",
                    {
                        e["rule"]
                        for e in self.scan(
                            alias, source + "\nimport scaldp.reporting\n"
                        )
                    },
                )
                self.assertIn(
                    "dependency",
                    {
                        e["rule"]
                        for e in self.scan(cfg["owner"], "import scaldp.reporting\n")
                    },
                )

    def test_config_contracts_refuse_lifecycle_and_unreviewed_consumers(self):
        for owner in ("config_guided", "config_action_matching", "config_logging"):
            for target in (
                "runs",
                "trainers",
                "supervision",
                "envs.builders",
                "policies",
                "torch",
            ):
                target = target if target == "torch" else "scaldp." + target
                with self.subTest(owner=owner, target=target):
                    self.assertIn(
                        "dependency",
                        {
                            e["rule"]
                            for e in self.scan("scaldp." + owner, f"import {target}\n")
                        },
                    )
            self.assertIn(
                "dependency",
                {
                    e["rule"]
                    for e in self.scan(
                        "scaldp.envs.unreviewed", f"import scaldp.{owner}\n"
                    )
                },
            )

    def test_checkpoint_task_access_is_only_family_vocabulary(self):
        for symbol in (
            "CANONICAL_FAMILIES",
            "FAMILY_ALIASES",
            "canonical_family",
            "ordered_families",
        ):
            with self.subTest(symbol=symbol):
                self.assertEqual(
                    self.scan(
                        "scaldp.checkpoints.depth",
                        f"from scaldp.tasks import {symbol}\n",
                    ),
                    [],
                )
        for symbol in ("TASK_SPECS", "TaskSpec", "get_task_spec"):
            with self.subTest(symbol=symbol):
                self.assertIn(
                    "dependency",
                    {
                        e["rule"]
                        for e in self.scan(
                            "scaldp.checkpoints.depth",
                            f"from scaldp.tasks import {symbol}\n",
                        )
                    },
                )

    def test_cli_live_import_is_record_only_and_external_imports_are_inert(self):
        target = "scaldp.eval.diagnostics.gait"
        self.assertEqual(
            self.scan("scaldp.cli.gait_probe", f"def record():\n    import {target}\n"),
            [],
        )
        for source in (
            f"import {target}\n",
            f"def summarize():\n    import {target}\n",
            "import torch\n",
            "import requests\n",
            "import scaldp.runs\n",
        ):
            with self.subTest(source=source):
                self.assertIn(
                    "dependency",
                    {e["rule"] for e in self.scan("scaldp.cli.gait_probe", source)},
                )

    def test_exact_retained_keys_and_new_contract_metadata(self):
        # The retained roster is independently pinned; moves cannot add exceptions.
        import hashlib

        keys = sorted(row["key"] for row in MANIFEST["exceptions"])
        self.assertEqual(len(keys), 36)
        self.assertEqual(
            hashlib.sha256(
                json.dumps(keys, separators=(",", ":")).encode()
            ).hexdigest(),
            "3759a6aafc2f9300e9f0f4a384933a62c84028c736061f7e057166db136c3945",
        )
        reviewed = json.loads((FIXTURES / "reviewed-contract.json").read_text())
        for field in ("contract_consumers", "scoped_imports", "external_imports"):
            self.assertEqual(MANIFEST["target_contract"][field], reviewed[field])

    def test_registry_historical_dagger_row_targets_real_owner(self):
        source = (ROOT / "src/scaldp/runs/family_registry.py").read_text()
        row = "scaldp.trainers.depth_dagger.DepthDaggerRunner"
        self.assertIn(row, source)
        self.assertIn(row, MANIFEST["target_contract"]["registry_rows"])
        self.assertEqual(
            MANIFEST["module_object_aliases"]["scaldp.trainers.depth_dagger"]["owner"],
            "scaldp.runs.depth_dagger",
        )
        # Metadata stamps do not grant permission to use the old name as a row.
        changed = source + '\nUNREVIEWED = "scaldp.registry"\n'
        errors = self.scan("scaldp.runs.family_registry", changed)
        self.assertTrue(
            any(
                e["rule"] == "dependency" and e["detail"] == "scaldp.registry"
                for e in errors
            ),
            errors,
        )
