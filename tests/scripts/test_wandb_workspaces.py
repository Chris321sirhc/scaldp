from __future__ import annotations

import contextlib
import copy
import io
import os
from pathlib import Path
import sys
import subprocess
import tempfile
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "containers/wandb-workspaces/src"))

from wandb_workspace_client import client  # noqa: E402
from wandb_workspace_client.cli import auth_source, main  # noqa: E402


LAYOUT_PATH = ROOT / "containers/wandb-workspaces/layouts/base-trudi.json"


class FakeMetric:
    def __init__(self, name: str):
        self.name = name

    def isin(self, values: list[str]):
        return {"metric": self.name, "operator": "in", "values": list(values)}


class FakeObject:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class FakeWorkspace(FakeObject):
    save_calls = 0
    save_as_new_view_calls = 0
    last_from_url = None

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        for attribute in (
            "name",
            "sections",
            "settings",
            "runset_settings",
            "auto_generate_panels",
        ):
            setattr(self, attribute, kwargs.get(attribute))

    @classmethod
    def from_url(cls, url: str):
        workspace = cls(
            name="loaded",
            sections=[],
            settings="loaded-settings",
            runset_settings="loaded-runs",
        )
        setattr(workspace, "loaded_url", url)
        cls.last_from_url = workspace
        return workspace

    def save_as_new_view(self):
        type(self).save_as_new_view_calls += 1
        type(self).save_calls += 1
        return "https://wandb.ai/example/project/workspaces/base-trudi"

    def save(self):
        type(self).save_calls += 1
        return None


def fake_sdk() -> tuple[types.SimpleNamespace, types.SimpleNamespace]:
    workspaces = types.SimpleNamespace(
        Metric=FakeMetric,
        RunsetSettings=FakeObject,
        Section=FakeObject,
        SectionLayoutSettings=FakeObject,
        Workspace=FakeWorkspace,
    )
    reports_v2 = types.SimpleNamespace(
        LinePlot=FakeObject,
        ScalarChart=FakeObject,
        MediaBrowser=FakeObject,
        WeavePanelSummaryTable=FakeObject,
        Layout=FakeObject,
    )
    return workspaces, reports_v2


class WandbWorkspaceClientTests(unittest.TestCase):
    def setUp(self) -> None:
        self.layout = client.load_layout(LAYOUT_PATH)
        FakeWorkspace.save_calls = 0
        FakeWorkspace.save_as_new_view_calls = 0
        FakeWorkspace.last_from_url = None

    def test_dry_run_manifest_has_one_view_six_sections_and_fourteen_panels(
        self,
    ) -> None:
        manifest = client.build_manifest(self.layout)
        self.assertTrue(manifest["presentation_only"])
        self.assertEqual(manifest["saved_view_count"], 1)
        self.assertEqual(manifest["section_count"], 6)
        self.assertEqual(manifest["panel_count"], 14)
        self.assertEqual(
            [len(section["panels"]) for section in manifest["sections"]],
            [2, 2, 2, 2, 2, 4],
        )
        self.assertEqual(
            [panel["title"] for panel in manifest["sections"][-1]["panels"]],
            [
                "Training rollout",
                "Qualitative clean",
                "Qualitative stress",
                "Historical evaluation clips",
            ],
        )

    def test_runset_filter_is_exactly_the_four_run_ids(self) -> None:
        workspaces, reports_v2 = fake_sdk()
        workspace = client.build_workspace(
            workspaces, reports_v2, self.layout, entity="entity", project="project"
        )
        runset = workspace.kwargs["runset_settings"]
        self.assertEqual(
            runset.kwargs["filters"],
            [
                {
                    "metric": "ID",
                    "operator": "in",
                    "values": ["csm2x9h1", "s0xwwdgk", "lkh0cogf", "bl0kh55j"],
                }
            ],
        )

    def test_training_and_evaluation_keys_and_media_are_separate(self) -> None:
        manifest = client.build_manifest(self.layout)
        training = manifest["sections"][1]["panels"]
        evaluation = manifest["sections"][4]["panels"]
        media = manifest["sections"][5]["panels"]
        training_keys = {
            selector["key"] for panel in training for selector in panel["series"]
        }
        evaluation_keys = {
            selector["key"] for panel in evaluation for selector in panel["series"]
        }
        media_keys = {
            selector["key"] for panel in media for selector in panel["series"]
        }
        self.assertTrue(any(key.startswith("episode_") for key in training_keys))
        self.assertTrue(all(key.startswith("evaluation/") for key in evaluation_keys))
        self.assertNotIn("evaluation/clip", evaluation_keys)
        self.assertNotIn("media/clip", evaluation_keys)
        self.assertIn("media/clip", media_keys)
        self.assertIn("evaluation/clip", media_keys)
        self.assertNotIn("media/train_rollout", evaluation_keys)

    def test_panels_have_non_overlapping_two_column_grid_layouts(self) -> None:
        workspaces, reports_v2 = fake_sdk()
        workspace = client.build_workspace(
            workspaces, reports_v2, self.layout, entity="entity", project="project"
        )
        self.assertEqual(len(workspace.sections), 6)
        for section in workspace.sections:
            layouts = [
                panel.kwargs["layout"].kwargs for panel in section.kwargs["panels"]
            ]
            self.assertEqual(
                len(layouts), len({tuple(sorted(layout.items())) for layout in layouts})
            )
            self.assertEqual(section.kwargs["is_open"], True)
            settings = section.kwargs["layout_settings"].kwargs
            self.assertEqual(settings, {"columns": 2, "rows": 2})

    def test_prefix_selectors_use_metric_regex_and_exact_selectors_use_y(self) -> None:
        workspaces, reports_v2 = fake_sdk()
        workspace = client.build_workspace(
            workspaces, reports_v2, self.layout, entity="entity", project="project"
        )
        reward = workspace.sections[0].kwargs["panels"][0].kwargs
        exact = workspace.sections[0].kwargs["panels"][1].kwargs
        self.assertIn("metric_regex", reward)
        self.assertNotIn("y", reward)
        self.assertEqual(
            exact["y"],
            [
                "episode_return_mean",
                "episode_return_std",
                "actor_loss",
                "critic_loss",
                "auxiliary_loss",
            ],
        )

    def test_evaluation_regex_excludes_clip(self) -> None:
        import re

        workspaces, reports_v2 = fake_sdk()
        workspace = client.build_workspace(
            workspaces, reports_v2, self.layout, entity="entity", project="project"
        )
        evaluation = workspace.sections[4].kwargs["panels"][0].kwargs
        self.assertIsNone(re.fullmatch(evaluation["metric_regex"], "evaluation/clip"))
        self.assertIsNotNone(
            re.fullmatch(evaluation["metric_regex"], "evaluation/return_mean")
        )

    def test_evaluation_clip_in_scalar_panel_is_refused(self) -> None:
        invalid = copy.deepcopy(self.layout)
        invalid["sections"][4]["panels"][0]["excludes"] = []
        invalid["sections"][4]["panels"][0]["series"].append(
            {"match": "exact", "key": "evaluation/clip", "contextual": False}
        )
        with self.assertRaises(client.LayoutError):
            client.validate_layout(invalid)

    def test_media_clip_in_scalar_panel_is_refused(self) -> None:
        invalid = copy.deepcopy(self.layout)
        invalid["sections"][4]["panels"][0]["series"].append(
            {"match": "exact", "key": "media/clip", "contextual": False}
        )
        with self.assertRaises(client.LayoutError):
            client.validate_layout(invalid)

    def test_invalid_presentation_flag_is_refused(self) -> None:
        invalid = dict(self.layout, presentation_only=False)
        with self.assertRaises(client.LayoutError):
            client.validate_layout(invalid)

    def test_auth_source_prefers_env_key_without_reading_netrc(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            home = Path(temp)
            self.assertEqual(
                auth_source(env={"WANDB_API_KEY": "placeholder"}, home=home),
                "WANDB_API_KEY",
            )

    def test_auth_source_accepts_netrc_file_without_reading_contents(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            home = Path(temp)
            (home / ".netrc").touch()
            self.assertEqual(auth_source(env={}, home=home), "~/.netrc")

    def test_auth_source_refuses_when_neither_source_exists(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            self.assertIsNone(auth_source(env={}, home=Path(temp)))

    def test_dry_run_does_not_import_or_call_the_mutating_path(self) -> None:
        with mock.patch("wandb_workspace_client.cli.apply_workspace") as apply:
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(main(["--layout", str(LAYOUT_PATH)]), 0)
            apply.assert_not_called()
        self.assertIn('"panel_count": 14', output.getvalue())
        self.assertNotIn("WANDB_API_KEY", output.getvalue())

    def test_apply_refuses_without_auth_source_before_importing_wandb(self) -> None:
        with (
            tempfile.TemporaryDirectory() as temp,
            mock.patch.dict(
                os.environ,
                {"WANDB_ENTITY": "entity", "WANDB_PROJECT": "mjlab"},
                clear=True,
            ),
            mock.patch("wandb_workspace_client.cli.Path.home", return_value=Path(temp)),
        ):
            error = io.StringIO()
            with contextlib.redirect_stderr(error):
                self.assertEqual(main(["--apply", "--layout", str(LAYOUT_PATH)]), 2)
            self.assertIn("WANDB_API_KEY or ~/.netrc", error.getvalue())
            self.assertNotIn("placeholder", error.getvalue())

    def test_only_apply_calls_save_as_new_view(self) -> None:
        workspaces, reports_v2 = fake_sdk()
        client.build_workspace(
            workspaces, reports_v2, self.layout, entity="entity", project="project"
        )
        self.assertEqual(FakeWorkspace.save_calls, 0)
        url = client.apply_workspace(
            workspaces, reports_v2, self.layout, entity="entity", project="project"
        )
        self.assertEqual(url, "https://wandb.ai/example/project/workspaces/base-trudi")
        self.assertEqual(FakeWorkspace.save_calls, 1)
        self.assertEqual(FakeWorkspace.save_as_new_view_calls, 1)

    def test_repair_loads_existing_view_and_calls_save_once(self) -> None:
        workspaces, reports_v2 = fake_sdk()
        url = client.repair_workspace(
            workspaces,
            reports_v2,
            self.layout,
            view_url="https://wandb.ai/entity/project?nw=existing",
            entity="entity",
            project="project",
        )
        self.assertEqual(url, "https://wandb.ai/entity/project?nw=existing")
        self.assertEqual(FakeWorkspace.save_calls, 1)
        self.assertEqual(FakeWorkspace.save_as_new_view_calls, 0)
        self.assertIsNotNone(FakeWorkspace.last_from_url)
        self.assertEqual(
            getattr(FakeWorkspace.last_from_url, "loaded_url"),
            "https://wandb.ai/entity/project?nw=existing",
        )
        self.assertEqual(len(getattr(FakeWorkspace.last_from_url, "sections")), 6)

    def test_workspace_and_report_panels_use_separate_sdk_modules(self) -> None:
        workspaces, reports_v2 = fake_sdk()
        workspace = client.build_workspace(
            workspaces, reports_v2, self.layout, entity="entity", project="project"
        )
        self.assertFalse(workspace.kwargs["auto_generate_panels"])
        self.assertEqual(type(workspace.kwargs["runset_settings"]), FakeObject)
        self.assertTrue(
            all(
                panel.kwargs
                for section in workspace.kwargs["sections"]
                for panel in section.kwargs["panels"]
            )
        )
        with self.assertRaises(client.LayoutError):
            client.build_workspace(
                workspaces,
                types.SimpleNamespace(),
                self.layout,
                entity="entity",
                project="project",
            )

    def _run_make_apply(
        self, *, api_key: str | None, netrc: bool
    ) -> tuple[subprocess.CompletedProcess[str], str | None]:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            capture = root / "podman-args"
            fake_bin = root / "bin"
            fake_bin.mkdir()
            podman = fake_bin / "podman"
            podman.write_text(
                '#!/bin/sh\nprintf "%s\\n" "$@" > "$CAPTURE"\n', encoding="utf-8"
            )
            podman.chmod(0o755)
            if netrc:
                (root / ".netrc").touch()
            env = os.environ.copy()
            env.update({"HOME": str(root), "CAPTURE": str(capture)})
            env.pop("WANDB_API_KEY", None)
            if api_key is not None:
                env["WANDB_API_KEY"] = api_key
            env["PATH"] = f"{fake_bin}{os.pathsep}{env['PATH']}"
            result = subprocess.run(
                [
                    "make",
                    "-C",
                    str(ROOT / "containers"),
                    "wandb-workspaces-apply",
                    "WANDB_ENTITY=entity",
                    "WANDB_PROJECT=mjlab",
                ],
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )
            return result, capture.read_text(
                encoding="utf-8"
            ) if capture.exists() else None

    def test_make_apply_forwards_explicit_key_without_netrc_mount(self) -> None:
        result, capture = self._run_make_apply(api_key="placeholder", netrc=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIsNotNone(capture)
        args = capture or ""
        self.assertIn("-e\nWANDB_API_KEY", args)
        self.assertNotIn(".netrc", args)
        self.assertNotIn("placeholder", result.stdout + result.stderr + args)

    def test_make_apply_mounts_netrc_when_key_is_absent(self) -> None:
        result, capture = self._run_make_apply(api_key=None, netrc=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIsNotNone(capture)
        args = capture or ""
        self.assertIn("-v\n", args)
        self.assertIn(":/root/.netrc:ro", args)
        self.assertNotIn("-e\nWANDB_API_KEY", args)

    def test_make_apply_refuses_without_either_auth_source(self) -> None:
        result, capture = self._run_make_apply(api_key=None, netrc=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("no WANDB_API_KEY", result.stderr)
        self.assertIsNone(capture)
        self.assertNotIn("placeholder", result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
