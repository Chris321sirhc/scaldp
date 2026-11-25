"""Tests for scripts/check_campaign_slug.sh (plan 06-code Batch J).

Fixtures live in temporary trees, never in the repo's own campaign folders: every
scenario builds its own containers/configs/docs/logs skeleton and runs the real
checker against it. The negative cases pin the three review defects — config
declarations must be recognized in every literal form submit.sh accepts and fail
when missing, empty or unparseable; config paths must land under configs/campaigns/
or the kept configs/trudi/ defaults; and a missing or empty logs root fails closed
while check 4 lists unmatched logs/kit names.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "check_campaign_slug.sh"

VALID_ENVS = {
    # double-quoted, exported (the form the first parser understood)
    "2026-09-23-demo.env": (
        'export CAMPAIGN="2026-09-23-demo"\n'
        'export PARTITION="gpu_h100"\n'
        'export TIME="00:10:00"\n'
        'export ENTRY_POINT="train_trudi_mjlab.py"\n'
        'export CONFIG="configs/campaigns/2026-09-23-demo.yaml"\n'
    ),
    # single-quoted base and plain unquoted cell config: both accepted by submit.sh
    "2026-09-23-multi.env": (
        "export ENTRY_POINT=train_trudi_mjlab.py\n"
        "CONFIG='configs/campaigns/2026-09-23-multi-stairs.yaml'\n"
        "CELL_1_CONFIG=configs/campaigns/2026-09-23-multi-slopes.yaml\n"
    ),
    # cross-slug cell config (Batch E): another live campaign's overlay
    "2026-09-23-cross.env": (
        'export ENTRY_POINT="train_trudi_mjlab.py"\n'
        'export CONFIG="configs/campaigns/2026-09-23-demo.yaml"\n'
    ),
    # kept task default under configs/trudi/ (Batch D)
    "2026-09-23-defaults.env": (
        "export ENTRY_POINT=train_trudi_mjlab.py\n"
        "export CONFIG=configs/trudi/stairs.yaml\n"
    ),
    # eval kind: no CONFIG required
    "2026-09-23-eval.env": (
        'export ENTRY_POINT="train_ppo_safe_rl_mjlab.py"\n'
        'export PARTITION="gpu_a100_short"\n'
        'export TIME="00:10:00"\n'
    ),
}

VALID_CONFIGS = (
    "configs/campaigns/2026-09-23-demo.yaml",
    "configs/campaigns/2026-09-23-multi-stairs.yaml",
    "configs/campaigns/2026-09-23-multi-slopes.yaml",
    "configs/trudi/stairs.yaml",
)


def build_tree(
    base: Path,
    envs: dict[str, str] | None = None,
    configs: tuple[str, ...] = VALID_CONFIGS,
    with_logs: bool = True,
) -> None:
    for sub in (
        "containers/kit/campaigns",
        "configs/campaigns",
        "configs/trudi",
        "docs/reports",
        "scripts",
    ):
        (base / sub).mkdir(parents=True, exist_ok=True)
    if with_logs:
        (base / "logs/analysis").mkdir(parents=True, exist_ok=True)
        (base / "logs/kit").mkdir(parents=True, exist_ok=True)
        (base / "docs/reports/2026-09-23-pair").mkdir(parents=True, exist_ok=True)
        (base / "logs/analysis/2026-09-23-pair").mkdir(parents=True, exist_ok=True)
        (base / "logs/analysis/2026-09-23-live-doc-output").mkdir(
            parents=True, exist_ok=True
        )
        (base / "logs/kit/2026-09-23-demo").mkdir(parents=True, exist_ok=True)
        (base / "logs/kit/some-run-dir-1234").mkdir(parents=True, exist_ok=True)
    for name, body in (VALID_ENVS if envs is None else envs).items():
        (base / "containers/kit/campaigns" / name).write_text(body, encoding="utf-8")
    for rel in configs:
        path = base / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("task_id: stub\n", encoding="utf-8")


def run_checker(
    base: Path, logs_root: Path | None = None
) -> subprocess.CompletedProcess[str]:
    env = {
        "PATH": "/usr/bin:/bin:/usr/local/bin",
        "HOME": "/HOME_PLACEHOLDER",
        "LANG": "C",
        "LOGS_ROOT": str(logs_root if logs_root is not None else base / "logs"),
        # never let git above the fixture tree claim it as a worktree
        "GIT_CEILING_DIRECTORIES": str(base),
    }
    return subprocess.run(
        ["bash", str(SCRIPT)],
        cwd=base,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )


class PositiveControlTests(unittest.TestCase):
    def test_valid_fixture_tree_passes(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            base = Path(raw)
            build_tree(base)
            result = run_checker(base)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_every_literal_assignment_form_is_recognized(self) -> None:
        # single-quoted base + plain unquoted cell config + no-export forms must all
        # be read (the review's defect 1 class, positive side).
        with tempfile.TemporaryDirectory() as raw:
            base = Path(raw)
            build_tree(base)
            result = run_checker(base)
            self.assertIn("every campaign config declaration is literal", result.stdout)


class ConfigDeclarationTests(unittest.TestCase):
    def _run_with_env(self, body: str, configs: tuple[str, ...] = VALID_CONFIGS):
        raw = tempfile.TemporaryDirectory()
        self.addCleanup(raw.cleanup)
        base = Path(raw.name)
        envs = dict(VALID_ENVS)
        envs["2026-09-23-case.env"] = body
        build_tree(base, envs=envs, configs=configs)
        return run_checker(base)

    def test_single_quoted_missing_overlay_fails(self) -> None:
        # The review's isolated fixture: submit.sh accepts CONFIG='…', so the
        # checker must see it and refuse the missing overlay.
        result = self._run_with_env(
            "export PARTITION=gpu_h100\n"
            "export TIME=00:10:00\n"
            "CONFIG='configs/campaigns/2026-09-23-no-such-overlay.yaml'\n"
        )
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("(missing)", result.stdout)

    def test_plain_and_exported_missing_overlays_fail(self) -> None:
        for decl in (
            "CONFIG=configs/campaigns/2026-09-23-no-such-overlay.yaml\n",
            'export CONFIG="configs/campaigns/2026-09-23-no-such-overlay.yaml"\n',
        ):
            with self.subTest(decl=decl.strip()):
                result = self._run_with_env(
                    "export ENTRY_POINT=train_trudi_mjlab.py\n" + decl
                )
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertIn("(missing)", result.stdout)

    def test_empty_declaration_fails(self) -> None:
        result = self._run_with_env(
            "export ENTRY_POINT=train_trudi_mjlab.py\nCONFIG=\n"
        )
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("empty config declaration", result.stdout)

    def test_unparseable_declarations_fail(self) -> None:
        for decl in (
            "CONFIG=$CONFIG_ROOT/2026-09-23-demo.yaml\n",
            'CONFIG="configs/campaigns/$SLUG.yaml"\n',
            "CONFIG='configs/campaigns/2026-09-23-demo.yaml\n",
            'CONFIG="configs/campaigns/../trudi/stairs.yaml"\n',
        ):
            with self.subTest(decl=decl.strip()):
                result = self._run_with_env(
                    "export ENTRY_POINT=train_trudi_mjlab.py\n" + decl
                )
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertIn("unparseable config declaration", result.stdout)

    def test_train_campaign_without_a_config_declaration_fails(self) -> None:
        result = self._run_with_env(
            'export ENTRY_POINT="train_trudi_mjlab.py"\nexport TASK="Unitree-G1-Stairs"\n'
        )
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("no config declaration covers submitted cell 0", result.stdout)

    def test_lone_cell_config_without_a_base_or_cell_zero_fails(self) -> None:
        # submit.sh defaults ARRAY to 0-0: a lone CELL_1_CONFIG leaves submitted
        # cell 0 with no config at all (round-two defect 1).
        result = self._run_with_env(
            'export ENTRY_POINT="train_trudi_mjlab.py"\n'
            "CELL_1_CONFIG=configs/campaigns/2026-09-23-demo.yaml\n"
        )
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("no config declaration covers submitted cell 0", result.stdout)

    def test_every_submitted_cell_covered_passes_without_a_base(self) -> None:
        result = self._run_with_env(
            'export ENTRY_POINT="train_trudi_mjlab.py"\n'
            'export ARRAY="1-1"\n'
            "CELL_1_CONFIG=configs/campaigns/2026-09-23-demo.yaml\n"
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_eval_campaign_without_a_config_declaration_passes(self) -> None:
        result = self._run_with_env('export ENTRY_POINT="train_ppo_safe_rl_mjlab.py"\n')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


class ConfigPathWhitelistTests(unittest.TestCase):
    def test_config_outside_the_two_trees_fails(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            base = Path(raw)
            envs = dict(VALID_ENVS)
            envs["2026-09-23-outsider.env"] = (
                'export ENTRY_POINT="train_trudi_mjlab.py"\n'
                'export CONFIG="scripts/check_campaign_slug.sh"\n'
            )
            configs = VALID_CONFIGS + ("scripts/check_campaign_slug.sh",)
            build_tree(base, envs=envs, configs=configs)
            result = run_checker(base)
            self.assertNotEqual(result.returncode, 0, result.stdout)
            self.assertIn("outside configs/campaigns", result.stdout)

    def test_overlay_without_a_live_campaign_slug_prefix_fails(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            base = Path(raw)
            envs = dict(VALID_ENVS)
            envs["2026-09-23-stray.env"] = (
                'export ENTRY_POINT="train_trudi_mjlab.py"\n'
                'export CONFIG="configs/campaigns/2026-09-23-unrelated-arms.yaml"\n'
            )
            configs = VALID_CONFIGS + (
                "configs/campaigns/2026-09-23-unrelated-arms.yaml",
            )
            build_tree(base, envs=envs, configs=configs)
            result = run_checker(base)
            self.assertNotEqual(result.returncode, 0, result.stdout)
            self.assertIn("no live campaign slug prefix", result.stdout)


class KeptTaskDefaultTests(unittest.TestCase):
    def test_non_task_default_trudi_config_fails(self) -> None:
        # Only the kept task defaults are exempt from the slug-prefix rule; the
        # protected 500M campaign overlay is not one (round-two defect 2).
        with tempfile.TemporaryDirectory() as raw:
            base = Path(raw)
            envs = dict(VALID_ENVS)
            envs["2026-09-23-five-hundred.env"] = (
                'export ENTRY_POINT="train_trudi_mjlab.py"\n'
                'export CONFIG="configs/trudi/stairs_rom_tanhrate500m.yaml"\n'
            )
            configs = VALID_CONFIGS + ("configs/trudi/stairs_rom_tanhrate500m.yaml",)
            build_tree(base, envs=envs, configs=configs)
            result = run_checker(base)
            self.assertNotEqual(result.returncode, 0, result.stdout)
            self.assertIn(
                "configs/trudi/ path is not a kept task default", result.stdout
            )


class LogsRootTests(unittest.TestCase):
    def test_missing_logs_root_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            base = Path(raw)
            build_tree(base, with_logs=False)
            result = run_checker(base, logs_root=base / "not-there")
            self.assertNotEqual(result.returncode, 0, result.stdout)
            self.assertIn("logs root missing or empty", result.stdout)

    def test_empty_logs_root_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            base = Path(raw)
            build_tree(base, with_logs=False)
            (base / "logs").mkdir(parents=True, exist_ok=True)
            result = run_checker(base, logs_root=base / "logs")
            self.assertNotEqual(result.returncode, 0, result.stdout)
            self.assertIn("no analysis/ tree", result.stdout)

    def test_check4_lists_unmatched_logs_kit_names(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            base = Path(raw)
            build_tree(base)
            result = run_checker(base)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn(
                "logs/kit/some-run-dir-1234 -> (no campaign/report/analysis slug",
                result.stdout,
            )
            self.assertIn("logs/kit/2026-09-23-demo -> campaigns", result.stdout)


if __name__ == "__main__":
    unittest.main()
