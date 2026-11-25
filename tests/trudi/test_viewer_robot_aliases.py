"""Alias and command wiring only; checkpoint loading and simulation are mocked."""

import contextlib
import io
from pathlib import Path
import sys
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

from scripts import view
from scripts.viewers import ppo, rsl
from scaldp.supervision import manifests
from scaldp.tasks import get_task_spec, teacher_contract_for_task


class ViewerRobotAliasTests(unittest.TestCase):
    def args(self, *tokens):
        return view.build_parser().parse_args(list(tokens))

    def test_parser_none_sentinel_and_choices(self):
        self.assertIsNone(self.args("--family", "stairs").robot)
        self.assertEqual(self.args("--family", "stairs", "--robot", "go2").robot, "go2")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.args("--family", "stairs", "--robot", "ant")

    def test_four_families_both_robots(self):
        for robot in ("g1", "go2"):
            records = manifests.load_teacher_records_for_robot(robot, ppo.REPO_ROOT)
            for family in view.SPECIALIST_FAMILIES:
                with self.subTest(robot=robot, family=family):
                    record = next(
                        record
                        for record in records.values()
                        if get_task_spec(record.task_id).family == family
                    )
                    args = self.args("--family", family, "--robot", robot)
                    with patch.object(
                        manifests,
                        "verify_record",
                        return_value=record.resolve(ppo.REPO_ROOT),
                    ) as verify:
                        self.assertEqual(
                            ppo._resolve_checkpoint(args, family),
                            record.resolve(ppo.REPO_ROOT),
                        )
                        verify.assert_called_once_with(record, ppo.REPO_ROOT)
                    self.assertEqual(args.task, record.task_id)
                    if robot == "go2" and family == "rough":
                        self.assertEqual(args.task, "Unitree-Go2-RandomRough-G1Cmd")
                    args = self.args(
                        "--family",
                        "rsl",
                        "--alias",
                        family + "-spec",
                        "--robot",
                        robot,
                        "--dry-run",
                    )
                    with (
                        patch.object(manifests, "verify_record") as verify,
                        patch.object(rsl, "_finish") as finish,
                        contextlib.redirect_stdout(io.StringIO()),
                    ):
                        rsl._main_alias(args, args.alias)
                        verify.assert_called_once_with(record, rsl.REPO)
                    command = finish.call_args.args[1]
                    self.assertEqual(
                        command[command.index("--task") + 1], record.task_id
                    )
                    self.assertIn(
                        f"{rsl.REPO}/{record.artifact_root}:/workspace/{record.artifact_root}:ro",
                        command,
                    )

    def test_default_g1_and_explicit_task_inference(self):
        for family in view.SPECIALIST_FAMILIES:
            record = manifests.load_teacher_records_for_robot("g1", ppo.REPO_ROOT)[
                family
            ]
            args = self.args("--family", family)
            with patch.object(
                manifests, "verify_record", return_value=Path("verified")
            ):
                ppo._resolve_checkpoint(args, family)
            self.assertEqual(args.task, record.task_id)
        task = "Unitree-Go2-Stairs-G1Cmd"
        for family in ("ppo", "stairs"):
            args = self.args("--family", family, "--task", task)
            self.assertIsNone(args.robot)
            self.assertEqual(ppo.resolve_robot(args), "go2")
            with patch.object(
                manifests, "verify_record", return_value=Path("verified")
            ):
                ppo._resolve_checkpoint(args, None if family == "ppo" else family)
            self.assertEqual(args.task, task)
        args = self.args("--family", "rsl", "--alias", "stairs-spec", "--task", task)
        with (
            patch.object(manifests, "verify_record"),
            patch.object(rsl, "_finish") as finish,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            rsl._main_alias(args, args.alias)
        self.assertIn(task, finish.call_args.args[1])

    def test_mismatch_rejected_even_with_explicit_checkpoint(self):
        for checkpoint in ([], ["--ckpt", "policy.pt"]):
            args = self.args(
                "--family",
                "stairs",
                "--robot",
                "g1",
                "--task",
                "Unitree-Go2-Stairs-G1Cmd",
                *checkpoint,
            )
            with self.assertRaisesRegex(SystemExit, "conflicts with task robot"):
                ppo._resolve_checkpoint(args, "stairs")
        args = self.args(
            "--family", "stairs", "--robot", "go2", "--task", "Unitree-Go2-Waves-G1Cmd"
        )
        with self.assertRaisesRegex(SystemExit, "specialist task mismatch"):
            ppo._resolve_checkpoint(args, "stairs")

    def test_unsupported_robot_routes_rejected(self):
        for family in ("trudi", "moe", "nav", "dp"):
            with (
                self.subTest(family=family),
                self.assertRaisesRegex(SystemExit, "supported only"),
            ):
                view.main(["--family", family, "--robot", "go2"])
        for alias in ("rough", "stairs-ft", "flat-reppo"):
            with (
                self.subTest(alias=alias),
                self.assertRaisesRegex(SystemExit, "supported only"),
            ):
                view.main(["--family", "rsl", "--alias", alias, "--robot", "go2"])

    def test_g1_dry_run_command_and_no_launch(self):
        args = self.args("--family", "rsl", "--alias", "stairs-spec", "--dry-run")
        output = io.StringIO()
        with (
            patch.object(manifests, "verify_record"),
            patch.object(rsl.shutil, "which", return_value="/bin/podman"),
            patch.object(rsl.os, "makedirs"),
            patch.object(rsl.os, "execvp") as launch,
            contextlib.redirect_stdout(output),
        ):
            rsl.main(args)
        launch.assert_not_called()
        self.assertIn("Task:       Unitree-G1-Stairs", output.getvalue())
        self.assertIn("DRY_RUN:    podman launch skipped", output.getvalue())
        command = rsl._spec_podman_args("stairs", "Unitree-G1-Stairs", args)
        self.assertEqual(
            command[-9:],
            [
                "python",
                "-u",
                "scripts/view.py",
                "--family",
                "stairs",
                "--task",
                "Unitree-G1-Stairs",
                "--port",
                "8080",
            ],
        )
        self.assertNotIn(
            "--robot", command
        )  # explicit task carries robot into the container

    def test_explicit_checkpoint_uses_task_contract_gate(self):
        class GateReached(Exception):
            pass

        loader = Mock(side_effect=GateReached)
        modules = {
            name: ModuleType(name)
            for name in (
                "mjlab",
                "mjlab.tasks",
                "mjlab.viewer",
                "src",
                "src.tasks",
                "torch",
                "viser",
                "scaldp.inference.adapters.ppo",
            )
        }
        modules["mjlab.viewer"].ViserPlayViewer = Mock()
        modules["scaldp.inference.adapters.ppo"].load_ppo_actor = loader
        for task in ("Unitree-G1-Stairs", "Unitree-Go2-Stairs-G1Cmd"):
            args = self.args("--family", "ppo", "--task", task, "--ckpt", "policy.pt")
            loader.reset_mock()
            with (
                patch.dict(sys.modules, modules),
                patch.object(Path, "exists", return_value=True),
            ):
                with self.assertRaises(GateReached):
                    ppo.main(args)
            loader.assert_called_once_with(
                Path("policy.pt"),
                device=args.device,
                expected_contract=teacher_contract_for_task(task),
            )


if __name__ == "__main__":
    unittest.main()
