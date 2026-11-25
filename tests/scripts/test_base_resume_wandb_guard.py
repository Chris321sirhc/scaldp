"""AZ WP9: Base resume refuses to fork W&B history.

With --wandb and --resume, a checkpoint without metadata.wandb_run_id raises
-- the refusal the student's entry point has always made -- unless
--new-wandb-run-on-resume marks the fork as deliberate (tag purpose:resume,
note resumed_from_checkpoint with the path and sha256).
"""

from __future__ import annotations

import unittest

try:
    from scaldp.runs.launch_base import parser, resolve_resume_wandb_id
except (
    ImportError
) as error:  # Simulator dependencies are available in the sim container.
    raise unittest.SkipTest(
        "resume-guard tests run in unitree-rl-mjlab:latest"
    ) from error


class ResolveResumeWandbIdTests(unittest.TestCase):
    def test_an_id_present_in_the_checkpoint_resumes_the_original_run(self) -> None:
        payload = {"metadata": {"wandb_run_id": "h8otkead"}}
        self.assertEqual(
            resolve_resume_wandb_id(payload, wandb=True, new_run_on_resume=False),
            "h8otkead",
        )

    def test_an_id_absent_checkpoint_is_refused_with_wandb_on(self) -> None:
        for payload in ({"metadata": {}}, {}, None):
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(RuntimeError, "refusing to fork"):
                    resolve_resume_wandb_id(
                        payload, wandb=True, new_run_on_resume=False
                    )

    def test_the_flag_turns_the_refusal_into_a_deliberate_fresh_run(self) -> None:
        for payload in ({"metadata": {}}, None):
            with self.subTest(payload=payload):
                self.assertIsNone(
                    resolve_resume_wandb_id(payload, wandb=True, new_run_on_resume=True)
                )

    def test_wandb_off_never_refuses(self) -> None:
        self.assertIsNone(
            resolve_resume_wandb_id(
                {"metadata": {}}, wandb=False, new_run_on_resume=False
            )
        )

    def test_the_flag_is_opt_in(self) -> None:
        args = parser().parse_args(["Unitree-G1-Stairs", "--config", "config.yaml"])
        self.assertFalse(args.new_wandb_run_on_resume)
        args = parser().parse_args(
            [
                "Unitree-G1-Stairs",
                "--config",
                "config.yaml",
                "--new-wandb-run-on-resume",
            ]
        )
        self.assertTrue(args.new_wandb_run_on_resume)


if __name__ == "__main__":
    unittest.main()
