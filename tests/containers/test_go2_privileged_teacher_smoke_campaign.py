"""PF4b: the privileged teacher smoke resolves to the intended PPO launch.

Sources the real `.env` the way containers/kit/submit.sh does (kind `ppo` ->
containers/kit-train.sbatch -> containers/kit-run.sh ->
unitree_rl_mjlab/scripts/train.py main()), freezes the cell's run name and
group with the real kit-naming.sh, checks the managed-PPO declaration the
EF5 gate consumes (src/scaldp/eval/preflight.py prepare_ppo), and checks the campaign's
post-run stamp line (scripts/check_privileged_teacher_stamp.py).
"""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[2]
ENV = ROOT / "containers/kit/campaigns/2026-10-12-go2-privileged-teacher-smoke.env"
INTENT = ROOT / "configs/trudi/managed_go2_depth_privileged_ppo_intent.yaml"
TASK = "Unitree-Go2-Stairs-G1Cmd-Depth-Privileged"
DEPTH_TASK = "Unitree-Go2-Stairs-G1Cmd-Depth"
NAME = "go2-depth.g1cmd.smoke.ppo-stairs-depth-privileged-uniformnoise-s0-job1-0"
GROUP = "go2-depth-ppo-stairs-depth-privileged-uniformnoise"

CELL_SCRIPT = r"""
set -eu
set -a
. "$1"
set +a
. "$2/containers/kit-naming.sh"
export SEED="${SEEDS%% *}"
export RUN_CAMPAIGN="$CAMPAIGN"
kit_export_wandb_fields "${TERRAINS%% *}"
printf '%s\t%s\t%s\t%s\n' "${TERRAINS%% *}" "$(kit_run_name "${TERRAINS%% *}")" "$WANDB_RUN_GROUP" "$ARGS"
"""


def cell(env_file: Path, path_prefix: str) -> list[str]:
    result = subprocess.run(
        ["bash", "-c", CELL_SCRIPT, "cell", str(env_file), str(ROOT)],
        capture_output=True,
        text=True,
        env={
            "PATH": path_prefix,
            "HOME": "/home/u",
            "SLURM_ARRAY_TASK_ID": "0",
            "RUN_UID": "job1-0",
        },
        check=True,
    )
    return result.stdout.rstrip("\n").split("\t")


class _WsFindStub:
    def __init__(self, workspace: Path):
        self.workspace = workspace

    def __enter__(self):
        bin_dir = self.workspace / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        stub = bin_dir / "ws_find"
        stub.write_text(f"#!/bin/sh\necho '{self.workspace}'\n")
        stub.chmod(0o755)
        return f"{bin_dir}:/usr/bin:/bin"

    def __exit__(self, *args):
        return False


class PrivilegedTeacherSmokeCampaignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._temp = tempfile.TemporaryDirectory()
        cls.prefix = _WsFindStub(Path(cls._temp.name) / "ws").__enter__()

    @classmethod
    def tearDownClass(cls):
        cls._temp.cleanup()

    def test_cell_resolves_the_privileged_task_its_name_and_group(self) -> None:
        task, name, group, args = cell(ENV, self.prefix)
        self.assertEqual((task, name, group), (TASK, NAME, GROUP))
        self.assertIn(
            "--eval-preflight configs/trudi/managed_go2_depth_privileged_ppo_intent.yaml",
            args,
        )
        self.assertIn("--agent.max-iterations=3", args)
        self.assertIn("--agent.save-interval=1", args)

    def test_launch_shape_follows_the_ppo_route_and_paths_stay_tree_relative(
        self,
    ) -> None:
        text = ENV.read_text(encoding="utf-8")
        for line in (
            'export PARTITION="gpu_h100_short"',
            'export TIME="00:30:00"',
            'export ARRAY="0-0"',
            'export RUN_ALGO="ppo"',
            'export NUM_ENVS="4096"',
            'export TERRAINS="Unitree-Go2-Stairs-G1Cmd-Depth-Privileged"',
            'export SEEDS="0"',
            'export VIDEO="False"',
        ):
            self.assertIn(line, text)
        self.assertIn(
            "containers/kit/submit.sh 2026-10-12-go2-privileged-teacher-smoke ppo", text
        )
        self.assertIn("scripts/check_privileged_teacher_stamp.py", text)
        self.assertNotRegex(text, re.compile(r"scaldp-depth" + "-stack"))
        self.assertNotRegex(text, re.compile(r"ka_" + "jg5338"))
        self.assertIn(
            'export REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"', text
        )
        self.assertIn('export SIF="$(ws_find scaldp)/unitree-rl-mjlab-cu126.sif"', text)
        # The PPO route launches through kit-train.sbatch/kit-run.sh, not
        # containers/kit/train.sbatch (whose entry-point list is TruDi-only).
        self.assertNotIn("ENTRY_POINT", text)
        self.assertNotIn("train_trudi_mjlab.py", text)

    def test_the_task_row_and_the_managed_intent_describe_the_privileged_producer(
        self,
    ) -> None:
        import yaml

        from scaldp.tasks import TASK_SPECS, get_task_spec

        privileged, depth = get_task_spec(TASK), get_task_spec(DEPTH_TASK)
        self.assertIn(TASK, TASK_SPECS)
        self.assertEqual(privileged.contract, depth.contract)
        self.assertEqual(
            (
                privileged.control_frequency_hz,
                privileged.camera_shape,
                privileged.observation_schema_version,
            ),
            (50, (1, 58, 87), 2),
        )
        self.assertFalse(privileged.campaign_task)
        intent = yaml.safe_load(INTENT.read_text(encoding="utf-8"))
        self.assertEqual(intent["schema"], "training-intent/v1")
        self.assertEqual(intent["actor"]["family"], "go2_depth_privileged_ppo")
        self.assertEqual(intent["actor"]["observation_profile"], "depth")
        self.assertEqual(
            intent["actor"]["normalization"],
            {
                "kind": "EmpiricalNormalization",
                "eps": 0.01,
                "statistic_width": 1222,
                "camera": "identity",
                "formula": "(x-mean)/(std+eps)",
            },
        )
        self.assertEqual(
            intent["metadata_promises"],
            ["training_task_id", "input_schema", "action", "normalization", "suite"],
        )

    def test_the_ef5_gate_admits_the_privileged_launch_as_managed(self) -> None:
        from dataclasses import replace

        from scaldp.eval.preflight import prepare_ppo

        def module(name, path):
            # Register the mjlab tasks first: train.py's TrainConfig.from_task
            # reads the registry, and an earlier test's import must not be what
            # populates it (this test has to pass standalone).
            import mjlab.tasks  # noqa: F401
            import src.tasks  # noqa: F401

            spec = importlib.util.spec_from_file_location(name, ROOT / path)
            loaded = importlib.util.module_from_spec(spec)
            sys.modules[name] = loaded
            spec.loader.exec_module(loaded)
            return loaded

        train = module("pf4b_priv_train", "unitree_rl_mjlab/scripts/train.py")
        cfg = replace(train.TrainConfig.from_task(TASK), eval_preflight=str(INTENT))
        record = prepare_ppo(TASK, cfg)
        self.assertEqual(record["mode"], "managed")
        self.assertEqual(record["actor_family"], "go2_depth_privileged_ppo")
        self.assertEqual(record["profile"], "ppo")
        self.assertEqual(record["training_task_id"], TASK)
        self.assertEqual(record["normalization"]["statistic_width"], 1222)

    def test_the_live_gate_accepts_the_privileged_mlp_actor(self) -> None:
        from dataclasses import asdict, replace

        from rsl_rl.models import MLPModel
        from tensordict import TensorDict

        from scaldp.eval.preflight import check_ppo_live, prepare_ppo

        def module(name, path):
            # Same registry population as the EF5 test above: standalone runs
            # must not depend on a previous test's imports.
            import mjlab.tasks  # noqa: F401
            import src.tasks  # noqa: F401

            spec = importlib.util.spec_from_file_location(name, ROOT / path)
            loaded = importlib.util.module_from_spec(spec)
            sys.modules[name] = loaded
            spec.loader.exec_module(loaded)
            return loaded

        train = module("pf4b_live_train", "unitree_rl_mjlab/scripts/train.py")
        cfg = replace(train.TrainConfig.from_task(TASK), eval_preflight=str(INTENT))
        record = prepare_ppo(TASK, cfg)
        agent = asdict(cfg.agent)
        actor = MLPModel(
            TensorDict(
                {"critic": torch.zeros((1, 1222)), "actor": torch.zeros((1, 1222))},
                batch_size=[1],
            ),
            agent["obs_groups"],
            "actor",
            12,
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=True,
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": 1.0,
                "std_type": "scalar",
            },
        )
        env = SimpleNamespace(cfg=cfg.env, step_dt=1 / 50)
        runner = SimpleNamespace(alg=SimpleNamespace(actor=actor))
        checked = check_ppo_live(record, env, runner)
        self.assertTrue(checked["actual_checked"])
        self.assertEqual(
            (checked["actor_class"], checked["normalization"]["statistic_width"]),
            ("MLPModel", 1222),
        )

    def test_the_post_run_check_prints_the_checkpoint_stamp(self) -> None:
        import torch

        from scripts.check_privileged_teacher_stamp import main, stamp_of

        stamp = {
            "kind": "privileged_critic",
            "observation_dim": 1222,
            "action_dim": 12,
            "joint_order": [f"j{i}" for i in range(12)],
            "action_scale": [0.25] * 12,
            "action_offset": [0.0] * 12,
            "history_steps": 1,
        }
        with tempfile.TemporaryDirectory() as temp:
            stamped = Path(temp) / "model_3.pt"
            torch.save(
                {"actor_state_dict": {}, "infos": {"privileged_teacher": stamp}},
                stamped,
            )
            bare = Path(temp) / "model_1.pt"
            torch.save({"actor_state_dict": {}, "infos": {}}, bare)
            self.assertEqual(stamp_of(stamped), stamp)
            self.assertIsNone(stamp_of(bare))
            self.assertEqual(main([str(stamped)]), 0)
            self.assertEqual(main([str(bare)]), 1)

    def test_the_campaign_args_resolve_from_the_mjlab_cwd(self) -> None:
        """PF4 KIT K2: kit-run.sh runs train.py with pwd unitree_rl_mjlab/.

        KIT 7637540 failed with FileNotFoundError on
        /workspace/unitree_rl_mjlab/configs/trudi/...: the campaign's relative
        --eval-preflight resolved against that cwd. Parse the real ARGS with the
        real TrainConfig and run the EF5 gate and the resolved-config hash from
        that cwd.
        """
        import hashlib
        import os
        import shlex
        from dataclasses import replace

        import tyro

        import mjlab.tasks  # noqa: F401
        import src.tasks  # noqa: F401
        from scaldp.eval.preflight import prepare_ppo

        args = cell(ENV, self.prefix)[3]
        spec = importlib.util.spec_from_file_location(
            "pf4kit_train", ROOT / "unitree_rl_mjlab/scripts/train.py"
        )
        train = importlib.util.module_from_spec(spec)
        sys.modules["pf4kit_train"] = train
        spec.loader.exec_module(train)
        cfg = tyro.cli(
            train.TrainConfig,
            args=shlex.split(args),
            default=train.TrainConfig.from_task(TASK),
        )
        self.assertEqual(
            cfg.eval_preflight,
            "configs/trudi/managed_go2_depth_privileged_ppo_intent.yaml",
        )

        cwd = os.getcwd()
        self.addCleanup(os.chdir, cwd)
        os.chdir(ROOT / "unitree_rl_mjlab")
        self.assertFalse(
            Path(cfg.eval_preflight).exists(), "the cwd must not contain the intent"
        )
        record = prepare_ppo(TASK, cfg)
        self.assertEqual(record["mode"], "managed")
        self.assertEqual(record["actor_family"], "go2_depth_privileged_ppo")
        digest = train._resolved_config(cfg)["eval_preflight"]["sha256"]
        self.assertEqual(digest, hashlib.sha256(INTENT.read_bytes()).hexdigest())

    def test_resolve_declaration_names_both_tried_paths(self) -> None:
        import os

        from scaldp.eval.preflight import PreflightError, resolve_declaration

        cwd = os.getcwd()
        self.addCleanup(os.chdir, cwd)
        os.chdir(ROOT / "unitree_rl_mjlab")
        self.assertEqual(
            resolve_declaration(
                "configs/trudi/managed_go2_depth_privileged_ppo_intent.yaml"
            ),
            INTENT,
        )
        self.assertEqual(resolve_declaration(str(INTENT)), INTENT)
        with self.assertRaises(PreflightError) as caught:
            resolve_declaration("configs/trudi/no_such_intent.yaml")
        message = str(caught.exception)
        self.assertIn(
            str(ROOT / "unitree_rl_mjlab/configs/trudi/no_such_intent.yaml"), message
        )
        self.assertIn(str(ROOT / "configs/trudi/no_such_intent.yaml"), message)
        # A cwd-relative file wins over the repo root.
        with tempfile.TemporaryDirectory() as tmp:
            local = (
                Path(tmp) / "configs/trudi/managed_go2_depth_privileged_ppo_intent.yaml"
            )
            local.parent.mkdir(parents=True)
            local.write_text("x: 1\n")
            os.chdir(tmp)
            self.assertEqual(
                resolve_declaration(
                    "configs/trudi/managed_go2_depth_privileged_ppo_intent.yaml"
                ),
                local.resolve(),
            )


if __name__ == "__main__":
    unittest.main()
