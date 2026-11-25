"""The rsl family: replay an rsl_rl or safe_rl checkpoint through Viser.

Host-side command builders only — this family never loads a checkpoint itself.
It resolves a profile, alias, or explicit task + checkpoint into one podman
command and execs it, which is what the deleted ``scripts/view_rsl_viser.sh``
and ``scripts/view_viser.sh`` did (Batch F2, plan
`.agent/plans/readability/06-code.md`). Their payloads keep their shapes:

* the manifest aliases. ``<family>-spec`` names the live karam_specialists set
  (D27) and routes to the in-container ``view.py --family <family>`` viewer,
  because those checkpoints are safe_rl-format and mjlab's ``play.py`` cannot
  load them (``scripts/viewers/ppo.py`` builds the actor from tensor shapes).
  The ``*-ft``/``teacher-v2`` aliases name the RETIRED wave_transfer set and
  resolve only against its manifest, which the loader otherwise refuses.
* ``<terrain>-<algo>`` profiles into ``logs/safe_rl/``, replayed through
  safe_rl's own eval entry point. Those runs save no ``params/agent.yaml``, so
  the algo config is detected from the run path (override: ``--train-cfg``) and
  the SAFE_LAUNCH payload below flattens it to the shape the runner expects
  before starting the eval — on-policy spreads the runner block to top level,
  off-policy keeps it nested, mirroring ``scripts/train_safe_mjlab.py``.
* local PPO runs and explicit ``--task``/``--ckpt`` pairs, replayed through
  mjlab's ``scripts/play.py``. Where the two deleted launchers disagreed on
  which checkpoint a run dir owns (hardcoded ``model_1499.pt`` vs the
  highest-numbered one), the highest-numbered one wins — that is what
  ``view_viser.sh`` already superseded.

Aliased checkpoint resolution goes through ``scripts/ppo_router_demo.py``'s
verifier, so a hash mismatch fails closed instead of replaying a stale
checkpoint.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from scaldp.playback.shared import REPO_ROOT

REPO = Path(REPO_ROOT)

LIVE_MANIFEST = "configs/karam_specialists/artifacts.json"
RETIRED_MANIFEST = "configs/trudi/artifacts.json"

# Safe_rl runs do not save params/agent.yaml, so eval must be told which config
# rebuilt the policy; the algo token in the run path picks it.
SAFE_CONFIG_BY_TOKEN = (
    ("p3o", "configs/safe_rl/p3o.yaml"),
    ("reppo", "configs/safe_rl/reppo.yaml"),
    ("fastsac", "configs/safe_rl/fast_sac.yaml"),
    ("fast-sac", "configs/safe_rl/fast_sac.yaml"),
    ("fast_sac", "configs/safe_rl/fast_sac.yaml"),
)

# Longest first, so inverted-pyramid beats pyramid when matching <terrain>-<algo>.
SAFE_TERRAINS = ("inverted-pyramid", "flat", "rough", "pyramid")

# The safe_rl eval payload, verbatim from view_viser.sh's heredoc. It runs
# inside the sim container: flatten the algo config, write a params/agent.yaml
# the runner accepts, patch the viewer for safe_rl's (obs, extras) tuples and
# the play env cfg, then hand over to safe_rl's eval entry point. It imports
# the repository's shared velocity-GUI patch (sliders only, no teleop) instead
# of carrying its own copy.
SAFE_LAUNCH_PY = """import os, runpy, sys
import yaml

OFF_POLICY = {"SAC", "TD3", "SafeSAC", "FastSAC", "FastTD3"}
with open(os.environ["EVAL_CFG"], encoding="utf-8") as fh:
    cfg = yaml.safe_load(fh)
alg = cfg["algorithm"].get("class_name", "PPO")
runner = dict(cfg.get("runner", {}))
runner.pop("experiment_name", None)
runner.pop("max_iterations", None)
if alg in OFF_POLICY:
    runner.setdefault("num_steps_per_env", 1)
    train_cfg = {"algorithm": cfg["algorithm"], "policy": cfg["policy"], "runner": runner}
else:
    runner.setdefault("num_steps_per_env", 24)
    runner.setdefault("empirical_normalization", False)
    train_cfg = {"algorithm": cfg["algorithm"], "policy": cfg["policy"], **runner}
out = "/tmp/_view_viser_agent.yaml"
with open(out, "w", encoding="utf-8") as fh:
    yaml.safe_dump(train_cfg, fh, sort_keys=False)
print(f"[view] flattened {os.environ['EVAL_CFG']} (alg={alg}) -> {out}")


def _patch_viewer_unpack_obs():
    # safe_rl's VecEnv.get_observations() returns (obs, extras), but mjlab's viewer feeds
    # that whole tuple to the policy (base.py: actions = self.policy(obs)), while safe_rl's
    # inference policies expect a bare tensor. Wrap the policy to unpack the tuple, for both
    # the viser and native viewers (they share BaseViewer.__init__, which stores self.policy).
    from mjlab.viewer.base import BaseViewer

    orig_init = BaseViewer.__init__

    def __init__(self, env, policy, *args, **kwargs):
        def unwrapped(obs):
            if isinstance(obs, (tuple, list)):
                obs = obs[0]
            return policy(obs)

        reset = getattr(policy, "reset", None)
        if reset is not None:
            unwrapped.reset = reset
        orig_init(self, env, unwrapped, *args, **kwargs)

    BaseViewer.__init__ = __init__


def _patch_play_env_cfg():
    # The eval calls load_env_cfg(task) with play=False -> training cfg: terrain curriculum on,
    # so a single env spawns at terrain level 0 (the flat outskirts). mjlab's PPO play.py uses
    # play=True, whose play_env_cfg adds a randomize_terrain reset event that drops each env on
    # a random sub-terrain cell (row=difficulty, col=type) -> the robot lands on the actual
    # obstacles, and the viewer's Reset button re-rolls it. Force play here for parity.
    # Opt out with VIEW_PLAY=0 to watch the raw training terrain instead.
    if os.environ.get("VIEW_PLAY", "1") == "0":
        return
    import mjlab.tasks.registry as reg

    orig_load_env_cfg = reg.load_env_cfg

    def load_env_cfg(task_name, play=False):
        return orig_load_env_cfg(task_name, play=True)

    reg.load_env_cfg = load_env_cfg


# The velocity-GUI patch is the repository's shared one (scripts/viewers/shared.py),
# imported rather than copied. Sliders-only TeleopCfg: no teleop hotkeys, no lateral
# unlock, so the safe_rl eval keeps the controls it always had.
sys.path.insert(0, "/workspace/scripts")
from viewers.shared import TeleopCfg, _patch_velocity_gui

_patch_velocity_gui(TeleopCfg(lin_x=1.0, ang_z=1.0, lateral_max=0.0, hotkeys=False))
_patch_viewer_unpack_obs()
_patch_play_env_cfg()

sys.argv = [
    "unitree_mjlab.py", os.environ["EVAL_TASK"],
    "--checkpoint", os.environ["EVAL_CKPT"],
    "--train_cfg", out,
    "--viewer", "viser",
    "--num_envs", os.environ["EVAL_NUM_ENVS"],
    "--device", "cuda:0",
]
runpy.run_path("/workspace/safe_rl/scripts/eval/unitree_mjlab.py", run_name="__main__")
"""

USAGE = """pass one of:
  --alias <family>-spec          view a live karam_specialists expert (view.py --family)
  --alias <family>-ft|teacher-v2 replay a retired wave_transfer checkpoint via play.py
  --alias flat|rough|pyramid|inverted[-pyramid]
                                 replay the newest local PPO run via play.py
  --alias <terrain>-<algo>       replay the newest safe_rl run, e.g. flat-reppo, rough-p3o
  --task <mjlab-Task-Id> --ckpt <checkpoint> [--algo ppo|safe]
"""


def _newest_run_dir(root: Path, pattern: str, *, deep: bool = False) -> Path | None:
    """Newest directory under `root` matching `pattern` (by mtime), or None.

    safe_rl nests experiments, so its shortcuts search deep; the rsl_rl
    shortcuts only look one level down.
    """
    if not root.is_dir():
        return None
    it = root.rglob(pattern) if deep else root.glob(pattern)
    candidates = [p for p in it if p.is_dir()]
    return max(candidates, key=lambda p: p.stat().st_mtime) if candidates else None


def _latest_checkpoint(run_dir: Path) -> Path | None:
    """Highest-numbered model_<N>.pt in a run dir."""
    candidates = [
        p for p in run_dir.glob("model_*.pt") if p.stem[len("model_") :].isdigit()
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda p: int(p.stem[len("model_") :]))


def _terrain_task(terrain: str) -> str:
    return {
        "flat": "Unitree-G1-Flat",
        "rough": "Unitree-G1-Rough",
        "pyramid": "Unitree-G1-Pyramid",
        "inverted": "Unitree-G1-Inverted-Pyramid",
        "inverted-pyramid": "Unitree-G1-Inverted-Pyramid",
    }[terrain]


def _resolve_alias_checkpoint(alias: str, manifest: str):
    """sha256-verified alias resolution from ppo_router_demo (fails closed)."""
    from scaldp.playback.ppo_router_demo import verify_alias_checkpoint

    manifest_path = REPO / manifest
    if not manifest_path.is_file():
        raise SystemExit(f"Artifact manifest not found: {manifest_path}")
    return verify_alias_checkpoint(manifest_path, REPO, alias)


def _warp_cache() -> str:
    return os.environ.get("WARP_CACHE", str(REPO / ".cache" / "warp"))


def _spec_podman_args(family: str, task: str, args: Any) -> list[str]:
    """view.py --family <family> in a whole-repo mount: the live-specialist shape.

    Whole-repo (not just the submodule) because view.py imports trudi/, and the
    checkpoints are read from the robot's artifact directory, bound read-only on
    top of it.
    """
    # R9 retained: scaldp.supervision.manifests.load_manifest,
    # scaldp.supervision.manifests.teacher_manifest_for only. Playback may read and verify this
    # manifest only. Never load a teacher, trainer or managed evaluator through this reader edge, or
    # import runs lifecycle.
    from scaldp.supervision.manifests import load_manifest, teacher_manifest_for
    from scaldp.tasks import get_task_spec

    manifest = load_manifest(REPO / teacher_manifest_for(get_task_spec(task).robot))
    artifact_root = manifest["artifact_root"]
    return [
        "--rm",
        "-it",
        "--device",
        "nvidia.com/gpu=all",
        "--ipc=host",
        "-p",
        f"{args.host_port}:8080",
        "-v",
        f"{REPO}:/workspace",
        "-v",
        f"{REPO}/{artifact_root}:/workspace/{artifact_root}:ro",
        "-v",
        f"{_warp_cache()}:/root/.cache/warp",
        "-e",
        "MUJOCO_GL=egl",
        "-e",
        "PYTHONPATH=/workspace/src:/workspace:/workspace/unitree_rl_mjlab",
        "-w",
        "/workspace",
        os.environ.get("IMAGE", "unitree-rl-mjlab:latest"),
        "python",
        "-u",
        "scripts/view.py",
        "--family",
        family,
        "--task",
        task,
        "--port",
        "8080",
    ]


def _play_podman_args(
    task: str, container_checkpoint: str, args: Any, *, trudi_artifacts: bool
) -> list[str]:
    """play.py in the sim container; trudi_artifacts adds the retired-set bind."""
    podman_args = [
        "--rm",
        "-it",
        "--device",
        "nvidia.com/gpu=all",
        "--ipc=host",
        "-p",
        f"{args.host_port}:8080",
        "-v",
        f"{REPO}/unitree_rl_mjlab:/workspace/unitree_rl_mjlab",
        "-v",
        f"{REPO}/safe_rl:/workspace/safe_rl",
        "-v",
        f"{REPO}/scripts:/workspace/scripts",
        "-v",
        f"{REPO}/configs:/workspace/configs",
        "-v",
        f"{REPO}/logs:/workspace/unitree_rl_mjlab/logs",
    ]
    if trudi_artifacts:
        podman_args += [
            "-v",
            f"{REPO}/artifacts/trudi:/workspace/unitree_rl_mjlab/artifacts/trudi:ro",
        ]
    podman_args += [
        "-v",
        f"{_warp_cache()}:/root/.cache/warp",
        "-e",
        "MUJOCO_GL=egl",
        "-e",
        "PYTHONPATH=/workspace/safe_rl:/workspace/unitree_rl_mjlab",
        "-e",
        "UNITREE_RL_MJLAB_PATH=/workspace/unitree_rl_mjlab",
        "-w",
        "/workspace/unitree_rl_mjlab",
        os.environ.get("IMAGE", "unitree-rl-mjlab:latest"),
        "python",
        "scripts/play.py",
        task,
        f"--checkpoint_file={container_checkpoint}",
        "--viewer=viser",
        f"--num_envs={args.num_envs if args.num_envs is not None else 1}",
        *args.play_args,
    ]
    return podman_args


def _safe_podman_args(
    task: str, checkpoint: str, safe_cfg: str, args: Any
) -> list[str]:
    return [
        "--rm",
        "-it",
        "--device",
        "nvidia.com/gpu=all",
        "--ipc=host",
        "-p",
        f"{args.host_port}:8080",
        "-v",
        f"{REPO}/unitree_rl_mjlab:/workspace/unitree_rl_mjlab",
        "-v",
        f"{REPO}/safe_rl:/workspace/safe_rl",
        "-v",
        f"{REPO}/scripts:/workspace/scripts",
        "-v",
        f"{REPO}/src:/workspace/src:ro",
        "-v",
        f"{REPO}/configs:/workspace/configs",
        "-v",
        f"{REPO}/logs:/workspace/unitree_rl_mjlab/logs",
        "-v",
        f"{_warp_cache()}:/root/.cache/warp",
        "-e",
        "MUJOCO_GL=egl",
        "-e",
        "PYTHONPATH=/workspace/safe_rl:/workspace/unitree_rl_mjlab",
        "-e",
        "UNITREE_RL_MJLAB_PATH=/workspace/unitree_rl_mjlab",
        "-e",
        f"EVAL_TASK={task}",
        "-e",
        f"EVAL_CKPT={checkpoint}",
        "-e",
        f"EVAL_CFG=/workspace/{safe_cfg}",
        "-e",
        f"EVAL_NUM_ENVS={args.num_envs if args.num_envs is not None else 1}",
        "-w",
        "/workspace/unitree_rl_mjlab",
        os.environ.get("IMAGE", "unitree-rl-mjlab:latest"),
        "python",
        "-c",
        SAFE_LAUNCH_PY,
    ]


def _detect_safe_config(checkpoint: str, args: Any) -> str:
    if args.train_cfg:
        return args.train_cfg
    for token, config in SAFE_CONFIG_BY_TOKEN:
        if token in checkpoint:
            return config
    raise SystemExit(
        f"Could not determine the safe_rl algorithm config from: {checkpoint}\n"
        "Set --train-cfg=configs/safe_rl/<algo>.yaml explicitly."
    )


def _resolve_local_run(args: Any, alias: str) -> tuple[str, Path]:
    """Alias -> (task, checkpoint), newest g1_velocity run, highest checkpoint."""
    terrain = "inverted-pyramid" if alias in ("inverted", "inverted-pyramid") else alias
    task = _terrain_task(alias)
    run_dir = _newest_run_dir(
        REPO / "logs" / "rsl_rl" / "g1_velocity", f"*_{terrain}-ppo-lateral0"
    )
    if args.ckpt:
        return task, Path(args.ckpt)
    if run_dir is None:
        raise SystemExit(
            f"No local run directory found for alias '{alias}'.\n"
            "Sync runs first with: scripts/sync_runs.sh rsl_rl"
        )
    checkpoint = _latest_checkpoint(run_dir)
    if checkpoint is None:
        raise SystemExit(f"No model_*.pt checkpoint in: {run_dir}")
    return task, checkpoint


def _main_alias(args: Any, alias: str) -> None:
    from scaldp.playback.ppo_router_demo import LEGACY_ALIASES, SPECIALIST_ALIASES

    if alias in SPECIALIST_ALIASES:
        if args.ckpt:
            raise SystemExit(
                f"Checkpoint override is not allowed for manifest-owned alias '{alias}'."
            )
        from scaldp.playback.adapters.ppo import resolve_robot, specialist_record

        # R9 retained: scaldp.supervision.manifests.verify_record only. Playback may read and verify
        # this manifest only. Never load a teacher, trainer or managed evaluator through this reader
        # edge, or import runs lifecycle.
        from scaldp.supervision.manifests import verify_record
        from scaldp.playback.ppo_router_demo import PpoAlias

        robot = resolve_robot(args)
        record = specialist_record(robot, alias.removesuffix("-spec"), REPO)
        if args.task and args.task != record.task_id:
            raise SystemExit(
                f"specialist task mismatch: {args.task} != {record.task_id}"
            )
        verify_record(record, REPO)
        resolved = PpoAlias(
            alias=alias,
            role="specialist",
            family=record.family,
            task_id=record.task_id,
            checkpoint=record.relative_path,
            sha256=record.sha256,
            container_checkpoint=record.container_checkpoint,
        )
        print(f"Verified SHA-256: {resolved.sha256}")
        print(f"Task:       {resolved.task_id}")
        print(f"Checkpoint: {resolved.relative_checkpoint}")
        print(f"Container checkpoint: {resolved.container_checkpoint}")
        print(f"URL:        http://localhost:{args.host_port}")
        podman_args = _spec_podman_args(
            alias.removesuffix("-spec"), resolved.task_id, args
        )
    elif alias in LEGACY_ALIASES:
        if args.ckpt:
            raise SystemExit(
                f"Checkpoint override is not allowed for manifest-owned alias '{alias}'."
            )
        resolved = _resolve_alias_checkpoint(alias, RETIRED_MANIFEST)
        print(f"Verified SHA-256: {resolved.sha256}")
        print(f"Task:       {resolved.task_id}")
        print(f"Checkpoint: {resolved.relative_checkpoint}")
        print(f"Container checkpoint: {resolved.container_checkpoint}")
        print(f"URL:        http://localhost:{args.host_port}")
        podman_args = _play_podman_args(
            resolved.task_id, resolved.container_checkpoint, args, trudi_artifacts=True
        )
    elif alias in ("flat", "rough", "pyramid", "inverted", "inverted-pyramid"):
        task, checkpoint = _resolve_local_run(args, alias)
        container_checkpoint = _container_relative(checkpoint)
        print(f"Task:       {task}")
        print(f"Checkpoint: {container_checkpoint}")
        print(f"Container checkpoint: {container_checkpoint}")
        print(f"URL:        http://localhost:{args.host_port}")
        podman_args = _play_podman_args(
            task, container_checkpoint, args, trudi_artifacts=False
        )
    else:
        safe = _split_safe_alias(alias)
        if safe is None:
            raise SystemExit(
                f"Unknown alias: {alias}\n"
                "Live specialists:  stairs-spec, slopes-spec, rough-spec, waves-spec\n"
                "Local run aliases: flat, rough, pyramid, inverted-pyramid\n"
                "Retired (wave_transfer): stairs-ft, slopes-ft, roughonly-ft, waves-ft, teacher-v2\n"
                "safe_rl aliases:   <terrain>-<algo>  e.g. flat-reppo, rough-p3o, flat-fastsac\n"
                "Or pass: --task <mjlab-Task-Id> --ckpt <checkpoint-path>"
            )
        terrain, algo = safe
        run_dir = _newest_run_dir(
            REPO / "logs" / "safe_rl", f"*_{terrain}-{algo}*", deep=True
        )
        if run_dir is None:
            raise SystemExit(
                f"No local run directory found for alias '{alias}'.\n"
                "Sync runs first with: scripts/sync_runs.sh"
            )
        checkpoint = _latest_checkpoint(run_dir)
        if checkpoint is None:
            raise SystemExit(f"No model_*.pt checkpoint in: {run_dir}")
        task = _terrain_task(terrain)
        # P3O trains on the -Safe task variant; its run dir lives under the
        # g1_velocity_safe experiment.
        if str(run_dir).endswith("_safe"):
            task = f"{task}-Safe"
        checkpoint = _container_relative(checkpoint)
        safe_cfg = _detect_safe_config(checkpoint, args)
        print(f"Task:       {task}")
        print(f"Framework:  safe")
        print(f"Config:     {safe_cfg}")
        print(f"Checkpoint: {checkpoint}")
        print(f"URL:        http://localhost:{args.host_port}")
        podman_args = _safe_podman_args(task, checkpoint, safe_cfg, args)

    _finish(args, podman_args)


def _split_safe_alias(alias: str) -> tuple[str, str] | None:
    """'<terrain>-<algo>' -> (terrain, algo), terrain longest-first."""
    for terrain in SAFE_TERRAINS:
        if alias.startswith(f"{terrain}-") and len(alias) > len(terrain) + 1:
            return terrain, alias[len(terrain) + 1 :]
    return None


def _container_relative(checkpoint: Path | str) -> str:
    text = str(checkpoint)
    prefix = str(REPO) + "/"
    return text[len(prefix) :] if text.startswith(prefix) else text


def _main_explicit(args: Any, checkpoint: str) -> None:
    framework = args.algo or os.environ.get("ALGO") or ""
    if not framework:
        if "/safe_rl/" in checkpoint or checkpoint.startswith("safe_rl/"):
            framework = "safe"
        elif "/rsl_rl/" in checkpoint or checkpoint.startswith("rsl_rl/"):
            framework = "ppo"
        else:
            raise SystemExit(
                f"Cannot infer framework from checkpoint path: {checkpoint}\n"
                "Force it with --algo ppo or --algo safe."
            )
    if framework == "safe":
        safe_cfg = _detect_safe_config(checkpoint, args)
        print(f"Task:       {args.task}")
        print(f"Framework:  safe")
        print(f"Config:     {safe_cfg}")
        print(f"Checkpoint: {checkpoint}")
        print(f"URL:        http://localhost:{args.host_port}")
        podman_args = _safe_podman_args(args.task, checkpoint, safe_cfg, args)
    else:
        print(f"Task:       {args.task}")
        print(f"Framework:  ppo")
        print(f"Config:     (mjlab task registry)")
        print(f"Checkpoint: {checkpoint}")
        print(f"URL:        http://localhost:{args.host_port}")
        podman_args = _play_podman_args(
            args.task, checkpoint, args, trudi_artifacts=False
        )

    _finish(args, podman_args)


def _finish(args: Any, podman_args: list[str]) -> None:
    os.makedirs(_warp_cache(), exist_ok=True)
    if args.dry_run or os.environ.get("DRY_RUN") == "1":
        print("Image:      " + os.environ.get("IMAGE", "unitree-rl-mjlab:latest"))
        print("DRY_RUN:    podman launch skipped")
        return
    # exec: this process's job ends here, like the shell's `exec podman run`.
    os.execvp("podman", ["podman", "run", *podman_args])


def main(args: Any) -> None:
    if getattr(args, "robot", None) is not None:
        from scaldp.playback.ppo_router_demo import SPECIALIST_ALIASES

        if args.alias not in SPECIALIST_ALIASES:
            raise SystemExit("--robot is supported only for rsl *-spec aliases")
    if not shutil.which("podman"):
        print(
            "[view] podman not found on PATH; the rsl family launches containers",
            file=sys.stderr,
        )
        raise SystemExit(1)
    checkpoint = args.ckpt
    if checkpoint and not (Path(checkpoint).is_file() or (REPO / checkpoint).is_file()):
        raise SystemExit(f"Checkpoint not found: {checkpoint}")
    if args.alias:
        _main_alias(args, args.alias)
    elif args.task and checkpoint:
        _main_explicit(args, _container_relative(checkpoint))
    else:
        raise SystemExit(USAGE)
