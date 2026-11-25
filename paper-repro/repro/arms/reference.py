"""The reference arm: the vendored upstream trainer, run unmodified.

This is the exact invocation I ran by hand during P3, with the hand-typed hydra
overrides replaced by a plan the recipe computes. Nothing in the vendored tree is
edited; every difference from upstream defaults is an override listed here.

Why this trainer and this config: docs/P0-reference-arm-lineage.md.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

from ..recipe import Plan

# The trainer PRINTS the SDE eval ("Eval return: ...") and only sends the
# deterministic ODE eval to wandb as eval/episode_return_ode_100. The paper's
# reported metric is the ODE one (section 4.4), so stdout is the wrong source and
# scraping it would silently label an SDE number as ODE. We take the run id from the
# banner instead and pull the ODE series from wandb after the run.
RUN_URL = re.compile(r"View run at\s+(?P<url>\S+/runs/(?P<id>[A-Za-z0-9]+))")

SUBDIR = Path(__file__).resolve().parents[2]
VENDOR = SUBDIR / "vendor" / "trudi-b564c531"
TRAINER = "src/torchrl/reppo_dime_rev_kl.py"
CONFIG_NAME = "reppo_dime_torch"

WANDB_ENTITY = "chrismitschmiss"
WANDB_PROJECT = "paper-repro-trudi-base"


# Which hydra env group each backend selects. Upstream ships mjx_dmc; mjlab is ours,
# added by patches/0002 (the wrapper and the make_envs branch) and 0003 (this config
# group). Before 0003 existed there was a branch no config could reach, which is why
# all five Ant-Flat reference cells of campaign 6726574 failed in 66 seconds.
ENV_GROUP = {"mjx": "mjx_dmc", "mjlab": "mjlab"}


def run_dir_for(plan: Plan) -> Path:
    """Where this cell's artefacts go. Shared by build_command and run()."""
    return SUBDIR / "runs" / plan.task.name / "reference" / f"seed{plan.seed}"


def build_command(plan: Plan, *, run_name: str, tags: list[str], wandb_mode: str) -> list[str]:
    group = ENV_GROUP.get(plan.task.backend)
    if group is None:
        raise NotImplementedError(
            f"the reference arm has no {plan.task.backend!r} backend. Upstream "
            "src/torchrl/envs.py::make_envs handles humanoid_bench, isaaclab, mjx and "
            f"maniskill; paper-repro adds mjlab. Known here: {sorted(ENV_GROUP)}."
        )
    return [
        sys.executable,
        TRAINER,
        f"--config-name={CONFIG_NAME}",
        f"env={group}",
        f"env.name={plan.task.upstream_env}",
        # The registry owns the critic support, for both arms. The env group carries
        # working defaults so the config is valid on its own; passing them explicitly
        # here is what stops the two files drifting into two different runs.
        f"env.vmin={plan.task.vmin}",
        f"env.vmax={plan.task.vmax}",
        f"hyperparameters.num_envs={plan.num_envs}",
        f"hyperparameters.num_steps={plan.num_steps}",
        f"hyperparameters.total_time_steps={plan.total_steps}",
        f"hyperparameters.num_eval={plan.num_eval}",
        # Video is built into the upstream trainer and logs to wandb as `render_video`;
        # it is simply off by default (render_interval: 0). No patch needed.
        f"hyperparameters.render_interval={plan.render_interval}",
        f"hyperparameters.gamma={plan.task.gamma}",
        f"seed={plan.seed}",
        f"name={run_name}",
        f"tags=[{','.join(tags)}]",
        f"wandb.mode={wandb_mode}",
        f"wandb.entity={WANDB_ENTITY}",
        f"wandb.project={WANDB_PROJECT}",
        # Campaign 6726574 saved no model on EITHER arm. Upstream ships
        # `save_final_checkpoint: false` (config/reppo_dime_torch.yaml:156) and this arm
        # passed no override, so 80 cells produced a scalar series and nothing that can
        # be re-evaluated, re-rendered or inspected afterwards. Same-seed episodes are
        # not reproducible across processes, so those 80 policies cannot be recovered by
        # re-running: they are gone. One final save costs a few minutes of disk.
        "save_final_checkpoint=true",
        # Upstream defaults `checkpoint_dir` to ./checkpoints RELATIVE TO THE VENDOR
        # TREE, which is outside $LOGS and shared by every concurrent array cell. Point
        # it at the cell's own run directory instead.
        f"checkpoint_dir={run_dir_for(plan)}",
    ]


def run(plan: Plan, *, run_name: str, tags: list[str], wandb_mode: str, dry_run: bool = False) -> int:
    if not VENDOR.exists():
        raise SystemExit(f"vendor tree missing: {VENDOR}\nRun: make vendor")

    command = build_command(plan, run_name=run_name, tags=tags, wandb_mode=wandb_mode)

    # `python src/torchrl/x.py` puts src/torchrl on sys.path, not the repo root, so
    # `import src.torchrl` fails without this.
    # PYTHONUNBUFFERED because the child writes into a pipe: its own stdout would
    # otherwise be block-buffered and the "Eval return:" lines would arrive in one
    # lump at exit, while tqdm's stderr writes stream through and make the run look
    # like it is evaluating nothing.
    # MUJOCO_GL only where something actually renders. MJX rendering needs a GL
    # backend and EGL is the one that works headless -- campaign 6726574 proved it on
    # the compute nodes, 4 clips per cell on all 35 successful reference runs. mjlab
    # runs on warp and needs no GL at all, and forcing EGL there is what killed
    # `import mujoco` under the sif (commit 6376a22), so inherit the launcher's empty
    # value instead of overriding it.
    overrides = {"PYTHONPATH": str(VENDOR), "PYTHONUNBUFFERED": "1"}
    if plan.task.backend == "mjx":
        overrides["MUJOCO_GL"] = "egl"
    env = dict(os.environ, **overrides)

    print(f"cd {VENDOR}")
    print("PYTHONPATH=. \\\n  " + " \\\n  ".join(command))
    if dry_run:
        return 0

    # The upstream trainer writes no eval JSON. Rather than patch its logging, tee
    # stdout to catch the wandb run id, then pull the ODE eval series from wandb after
    # the run and write records in the SAME schema our arm writes.
    run_dir = run_dir_for(plan)
    run_dir.mkdir(parents=True, exist_ok=True)

    process = subprocess.Popen(
        command, cwd=VENDOR, env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    assert process.stdout is not None
    run_id = None
    for line in process.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        match = RUN_URL.search(line)
        if match and run_id is None:
            run_id = match.group("id")
    code = process.wait()

    if code == 0:
        written = harvest_eval_series(plan, run_id, run_dir, wandb_mode)
        print(f"wrote {written} eval record(s) to {run_dir}")
    return code


def harvest_eval_series(plan: Plan, run_id: str | None, run_dir: Path, wandb_mode: str) -> int:
    """Pull eval/episode_return_ode_100 from the finished wandb run."""
    if wandb_mode != "online" or run_id is None:
        print(
            "WARNING  no eval JSON written: the ODE metric lives only in wandb and this "
            f"run was {wandb_mode!r} (run id {run_id!r}). Re-run with WANDB=online, or "
            "sync the offline run before comparing.",
            file=sys.stderr,
        )
        return 0

    import time

    import wandb

    api = wandb.Api()
    # len(eval_iterations), not plan.num_eval: upstream's integer division means the
    # count that actually fires is often lower, and polling for a number that can never
    # arrive would just burn three minutes on every cell.
    expected = len(plan.eval_iterations)

    # The trainer's last rows may still be uploading when the process exits, so a
    # single fetch silently returns a partial series and the comparison then runs on
    # whatever happened to arrive. Poll until the expected count is there.
    rows: list = []
    deadline = time.time() + 180
    while time.time() < deadline:
        run = api.run(f"{WANDB_ENTITY}/{WANDB_PROJECT}/{run_id}")
        rows = [
            row
            for row in run.history(keys=["eval/episode_return_ode_100"], pandas=False, samples=10_000)
            if row.get("eval/episode_return_ode_100") is not None
        ]
        if len(rows) >= expected:
            break
        time.sleep(10)

    if len(rows) < expected:
        print(
            f"WARNING  harvested {len(rows)} of {expected} expected eval points from "
            f"wandb run {run_id}. The comparison will run on a partial series.",
            file=sys.stderr,
        )

    written = 0
    for row in rows:
        value = row.get("eval/episode_return_ode_100")
        if value is None:
            continue
        steps = int(row["_step"])
        record = {
            "step": steps,
            "seed": plan.seed,
            "arm": "reference",
            "task": plan.task.name,
            "vendor_commit": "b564c531575be7149a88a31f520f798bd32b3118",
            "wandb_run": run_id,
            "episode_return_ode_100": float(value),
            # None, not 0.0: the length key is not part of the fetch, and writing a
            # zero would state a wrong number rather than an absent one.
            "episode_length": None,
            "num_episodes": plan.num_envs,
            "sampler": "ode",
            "ode_coef": 1.0,
        }
        (run_dir / f"eval_{steps}.json").write_text(json.dumps(record, indent=2))
        written += 1
    return written
