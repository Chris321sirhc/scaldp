"""Shared fixtures and helpers for the analysis-runner acceptance suite.

Host-light by design: this module imports only the standard library. Tests
that need numpy/matplotlib/pyyaml gate themselves with REQUIRES_FULL_ENV.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Appended, not prepended: the mirrored test packages (tests/trudi/ and friends)
# must win the import name against the same-named source trees. This module runs
# before them and used to poison sys.path[0] on its way to a later failure.
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
    sys.path.insert(0, str(ROOT / "src"))

# The worktree lives at <scaldp>/.slim/worktrees/analysis-runner; the main
# checkout (READ-ONLY for logs/ and docs/) is three levels up.
MAIN_CHECKOUT = ROOT.parents[2]
SCRIPT = ROOT / "scripts" / "run_report.py"
PLOT_EVAL = ROOT / "scripts" / "plot_eval_curves.py"
PLOT_COMPARISON = ROOT / "scripts" / "plot_run_comparison.py"
READOUT_DIR = MAIN_CHECKOUT / "docs" / "current" / "term-size-readout-2026-09-16"

_MISSING = [
    name
    for name in ("numpy", "matplotlib", "yaml")
    if importlib.util.find_spec(name) is None
]
REQUIRES_FULL_ENV = unittest.skipIf(
    _MISSING,
    "needs numpy/matplotlib/pyyaml; run under "
    "`uv run --with matplotlib --with numpy --with pyyaml python -m unittest ...`",
)

# ---------------------------------------------------------------------------
# Synthetic fixtures
# ---------------------------------------------------------------------------

G1_JOINTS = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]
assert len(G1_JOINTS) == 29

ANT_JOINTS = [
    "front_left_hip_joint",
    "front_left_ankle_joint",
    "front_right_hip_joint",
    "front_right_ankle_joint",
    "back_left_hip_joint",
    "back_left_ankle_joint",
    "back_right_hip_joint",
    "back_right_ankle_joint",
]
assert len(ANT_JOINTS) == 8

G1_TRANSITIONS = (5_000_000, 10_000_000, 15_000_000)

G1_META = {
    "env_profile": "g1_velocity",
    "policy_profile": "canonical_reverse_base",
    "state": "terminal",
    "task_id": "Unitree-G1-Stairs",
}
ANT_META = {
    "env_profile": "ant_flat",
    "policy_profile": "ppo_reference",
    "state": "terminal",
    "task_id": "Ant-Flat",
}


def g1_trainer_row(t: int) -> dict:
    """One action-matching-style trainer row; per-step terms are
    pose +0.30, action_rate_l2 -0.20, is_terminated -0.05 after the
    episode_sum * 20 s / episode_length_mean conversion."""
    return {
        "transitions": t,
        "task_reward_mean": 1.0 + t / 1e7,
        "matching_penalty_mean": 0.1,
        "shaped_reward_mean": 0.9 + t / 1e7,
        "task_episode_return_mean": 200.0 + 20.0 * (t / 1e7),
        "episode_return_mean": 180.0 + 20.0 * (t / 1e7),
        "episode_length_mean": 500.0,
        "env/Episode_Reward/pose": 0.30,
        "env/Episode_Reward/action_rate_l2": -0.20,
        "env/Episode_Reward/is_terminated": -0.05,
        "family/stairs/penalty_mean": 0.08,
        "mean_q": 2.0,
        "policy_entropy": 1.5,
    }


def ant_trainer_row(t: int) -> dict:
    return {
        "transitions": t,
        "task_reward_mean": 2.0 + t / 1e7,
        "matching_penalty_mean": 0.0,
        "shaped_reward_mean": 2.0 + t / 1e7,
        "task_episode_return_mean": 100.0 + 10.0 * (t / 1e7),
        "episode_return_mean": 100.0 + 10.0 * (t / 1e7),
        "episode_length_mean": 200.0,
        "env/Episode_Reward/forward": 0.40,
        "env/Episode_Reward/control_cost": -0.10,
        "mean_q": 3.0,
        "policy_entropy": 2.0,
    }


def write_trainer_out(
    run_dir: Path, rows: list[dict], name: str = "training.out"
) -> Path:
    banner = "".join(f"[preflight] line {i} — scheduler chatter\n" for i in range(3))
    body = "".join(json.dumps(row) + "\n" for row in rows)
    path = run_dir / name
    path.write_text(banner + body, encoding="utf-8")
    return path


def g1_eval_payload(
    t: int, *, episodes: int = 100, detail: bool = False, **overrides
) -> dict:
    payload = {
        "transitions": t,
        "episodes": episodes,
        "return_mean": 10.0 + t / 1e7,
        "return_std": 1.0,
        "episode_length_mean": 500.0,
        "episode_length_max": 1000,
        "fall_rate": 0.05,
        "terminated_fraction": 0.05,
        "velocity_tracking_error_mean": 0.35,
        "velocity_tracking_error_yaw_mean": 0.12,
    }
    payload.update(overrides)
    if detail:
        payload["episodes_detail"] = {
            "env_id": list(range(episodes)),
            "return": [10.0 + 0.1 * i for i in range(episodes)],
            "length": [500 + (i % 7) * 10 for i in range(episodes)],
            "velocity_error_xy": [0.3 + 0.01 * (i % 5) for i in range(episodes)],
            "fell": [i % 20 == 0 for i in range(episodes)],
        }
    return payload


def prefixed_eval_payload(
    t: int, condition: str = "play_headline", *, detail: bool = False, **overrides
) -> dict:
    flat = g1_eval_payload(t, detail=False, **overrides)
    payload = {f"{condition}/{key}": value for key, value in flat.items()}
    if detail:
        payload[f"{condition}/episodes_detail"] = g1_eval_payload(t, detail=True)[
            "episodes_detail"
        ]
    return payload


def monitor_payload(t: int = 20) -> dict:
    source = [[0] * 20 for _ in range(10)]
    sampled = [[0] * 20 for _ in range(10)]
    source[0][0] = 4
    sampled[0][0] = 100
    return {
        "schema_version": "trudi-monitor-current/v1",
        "evidence_role": "monitoring_only",
        "transitions": t,
        "source": {
            "kind": "live_training_terrain_snapshot",
            "grid_shape": [10, 20],
            "num_envs": 4,
        },
        "terrain_generator_curriculum": True,
        "terrain_level_updates": False,
        "population": 100,
        "sampler": "ode",
        "allocation_rule": "largest_remainder_floor_then_fractional_remainder_seeded_ties",
        "episode_sampling": {
            "rule": "one_episode_per_env",
            "num_envs": 100,
            "length_bias": "none",
        },
        "sampled_pairs": [[0, 0]] * 100,
        "source_occupancy": source,
        "sampled_occupancy": sampled,
    }


def stratified_payload(
    t: int, family: str = "stairs", row_index: int = 2, **overrides
) -> dict:
    row = {
        "transitions": t,
        "terrain_family": family,
        "terrain_row": row_index,
        "return_mean": 5.0 + t / 1e7,
        "episode_length_mean": 400.0,
        "fall_rate": 0.1,
    }
    row.update(overrides)
    return {"transitions": t, "stratified_v2": {"rows": [row]}}


def action_cell(
    joints: list[str],
    *,
    policy_kind: str = "ctrudi",
    clip: float | None = 1.0,
    over_clip: float | None = 0.0,
    targets: bool = False,
    samples: int = 0,
    transitions: int = 15_000_000,
    task_id: str = "Unitree-G1-Stairs",
) -> dict:
    stats: dict = {
        "per_joint": [
            {
                "joint": name,
                "mean": -0.05 + 0.01 * index,
                "std": 0.2,
                "p50": -0.05 + 0.01 * index,
                "p95": 0.3,
                **(
                    {"sample": [-0.3 + 0.1 * k for k in range(samples)]}
                    if samples
                    else {}
                ),
            }
            for index, name in enumerate(joints)
        ]
    }
    if clip is not None:
        stats["clip"] = clip
    if over_clip is not None:
        stats["fraction_dimsteps_over_clip"] = over_clip
    if targets:
        stats["per_joint_target"] = [
            {
                "joint": name,
                "mean": 0.05 * index,
                "std": 0.1,
                "p50": 0.05 * index,
                "p95": 0.2,
            }
            for index, name in enumerate(joints)
        ]
    return {
        "action_statistics": stats,
        "policy_kind": policy_kind,
        "transitions": transitions,
        "task_id": task_id,
        "units": "rad",
    }


def make_g1_run(
    root: Path, name: str = "g1-a", *, samples: int = 6, detail: bool = True
) -> Path:
    """A COMPLETE synthetic G1 run: trainer log, flat evals, action cell."""
    run = root / name
    run.mkdir(parents=True)
    write_trainer_out(run, [g1_trainer_row(t) for t in G1_TRANSITIONS])
    for t in G1_TRANSITIONS:
        (run / f"evaluation_{t}.json").write_text(
            json.dumps(g1_eval_payload(t, detail=(detail and t == G1_TRANSITIONS[-1])))
            + "\n",
            encoding="utf-8",
        )
    (run / "action_cell.json").write_text(
        json.dumps(action_cell(G1_JOINTS, samples=samples)) + "\n", encoding="utf-8"
    )
    return run


def make_ant_run(root: Path, name: str = "ant-a") -> Path:
    """A COMPLETE synthetic Ant-Flat run with its own typed 8-joint assets."""
    run = root / name
    run.mkdir(parents=True)
    write_trainer_out(run, [ant_trainer_row(t) for t in G1_TRANSITIONS])
    for t in G1_TRANSITIONS:
        (run / f"evaluation_{t}.json").write_text(
            json.dumps(g1_eval_payload(t, return_mean=4.0 + t / 1e7)) + "\n",
            encoding="utf-8",
        )
    (run / "action_cell.json").write_text(
        json.dumps(
            action_cell(ANT_JOINTS, policy_kind="ppo_reference", task_id="Ant-Flat")
        )
        + "\n",
        encoding="utf-8",
    )
    return run


# ---------------------------------------------------------------------------
# Manifests and CLI
# ---------------------------------------------------------------------------


def trainer_source(
    path: str = "training.out", sid: str = "trainer-log", **extra
) -> dict:
    source = {
        "id": sid,
        "kind": "trainer_log",
        "path": path,
        "condition": None,
        "schema": "jsonl",
        "axis_mapping": {"x": "transitions"},
    }
    source.update(extra)
    return source


def eval_source(
    path: str,
    sid: str,
    *,
    condition: str | None = None,
    schema: str = "native_trudi_runner",
    **extra,
) -> dict:
    source = {
        "id": sid,
        "kind": "eval_json",
        "path": path,
        "condition": condition,
        "schema": schema,
        "axis_mapping": {"x": "transitions"},
    }
    source.update(extra)
    return source


def action_source(
    path: str = "action_cell.json", sid: str = "action-probe", **extra
) -> dict:
    source = {
        "id": sid,
        "kind": "action_probe",
        "path": path,
        "condition": None,
        "schema": "action_probe_cell_v1",
        "axis_mapping": {},
    }
    source.update(extra)
    return source


def wandb_source(
    path: str,
    sid: str = "wandb-metrics",
    *,
    input_root: str | None = None,
    remote: str | None = None,
    schema: str = "wandb_export_rows_v1",
    **extra,
) -> dict:
    source = {
        "id": sid,
        "kind": "wandb_export",
        "path": path,
        "condition": None,
        "schema": schema,
        "axis_mapping": {"x": "transitions"},
    }
    if input_root is not None:
        source["input_root"] = input_root
    if remote is not None:
        source["remote"] = remote
    source.update(extra)
    return source


def run_record(
    run_dir,
    run_id: str,
    sources: list[dict],
    *,
    meta: dict | None = None,
    label: str | None = None,
    **overrides,
) -> dict:
    record = {
        "schema_version": "analysis-run/v1",
        "id": run_id,
        "run_dir": str(run_dir),
        "label": label or run_id,
        "sources": sources,
    }
    record.update(meta or G1_META)
    record.update(overrides)
    return record


def write_manifest(
    temp: Path,
    runs: list[dict],
    input_roots: dict | None = None,
    name: str = "selection.json",
) -> Path:
    payload: dict = {"schema_version": "analysis-runs/v1", "runs": runs}
    if input_roots is not None:
        payload["input_roots"] = input_roots
    path = temp / name
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def run_cli(*args, cwd=None, env=None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *[str(a) for a in args]],
        capture_output=True,
        text=True,
        cwd=cwd,
        env=env,
    )


def run_python(
    code: str, *args: str, cwd=None, env=None
) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", code, *[str(a) for a in args]],
        capture_output=True,
        text=True,
        cwd=cwd,
        env=env,
    )


def artifact_path(
    output: Path,
    analysis: str,
    run_id: str | None,
    condition: str | None,
    artifact_id: str,
    ext: str,
) -> Path:
    from scaldp.analysis.export import stable_name

    folder = "figures" if ext in ("png", "svg") else "tables"
    return (
        output
        / analysis
        / folder
        / stable_name(analysis, run_id or "all", condition, artifact_id, ext)
    )


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def find_frames(frames: list[dict], canonical: str | None = None, **eq) -> list[dict]:
    """Filter frame dicts; `derived_<key>=value` matches inside derived."""
    out = []
    for frame in frames:
        if canonical is not None and frame.get("canonical_metric") != canonical:
            continue
        ok = True
        for key, want in eq.items():
            if key.startswith("derived_"):
                got = frame.get("derived", {}).get(key[len("derived_") :])
            else:
                got = frame.get(key)
            if got != want:
                ok = False
                break
        if ok:
            out.append(frame)
    return out


def one_frame(frames: list[dict], canonical: str | None = None, **eq) -> dict:
    matches = find_frames(frames, canonical, **eq)
    assert len(matches) == 1, (
        f"expected exactly one frame for {canonical} {eq}, got {len(matches)}"
    )
    return matches[0]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def imread(path: Path):
    """Decoded pixel array of a PNG (contract's sanctioned byte-fallback)."""
    import matplotlib.image

    return matplotlib.image.imread(str(path))


def hash_tree(root: Path) -> dict[str, str]:
    """sha256 of every regular file below root, keyed by relative path."""
    out: dict[str, str] = {}
    for path in sorted(Path(root).rglob("*")):
        if path.is_file() and not path.is_symlink():
            out[path.relative_to(root).as_posix()] = sha256_bytes(path.read_bytes())
    return out


def load_module_from_script(script: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TempCase(unittest.TestCase):
    """TestCase with a per-test temp root."""

    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory()
        self.addCleanup(self._temp.cleanup)
        self.tmp = Path(self._temp.name)
