"""H-E30 comparable-figures acceptance tests: the PPO evaluation adapter,
the TruDi declared-condition bridged records, the shared-metrics analysis
(intersection, unavailable, protocol split), stable per-run colours, the
tfevents adapter, PPO training curves, and PNG determinism.

This package is deliberately NOT tests/analysis/: the gate command
(`python -m unittest discover -s tests`) resolves that directory as the
package `analysis`, which collides with the source `analysis` package and
makes source imports impossible there. These tests must run green inside
the gate, so they live under their own package name and are self-contained:
no _analysis_support import.

Host-light by design: adapter parsing and analysis logic run anywhere — the
analyses only build figure artifacts, rendering happens when the runner
writes them. Tests that render figures or run the end-to-end CLI gate
themselves with REQUIRES_FULL_ENV.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
    sys.path.insert(0, str(ROOT / "src"))

from scaldp.analysis import adapters, figures
from scaldp.analysis.adapters.managed_grid import MANAGED_CANONICAL
from scaldp.analysis.analyses import ppo_training_curves, shared_metrics
from scaldp.analysis.analyses.base import AnalysisContext
from scaldp.analysis.errors import AnalysisError, ProfileConflictError, UnavailableError
from scaldp.analysis.registry import get_spec
from scaldp.analysis.request import Options
from scaldp.analysis.runner import prepare_evidence
from scaldp.analysis.selector import RunRecord as SelectorRun, SourceRef, load_manifest

SCRIPT = ROOT / "scripts" / "run_report.py"

_MISSING = [
    name
    for name in ("numpy", "matplotlib", "yaml")
    if importlib.util.find_spec(name) is None
]
REQUIRES_FULL_ENV = unittest.skipIf(
    _MISSING,
    "needs numpy/matplotlib/pyyaml; run in the unitree-rl-mjlab image or with "
    "`uv run --with matplotlib --with numpy --with pyyaml python -m unittest ...`",
)

G1_META = {
    "env_profile": "g1_velocity",
    "policy_profile": "canonical_reverse_base",
    "state": "terminal",
    "task_id": "Unitree-G1-Stairs",
}
G1_PPO_META = {
    "env_profile": "g1_velocity",
    "policy_profile": "ppo_reference",
    "state": "terminal",
    "task_id": "Unitree-G1-Stairs",
}
ANT_META = {
    "env_profile": "ant_flat",
    "policy_profile": "canonical_reverse_base",
    "state": "terminal",
    "task_id": "Ant-Flat",
}


def ant_trudi_payload(t: int, *, episodes: int = 100, **overrides) -> dict:
    payload = {
        "transitions": t,
        "episodes": episodes,
        "return_mean": 10.0 + t / 1e7,
        "return_std": 1.0,
        "episode_length_mean": 400.0,
        "episode_length_max": 1000,
        "fall_rate": 0.1,
        "terminated_fraction": 0.05,
        "velocity_tracking_error_mean": 0.35,
        "velocity_tracking_error_yaw_mean": 0.12,
    }
    payload.update(overrides)
    return payload


def ant_ppo_payload(t: int, *, episodes: int = 100, **overrides) -> dict:
    payload = ant_trudi_payload(t, episodes=episodes)
    payload.pop("velocity_tracking_error_yaw_mean")
    payload.update(
        {
            "arm": "ppo",
            "policy": "ppo_teacher",
            "variant": "unclipped",
            "terrain": "stairs",
            "training_seed": 0,
            "protocol_terrain_seed": 0,
            "protocol_command_seed": 0,
            "sampler": "ode",
            "terrain_curriculum": False,
        }
    )
    payload.update(overrides)
    return payload


def stratified_row(t: int, row: int, **overrides) -> dict:
    row_payload = {
        "transitions": t,
        "terrain_row": row,
        "return_mean": 5.0 + row / 10.0,
        "episode_length_mean": 380.0,
        "fall_rate": 0.08,
        "path_efficiency_mean": 0.70 + row / 100.0,
        "displacement_efficiency_mean": 0.55 + row / 100.0,
        "command_progress_mean": 12.0 + row,
        "command_progress_efficiency_mean": 0.60 + row / 100.0,
        "travel_episodes": 90,
    }
    row_payload.update(overrides)
    return row_payload


def ppo_stratified_payload(t: int, rows: list[int]) -> dict:
    """The flattened 'stratified_v2/row_<n>/<field>' shape the real writer
    emits (verified against logs/trudi/ppo-reference/waves/...)."""
    payload: dict = {"episodes": 100, "arm": "ppo", "task_id": "Unitree-G1-Stairs"}
    for row in rows:
        for key, value in stratified_row(t, row).items():
            payload[f"stratified_v2/row_{row}/{key}"] = value
    return payload


def trudi_stratified_payload(t: int, rows: list[int]) -> dict:
    """The TruDi stratified shape: a rows list of per-row dicts."""
    return {
        "transitions": t,
        "stratified_v2": {"rows": [stratified_row(t, row) for row in rows]},
    }


def two_condition_payload(t: int) -> dict:
    """A bridged TruDi record: two condition prefix groups, as the box-arms
    runs write them."""
    flat = ant_trudi_payload(t)
    payload: dict = {
        "evaluation_config": "bridged",
        "evaluation_configs": ["play_headline", "training_bridge"],
    }
    for condition in ("play_headline", "training_bridge"):
        for key, value in flat.items():
            payload[f"{condition}/{key}"] = value
    return payload


def ppo_two_condition_payload(t: int, rows: list[int], **overrides) -> dict:
    """A bridged PPO record like the Go2 recipe A evaluations: several
    '<condition>/' headline groups, stratified rows, top-level identity."""
    payload = dict(ant_ppo_payload(t, **overrides))
    for condition in ("play_headline", "sde_headline", "training_bridge"):
        for key, value in list(payload.items()):
            payload[f"{condition}/{key}"] = value
    for row in rows:
        for key, value in stratified_row(t, row).items():
            payload[f"stratified_v2/row_{row}/{key}"] = value
    return payload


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


def ppo_source(
    path: str,
    sid: str,
    *,
    condition: str | None = None,
    schema: str = "flat_ppo_reference",
    **extra,
) -> dict:
    source = {
        "id": sid,
        "kind": "ppo_eval_json",
        "path": path,
        "condition": condition,
        "schema": schema,
        "axis_mapping": {"x": "transitions"},
    }
    source.update(extra)
    return source


def tfevents_source(path: str, sid: str = "tb") -> dict:
    return {
        "id": sid,
        "kind": "tfevents",
        "path": path,
        "condition": None,
        "schema": "tfevents",
        "axis_mapping": {"x": "step"},
    }


def run_record(run_dir: Path, run_id: str, sources: list[dict], *, meta: dict) -> dict:
    return {
        "schema_version": "analysis-run/v1",
        "id": run_id,
        "run_dir": str(run_dir),
        "label": run_id,
        **meta,
        "sources": sources,
    }


def write_manifest(
    temp: Path, runs: list[dict], input_roots: dict | None = None
) -> Path:
    payload: dict = {"schema_version": "analysis-runs/v1", "runs": runs}
    if input_roots is not None:
        payload["input_roots"] = input_roots
    path = temp / "selection.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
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
    out = []
    for frame in frames:
        if canonical is not None and frame.get("canonical_metric") != canonical:
            continue
        if all(frame.get(key) == want for key, want in eq.items()):
            out.append(frame)
    return out


def hash_tree(root: Path) -> dict[str, str]:
    """sha256 of every regular file below root, keyed by relative path."""
    out: dict[str, str] = {}
    for path in sorted(Path(root).rglob("*")):
        if path.is_file() and not path.is_symlink():
            out[path.relative_to(root).as_posix()] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
    return out


class TempCase(unittest.TestCase):
    """TestCase with a per-test temp root."""

    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory()
        self.addCleanup(self._temp.cleanup)
        self.tmp = Path(self._temp.name)


def _ref(meta: dict, run_dir: Path, source: dict) -> tuple[SourceRef, SelectorRun]:
    source_ref = SourceRef(
        source_id=source["id"],
        kind=source["kind"],
        declared_path=source["path"],
        condition=source.get("condition"),
        schema=source["schema"],
        axis_mapping=source["axis_mapping"],
        run_dir=run_dir,
    )
    source_ref.resolved_path = run_dir / source_ref.declared_path
    run = SelectorRun(
        run_id="r",
        run_dir=run_dir,
        label="r",
        env_profile=meta["env_profile"],
        policy_profile=meta["policy_profile"],
        state=meta["state"],
        task_id=meta["task_id"],
        sources=[source_ref],
    )
    return source_ref, run


class PPOEvalAdapterTests(TempCase):
    """The eval_ppo_reference.py output reader: flat, stratified, bridged."""

    def test_flat_record_yields_canonical_frames_and_gaps(self) -> None:
        run_dir = self.tmp / "ant-ppo"
        run_dir.mkdir()
        payload = ant_ppo_payload(13_107_200)
        del payload["terminated_fraction"]  # its absence must become a gap
        (run_dir / "reference.json").write_text(
            json.dumps(payload) + "\n", encoding="utf-8"
        )
        source, run = _ref(ANT_META, run_dir, ppo_source("reference.json", "s"))
        result = adapters.read_ppo_eval_source(source, run)
        self.assertEqual(result.producer["name"], "ppo_reference_json")
        self.assertEqual(result.producer["schema"], "flat_ppo_reference")
        self.assertEqual(result.producer["record"]["arm"], "ppo")
        canonical = {frame.canonical_metric for frame in result.frames}
        self.assertIn("return", canonical)
        self.assertIn("fall_rate", canonical)
        self.assertIn("tracking_error_xy", canonical)
        self.assertNotIn("tracking_error_yaw", canonical)  # key absent upstream
        means = find_frames(
            [f.to_dict() for f in result.frames], canonical="return", statistic="mean"
        )
        self.assertEqual(len(means), 1)
        self.assertEqual(means[0]["axis_value"], 13_107_200)
        self.assertEqual(means[0]["sample_count"], 100)
        gaps = {gap.canonical_metric for gap in result.coverage}
        self.assertIn("terminated_fraction", gaps)
        self.assertIn("tracking_error_yaw", gaps)

    def test_flat_record_without_transitions_never_fakes_an_axis(self) -> None:
        run_dir = self.tmp / "ant-ppo"
        run_dir.mkdir()
        payload = ant_ppo_payload(13_107_200)
        del payload["transitions"]
        (run_dir / "reference.json").write_text(
            json.dumps(payload) + "\n", encoding="utf-8"
        )
        source, run = _ref(ANT_META, run_dir, ppo_source("reference.json", "s"))
        result = adapters.read_ppo_eval_source(source, run)
        self.assertEqual(result.frames, [])
        self.assertEqual(
            [gap.reason for gap in result.coverage if gap.canonical_metric == "*"],
            ["missing finite transitions"],
        )

    def test_stratified_record_carries_efficiencies_and_rows(self) -> None:
        run_dir = self.tmp / "g1-ppo"
        run_dir.mkdir()
        payload = ppo_stratified_payload(524_288_000, rows=[2, 6])
        (run_dir / "evaluation_0.json").write_text(
            json.dumps(payload) + "\n", encoding="utf-8"
        )
        source, run = _ref(
            G1_PPO_META,
            run_dir,
            ppo_source("evaluation_0.json", "s", schema="stratified_ppo_reference"),
        )
        result = adapters.read_ppo_eval_source(source, run)
        canonical = {frame.canonical_metric for frame in result.frames}
        for name in (
            "path_efficiency",
            "command_progress",
            "command_progress_efficiency",
        ):
            self.assertIn(name, canonical)
        rows = {frame.terrain_row for frame in result.frames}
        self.assertEqual(rows, {2, 6})
        conditions = {frame.condition_id for frame in result.frames}
        self.assertEqual(conditions, {"stratified_v2"})
        asset = result.typed_assets["stratified_rows"]
        self.assertEqual([entry["row"] for entry in asset], [2, 6])
        progress = find_frames(
            [f.to_dict() for f in result.frames],
            canonical="command_progress_efficiency",
            condition_id="stratified_v2",
        )
        self.assertEqual(
            sorted(round(entry["value"], 6) for entry in progress), [0.62, 0.66]
        )

    def test_bridged_record_splits_headline_and_stratified(self) -> None:
        run_dir = self.tmp / "g1-ppo"
        run_dir.mkdir()
        payload = {
            "episodes": 100,
            "evaluation_config": "bridged",
            "evaluation_configs": ["play_headline", "stratified_v2"],
        }
        headline = ant_ppo_payload(524_288_000)
        headline["task_id"] = "Unitree-G1-Stairs"
        for key, value in headline.items():
            payload[f"play_headline/{key}"] = value
        for key, value in stratified_row(524_288_000, 6).items():
            payload[f"stratified_v2/row_6/{key}"] = value
        (run_dir / "evaluation_0.json").write_text(
            json.dumps(payload) + "\n", encoding="utf-8"
        )
        source, run = _ref(
            G1_PPO_META,
            run_dir,
            ppo_source(
                "evaluation_0.json",
                "s",
                condition="play_headline",
                schema="bridged_ppo_reference",
            ),
        )
        result = adapters.read_ppo_eval_source(source, run)
        headline_frames = find_frames(
            [f.to_dict() for f in result.frames], condition_id="play_headline"
        )
        stratified_frames = find_frames(
            [f.to_dict() for f in result.frames], condition_id="stratified_v2"
        )
        self.assertTrue(headline_frames)
        self.assertTrue(stratified_frames)
        headline_transitions = {frame["axis_value"] for frame in headline_frames}
        self.assertEqual(headline_transitions, {524_288_000.0})
        protocol = {frame["protocol_id"] for frame in headline_frames}
        self.assertEqual(protocol, {"headline-v1"})

    def test_declared_condition_mismatch_is_refused(self) -> None:
        run_dir = self.tmp / "g1-ppo"
        run_dir.mkdir()
        (run_dir / "reference.json").write_text(
            json.dumps({"play_headline/transitions": 1_000}) + "\n", encoding="utf-8"
        )
        source, run = _ref(
            G1_PPO_META,
            run_dir,
            ppo_source("reference.json", "s", condition="training_bridge"),
        )
        with self.assertRaises(AnalysisError):
            adapters.read_ppo_eval_source(source, run)

    def test_observed_task_id_conflict_is_refused(self) -> None:
        run_dir = self.tmp / "ant-ppo"
        run_dir.mkdir()
        payload = ant_ppo_payload(13_107_200, task_id="Unitree-G1-Stairs")
        (run_dir / "reference.json").write_text(
            json.dumps(payload) + "\n", encoding="utf-8"
        )
        source, run = _ref(ANT_META, run_dir, ppo_source("reference.json", "s"))
        with self.assertRaises(ProfileConflictError):
            adapters.read_ppo_eval_source(source, run)

    def test_declared_condition_selects_one_group_of_a_multi_condition_record(
        self,
    ) -> None:
        """The Go2 recipe A records carry several '<condition>/' headline
        groups plus stratified rows. A declared condition selects exactly
        one headline group and the rows come along as stratified_v2."""
        run_dir = self.tmp / "go2-ppo"
        run_dir.mkdir()
        payload = ppo_two_condition_payload(
            983_040_000, rows=[0, 3], task_id="Unitree-Go2-Stairs-G1Cmd", clip=None
        )
        (run_dir / "reference.json").write_text(
            json.dumps(payload) + "\n", encoding="utf-8"
        )
        source, run = _ref(
            {
                "task_id": "Unitree-Go2-Stairs-G1Cmd",
                "env_profile": "go2_velocity",
                "policy_profile": "ppo_reference",
                "state": "terminal",
            },
            run_dir,
            ppo_source("reference.json", "s", condition="play_headline"),
        )
        result = adapters.read_ppo_eval_source(source, run)
        self.assertEqual(result.producer["schema"], "stratified_ppo_reference")
        self.assertEqual(result.producer["record"]["clip"], None)
        conditions = {frame.condition_id for frame in result.frames}
        self.assertEqual(conditions, {"play_headline", "stratified_v2"})
        headline = [
            frame for frame in result.frames if frame.condition_id == "play_headline"
        ]
        self.assertIn("return", {frame.canonical_metric for frame in headline})
        rows = [
            frame for frame in result.frames if frame.condition_id == "stratified_v2"
        ]
        self.assertIn("path_efficiency", {frame.canonical_metric for frame in rows})
        missed = [gap.reason for gap in result.coverage if "return_mean" in gap.reason]
        self.assertEqual(missed, [], result.coverage)


class TruDiDeclaredConditionTests(TempCase):
    """Multi-condition bridged TruDi records read under their declared
    condition; without one, the multi-prefix record stays unread."""

    def write_two_condition_record(self) -> Path:
        run_dir = self.tmp / "g1-trudi"
        run_dir.mkdir()
        payload = two_condition_payload(475_004_928)
        path = run_dir / "evaluation_475004928.json"
        path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
        return run_dir

    def test_declared_condition_selects_exactly_one_group(self) -> None:
        run_dir = self.write_two_condition_record()
        source, run = _ref(
            ANT_META,
            run_dir,
            eval_source(
                "evaluation_475004928.json",
                "s",
                condition="play_headline",
                schema="prefixed_trudi_runner",
            ),
        )
        result = adapters.read_eval_source(source, run)
        conditions = {frame.condition_id for frame in result.frames}
        self.assertEqual(conditions, {"play_headline"})
        values = find_frames(
            [f.to_dict() for f in result.frames], canonical="return", statistic="mean"
        )
        self.assertEqual(len(values), 1)
        self.assertAlmostEqual(values[0]["value"], 10.0 + 475_004_928 / 1e7)

    def test_multi_prefix_without_declared_condition_reads_nothing(self) -> None:
        run_dir = self.write_two_condition_record()
        source, run = _ref(
            ANT_META,
            run_dir,
            eval_source("evaluation_475004928.json", "s"),
        )
        result = adapters.read_eval_source(source, run)
        self.assertEqual(result.frames, [])
        self.assertTrue(result.coverage)

    def test_stratified_rows_carry_efficiencies(self) -> None:
        run_dir = self.tmp / "g1-trudi"
        run_dir.mkdir()
        payload = trudi_stratified_payload(524_288_000, rows=[2, 8])
        (run_dir / "evaluation_524288000.json").write_text(
            json.dumps(payload) + "\n", encoding="utf-8"
        )
        source, run = _ref(
            G1_META,
            run_dir,
            eval_source("evaluation_524288000.json", "s", schema="stratified_v2"),
        )
        result = adapters.read_eval_source(source, run)
        canonical = {frame.canonical_metric for frame in result.frames}
        self.assertIn("path_efficiency", canonical)
        self.assertIn("command_progress_efficiency", canonical)
        rows = {frame.terrain_row for frame in result.frames}
        self.assertEqual(rows, {2, 8})


def _run_shared_metrics(temp: Path, runs: list[dict]):
    """Run the shared_metrics analysis over a manifest without rendering:
    adapters and analysis logic only, so this stays host-light."""
    from scaldp.analysis.request import AnalysisRequest
    from scaldp.analysis.selector import build_selection, resolve_record

    manifest = write_manifest(temp, runs)
    selection = build_selection(None, manifest)
    for record in selection.runs:
        resolve_record(record, selection.input_roots)
    request = AnalysisRequest(
        analyses=["shared_metrics"],
        selector=selection,
        output_dir=temp / "out",
        options=Options(),
    )
    evidence = prepare_evidence(request, selection)
    ctx = AnalysisContext(
        spec=get_spec("shared_metrics"),
        parameters={"milestone_policy": "recorded_step_at_or_after"},
        runs=list(selection.runs),
        prepared=evidence["prepared"],
        output_dir=temp / "out",
        options=request.options,
        req_hash="test",
        generator={},
        helper_hashes={},
    )
    return shared_metrics.run(ctx)


class SharedMetricsLogicTests(TempCase):
    """Intersection logic, protocol split, and unavailable handling, driven
    through the analysis function directly (no rendering)."""

    def make_ant_pair(self) -> list[dict]:
        trudi = self.tmp / "ant-trudi"
        trudi.mkdir()
        for t in (5_242_880, 10_485_760):
            (trudi / f"evaluation_{t}.json").write_text(
                json.dumps(ant_trudi_payload(t)) + "\n", encoding="utf-8"
            )
        ppo = self.tmp / "ant-ppo"
        ppo.mkdir()
        for t in (13_107_200, 26_214_400):
            (ppo / f"reference-{t}.json").write_text(
                json.dumps(ant_ppo_payload(t)) + "\n", encoding="utf-8"
            )
        return [
            run_record(
                trudi,
                "ant-trudi",
                [
                    eval_source(f"evaluation_{t}.json", f"eval-{t}")
                    for t in (5_242_880, 10_485_760)
                ],
                meta=ANT_META,
            ),
            run_record(
                ppo,
                "ant-ppo",
                [
                    ppo_source(f"reference-{t}.json", f"ref-{t}")
                    for t in (13_107_200, 26_214_400)
                ],
                meta=ANT_META,
            ),
        ]

    def test_panels_are_the_recorded_intersection(self) -> None:
        output = _run_shared_metrics(self.tmp, self.make_ant_pair())
        self.assertEqual(output.status, "available", output.reason)
        groups = output.tables[0].payload["metadata"]["groups"]
        self.assertEqual(len(groups), 1)
        panels = groups[0]["panels"]
        self.assertIn("return", panels)
        self.assertIn("tracking_error_xy", panels)
        self.assertNotIn("tracking_error_yaw", panels)  # the PPO records lack it
        self.assertNotIn("path_efficiency", panels)  # no stratified evidence
        self.assertIn("tracking_error_yaw", groups[0]["excluded_metrics"])
        canonical = {frame.canonical_metric for frame in output.frames}
        self.assertTrue(canonical <= shared_metrics.PANEL_KEYS)

    def test_different_episode_counts_split_protocols(self) -> None:
        runs = self.make_ant_pair()
        ppo30 = self.tmp / "ant-ppo-30"
        ppo30.mkdir()
        for t in (13_107_200, 26_214_400):
            (ppo30 / f"reference-{t}.json").write_text(
                json.dumps(ant_ppo_payload(t, episodes=30)) + "\n", encoding="utf-8"
            )
        runs.append(
            run_record(
                ppo30,
                "ant-ppo-30",
                [
                    ppo_source(f"reference-{t}.json", f"ref-{t}")
                    for t in (13_107_200, 26_214_400)
                ],
                meta=ANT_META,
            )
        )
        output = _run_shared_metrics(self.tmp, runs)
        groups = output.tables[0].payload["metadata"]["groups"]
        self.assertEqual(len(groups), 2)
        self.assertEqual(sorted(group["episodes"] for group in groups), [30, 100])

    def test_clipped_and_unclipped_evaluations_never_share_an_axis(self) -> None:
        """The Go2 recipe A records state clip: null and clip: 1.0. Declared
        as two protocols they split into separate figures whose axes name
        the protocol — never one unlabelled shared axis."""
        go2_meta = {
            "env_profile": "go2_velocity",
            "policy_profile": "ppo_reference",
            "state": "terminal",
            "task_id": "Unitree-Go2-Stairs-G1Cmd",
        }
        runs = []
        for run_id, clip, protocol in (
            ("go2-cell3-s0-model_9999", None, "unclipped"),
            ("go2-cell3-s0-model_9999-clip1", 1.0, "clip1"),
        ):
            run_dir = self.tmp / run_id
            run_dir.mkdir()
            payload = ant_ppo_payload(
                983_040_000,
                task_id="Unitree-Go2-Stairs-G1Cmd",
                clip=clip,
                variant=f"baseline-{run_id}",
            )
            (run_dir / "reference.json").write_text(
                json.dumps(payload) + "\n", encoding="utf-8"
            )
            runs.append(
                run_record(
                    run_dir,
                    run_id,
                    [
                        ppo_source("reference.json", "eval"),
                    ],
                    meta={**go2_meta, "protocol_id": protocol},
                )
            )
        output = _run_shared_metrics(self.tmp, runs)
        groups = output.tables[0].payload["metadata"]["groups"]
        self.assertEqual(len(groups), 2, groups)
        by_protocol = {group["protocol_id"]: group for group in groups}
        self.assertEqual(set(by_protocol), {"unclipped", "clip1"})
        for protocol, group in by_protocol.items():
            self.assertIn(f"protocol {protocol}", group["protocol_label"])
            self.assertEqual(len(group["run_ids"]), 1, group)
        finals = [
            figure
            for figure in output.figures
            if figure.artifact_id == "shared-metrics-final"
        ]
        self.assertEqual(len(finals), 2)  # one labelled figure per protocol

    def test_stratified_efficiencies_join_across_adapters(self) -> None:
        trudi = self.tmp / "g1-trudi"
        trudi.mkdir()
        (trudi / "evaluation_524288000.json").write_text(
            json.dumps(trudi_stratified_payload(524_288_000, rows=[2, 8])) + "\n",
            encoding="utf-8",
        )
        ppo = self.tmp / "g1-ppo"
        ppo.mkdir()
        (ppo / "evaluation_0.json").write_text(
            json.dumps(ppo_stratified_payload(524_288_000, rows=[6])) + "\n",
            encoding="utf-8",
        )
        output = _run_shared_metrics(
            self.tmp,
            [
                run_record(
                    trudi,
                    "g1-trudi",
                    [
                        eval_source(
                            "evaluation_524288000.json",
                            "eval-stratified",
                            schema="stratified_v2",
                        )
                    ],
                    meta=G1_META,
                ),
                run_record(
                    ppo,
                    "g1-ppo",
                    [
                        ppo_source(
                            "evaluation_0.json",
                            "ref-stratified",
                            schema="stratified_ppo_reference",
                        )
                    ],
                    meta=G1_PPO_META,
                ),
            ],
        )
        self.assertEqual(output.status, "available", output.reason)
        groups = output.tables[0].payload["metadata"]["groups"]
        self.assertEqual(len(groups), 1)
        panels = groups[0]["panels"]
        for name in (
            "path_efficiency",
            "command_progress",
            "command_progress_efficiency",
        ):
            self.assertIn(name, panels)
        csv_rows = output.tables[0].csv_rows
        self.assertTrue(csv_rows)

    def test_metric_that_stops_before_the_end_is_unavailable(self) -> None:
        trudi = self.tmp / "ant-trudi"
        trudi.mkdir()
        # fall_rate is recorded at 5m only; the run's final checkpoint is 10m.
        (trudi / "evaluation_5242880.json").write_text(
            json.dumps(ant_trudi_payload(5_242_880)) + "\n", encoding="utf-8"
        )
        (trudi / "evaluation_10485760.json").write_text(
            json.dumps(ant_trudi_payload(10_485_760, fall_rate=None)) + "\n",
            encoding="utf-8",
        )
        ppo = self.tmp / "ant-ppo"
        ppo.mkdir()
        for t in (13_107_200, 26_214_400):
            (ppo / f"reference-{t}.json").write_text(
                json.dumps(ant_ppo_payload(t)) + "\n", encoding="utf-8"
            )
        output = _run_shared_metrics(
            self.tmp,
            [
                run_record(
                    trudi,
                    "ant-trudi",
                    [
                        eval_source(f"evaluation_{t}.json", f"eval-{t}")
                        for t in (5_242_880, 10_485_760)
                    ],
                    meta=ANT_META,
                ),
                run_record(
                    ppo,
                    "ant-ppo",
                    [
                        ppo_source(f"reference-{t}.json", f"ref-{t}")
                        for t in (13_107_200, 26_214_400)
                    ],
                    meta=ANT_META,
                ),
            ],
        )
        final_panel = next(
            panel
            for panel in output.figures
            if panel.artifact_id == "shared-metrics-final"
        )
        self.assertTrue(final_panel.render is not None)
        coverage = output.tables[0].payload.get("coverage", [])
        self.assertTrue(
            any(
                "final checkpoint" in str(entry.get("reason", "")) for entry in coverage
            ),
            coverage,
        )

    def test_no_eval_evidence_is_unavailable(self) -> None:
        run_dir = self.tmp / "empty"
        run_dir.mkdir()
        (run_dir / "action_cell.json").write_text(
            json.dumps({"action_statistics": {}}) + "\n", encoding="utf-8"
        )
        with self.assertRaises(UnavailableError):
            _run_shared_metrics(
                self.tmp,
                [
                    run_record(
                        run_dir,
                        "empty",
                        [
                            {
                                "id": "cell",
                                "kind": "action_probe",
                                "path": "action_cell.json",
                                "condition": None,
                                "schema": "action_probe_cell_v1",
                                "axis_mapping": {},
                            }
                        ],
                        meta=ANT_META,
                    ),
                ],
            )


def _slot_of(colour: str) -> int:
    return figures.PALETTE.index(colour)


def _ids_by_preferred_slot(per_slot: int) -> dict[int, list[str]]:
    """Test ids grouped by the palette slot their identity hashes to, so the
    cases below can force preferred-slot collisions and preferred confusable
    pairs."""
    found: dict[int, list[str]] = {}
    counter = 0
    while sum(len(bucket) for bucket in found.values()) < per_slot * len(
        figures.PALETTE
    ):
        run_id = f"probe-{counter}"
        digest = hashlib.sha256(run_id.encode("utf-8")).digest()
        slot = int.from_bytes(digest[:8], "big") % len(figures.PALETTE)
        bucket = found.setdefault(slot, [])
        if len(bucket) < per_slot:
            bucket.append(run_id)
        counter += 1
    return found


class StableColourTests(unittest.TestCase):
    """A run keeps its colour: identity-derived, order-free."""

    def test_colour_follows_identity_not_position(self) -> None:
        forward = figures.stable_colours(["ant-ppo", "ant-trudi", "g1-trudi"])
        backward = figures.stable_colours(["g1-trudi", "ant-trudi", "ant-ppo"])
        self.assertEqual(forward, backward)

    def test_lone_run_keeps_its_hash_slot(self) -> None:
        for run_id in ("a", "b", "ant-ppo", "g1-trudi", "run-17"):
            digest = hashlib.sha256(run_id.encode("utf-8")).digest()
            slot = int.from_bytes(digest[:8], "big") % len(figures.PALETTE)
            self.assertEqual(
                figures.stable_colours([run_id])[run_id], figures.PALETTE[slot]
            )

    def test_two_run_and_eight_run_figures_never_share_or_neighbour_similar_slots(
        self,
    ) -> None:
        similar = {frozenset(pair) for pair in figures.PALETTE_SIMILAR}
        by_slot = _ids_by_preferred_slot(per_slot=2)
        pairs = [
            (
                "box-arms-full-rom-tanhrate-6923947_1_s0",
                "box-arms-full-teacherbox-tanhrate-6923947_0_s0",
            ),
            (by_slot[4][0], by_slot[7][0]),  # prefers the pink/red pair
            (by_slot[2][0], by_slot[5][0]),  # prefers the teal/green pair
            (by_slot[0][0], by_slot[6][0]),  # prefers the blue/purple pair
            (by_slot[1][0], by_slot[3][0]),  # prefers the orange/yellow pair
            (by_slot[4][0], by_slot[4][1]),  # prefers the same slot
            (by_slot[0][0], by_slot[1][0]),  # prefers neighbouring slots
        ]
        for first, second in pairs:
            with self.subTest(first=first, second=second):
                colours = figures.stable_colours([first, second])
                slots = {_slot_of(colours[first]), _slot_of(colours[second])}
                self.assertEqual(len(slots), 2, colours)  # never share
                self.assertNotIn(frozenset(slots), similar, colours)
                for left in slots:
                    for right in slots:
                        if left != right:
                            self.assertGreaterEqual(
                                figures._ring_distance(left, right), 2, colours
                            )
        # Eight-run figures put the whole palette in play. Slots stay
        # distinct — a run never shares a slot — while the palette's four
        # similar pairs are unavoidable at full occupancy; the rule keeps
        # such figures deterministic instead (same set, same colours).
        full = [by_slot[slot][0] for slot in sorted(by_slot)]
        colours = figures.stable_colours(full)
        self.assertEqual(
            len({_slot_of(colours[run_id]) for run_id in full}), len(figures.PALETTE)
        )
        self.assertEqual(colours, figures.stable_colours(list(reversed(full))))

    def test_palette_limit_raises(self) -> None:
        runs = [f"run-{index}" for index in range(len(figures.PALETTE) + 1)]
        with self.assertRaises(ValueError):
            figures.stable_colours(runs)


class UnitMapTests(unittest.TestCase):
    """The unit map says what each canonical metric measures."""

    def test_unit_map_matches_the_metric_semantics(self) -> None:
        units: dict[str, str] = {}
        for (
            canonical,
            unit,
            _aggregation,
            _statistic,
        ) in adapters.EVAL_FRAME_KEYS.values():
            self.assertEqual(units.setdefault(canonical, unit), unit, canonical)
        self.assertEqual(units["tracking_error_xy"], "m_per_s")
        self.assertEqual(units["tracking_error_yaw"], "rad/s")  # angular rate, not m/s
        self.assertEqual(units["command_progress"], "m")
        self.assertEqual(units["fall_rate"], "fraction")
        # Managed metrics retain their versioned names and evaluator units.
        for canonical, unit in MANAGED_CANONICAL:
            self.assertEqual(units.setdefault(canonical, unit), unit, canonical)
        panel_units = {key: unit for key, _label, unit in shared_metrics.PANEL_METRICS}
        self.assertEqual(set(panel_units), set(units))
        for key, unit in panel_units.items():
            self.assertEqual(
                unit, units[key], key
            )  # panels quote the adapters verbatim


# ---------------------------------------------------------------------------
# tfevents: hand-built recordio fixtures, independent of the parser code
# ---------------------------------------------------------------------------


def _crc32c(data: bytes) -> int:
    table: list[int] = []
    for index in range(256):
        value = index
        for _ in range(8):
            value = (value >> 1) ^ (0x82F63B78 if value & 1 else 0)
        table.append(value)
    crc = 0xFFFFFFFF
    for byte in data:
        crc = table[(crc ^ byte) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


def _masked(data: bytes) -> bytes:
    crc = _crc32c(data)
    masked = (((crc >> 15) | (crc << 17)) + 0xA282EAD8) & 0xFFFFFFFF
    return struct.pack("<I", masked)


def _varint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _tag(field: int, wire: int) -> bytes:
    return _varint((field << 3) | wire)


def _length_delimited(field: int, payload: bytes) -> bytes:
    return _tag(field, 2) + _varint(len(payload)) + payload


def _pb_summary(tag: str, value: float) -> bytes:
    """A Summary message: repeated Value (field 1), each Value carrying the
    tag (field 1) and the float simple_value (field 2)."""
    value_msg = _length_delimited(1, tag.encode("utf-8"))
    value_msg += _tag(2, 5) + struct.pack("<f", value)
    return _length_delimited(1, value_msg)


def write_tfevents(
    path: Path, rows: list[tuple[int, dict[str, float]]], *, summary_field: int = 5
) -> None:
    """One event per (step, tag) scalar, in the RSL-RL/mjlab layout when
    summary_field=5 and the standard TensorFlow layout when 3."""
    blob_parts: list[bytes] = []
    for step, tags in rows:
        for tag, value in tags.items():
            event = (
                _tag(1, 1)
                + struct.pack("<d", 1727123456.0)  # wall_time
                + _tag(2, 0)
                + _varint(step)  # step
                + _length_delimited(summary_field, _pb_summary(tag, value))
            )
            blob_parts.append(
                struct.pack("<Q", len(event))
                + _masked(struct.pack("<Q", len(event)))
                + event
                + _masked(event)
            )
    path.write_bytes(b"".join(blob_parts))


class TfeventsAdapterTests(TempCase):
    """The recordio reader: RSL-RL field-5 and standard field-3 writers,
    plus corruption handling."""

    def read(self, name: str) -> adapters.AdapterResult:
        source = SourceRef(
            source_id="s",
            kind="tfevents",
            declared_path=name,
            condition=None,
            schema="tfevents",
            axis_mapping={"x": "step"},
            run_dir=self.tmp,
        )
        source.resolved_path = self.tmp / name
        run = SelectorRun(
            run_id="go2",
            run_dir=self.tmp,
            label="go2",
            env_profile="go2_velocity",
            policy_profile="ppo_reference",
            state="live",
            task_id="Go2-Stairs",
            sources=[source],
        )
        return adapters.read_tfevents_source(source, run)

    def test_rsl_rl_field5_writer_parses(self) -> None:
        write_tfevents(
            self.tmp / "events",
            [
                (1, {"Train/mean_reward": -4.5, "Train/mean_episode_length": 38.0}),
                (2, {"Train/mean_reward": -3.9, "Curriculum/terrain_levels": 2.9}),
            ],
        )
        result = self.read("events")
        asset = result.typed_assets["series"]
        self.assertEqual(asset["axis"]["kind"], "step")
        self.assertEqual(asset["axis"]["values"], [1, 2])
        self.assertAlmostEqual(asset["series"]["Train/mean_reward"][0], -4.5, places=5)
        self.assertAlmostEqual(
            asset["series"]["Curriculum/terrain_levels"][1], 2.9, places=5
        )
        self.assertEqual(result.producer["name"], "ppo_tfevents")

    def test_standard_field3_writer_parses(self) -> None:
        write_tfevents(
            self.tmp / "events",
            [
                (7, {"Metrics/twist/error_vel_xy": 0.21}),
            ],
            summary_field=3,
        )
        result = self.read("events")
        asset = result.typed_assets["series"]
        self.assertEqual(asset["axis"]["values"], [7])
        self.assertAlmostEqual(asset["series"]["Metrics/twist/error_vel_xy"][0], 0.21)

    def test_corrupt_body_raises(self) -> None:
        write_tfevents(self.tmp / "events", [(1, {"Train/mean_reward": 1.0})])
        data = bytearray((self.tmp / "events").read_bytes())
        data[-1] ^= 0xFF
        (self.tmp / "events").write_bytes(bytes(data))
        with self.assertRaises(AnalysisError):
            self.read("events")

    def test_truncated_tail_stops_cleanly(self) -> None:
        write_tfevents(
            self.tmp / "events",
            [
                (1, {"Train/mean_reward": 1.0}),
                (2, {"Train/mean_reward": 2.0}),
            ],
        )
        data = (self.tmp / "events").read_bytes()
        (self.tmp / "events").write_bytes(data[: len(data) - 8])
        result = self.read("events")
        asset = result.typed_assets["series"]
        self.assertEqual(asset["axis"]["values"], [1])

    def test_training_curves_refuse_runs_without_tfevents(self) -> None:
        # A run with only trainer_log (TruDi-style) sources never enters the
        # PPO training panels: the analysis reports unavailable instead.
        run_dir = self.tmp / "run"
        run_dir.mkdir()
        source = SourceRef(
            source_id="t",
            kind="trainer_log",
            declared_path="training.out",
            condition=None,
            schema="jsonl",
            axis_mapping={"x": "transitions"},
            run_dir=run_dir,
        )
        source.resolved_path = run_dir / "training.out"
        selector_run = SelectorRun(
            run_id="run",
            run_dir=run_dir,
            label="run",
            env_profile="go2_velocity",
            policy_profile="ppo_reference",
            state="terminal",
            task_id="Go2-Stairs",
            sources=[source],
        )
        ctx = AnalysisContext(
            spec=get_spec("ppo_training_curves"),
            parameters={},
            runs=[selector_run],
            prepared={"run": {}},
            output_dir=self.tmp,
            options=Options(),
            req_hash="x",
            generator={},
            helper_hashes={},
        )
        with self.assertRaises(UnavailableError):
            ppo_training_curves.run(ctx)


@REQUIRES_FULL_ENV
class ComparableFiguresCliTests(TempCase):
    """End-to-end CLI runs with figure rendering, in the full image env."""

    def make_ant_pair(self) -> list[dict]:
        trudi = self.tmp / "ant-trudi"
        trudi.mkdir()
        for t in (5_242_880, 10_485_760):
            (trudi / f"evaluation_{t}.json").write_text(
                json.dumps(ant_trudi_payload(t)) + "\n", encoding="utf-8"
            )
        ppo = self.tmp / "ant-ppo"
        ppo.mkdir()
        for t in (13_107_200, 26_214_400):
            (ppo / f"reference-{t}.json").write_text(
                json.dumps(ant_ppo_payload(t)) + "\n", encoding="utf-8"
            )
        return [
            run_record(
                trudi,
                "ant-trudi",
                [
                    eval_source(f"evaluation_{t}.json", f"eval-{t}")
                    for t in (5_242_880, 10_485_760)
                ],
                meta=ANT_META,
            ),
            run_record(
                ppo,
                "ant-ppo",
                [
                    ppo_source(f"reference-{t}.json", f"ref-{t}")
                    for t in (13_107_200, 26_214_400)
                ],
                meta=ANT_META,
            ),
        ]

    def shared_metrics_cli(self, runs: list[dict], out_name: str = "out"):
        manifest = write_manifest(self.tmp, runs)
        return run_cli(
            "--analysis",
            "shared_metrics",
            "--runs-json",
            str(manifest),
            "--output-dir",
            str(self.tmp / out_name),
        )

    def test_figures_render_and_rerun_is_byte_identical(self) -> None:
        runs = self.make_ant_pair()
        first = self.shared_metrics_cli(runs, out_name="out-1")
        self.assertEqual(first.returncode, 0, first.stderr)
        second = self.shared_metrics_cli(runs, out_name="out-2")
        self.assertEqual(second.returncode, 0, second.stderr)
        # PNGs must be byte-identical across reruns. The provenance sidecars
        # legitimately embed output-dependent fields (output path, cache dir,
        # per-artifact digests), so they are compared only between reruns
        # into the SAME output root (the demo does that; here the roots differ).
        hashes_1 = hash_tree(self.tmp / "out-1" / "shared_metrics" / "figures")
        hashes_2 = hash_tree(self.tmp / "out-2" / "shared_metrics" / "figures")
        pngs_1 = {
            name: digest for name, digest in hashes_1.items() if name.endswith(".png")
        }
        pngs_2 = {
            name: digest for name, digest in hashes_2.items() if name.endswith(".png")
        }
        self.assertEqual(sorted(pngs_1), sorted(pngs_2))
        for name in pngs_1:
            self.assertEqual(
                pngs_1[name], pngs_2[name], f"{name} differs between reruns"
            )
        finals = [name for name in pngs_1 if "shared-metrics-final" in name]
        self.assertEqual(len(finals), 1, finals)
        curves = [name for name in pngs_1 if "shared-metrics-curves" in name]
        self.assertEqual(len(curves), 1, curves)

    def test_training_curves_end_to_end(self) -> None:
        tags = {
            "Train/mean_reward": 5.0,
            "Train/mean_episode_length": 300.0,
            "Metrics/twist/error_vel_xy": 0.2,
            "Metrics/twist/error_vel_yaw": 0.1,
            "Curriculum/terrain_levels": 3.0,
        }
        go2_a = self.tmp / "go2-a"
        go2_a.mkdir()
        write_tfevents(
            go2_a / "events.out.tfevents.x", [(step, tags) for step in (1, 2, 3)]
        )
        go2_b = self.tmp / "go2-b"
        go2_b.mkdir()
        write_tfevents(
            go2_b / "events.out.tfevents.y",
            [(step, {**tags, "env/Episode_Reward/pose": 0.3}) for step in (1, 2, 3)],
        )
        go2_meta = {
            "env_profile": "go2_velocity",
            "policy_profile": "ppo_reference",
            "state": "live",
            "task_id": "Go2-Stairs",
        }
        manifest = write_manifest(
            self.tmp,
            [
                run_record(
                    go2_a,
                    "go2-a",
                    [tfevents_source("events.out.tfevents.x")],
                    meta=go2_meta,
                ),
                run_record(
                    go2_b,
                    "go2-b",
                    [tfevents_source("events.out.tfevents.y")],
                    meta=go2_meta,
                ),
            ],
        )
        result = run_cli(
            "--analysis",
            "ppo_training_curves",
            "--runs-json",
            str(manifest),
            "--output-dir",
            str(self.tmp / "out"),
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        table = load_json(
            artifact_path(
                self.tmp / "out",
                "ppo_training_curves",
                None,
                None,
                "ppo-training-curves",
                "json",
            )
        )
        self.assertEqual(table["metadata"]["axis"], "step")
        self.assertEqual(table["metadata"]["excluded_trudi_runs"], ["go2-b"])
        steps = sorted({frame["axis_value"] for frame in table["frames"]})
        self.assertEqual(steps, [1.0, 2.0, 3.0])
        kinds = {frame["axis_kind"] for frame in table["frames"]}
        self.assertEqual(kinds, {"step"})
        png = artifact_path(
            self.tmp / "out",
            "ppo_training_curves",
            None,
            None,
            "ppo-training-curves",
            "png",
        )
        self.assertTrue(png.exists())


class FingerprintOverlayTests(TempCase):
    """AZ WP-Q1: the H-E28 pairing is machine-checkable.

    A Base `training_bridge` record and the student's `stairs_slice` record
    are the same protocol when their `condition_fingerprint` matches -- one
    figure, whatever the labels -- and split with a "fingerprint mismatch"
    note when one identity field differs. Records without a fingerprint (all
    historical ones) keep today's split by condition label."""

    FINGERPRINT = "a" * 64
    OTHER_FINGERPRINT = "b" * 64

    def _bridge_payload(self, t: int, fingerprint: str | None) -> dict:
        payload = {
            "episodes": 100,
            "evaluation_config": "bridged",
        }
        fields = dict(ant_trudi_payload(t))
        fields["condition_fingerprint"] = fingerprint
        fields["condition_identity"] = {"condition": "training_bridge"}
        for key, value in fields.items():
            payload[f"training_bridge/{key}"] = value
        return payload

    def _slice_payload(self, t: int, fingerprint: str | None) -> dict:
        payload = ant_trudi_payload(t)
        payload["condition_fingerprint"] = fingerprint
        payload["condition_identity"] = {"condition": "stairs_slice"}
        payload["stairs_slice"] = True
        return payload

    def _pair(
        self, bridge_fingerprint: str | None, slice_fingerprint: str | None
    ) -> list[dict]:
        bridge = self.tmp / "go2-base"
        bridge.mkdir()
        (bridge / "evaluation_10485760.json").write_text(
            json.dumps(self._bridge_payload(10_485_760, bridge_fingerprint)) + "\n",
            encoding="utf-8",
        )
        student = self.tmp / "go2-student"
        student.mkdir()
        (student / "stairs_slice_10485760.json").write_text(
            json.dumps(self._slice_payload(10_485_760, slice_fingerprint)) + "\n",
            encoding="utf-8",
        )
        return [
            run_record(
                bridge,
                "go2-base",
                [
                    eval_source(
                        "evaluation_10485760.json",
                        "eval-10485760",
                        condition="training_bridge",
                        schema="prefixed_trudi_runner",
                    ),
                ],
                meta=ANT_META,
            ),
            run_record(
                student,
                "go2-student",
                [
                    eval_source(
                        "stairs_slice_10485760.json",
                        "slice-10485760",
                        condition="slice",
                        schema="native_trudi_runner",
                    ),
                ],
                meta=ANT_META,
            ),
        ]

    def test_matching_fingerprints_overlay_bridge_and_slice_into_one_figure(
        self,
    ) -> None:
        output = _run_shared_metrics(
            self.tmp, self._pair(self.FINGERPRINT, self.FINGERPRINT)
        )
        self.assertEqual(output.status, "available", output.reason)
        groups = output.tables[0].payload["metadata"]["groups"]
        self.assertEqual(len(groups), 1, groups)
        self.assertEqual(groups[0]["condition_fingerprint"], self.FINGERPRINT)
        # One condition name per meaning, two labels in the one protocol group.
        self.assertEqual(groups[0]["condition_labels"], ["slice", "training_bridge"])
        self.assertEqual(len(groups[0]["run_ids"]), 2)

    def test_one_differing_identity_field_splits_and_notes_the_mismatch(self) -> None:
        output = _run_shared_metrics(
            self.tmp, self._pair(self.FINGERPRINT, self.OTHER_FINGERPRINT)
        )
        groups = output.tables[0].payload["metadata"]["groups"]
        self.assertEqual(len(groups), 2)
        notes = output.tables[0].payload["metadata"]["fingerprint_mismatch"]
        self.assertEqual(len(notes), 1)
        self.assertEqual(notes[0]["note"], "fingerprint mismatch")
        self.assertEqual(
            sorted(group["condition_fingerprint"] for group in notes[0]["groups"]),
            sorted([self.FINGERPRINT, self.OTHER_FINGERPRINT]),
        )

    def test_historical_records_without_fingerprints_keep_the_label_split(self) -> None:
        output = _run_shared_metrics(self.tmp, self._pair(None, None))
        groups = output.tables[0].payload["metadata"]["groups"]
        self.assertEqual(len(groups), 2)
        for group in groups:
            self.assertIsNone(group["condition_fingerprint"])
        self.assertNotIn("fingerprint_mismatch", output.tables[0].payload["metadata"])

    def test_manifest_helper_declares_the_slice_its_own_source(self) -> None:
        from scaldp.analysis.manifest_helper import _eval_sources

        run_dir = self.tmp / "student-run"
        (run_dir / "videos").mkdir(parents=True)
        (run_dir / "stairs_slice_10485760.json").write_text(
            json.dumps(self._slice_payload(10_485_760, self.FINGERPRINT)) + "\n",
            encoding="utf-8",
        )
        (run_dir / "evaluation_5242880.json").write_text(
            json.dumps(ant_trudi_payload(5_242_880)) + "\n", encoding="utf-8"
        )
        sources = _eval_sources(run_dir)
        slices = [source for source in sources if source["condition"] == "slice"]
        self.assertEqual(len(slices), 1)
        self.assertEqual(slices[0]["schema"], "native_trudi_runner")
        self.assertEqual(slices[0]["kind"], "eval_json")
        self.assertTrue(slices[0]["path"].startswith("stairs_slice_"))


if __name__ == "__main__":
    unittest.main()
