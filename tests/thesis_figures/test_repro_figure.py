"""F14 reads only its pinned run set and refuses anything else.

Fixture tests build a toy paper-repro directory with the run set's tasks, seeds and
final steps, the repository's own `paper-repro/repro/compare.py` as the estimator, and
owner rows computed from the toy records. The real-data test runs only when
SCALDP_REPRO_DIR names the paper-repro directory that holds the pinned records.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("matplotlib")
yaml = pytest.importorskip("yaml")

from scaldp.reporting.thesis import repro_figure as rf  # noqa: E402
from scaldp.reporting.thesis.published_figures import (  # noqa: E402
    CheckFailed,
    PublishedInputError,
)
from scaldp.resources import source_root  # noqa: E402

REAL = os.environ.get("SCALDP_REPRO_DIR")
COMPARE = source_root() / "paper-repro" / rf.ESTIMATOR


def _value(spec: rf.TaskSpec, arm: str, seed: int, step: int) -> float:
    if not spec.percentage:  # one seed leaves the floor in each arm
        lifted = seed == (3000 if arm == "ours" else 4000)
        return round(1.1 + (40.0 if lifted else 0.0) * step / spec.final_step, 3)
    offset = 3.0 if arm == "reference" else 0.0
    return round(500.0 * step / spec.final_step + seed / 1000 + offset, 3)


def _owner_rows(repro: Path) -> list[dict]:
    spec_ = importlib.util.spec_from_file_location("_test_compare", repro / rf.ESTIMATOR)
    compare = importlib.util.module_from_spec(spec_)
    sys.modules[spec_.name] = compare
    spec_.loader.exec_module(compare)

    rows = []
    for spec in rf.RUN_SET:
        final = {
            arm: np.array([_value(spec, arm, s, spec.final_step) for s in rf.SEEDS])
            for arm in rf.ARMS
        }
        row = {"id": spec.owner_row}
        if not spec.percentage:
            row.update(
                ours=f"1/5 leaves floor; reaches {final['ours'].max():.1f} and still rises",
                reference=f"1/5 clearly escapes to {final['reference'].max():.1f}",
                gap="not defined",
                status="not percentage-evaluable",
            )
        else:
            stats = {}
            for arm in rf.ARMS:
                low, high = compare.bootstrap_ci(final[arm])
                stats[arm] = (compare.iqm(final[arm]), (low, high))
                row[arm] = f"{stats[arm][0]:.1f} ({low:.1f}, {high:.1f})"
            gap = abs(stats["ours"][0] - stats["reference"][0]) / stats["reference"][0]
            overlap = compare.overlaps(stats["ours"][1], stats["reference"][1])
            row["gap"] = f"{gap * 100:.1f}%, intervals {'overlap' if overlap else 'do not overlap'}"
            row["status"] = "PASS" if gap <= compare.GATE and overlap else "FAIL"
        rows.append(row)
    return rows


@pytest.fixture
def toy(tmp_path):
    repro, source = tmp_path / "paper-repro", tmp_path / "source"
    for spec in rf.RUN_SET:
        for arm in rf.ARMS:
            for seed in rf.SEEDS:
                folder = repro / spec.arm_dir(arm) / f"seed{seed}"
                folder.mkdir(parents=True)
                for step in (spec.final_step // 2, spec.final_step):
                    identity = rf._identity(arm)
                    record = {
                        "step": step,
                        "seed": seed,
                        "arm": arm,
                        "task": spec.task,
                        identity["record_key"]: identity["commit"],
                        "wandb_run": f"{spec.task[:4]}{arm[0]}{seed}",
                        rf.METRIC: _value(spec, arm, seed, step),
                        "episode_length": 1000.0,
                        "num_episodes": rf.NUM_EPISODES,
                        "sampler": rf.SAMPLER,
                        "ode_coef": rf.ODE_COEF,
                    }
                    (folder / f"eval_{step}.json").write_text(json.dumps(record))
    (repro / rf.ESTIMATOR).parent.mkdir(parents=True)
    shutil.copyfile(COMPARE, repro / rf.ESTIMATOR)
    owner = source / rf.OWNER_FILE
    owner.parent.mkdir(parents=True)
    owner.write_text(yaml.safe_dump({"rows": _owner_rows(repro)}))
    manifest = rf.write_manifest(rf.pin(repro, source), source / rf.MANIFEST_PATH)
    return repro, source, manifest


def _run_set(toy):
    repro, source, manifest = toy
    return rf.ReproRunSet(manifest, repro, source)


def _record(toy, spec: rf.TaskSpec, arm="ours", seed=1000) -> Path:
    return toy[0] / spec.arm_dir(arm) / f"seed{seed}" / f"eval_{spec.final_step}.json"


def test_render_draws_exactly_the_pinned_seed_values(toy, tmp_path):
    files = rf.render(_run_set(toy), tmp_path / "out")
    checks = json.loads((tmp_path / "out" / "F14-checks.json").read_text())
    assert checks["passed"], checks["failures"]
    rows = list(csv.DictReader((tmp_path / "out" / "F14-data.csv").open()))
    walker = rf.RUN_SET[0]
    final = next(
        r for r in rows
        if r["task"] == walker.task and r["arm"] == "reference" and int(r["step"]) == walker.final_step
    )
    assert float(final["seed_2000"]) == _value(walker, "reference", 2000, walker.final_step)
    hopper = [r for r in rows if r["task"] == "HopperHop"]
    assert hopper and all(r["iqm"] == r["ci95_low"] == "" for r in hopper)
    assert {p.suffix for p in files} == {".png", ".pdf", ".csv", ".json"}


def test_a_changed_record_is_refused(toy):
    path = _record(toy, rf.RUN_SET[2])
    record = json.loads(path.read_text())
    record[rf.METRIC] += 1.0
    path.write_text(json.dumps(record))
    with pytest.raises(PublishedInputError, match="differs from the manifest"):
        rf.check_reproduction(_run_set(toy))


def test_a_missing_record_is_refused(toy):
    _record(toy, rf.RUN_SET[6], arm="reference", seed=5000).unlink()
    with pytest.raises(PublishedInputError, match="listed but missing"):
        rf.check_reproduction(_run_set(toy))


def test_a_changed_estimator_is_refused(toy):
    estimator = toy[0] / rf.ESTIMATOR
    estimator.write_text(estimator.read_text().replace("BOOTSTRAP_SEED = 42", "BOOTSTRAP_SEED = 7"))
    with pytest.raises(PublishedInputError, match="differs from the manifest"):
        rf.check_reproduction(_run_set(toy))


def test_a_record_from_another_run_fails_the_check(toy):
    manifest = json.loads(toy[2].read_text())
    manifest["tasks"][0]["arms"]["ours"]["wandb_runs"]["1000"] = "other-run"
    toy[2].write_text(json.dumps(manifest))
    checks, _ = rf.check_reproduction(_run_set(toy))
    assert not checks["passed"]
    assert any("not the pinned 'other-run'" in f for f in checks["failures"])
    with pytest.raises(CheckFailed):
        rf.render(_run_set(toy), toy[1] / "out")


def test_an_endpoint_that_differs_from_the_owner_fails_the_check(toy):
    repro, source, manifest_path = toy
    owner = source / rf.OWNER_FILE
    rows = yaml.safe_load(owner.read_text())["rows"]
    rows[1]["reference"] = "999.9 (1.0, 2.0)"
    owner.write_text(yaml.safe_dump({"rows": rows}))
    manifest = json.loads(manifest_path.read_text())
    manifest["owner"]["sha256"] = hashlib.sha256(owner.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    checks, _ = rf.check_reproduction(_run_set(toy))
    assert [f for f in checks["failures"] if f.startswith("CartpoleBalance/reference")]


def test_pin_refuses_a_seed_holding_two_runs(toy):
    path = _record(toy, rf.RUN_SET[0], seed=3000)
    record = json.loads(path.read_text())
    record["wandb_run"] = "second-run"
    path.write_text(json.dumps(record))
    with pytest.raises(PublishedInputError, match="records of 2 runs"):
        rf.pin(toy[0], toy[1])


def test_pin_refuses_a_record_without_a_wandb_run(toy):
    path = _record(toy, rf.RUN_SET[4], arm="reference", seed=2000)
    record = json.loads(path.read_text())
    record["wandb_run"] = None
    path.write_text(json.dumps(record))
    with pytest.raises(PublishedInputError, match="no wandb_run"):
        rf.pin(toy[0], toy[1])


@pytest.mark.skipif(not REAL, reason="set SCALDP_REPRO_DIR to the paper-repro directory")
def test_the_pinned_run_set_reproduces_the_parity_report():
    root = source_root()
    run_set = rf.ReproRunSet(root / rf.MANIFEST_PATH, Path(REAL), root)
    checks, _ = rf.check_reproduction(run_set)
    assert checks["passed"], checks["failures"]
