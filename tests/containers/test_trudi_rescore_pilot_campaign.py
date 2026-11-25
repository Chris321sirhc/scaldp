"""The approved TruDi correction pilot cannot silently become another array."""
from pathlib import Path
import shlex
import subprocess


ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN = ROOT / "containers/kit/campaigns/2026-10-25-go2-depth-trudi-rescore-pilot.env"


def values(overrides=()):
    script = "\n".join([
        "set -eu",
        "ws_find() { echo /scratch/pilot-test; }",
        *overrides,
        f"source {shlex.quote(str(CAMPAIGN))}",
        "env",
    ])
    result = subprocess.run(["bash", "-c", script], env={"PATH": "/usr/bin:/bin"},
                            capture_output=True, text=True, check=True, timeout=10)
    return dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)


def test_pilot_is_exactly_one_short_kit_evaluation():
    result = values(["export ARRAY=0-999 TIME=72:00:00 PARTITION=gpu_h100"])
    assert result["ARRAY"] == "0-0"
    assert result["TIME"] == "00:30:00"
    assert result["PARTITION"] == "gpu_a100_short"
    assert result["TASK"] == "Unitree-Go2-Rough-G1Cmd-Depth"
    assert result["ROBOT"] == "go2" and result["RUN_SITE"] == "kit"
    assert result["ENTRY_POINT"] == "eval_waves_rescore.py"


def test_pilot_names_only_the_canonical_first_checkpoint():
    result = values()
    assert shlex.split(result["CELL_0_ARGS"]) == [
        "--run-dir", "/workspace/logs/2026-10-17-go2-depth-final-mixed/"
        "go2-depth.g1cmd.trudi-base-mixed-uniformnoise-s0-job7840267-0",
        "--checkpoints", "15204352",
    ]
    assert not any(key.startswith("CELL_1_") for key in result)


def test_default_outputs_are_isolated_and_explicit_paths_survive_replay():
    result = values()
    assert result["LOGS"] == "/scratch/pilot-test/scaldp-logs-trudi-rescore-pilot-20261025"
    result = values(["export REPO=/isolated/source LOGS=/isolated/results SIF=/existing/verified.sif"])
    assert result["REPO"] == "/isolated/source"
    assert result["LOGS"] == "/isolated/results"
    assert result["SIF"] == "/existing/verified.sif"
