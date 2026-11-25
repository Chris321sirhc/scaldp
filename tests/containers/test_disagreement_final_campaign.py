"""Exercise submit.sh -> eval.sbatch campaign forwarding for the final headline panel."""
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
SLUG = "2026-11-02-go2-disagreement-final"


def test_real_submit_and_job_replay_forward_campaign_into_container(tmp_path):
    repo = tmp_path / "repo"
    kit = repo / "containers/kit"
    (kit / "campaigns").mkdir(parents=True)
    for relative in ("containers/kit/submit.sh", "containers/kit/eval.sbatch", "containers/site-profile.sh",
                     f"containers/kit/campaigns/{SLUG}.env"):
        shutil.copy2(ROOT / relative, repo / relative)
    (repo / "containers/kit-launch-common.sh").write_text('''
kit_launch_init() { :; }
LOGS="$REPO/logs"
CACHE=/tmp
SIF=stub.sif
KIT_WANDB_ENV=()
KIT_TMP_BIND=()
WANDB_MODE=disabled
''')
    stub_bin = tmp_path / "bin"
    stub_bin.mkdir()
    sbatch = stub_bin / "sbatch"
    sbatch.write_text('''#!/bin/bash
set -eu
printf '%s\\n' "$@" > "$CAPTURE_SUBMIT"
while [[ "$1" == --* ]]; do shift; done
export SLURM_JOB_ID=123 SLURM_ARRAY_JOB_ID=123 SLURM_ARRAY_TASK_ID=0
unset RUN_CAMPAIGN CAMPAIGN TASK ENTRY_POINT ARGS RUN_PURPOSE
exec bash "$@"
''')
    apptainer = stub_bin / "apptainer"
    apptainer.write_text('''#!/bin/bash
printf '%s\\n' "$@" > "$CAPTURE_CONTAINER"
''')
    sbatch.chmod(0o755)
    apptainer.chmod(0o755)
    submit_capture = tmp_path / "submit.argv"
    container_capture = tmp_path / "container.argv"
    result = subprocess.run(["bash", str(kit / "submit.sh"), SLUG, "eval"],
        env={"PATH": f"{stub_bin}:/usr/bin:/bin", "HOME": str(tmp_path), "REPO": str(repo),
             "SITE": "kit", "CAPTURE_SUBMIT": str(submit_capture), "CAPTURE_CONTAINER": str(container_capture)},
        capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    submit_args = submit_capture.read_text().splitlines()
    assert "--time=00:30:00" in submit_args
    assert "--partition=gpu_h100_short" in submit_args
    assert "--array=0-0" in submit_args
    assert not any(arg.startswith("--export") for arg in submit_args)
    args = container_capture.read_text().splitlines()
    assert f"RUN_CAMPAIGN={SLUG}" in args
    index = args.index("scripts/eval_disagreement_final.py")
    assert args[index + 1:] == ["Unitree-Go2-Rough-G1Cmd-FwdScan", "--output",
        f"/workspace/logs/{SLUG}/panel-123-0"]


def test_eval_shim_requires_managed_campaign_before_collection(monkeypatch):
    from scripts import eval_disagreement_final as shim
    calls = []
    monkeypatch.setattr(shim, "main", lambda argv: calls.append(argv))
    monkeypatch.delenv("RUN_CAMPAIGN", raising=False)
    with pytest.raises(SystemExit, match="campaign identity"):
        shim.run(["Unitree-Go2-Rough-G1Cmd-FwdScan", "--output", "/unused"])
    assert not calls
    with pytest.raises(SystemExit, match="requires Unitree-Go2-Rough-G1Cmd-FwdScan"):
        shim.run(["Unitree-Go2-Rough-G1Cmd-Depth", "--output", "/unused"])
    assert not calls
    monkeypatch.setenv("RUN_CAMPAIGN", SLUG)
    shim.run(["Unitree-Go2-Rough-G1Cmd-FwdScan", "--output", "/unused"])
    assert len(calls) == 1
    argv = calls[0]
    assert argv[argv.index("--spec") + 1].endswith(
        "eval/configs/comparisons/go2-disagreement-fwdscan.yaml"
    )
    assert argv[argv.index("--box") + 1].endswith(
        "eval/configs/disagreement/fwdscan-box.json"
    )
    assert argv[argv.index("--oracle") + 1] == "fwdscan_oracle"
    assert argv[argv.index("--condition") + 1] == "mixed"
    assert argv[argv.index("--panel-id") + 1] == "go2-fwdscan-mixed-headline-v1"
    assert argv[argv.index("--output") + 1] == "/unused"
    assert argv[argv.index("--device") + 1] == "cuda:0"
    assert "--student" not in argv and "--cell-id" not in argv and "--seed" not in argv
