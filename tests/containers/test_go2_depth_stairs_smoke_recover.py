"""Frame test for containers/kit-go2-depth-stairs-smoke-recover.sbatch: postprocess-only recovery chain."""

import hashlib, json, os, re, signal, subprocess, tempfile, time, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SBATCH = ROOT / "containers/kit-go2-depth-stairs-smoke-recover.sbatch"
NAME = "go2-depth.g1cmd.smoke.ppo-stairs-uniformnoise-s0-job424242"
PINS = {"source_commit": "a" * 40, "mjlab_commit": "b" * 40, "input_sha256": "c" * 64}
WBID = "synthetic-wbid-rec"


def leg(index, start, end):
    return {
        "leg": index,
        "ended": "complete",
        "start_transitions": start * 98304,
        "start_iterations": start,
        "target_transitions": end * 98304,
        "target_iterations": end,
        "end_transitions": end * 98304,
        "end_iterations": end,
        **PINS,
    }


GPU_UUID = "GPU-0a1b2c3d-1111-2222-3333-444455556666"


class StairsRecoverySbatchFrameTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        base = self.base = Path(self.tmp.name)
        root = self.root = base / "repo"
        for path in (
            "containers",
            "configs/trudi",
            "scripts",
            "artifacts/kit-eval-protocol",
        ):
            (root / path).mkdir(parents=True)
        for name in (
            "kit-naming.sh",
            "kit-env.sh",
            "kit-launch-common.sh",
            "site-profile.sh",
            "kit-preflight.sh",
            "kit-go2-depth-stairs-common.sh",
            "kit-go2-depth-stairs-smoke-recover.sbatch",
        ):
            shutil_copy = (ROOT / "containers" / name).read_bytes()
            (root / "containers" / name).write_bytes(shutil_copy)
        for f in (
            "scripts/go2_depth_smoke_evidence.py",
            "src/scaldp/tooling/go2_depth_smoke_evidence.py",
            "scripts/eval_routed_stratified.py",
            "src/scaldp/training_eval/eval_routed_stratified.py",
            "scripts/render_go2_depth_smoke_preview.py",
            "src/scaldp/tooling/render_go2_depth_smoke_preview.py",
            "scripts/check_go2_depth_stairs_smoke.py",
            "src/scaldp/tooling/check_go2_depth_stairs_smoke.py",
            "src/scaldp/tooling/check_go2_depth_smoke.py",
            "artifacts/kit-eval-protocol/model_144179200.pt",
            "configs/trudi/candidate_a_go2_depth_smoke.yaml",
            "configs/trudi/candidate_a_go2_depth_smoke_schema2.yaml",
        ):
            (root / f).parent.mkdir(parents=True, exist_ok=True)
            (root / f).write_bytes(b"entrypoint\n")
        (root / ".scaldp-commit").write_text("9" * 40 + "\n")
        self.native = base / "native" / NAME
        self.native.mkdir(parents=True)
        ident = {
            "run_name": NAME,
            "wandb_run_id": WBID,
            "producer_provenance": dict(PINS),
            "baseline_config": {
                "env": {"scene": {"num_envs": 4096}},
                "agent": {"num_steps_per_env": 24, "seed": 0, "logger": "wandb"},
            },
            "target_history": [leg(1, 0, 25), leg(2, 25, 50)],
        }
        (self.native / "ppo_run_identity.json").write_text(json.dumps(ident))
        (self.native / "legs.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in ident["target_history"])
        )
        (self.native / "run_complete.json").write_text(
            json.dumps(
                {
                    "target_iterations": 50,
                    "end_iterations": 50,
                    "target_transitions": 4915200,
                    "end_transitions": 4915200,
                }
            )
        )
        (self.native / "params").mkdir()
        (self.native / "params/agent.yaml").write_text("agent: {}\n")
        (self.native / "params/env.yaml").write_text("scene:\n  num_envs: 4096\n")
        for name in (
            "model_24.pt",
            "model_49.pt",
            "depth_encoder_init.pt",
            "metrics.jsonl",
            "online.json",
        ):
            (self.native / name).write_bytes(
                b"synthetic-native-" + name.encode() + b"\n"
            )
        self.attempt = base / "attempt"
        self.attempt.mkdir()
        (self.attempt / "launch.txt").write_text(
            f"identity={NAME} group=go2-depth-ppo-stairs-uniformnoise job_type=ppo\nslurm_job_id=7464617\nstage_exit_code=1\n"
        )
        (self.attempt / "gpu-memory.csv").write_text("12000\n12500\n")
        (self.attempt / "gpu-memory.stderr").write_text("")
        (self.attempt / "input-hashes.sha256").write_text("original inputs\n")
        (self.attempt / "slurm-output.log").write_text(
            "original failed chain snapshot\n"
        )
        (base / "bin").mkdir()
        (base / "unitree-rl-mjlab.sif").write_bytes(b"image")
        (base / "bin/apptainer").write_text(f"""#!/usr/bin/env bash
printf '%s\\n' "$*" >> "$APPTAINER_LOG"
declare -A host_of=(); prev=""
for a in "$@"; do
  if [[ "$prev" == --bind && "$a" == *:* ]]; then bind="${{a%:ro}}"; host_of["${{bind##*:}}"]="${{bind%%:*}}"; fi
  if [[ "$prev" == --env ]]; then export "${{a%%=*}}"="${{a#*=}}"; fi
  prev="$a"
done
translate() {{ local p="$1" best=""; for c in "${{!host_of[@]}}"; do [[ "$p" == "$c"/* || "$p" == "$c" ]] && [[ ${{#c}} -gt ${{#best}} ]] && best="$c"; done; [[ -n "$best" ]] && printf '%s' "${{host_of[$best]}}${{p#"$best"}}" || printf '%s' "$p"; }}
export PYTHONPATH="${{REAL_REPO:-}}/src:${{REAL_REPO:-}}${{PYTHONPATH:+:$PYTHONPATH}}"
img=""; for a in "$@"; do [[ -z "$img" && "$a" == *.sif ]] && img="$a"; done
[[ -n "$img" ]] || {{ echo "fake apptainer: no .sif image in argv" >&2; exit 2; }}
after=(); seen=0
for a in "$@"; do if [[ "$a" == "$img" ]]; then seen=1; elif (( seen )); then after+=("$a"); fi; done
for a in "${{after[@]}}"; do case "$a" in --nv|--bind|--env|--pwd|--ro|--contain|--cleanenv) echo "fake apptainer: apptainer option after image: $a" >&2; exit 2;; esac; done
if [[ "${{after[0]}}" == python && "${{after[1]}}" == -c ]]; then
  shim='import sys, types; mod = types.ModuleType("scaldp.checkpoints.io"); mod.load_checkpoint = None; sys.modules["scaldp.checkpoints.io"] = mod;'
  args=(); for a in "${{after[@]:3}}"; do args+=("$(translate "$a")"); done
  (cd / && exec python3 -c "${{shim}}${{after[2]}}" "${{args[@]}}"); exit $?
fi
if [[ "${{after[0]}}" == python && "${{after[2]}}" == stage-stairs-schema2 ]]; then
  [[ -n "${{STAGE_FAIL:-}}" ]] && {{ echo "fake stage: induced failure" >&2; exit 2; }}
  run="$(translate "${{after[3]}}")"; package="$(translate "${{after[4]}}")"; want="${{after[6]}}"
  [[ -d "$run" && ! -e "$package" && "$want" == {WBID} ]] || {{ echo "fake stage: missing source run, existing package, or wrong W&B id" >&2; exit 2; }}
  [[ "$(basename "$run")" == {NAME} ]] || {{ echo "fake stage: native source basename differs from the run identity" >&2; exit 2; }}
  python3 - "$run" "$package" "$want" <<'PY'
import hashlib, json, pathlib, shutil, sys
run, package, want = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
ident = json.loads((run / "ppo_run_identity.json").read_text())
if ident.get("wandb_run_id") != want: raise SystemExit("fake stage: producer W&B identity mismatch")
shutil.copytree(run, package / "run", symlinks=False)
pins = ident["producer_provenance"]; digest = hashlib.sha256((package / "run/model_49.pt").read_bytes()).hexdigest()
print(json.dumps({{"invocation": "stage-stairs-schema2", "transport_rehearsal": "local_staging_only",
    "kit_run_uid": ident["run_name"].rsplit("-", 1)[-1], "schema2_acceptance": "not_established",
    "run_name": ident["run_name"], "source_commit": pins["source_commit"], "mjlab_commit": pins["mjlab_commit"],
    "input_sha256": pins["input_sha256"], "wandb_run_id": want, "checkpoint": "run/model_49.pt", "checkpoint_sha256": digest,
    "artifacts": ["run/ppo_run_identity.json", "run/run_complete.json", "run/legs.jsonl",
                  "run/params/agent.yaml", "run/params/env.yaml", "run/model_49.pt"]}}, sort_keys=True))
PY
  exit 0
fi
if [[ "${{after[0]}}" == python && "${{after[1]}}" == scripts/eval_routed_stratified.py ]]; then
  [[ -n "${{DIAG_FAIL:-}}" ]] && {{ echo "fake eval: induced failure" >&2; exit 2; }}
  eval_args=("${{after[@]:2}}"); declare -A opt=(); rows=""
  for ((i=0; i<${{#eval_args[@]}}; i++)); do
    if [[ "${{eval_args[i]}}" == --rows ]]; then rows=""
      while [[ $((i + 1)) -lt ${{#eval_args[@]}} && "${{eval_args[i+1]}}" != --* ]]; do i=$((i+1)); rows="$rows ${{eval_args[i]}}"; done
      opt["--rows"]="${{rows# }}"
    elif [[ "${{eval_args[i]}}" == --* ]]; then opt["${{eval_args[i]}}"]="$(translate "${{eval_args[i+1]}}")"; i=$((i+1)); fi
  done
  [[ -n "${{opt[--checkpoint]}}" && -f "${{opt[--checkpoint]}}" && -n "${{opt[--protocol-checkpoint]}}" && "${{opt[--episodes]}}" == 20 && "${{opt[--rows]}}" == "0 3 6 9" && -n "${{opt[--output]}}" ]] || {{ echo "fake eval: unexpected argv" >&2; exit 2; }}
  python3 - "${{opt[--output]}}" <<'PY'
import hashlib, json, pathlib, sys
output = pathlib.Path(sys.argv[1])
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps({{"task_id": "Unitree-Go2-Stairs-G1Cmd-Depth", "policy": "depth-ppo", "rows": [0, 3, 6, 9], "episodes_per_row": 20, "evaluation_complete": False, "wandb_run_id": None}}, sort_keys=True) + "\\n")
output.with_name(output.stem + ".provenance.json").write_text(json.dumps({{"entry_point": "eval_routed_stratified.py", "site": "kit"}}, sort_keys=True) + "\\n")
PY
  exit 0
fi
if [[ "${{after[0]}}" == python && "${{after[1]}}" == scripts/render_go2_depth_smoke_preview.py ]]; then
  [[ -n "${{PREVIEW_FAIL:-}}" ]] && {{ echo "fake preview: induced failure" >&2; exit 2; }}
  declare -A opt=()
  for ((i=2; i<${{#after[@]}}; i++)); do if [[ "${{after[i]}}" == --* ]]; then opt["${{after[i]}}"]="$(translate "${{after[i+1]}}")"; i=$((i+1)); fi; done
  [[ "${{opt[--arm]}}" == b && -n "${{opt[--sha256]}}" && -f "${{opt[--checkpoint]}}" && -n "${{opt[--output]}}" && -f "${{opt[--config]}}" && -f "${{opt[--protocol-checkpoint]}}" ]] || {{ echo "fake preview: unexpected argv" >&2; exit 2; }}
  [[ "$(sha256sum "${{opt[--checkpoint]}}" | cut -d' ' -f1)" == "${{opt[--sha256]}}" ]] || {{ echo "fake preview: checkpoint sha differs from --sha256" >&2; exit 2; }}
  python3 - "${{opt[--output]}}" <<'PY'
import json, pathlib, sys
output = pathlib.Path(sys.argv[1]); output.parent.mkdir(parents=True, exist_ok=True)
output.write_bytes(b"synthetic-preview-video\\n"); output.with_name(output.stem + ".camera.png").write_bytes(b"witness\\n")
output.with_suffix(".capture.json").write_text(json.dumps({{"schema_version": "go2-depth-smoke-preview/v2", "arm": "b"}}, sort_keys=True) + "\\n")
PY
  exit 0
fi
if [[ "${{after[0]}}" == python && "${{after[1]}}" == scripts/check_go2_depth_stairs_smoke.py ]]; then
  case "${{after[2]}}" in receipt-recovery|check-recovery) ;; *) echo "fake checker: unexpected argv: ${{after[*]}}" >&2; exit 2;; esac
  package="$(translate "${{after[3]}}")"
  [[ -d "$package" ]] || {{ echo "fake checker: package absent" >&2; exit 2; }}
  [[ -n "${{RECEIPT_FAIL:-}}" && "${{after[2]}}" == receipt-recovery ]] && {{ echo "fake checker: induced receipt failure" >&2; exit 2; }}
  [[ -n "${{CHECK_FAIL:-}}" && "${{after[2]}}" == check-recovery ]] && {{ echo "fake checker: induced check failure" >&2; exit 2; }}
  [[ "${{after[2]}}" == check-recovery ]] && printf 'DEPTH STAIRS SMOKE ppo RECOVERY PASS\\n'
  exit 0
fi
exit 0
""")
        (base / "bin/nvidia-smi").write_text(
            '#!/usr/bin/env python3\nimport os, sys, time\nif "--query-gpu=uuid" in sys.argv:\n    print(*os.environ["FAKE_GPU_UUIDS"].split(","), sep="\\n"); sys.exit(0)\nopen(os.environ["NVIDIA_PID"], "w").write(str(os.getpid()))\nwhile True:\n    print("9000", flush=True)\n    time.sleep(0.05)\n'
        )
        for name, body in (
            ("ws_find", f'#!/usr/bin/env bash\necho "{base}"\n'),
            (
                "curl",
                '#!/usr/bin/env bash\ncat >/dev/null; printf \'{{"data":{{"viewer":{{"username":"fixture"}}}}}}\\n\'\n',
            ),
        ):
            (base / "bin" / name).write_text(body)
        for name in ("apptainer", "ws_find", "curl", "nvidia-smi"):
            (base / "bin" / name).chmod(0o755)
        self.nvidia_pid = base / "nvidia.pid"
        self.apptainer_log = base / "apptainer.args"
        self.out = (
            root
            / "logs/herdr-scratch/go2-depth/smokes/ppo/stairs"
            / ("recovery-" + NAME)
        )

    def env(self, **over):
        values = {
            "PATH": f"{self.base}/bin:{os.environ['PATH']}",
            "REPO": str(self.root),
            "SLURM_JOB_ID": "424242",
            "CUDA_VISIBLE_DEVICES": "0",
            "GPU_DEVICE_ORDINAL": "0",
            "SLURM_JOB_GPUS": "1",
            "FAKE_GPU_UUIDS": GPU_UUID,
            "SCALDP_NATIVE_RUN": str(self.native),
            "SCALDP_ATTEMPT_DIR": str(self.attempt),
            "SCALDP_OUTPUT": str(self.out),
            "SCALDP_WANDB_RUN_ID": WBID,
            "SCALDP_SOURCE_COMMIT": PINS["source_commit"],
            "SCALDP_MJLAB_COMMIT": PINS["mjlab_commit"],
            "SCALDP_INPUT_SHA256": PINS["input_sha256"],
            "NVIDIA_PID": str(self.nvidia_pid),
            "APPTAINER_LOG": str(self.apptainer_log),
            "REAL_REPO": str(ROOT),
        }
        for key, value in over.items():
            values.pop(key, None) if value is None else values.__setitem__(
                key, str(value)
            )
        return {**os.environ, **values}

    def run_frame(self, **over):
        return subprocess.run(
            [
                "bash",
                str(self.root / "containers/kit-go2-depth-stairs-smoke-recover.sbatch"),
            ],
            cwd=self.root,
            env=self.env(**over),
            text=True,
            capture_output=True,
            timeout=120,
        )

    def test_submit_contract_directives_are_present(self):
        text = SBATCH.read_text()
        for directive in (
            "--partition=gpu_h100_short",
            "--time=00:30:00",
            "--gres=gpu:1",
            "--cpus-per-task=24",
            "--export=ALL",
            "--no-requeue",
            "--exclude=uc3n082,uc3n088",
        ):
            self.assertIn(directive, text, directive)
        self.assertNotIn("--array", text)

    def test_recovery_chain_stages_seals_and_passes_with_attempt_audit(self):
        result = self.run_frame()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("DEPTH STAIRS SMOKE ppo RECOVERY PASS", result.stdout)
        self.assertIn("stairs recovery local gates complete", result.stderr)
        launch = (self.out / "recovery-launch.txt").read_text()
        for value in (
            f"recovery_recipe=kit-go2-depth-stairs-smoke-recover.sbatch consumer_source_commit={'9' * 40} code_and_diff_tree_sha256=",
            f"producer_pins={PINS['source_commit']} {PINS['mjlab_commit']} {PINS['input_sha256']}",
            "slurm_job_id=424242",
            "gpu_memory_scope=postprocess",
            "gpu_memory_start_utc=",
            "stage_exit_code=0",
            "diagnostic_exit_code=0",
            "preview_exit_code=0",
            "online_evidence_copy=producer_to_package bytes=",
            "gpu_memory_end_utc=",
            "evidence_sealed=",
            "receipt_exit_code=0",
            "check_exit_code=0",
            "chain_state=local_recovery_check_passed",
            f"check_go2_depth_stairs_smoke.py receipt-recovery /workspace/{self.out.relative_to(self.root)}",
            f"check_go2_depth_stairs_smoke.py check-recovery /workspace/{self.out.relative_to(self.root)}",
        ):
            self.assertIn(value, launch, value)
        order = [
            launch.index(stamp)
            for stamp in (
                "slurm_job_id=",
                "gpu_memory_start_utc=",
                "stage_exit_code=",
                "diagnostic_exit_code=",
                "preview_exit_code=",
                "gpu_memory_end_utc=",
                "evidence_sealed=",
                "receipt_exit_code=",
                "check_exit_code=",
            )
        ]
        self.assertEqual(order, sorted(order))
        for name in (
            "launch.txt",
            "gpu-memory.csv",
            "gpu-memory.stderr",
            "input-hashes.sha256",
            "slurm-output.log",
        ):
            self.assertTrue((self.out / "attempt" / name).is_file(), name)
            self.assertEqual(
                (self.out / "attempt" / name).read_bytes(),
                (self.attempt / name).read_bytes(),
                name,
            )
        self.assertEqual(
            (self.out / "online.json").read_bytes(),
            (self.native / "online.json").read_bytes(),
        )
        self.assertTrue(
            (self.out / "gpu-memory-postprocess.csv").read_text().startswith("9000\n")
        )
        self.assertTrue(
            (self.out / "input-hashes.sha256")
            .read_text()
            .startswith(hashlib.sha256(b"image").hexdigest())
            or "unitree-rl-mjlab.sif" in (self.out / "input-hashes.sha256").read_text()
        )
        stage = json.loads((self.out / "stage-result.json").read_text())
        self.assertEqual(
            (stage["run_name"], stage["wandb_run_id"], stage["kit_run_uid"]),
            (NAME, WBID, "job424242"),
        )
        self.assertEqual(
            stage["checkpoint_sha256"],
            hashlib.sha256((self.out / "run/model_49.pt").read_bytes()).hexdigest(),
        )
        argv = self.apptainer_log.read_text().splitlines()
        gate_line = [line for line in argv if "python -c" in line][0]
        self.assertNotIn("--nv", gate_line)
        self.assertIn(f"/workspace/native/{NAME}:ro", gate_line)
        stage_line = [line for line in argv if "stage-stairs-schema2" in line][0]
        self.assertNotIn("--nv", stage_line)
        self.assertIn(
            f"stage-stairs-schema2 /workspace/native/{NAME} /workspace/", stage_line
        )
        diag_line = [line for line in argv if "eval_routed_stratified.py" in line][0]
        preview_line = [
            line for line in argv if "render_go2_depth_smoke_preview.py" in line
        ][0]
        for gpu_line in (diag_line, preview_line):
            self.assertLess(gpu_line.index("--nv"), gpu_line.index(".sif"), gpu_line)
        for piece in (
            f"--checkpoint /workspace/{self.out.relative_to(self.root)}/run/model_49.pt",
            "--protocol-checkpoint /workspace/artifacts/kit-eval-protocol/model_144179200.pt",
            "--episodes 20 --rows 0 3 6 9",
        ):
            self.assertIn(piece, diag_line, piece)
        self.assertIn(f"/workspace/native/{NAME}:ro", diag_line)
        for line in (line for line in argv if ".sif" in line and "native-run" in line):
            self.assertIn("/workspace/native-run:ro", line, line)
        self.assertRaises(
            ProcessLookupError, os.kill, int(self.nvidia_pid.read_text()), 0
        )

    def test_stage_diagnostic_preview_failures_stop_later_work_and_sampler(self):
        for over, marker, absent in (
            (
                {"STAGE_FAIL": "1"},
                "recovery staging failed",
                "eval_routed_stratified.py",
            ),
            (
                {"DIAG_FAIL": "1"},
                "diagnostic failed",
                "render_go2_depth_smoke_preview.py",
            ),
            ({"PREVIEW_FAIL": "1"}, "preview failed", "receipt-recovery"),
        ):
            self.setUp()
            result = self.run_frame(**over)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn(marker, result.stderr)
            self.assertNotIn(absent, self.apptainer_log.read_text())
            self.assertRaises(
                ProcessLookupError, os.kill, int(self.nvidia_pid.read_text()), 0
            )

    def test_receipt_or_check_failure_refuses_pass(self):
        for over, marker in (
            ({"RECEIPT_FAIL": "1"}, "recovery receipt failed"),
            ({"CHECK_FAIL": "1"}, "recovery check failed"),
        ):
            self.setUp()
            result = self.run_frame(**over)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn(marker, result.stderr)
            self.assertNotIn("RECOVERY PASS", result.stdout + result.stderr)
            self.assertNotIn(
                "chain_state=local_recovery_check_passed",
                (self.out / "recovery-launch.txt").read_text(),
            )
            self.assertRaises(
                ProcessLookupError, os.kill, int(self.nvidia_pid.read_text()), 0
            )

    def test_preflight_refusals_fail_before_sampler(self):
        cases = (
            (
                "attempt evidence must be a real directory",
                {"SCALDP_ATTEMPT_DIR": "__absent__"},
            ),
            ("native producer pins differ", {"SCALDP_SOURCE_COMMIT": "d" * 40}),
            ("refusing stale output", {"STALE": "1"}),
            (
                "exactly one visible GPU",
                {"FAKE_GPU_UUIDS": GPU_UUID + "," + GPU_UUID.replace("0a1b", "9f8e")},
            ),
            ("exactly one visible GPU", {"FAKE_GPU_UUIDS": ""}),
            ("native W&B id differs", {"SCALDP_WANDB_RUN_ID": "other"}),
        )
        for marker, over in cases:
            self.setUp()
            stale = None
            if over.get("SCALDP_ATTEMPT_DIR") == "__absent__":
                over["SCALDP_ATTEMPT_DIR"] = str(self.base / "absent")
            if over.get("STALE") == "1":
                self.out.mkdir(parents=True)
                (self.out / "keep").write_text("x")
                stale = self.out / "keep"
            result = self.run_frame(**{k: v for k, v in over.items() if k != "STALE"})
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn(marker, result.stderr)
            self.assertFalse(self.nvidia_pid.exists(), marker)
            if stale:
                self.assertTrue(stale.exists())

    def test_consumer_manifest_changes_when_imported_helper_changes(self):
        text = SBATCH.read_text()
        match = re.search(r'consumer_manifest="\$\((.+?)\)"', text)
        self.assertIsNotNone(match, "consumer_manifest pipeline missing from sbatch")
        cmd = match.group(1)
        self.assertIn("src/scaldp/tooling/check_go2_depth_smoke.py", cmd)
        paths_match = re.search(r"sha256sum\s+(.+?)\s*\|\s*sha256sum", cmd)
        self.assertIsNotNone(
            paths_match, "sha256sum file list missing from consumer_manifest pipeline"
        )
        files = paths_match.group(1).split()
        idx = files.index("src/scaldp/tooling/check_go2_depth_stairs_smoke.py")
        self.assertEqual(files[idx + 1], "src/scaldp/tooling/check_go2_depth_smoke.py")
        for rel in files:
            self.assertTrue(
                (self.root / rel).is_file(),
                f"named file missing in fixture checkout: {rel}",
            )
        m1 = subprocess.check_output(
            ["bash", "-euo", "pipefail", "-c", cmd],
            cwd=self.root,
            env={**os.environ, "REPO": str(self.root)},
            text=True,
        ).strip()
        self.assertRegex(m1, r"^[0-9a-f]{64}$")
        helper = self.root / "src/scaldp/tooling/check_go2_depth_smoke.py"
        helper.write_text("tampered helper content\n")
        m2 = subprocess.check_output(
            ["bash", "-euo", "pipefail", "-c", cmd],
            cwd=self.root,
            env={**os.environ, "REPO": str(self.root)},
            text=True,
        ).strip()
        self.assertRegex(m2, r"^[0-9a-f]{64}$")
        self.assertNotEqual(m1, m2)
        helper.unlink()
        res = subprocess.run(
            ["bash", "-euo", "pipefail", "-c", cmd],
            cwd=self.root,
            env={**os.environ, "REPO": str(self.root)},
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("src/scaldp/tooling/check_go2_depth_smoke.py", res.stderr)


if __name__ == "__main__":
    unittest.main()
