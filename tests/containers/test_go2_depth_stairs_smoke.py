import hashlib, json, os, re, shutil, signal, subprocess, tempfile, time, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COMMON = ROOT / "containers/kit-go2-depth-stairs-common.sh"


def hashed_inputs():
    text = COMMON.read_text()
    match = re.search(r"local -a inputs=\((.*?)\n  \)", text, re.S)
    if match is None:
        raise AssertionError("stairs provenance input list was not found")
    return match.group(1).split()


def copy_hashed_inputs(root):
    for relative in hashed_inputs():
        source = ROOT / relative
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if source.is_file():
            shutil.copyfile(source, destination)
        else:
            destination.write_text("synthetic hashed input\n")


class StairsSmokeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        base = Path(self.tmp.name)
        self.root = base / "repo"
        seed = base / "mjlab-seed"
        for relative in hashed_inputs():
            if relative.startswith("unitree_rl_mjlab/"):
                continue
            source = ROOT / relative
            destination = self.root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if source.is_file():
                shutil.copyfile(source, destination)
            else:
                destination.write_text("synthetic hashed input\n")
        task_input = hashed_inputs()[-1]
        seed_input = seed / task_input.removeprefix("unitree_rl_mjlab/")
        seed_input.parent.mkdir(parents=True)
        shutil.copyfile(ROOT / task_input, seed_input)
        subprocess.run(["git", "init", "-q", str(seed)], check=True)
        subprocess.run(["git", "-C", str(seed), "add", "."], check=True)
        subprocess.run(
            [
                "git",
                "-C",
                str(seed),
                "-c",
                "user.name=x",
                "-c",
                "user.email=x",
                "commit",
                "-qm",
                "fixture",
            ],
            check=True,
        )
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        subprocess.run(
            [
                "git",
                "-C",
                str(self.root),
                "-c",
                "protocol.file.allow=always",
                "submodule",
                "add",
                "-q",
                str(seed),
                "unitree_rl_mjlab",
            ],
            check=True,
        )
        subprocess.run(["git", "-C", str(self.root), "add", "."], check=True)
        subprocess.run(
            [
                "git",
                "-C",
                str(self.root),
                "-c",
                "user.name=x",
                "-c",
                "user.email=x",
                "commit",
                "-qm",
                "fixture",
            ],
            check=True,
        )

    def helper(self, function, *args):
        return subprocess.run(
            [
                "bash",
                "-c",
                'source "$1"; shift; ' + function + ' "$@"',
                "helper",
                str(ROOT / "containers/kit-go2-depth-stairs-common.sh"),
                *map(str, args),
            ],
            text=True,
            capture_output=True,
        )

    def pins(self):
        result = self.helper("kit_go2_depth_stairs_resolve_provenance", self.root)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout.strip().split()

    def test_canonical_input_digest_matches_copied_roots(self):
        clone = Path(self.tmp.name) / "copied-root"
        copy_hashed_inputs(clone)
        cmd = 'source "$1"; kit_go2_depth_stairs_input_sha256 "$2"'
        hashes = [
            subprocess.check_output(
                [
                    "bash",
                    "-c",
                    cmd,
                    "hash",
                    str(ROOT / "containers/kit-go2-depth-stairs-common.sh"),
                    str(root),
                ],
                text=True,
            ).strip()
            for root in (self.root, clone)
        ]
        self.assertEqual(hashes[0], hashes[1])

    def test_gitlink_mismatch_fails_closed(self):
        child = self.root / "unitree_rl_mjlab"
        changed = child / hashed_inputs()[-1].removeprefix("unitree_rl_mjlab/")
        changed.write_text("changed\n")
        subprocess.run(["git", "-C", str(child), "add", "."], check=True)
        subprocess.run(["git", "-C", str(child), "-c", "user.name=x", "-c", "user.email=x", "commit", "-qm", "drift"], check=True)
        result = self.helper("kit_go2_depth_stairs_resolve_provenance", self.root)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("gitlink", result.stderr)

    def test_deploy_stamps_verify_without_git_and_reject_bad_or_missing_stamps(self):
        source, mjlab, digest = self.pins()
        shutil.rmtree(self.root / ".git")
        (self.root / "unitree_rl_mjlab/.git").unlink()
        source_stamp = self.root / ".scaldp-commit"
        mjlab_stamp = self.root / ".scaldp-mjlab-commit"
        source_stamp.write_text(source + "\n")
        mjlab_stamp.write_text(mjlab + "\n")
        self.assertEqual(
            self.helper(
                "kit_go2_depth_stairs_verify_provenance",
                self.root,
                source,
                mjlab,
                digest,
            ).returncode,
            0,
        )
        for stamp, value in ((source_stamp, ""), (mjlab_stamp, "malformed\n")):
            old = stamp.read_text()
            stamp.write_text(value)
            self.assertNotEqual(
                self.helper(
                    "kit_go2_depth_stairs_resolve_provenance", self.root
                ).returncode,
                0,
            )
            stamp.write_text(old)
        mjlab_stamp.unlink()
        self.assertNotEqual(
            self.helper(
                "kit_go2_depth_stairs_resolve_provenance", self.root
            ).returncode,
            0,
        )
        mjlab_stamp.write_text(mjlab + "\n")
        path = self.root / hashed_inputs()[-1]
        path.write_text("tampered deploy bytes\n")
        self.assertNotEqual(
            self.helper(
                "kit_go2_depth_stairs_verify_provenance",
                self.root,
                source,
                mjlab,
                digest,
            ).returncode,
            0,
        )

    def test_content_and_each_expected_pin_mismatch_fail_verification(self):
        source, mjlab, digest = self.pins()
        expected = [source, mjlab, digest]
        for index, bad in enumerate(("0" * 40, "1" * 40, "2" * 64)):
            altered = expected.copy()
            altered[index] = bad
            result = self.helper(
                "kit_go2_depth_stairs_verify_provenance", self.root, *altered
            )
            self.assertNotEqual(result.returncode, 0)
        (self.root / hashed_inputs()[-1]).write_text("tampered input\n")
        self.assertNotEqual(
            self.helper(
                "kit_go2_depth_stairs_verify_provenance",
                self.root,
                source,
                mjlab,
                digest,
            ).returncode,
            0,
        )


class StairsSmokeSbatchFrameTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        base = self.base = Path(self.tmp.name)
        root = self.root = base / "repo"
        copy_hashed_inputs(root)
        shutil.copyfile(ROOT / "containers/kit-go2-depth-stairs-smoke.sbatch", root / "containers/kit-go2-depth-stairs-smoke.sbatch")
        (root / "containers/kit").mkdir(exist_ok=True)
        (root / "containers/kit/train.sbatch").write_text("""#!/usr/bin/env bash
 target="$4"; name="$5"
 w=${SCALDP_DEPTH_SMOKE_WITNESSES-<unset>}; [[ $w == 0 ]] && w=; printf 'args=%s\\nwitnesses=%s\\nrun_name=%s\\n' "$*" "$w" "${RUN_NAME-<unset>}" >> "$LEG1_LOG"
 [[ "$1" == kit && "$2" == 2026-10-16-go2-depth-stairs-smoke && "$3" == "$REPO" && ( "$target" == 25 || "$target" == 50 ) && "$name" == "$RUN_NAME" ]] || exit 87
 if [[ -n "${LEG1_STARTED:-}" ]]; then touch "$LEG1_STARTED"; trap 'echo TERM >> "$LEG1_LOG"; exit 0' TERM; while :; do sleep 0.05; done; fi
 [[ "$target" == 25 && -n "${DRIFT:-}" ]] && printf 'tampered input\\n' >> "$REPO/configs/trudi/managed_go2_depth_ppo_intent.yaml"
 run="$LOGS/rsl_rl/go2_depth_velocity/$RUN_NAME"; mkdir -p "$run"
 python3 - "$run" "$name" "$target" "$((4096 * 24 * $target))" "$SCALDP_SOURCE_COMMIT" "$SCALDP_MJLAB_COMMIT" "$SCALDP_INPUT_SHA256" <<'PY'
import json, os, pathlib, sys
run = pathlib.Path(sys.argv[1]); name = sys.argv[2]; updates = int(sys.argv[3]); trans = int(sys.argv[4])
ident_path = run / "ppo_run_identity.json"; ident = json.loads(ident_path.read_text()) if ident_path.exists() else {"run_name": name, "wandb_run_id": "synthetic-wbid-p19b",
    "producer_provenance": {"source_commit": sys.argv[5], "mjlab_commit": sys.argv[6], "input_sha256": sys.argv[7]}, "baseline_config": {"env": {"scene": {"num_envs": 4096}}, "agent": {"num_steps_per_env": 24, "seed": 0, "logger": "wandb"}}, "target_history": []}; row = {"leg": len(ident["target_history"]) + 1, "ended": "complete", "start_transitions": 0 if updates == 25 else 2457600, "start_iterations": 0 if updates == 25 else 25,
       "target_transitions": trans, "target_iterations": updates, "end_transitions": trans, "end_iterations": updates}
ident["target_history"].append(row); ident_path.write_text(json.dumps(ident))
with (run / "legs.jsonl").open("a") as handle: handle.write(json.dumps({**row, "start_transitions": 100 if os.environ.get("CLOCK_DRIFT") and updates == 25 else row["start_transitions"], "source_commit": "d" * 40 if os.environ.get("ROW_DRIFT") and updates == 25 else sys.argv[5], "mjlab_commit": sys.argv[6], "input_sha256": sys.argv[7]}) + "\\n")
(run / "run_complete.json").write_text(json.dumps({"target_transitions": trans, "target_iterations": updates, "end_transitions": trans, "end_iterations": updates}))
(run / ("model_%d.pt" % (updates - 1))).write_bytes(b"synthetic-checkpoint\\n")
if not os.environ.get("NO_ONLINE"):
    online = {"online_mode": "online", "wandb_run_id": ident["wandb_run_id"], "run_name": name,
              "url": "https://wandb.ai/%s/%s/runs/%s" % (os.environ.get("WANDB_ENTITY", "fake-entity"), os.environ.get("WANDB_PROJECT", "mjlab"), ident["wandb_run_id"]),
              "entity": os.environ.get("WANDB_ENTITY", "fake-entity"), "project": os.environ.get("WANDB_PROJECT", "mjlab"),
              "group": os.environ.get("WANDB_RUN_GROUP", ""), "tags": [t for t in os.environ.get("WANDB_TAGS", "").split(",") if t] + ["task:Unitree-Go2-Stairs-G1Cmd-Depth"],
              "train_config": {"experiment_name": "go2_depth_velocity", "run_name": name, "seed": 0, "max_iterations": 25}}
    (run / "online.json").write_text(json.dumps(online, sort_keys=True) + "\\n")
PY
 exit "${LEG1_EXIT:-0}"
""")
        (root / "containers/kit/train.sbatch").chmod(0o755)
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
        digest = subprocess.check_output(
            [
                "bash",
                "-c",
                'source "$1"; kit_go2_depth_stairs_input_sha256 "$2"',
                "h",
                str(ROOT / "containers/kit-go2-depth-stairs-common.sh"),
                str(root),
            ],
            text=True,
        ).strip()
        (root / ".scaldp-commit").write_text("a" * 40 + "\n")
        (root / ".scaldp-mjlab-commit").write_text("b" * 40 + "\n")
        self.pins = ("a" * 40, "b" * 40, digest)
        self.scratch = (
            root / "logs/herdr-scratch/go2-depth/smokes/ppo/stairs/.attempt-424242"
        )
        self.out = (
            root
            / "logs/herdr-scratch/go2-depth/smokes/ppo/stairs/go2-depth.g1cmd.smoke.ppo-stairs-uniformnoise-s0-job424242"
        )
        (base / "bin").mkdir()
        (base / "unitree-rl-mjlab.sif").write_bytes(b"image")
        (base / "bin/apptainer").write_text("""#!/usr/bin/env bash
printf '%s\\n' "$*" >> "$APPTAINER_LOG"
declare -A host_of=(); prev=""
for a in "$@"; do
  if [[ "$prev" == --bind && "$a" == *:* ]]; then host_of["${a##*:}"]="${a%%:*}"; fi
  if [[ "$prev" == --env ]]; then export "${a%%=*}"="${a#*=}"; fi
  prev="$a"
done
translate() { local p="$1" best=""; for c in "${!host_of[@]}"; do [[ "$p" == "$c"/* && ${#c} -gt ${#best} ]] && best="$c"; done; [[ -n "$best" ]] && printf '%s' "${host_of[$best]}${p#"$best"}" || printf '%s' "$p"; }
export PYTHONPATH="${REAL_REPO:-}/src:${REAL_REPO:-}${PYTHONPATH:+:$PYTHONPATH}"
img=""; for a in "$@"; do [[ -z "$img" && "$a" == *.sif ]] && img="$a"; done
[[ -n "$img" ]] || { echo "fake apptainer: no .sif image in argv" >&2; exit 2; }
after=(); seen=0
for a in "$@"; do if [[ "$a" == "$img" ]]; then seen=1; elif (( seen )); then after+=("$a"); fi; done
for a in "${after[@]}"; do case "$a" in --nv|--bind|--env|--pwd|--ro|--contain|--cleanenv) echo "fake apptainer: apptainer option after image: $a" >&2; exit 2;; esac; done
if [[ "${after[0]}" == python && "${after[1]}" == -c ]]; then
  shim='import sys, types; mod = types.ModuleType("scaldp.checkpoints.io"); mod.load_checkpoint = None; sys.modules["scaldp.checkpoints.io"] = mod;'
  args=(); for a in "${after[@]:3}"; do args+=("$(translate "$a")"); done
  (cd / && exec python3 -c "${shim}${after[2]}" "${args[@]}"); exit $?
fi
if [[ "${after[0]}" == python && "${after[2]}" == stage-stairs-schema2 ]]; then
  [[ -n "${STAGE_FAIL:-}" ]] && { echo "fake stage: induced failure" >&2; exit 2; }
  run="$(translate "${after[3]}")"; package="$(translate "${after[4]}")"; want="${after[6]}"
  [[ -d "$run" && ! -e "$package" && -n "$want" ]] || { echo "fake stage: missing source run, existing package, or empty W&B id" >&2; exit 2; }
  python3 - "$run" "$package" "$want" "${FAKE_CHECKPOINT:-run/model_49.pt}" <<'PY'
import hashlib, json, pathlib, shutil, sys
run, package, want, field = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3], sys.argv[4]
ident = json.loads((run / "ppo_run_identity.json").read_text())
if ident.get("wandb_run_id") != want: raise SystemExit("fake stage: producer W&B identity mismatch")
staged = package / "run"; shutil.copytree(run, staged, symlinks=False)
(staged / "params").mkdir(exist_ok=True)
for name in ("agent.yaml", "env.yaml"): (staged / "params" / name).write_text("synthetic-params\\n")
pins = ident["producer_provenance"]; digest = hashlib.sha256((staged / "model_49.pt").read_bytes()).hexdigest()
print(json.dumps({"invocation": "stage-stairs-schema2", "transport_rehearsal": "local_staging_only",
    "kit_run_uid": ident["run_name"].rsplit("-", 1)[-1], "schema2_acceptance": "not_established",
    "run_name": ident["run_name"], "source_commit": pins["source_commit"], "mjlab_commit": pins["mjlab_commit"],
    "input_sha256": pins["input_sha256"], "wandb_run_id": want, "checkpoint": field, "checkpoint_sha256": digest,
    "artifacts": ["run/ppo_run_identity.json", "run/run_complete.json", "run/legs.jsonl",
                  "run/params/agent.yaml", "run/params/env.yaml", "run/model_49.pt"]}, sort_keys=True))
PY
  exit 0
fi
if [[ "${after[0]}" == python && "${after[1]}" == scripts/eval_routed_stratified.py ]]; then
  [[ -n "${DIAG_FAIL:-}" ]] && { echo "fake eval: induced failure" >&2; exit 2; }
  eval_args=("${after[@]:2}"); declare -A eval_opt=(); eval_pos=(); eval_rows=""
  for ((i=0; i<${#eval_args[@]}; i++)); do
    if [[ "${eval_args[i]}" == --rows ]]; then eval_rows=""
      while [[ $((i + 1)) -lt ${#eval_args[@]} && "${eval_args[i+1]}" != --* ]]; do i=$((i+1)); eval_rows="$eval_rows ${eval_args[i]}"; done
      eval_opt["--rows"]="${eval_rows# }"
    elif [[ "${eval_args[i]}" == --* ]]; then eval_opt["${eval_args[i]}"]="$(translate "${eval_args[i+1]}")"; i=$((i+1))
    else eval_pos+=("${eval_args[i]}"); fi
  done
  [[ "${eval_pos[*]}" == "Unitree-Go2-Stairs-G1Cmd-Depth" && "${eval_opt[--policy]}" == depth-ppo && "${eval_opt[--episodes]}" == 20 && "${eval_opt[--rows]}" == "0 3 6 9" ]] || { echo "fake eval: unexpected task/policy/episodes/rows argv" >&2; exit 2; }
  [[ -n "${eval_opt[--checkpoint]}" && -n "${eval_opt[--protocol-checkpoint]}" && -n "${eval_opt[--output]}" && -f "${eval_opt[--checkpoint]}" && -f "${eval_opt[--protocol-checkpoint]}" ]] || { echo "fake eval: missing or absent checkpoint/protocol/output" >&2; exit 2; }
  python3 - "${eval_opt[--checkpoint]}" "${eval_opt[--output]}" <<'PY'
import hashlib, json, pathlib, sys
checkpoint, output = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]); digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
report = {"task_id": "Unitree-Go2-Stairs-G1Cmd-Depth", "policy": "depth-ppo", "sampler": "ode", "rows": [0, 3, 6, 9],
    "episodes_per_row": 20, "checkpoint": str(checkpoint), "checkpoint_sha256": digest, "evaluation_complete": False, "wandb_run_id": None}
output.write_text(json.dumps(report, sort_keys=True) + "\\n")
output.with_name(output.stem + ".provenance.json").write_text(json.dumps({"provenance_of": output.name, "checkpoint_sha256": digest}, sort_keys=True) + "\\n")
PY
  exit 0
fi
if [[ "${after[0]}" == python && "${after[1]}" == scripts/render_go2_depth_smoke_preview.py ]]; then
  [[ -n "${PREVIEW_FAIL:-}" ]] && { echo "fake preview: induced failure" >&2; exit 2; }
  declare -A preview_opt=()
  for ((i=2; i<${#after[@]}; i++)); do if [[ "${after[i]}" == --* ]]; then preview_opt["${after[i]}"]="$(translate "${after[i+1]}")"; i=$((i+1)); fi; done
  [[ "${preview_opt[--arm]}" == b && "${preview_opt[--task]}" == Unitree-Go2-Stairs-G1Cmd-Depth && "${preview_opt[--config]}" == */candidate_a_go2_depth_smoke_schema2.yaml && -n "${preview_opt[--sha256]}" && -n "${preview_opt[--output]}" && -f "${preview_opt[--checkpoint]}" && -f "${preview_opt[--config]}" && -f "${preview_opt[--protocol-checkpoint]}" ]] || { echo "fake preview: unexpected argv" >&2; exit 2; }
  [[ "$(sha256sum "${preview_opt[--checkpoint]}" | cut -d' ' -f1)" == "${preview_opt[--sha256]}" ]] || { echo "fake preview: checkpoint sha differs from --sha256" >&2; exit 2; }
  python3 - "${preview_opt[--output]}" "${preview_opt[--sha256]}" <<'PY'
import json, pathlib, sys
output, digest = pathlib.Path(sys.argv[1]), sys.argv[2]
output.write_bytes(b"synthetic-preview-video\\n"); output.with_name(output.stem + ".camera.png").write_bytes(b"synthetic-camera-witness\\n")
receipt = {"schema_version": "go2-depth-smoke-preview/v2", "arm": "b", "task_id": "Unitree-Go2-Stairs-G1Cmd-Depth", "iteration": 49,
    "transitions": 4915200, "seed": 0, "difficulty": 0.8, "seconds": 10, "fps": 30, "checkpoint_sha256": digest,
    "sampler": "deterministic_mean", "perturbed": False, "source_snapshot": None, "wandb_mode": "offline",
    "wandb_publication": "not_requested_standalone_preview", "camera_input_witness": {"path": "final.camera.png", "sha256": "0" * 64},
    "frames": 300, "width": 58, "height": 87, "encoder_fps": 30.0}
output.with_suffix(".capture.json").write_text(json.dumps(receipt, sort_keys=True) + "\\n")
PY
  exit 0
fi
if [[ "${after[0]}" == python && "${after[1]}" == scripts/check_go2_depth_stairs_smoke.py ]]; then
  [[ "${after[2]}" == receipt || "${after[2]}" == check ]] && (( ${#after[@]} == 4 )) || { echo "fake checker: unexpected argv: ${after[*]}" >&2; exit 2; }
  sub="${after[2]}"; package="$(translate "${after[3]}")"
  [[ -d "$package" ]] || { echo "fake checker: package absent: $package" >&2; exit 2; }
  [[ -n "${RECEIPT_FAIL:-}" && "$sub" == receipt ]] && { echo "fake checker: induced receipt failure" >&2; exit 2; }
  [[ -n "${CHECK_FAIL:-}" && "$sub" == check ]] && { echo "fake checker: induced check failure" >&2; exit 2; }
  [[ "$sub" == check ]] && printf 'DEPTH STAIRS SMOKE ppo PASS\n'
  exit 0
fi
exit 0
""")
        for name, body in (
            ("ws_find", f'#!/usr/bin/env bash\necho "{base}"\n'),
            (
                "curl",
                '#!/usr/bin/env bash\ncat >/dev/null; printf \'{"data":{"viewer":{"username":"fixture"}}}\\n\'\n',
            ),
        ):
            (base / "bin" / name).write_text(body)
        (base / "bin/nvidia-smi").write_text(
            '#!/usr/bin/env python3\nimport os, sys, time\n'
            'if "--query-gpu=uuid" in sys.argv:\n'
            '    for i in range(int(os.environ.get("UUID_COUNT", "1"))): print(os.environ.get("UUID_VALUE", "GPU-00000000-0000-0000-0000-%012x" % (i + 1)))\n'
            '    raise SystemExit(0)\n'
            'open(os.environ["NVIDIA_LOG"], "w").write(" ".join(sys.argv[1:]))\n'
            'open(os.environ["NVIDIA_PID"], "w").write(str(os.getpid()))\n'
            'while True:\n    print("12000", flush=True)\n    time.sleep(0.05)\n'
        )
        for name in ("apptainer", "ws_find", "curl", "nvidia-smi"):
            (base / "bin" / name).chmod(0o755)
        self.leg1 = base / "leg1.log"
        self.nvidia_log = base / "nvidia.args"
        self.nvidia_pid = base / "nvidia.pid"
        self.apptainer_log = base / "apptainer.args"
        self.slurm_log = (
            root
            / "logs/herdr-scratch/go2-depth/slurm/kit-go2-depth-stairs-smoke-424242.out"
        )
        self.slurm_log.parent.mkdir(parents=True, exist_ok=True)
        self.slurm_log.write_text("synthetic slurm output snapshot\n")

    def env(self, **over):
        base = {
            "PATH": f"{self.base}/bin:{os.environ['PATH']}",
            "REPO": str(self.root),
            "SLURM_JOB_ID": "424242",
            "CUDA_VISIBLE_DEVICES": "0",
            "TASK": "Unitree-Go2-Stairs-G1Cmd-Depth",
            "RUN_NAME": "go2-depth.g1cmd.smoke.ppo-stairs-uniformnoise-s0-job424242",
            "WANDB_MODE": "online",
            "WANDB_API_KEY": "SYNTHETIC_WANDB_SENTINEL_P19A",
            "WANDB_RUN_GROUP": "go2-depth-ppo-stairs-uniformnoise",
            "WANDB_JOB_TYPE": "ppo",
            "WANDB_TAGS": "robot:go2-depth,profile:go2-depth",
            "WANDB_PROJECT": "mjlab",
            "WANDB_ENTITY": "fake-entity",
            "WANDB_KEY_FILE": str(self.base / "no-key"),
            "SEED": "0",
            "NUM_ENVS": "4096",
            "SCALDP_UPDATES": "50",
            "SCALDP_DTYPE": "float32",
            "SCALDP_SOURCE_COMMIT": self.pins[0],
            "SCALDP_MJLAB_COMMIT": self.pins[1],
            "SCALDP_INPUT_SHA256": self.pins[2],
            "SCALDP_OUTPUT": str(self.out),
            "LEG1_LOG": str(self.leg1),
            "NVIDIA_LOG": str(self.nvidia_log),
            "NVIDIA_PID": str(self.nvidia_pid),
            "APPTAINER_LOG": str(self.apptainer_log),
            "REAL_REPO": str(ROOT),
        }
        for key, value in over.items():
            base.pop(key, None) if value is None else base.__setitem__(key, str(value))
        return {**os.environ, **base}

    def run_frame(self, submission_pins=None, **over):
        submission_pins = submission_pins or self.pins
        return subprocess.run(
            [
                "bash",
                str(self.root / "containers/kit-go2-depth-stairs-smoke.sbatch"),
                "kit",
                "2026-10-16-go2-depth-stairs-smoke",
                str(self.root),
                "",
                "",
                *submission_pins,
            ],
            cwd=self.root,
            env=self.env(**over),
            text=True,
            capture_output=True,
            timeout=120,
        )

    def test_frame_runs_two_legs_stages_seals_and_passes_with_original_identity(self):
        result = self.run_frame(GPU_DEVICE_ORDINAL="0", SLURM_JOB_GPUS="4")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("DEPTH STAIRS SMOKE ppo PASS", result.stdout)
        self.assertIn("stairs local gates complete", result.stderr)
        legs = self.leg1.read_text()
        self.assertIn(
            f"args=kit 2026-10-16-go2-depth-stairs-smoke {self.root} 25 go2-depth.g1cmd.smoke.ppo-stairs-uniformnoise-s0-job424242\nwitnesses=1\nrun_name=go2-depth.g1cmd.smoke.ppo-stairs-uniformnoise-s0-job424242\n",
            legs,
        )
        self.assertIn(
            f"args=kit 2026-10-16-go2-depth-stairs-smoke {self.root} 50 go2-depth.g1cmd.smoke.ppo-stairs-uniformnoise-s0-job424242\nwitnesses=\nrun_name=go2-depth.g1cmd.smoke.ppo-stairs-uniformnoise-s0-job424242\n",
            legs,
        )
        self.assertEqual(legs.count("args="), 2)
        launch = (self.out / "launch.txt").read_text()
        for value in (
            "identity=go2-depth.g1cmd.smoke.ppo-stairs-uniformnoise-s0-job424242 group=go2-depth-ppo-stairs-uniformnoise job_type=ppo",
            "slurm_job_id=424242",
            "gpu_memory_selector=GPU-00000000-0000-0000-0000-000000000001",
            "gpu_memory_units=MiB",
            "gpu_memory_interval_seconds=1",
            "gpu_memory_scope=whole_chain",
            "native_log_root=",
            "container_wandb_mode=online",
            "gpu_memory_start_utc=",
            "gpu_memory_end_utc=",
            "leg1_exit_code=0",
            "leg2_exit_code=0",
            "stage_exit_code=0",
            "chain_state=local_check_passed",
            "receipt_exit_code=0",
            "check_exit_code=0",
            "check_go2_depth_stairs_smoke.py receipt /workspace/",
            "check_go2_depth_stairs_smoke.py check /workspace/",
            "diagnostic_exit_code=0",
            "preview_exit_code=0",
            "evidence_handoff=scratch_to_package artifacts=",
            "slurm_output_copy=snapshot source=",
            "wandb_entity=fake-entity wandb_project=mjlab",
            "online_evidence_copy=producer_to_package bytes=",
            "evidence_sealed=",
            "leg2_gate=provenance_reverified leg2_witnesses=0",
            "leg1_verified_wandb_run_id=synthetic-wbid-p19b",
            "leg2_verified_wandb_run_id=synthetic-wbid-p19b",
        ):
            self.assertIn(value, launch)
        self.assertNotIn("chain_state=unfinished", launch)
        end, seal, receipt_code, check_code = (
            launch.index("gpu_memory_end_utc="),
            launch.index("evidence_sealed="),
            launch.index("receipt_exit_code="),
            launch.index("check_exit_code="),
        )
        self.assertLess(end, seal)
        self.assertLess(seal, receipt_code)
        self.assertLess(receipt_code, check_code)
        stage_lines = [
            line
            for line in self.apptainer_log.read_text().splitlines()
            if "stage-stairs-schema2" in line
        ]
        self.assertEqual(len(stage_lines), 1)
        self.assertLess(
            stage_lines[0].index(".sif"),
            stage_lines[0].index("--wandb-run-id synthetic-wbid-p19b"),
        )
        for line in (
            line
            for line in self.apptainer_log.read_text().splitlines()
            if ".sif" in line
        ):
            self.assertIn(
                "PYTHONPATH=/workspace/src:/workspace:/workspace/unitree_rl_mjlab",
                line,
                line,
            )
            self.assertLess(
                line.index(
                    "PYTHONPATH=/workspace/src:/workspace:/workspace/unitree_rl_mjlab"
                ),
                line.index(".sif"),
                line,
            )
        stage = json.loads((self.out / "stage-result.json").read_text())
        self.assertIn(
            '"wandb_run_id": "synthetic-wbid-p19b"',
            (self.out / "stage-result.json").read_text(),
        )
        self.assertNotIn(
            "SYNTHETIC_WANDB_SENTINEL_P19A", launch + result.stdout + result.stderr
        )
        rel = self.out.relative_to(self.root)
        checkpoint = self.out / "run/model_49.pt"
        self.assertTrue(checkpoint.is_file())
        self.assertEqual(stage["checkpoint"], "run/model_49.pt")
        self.assertEqual(
            stage["checkpoint_sha256"],
            hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        )
        for name in (
            "run/ppo_run_identity.json",
            "run/run_complete.json",
            "run/legs.jsonl",
            "run/params/agent.yaml",
            "run/params/env.yaml",
            "run/online.json",
            "online.json",
        ):
            self.assertTrue((self.out / name).is_file(), name)
        self.assertTrue(
            (self.out / "run/online.json").read_bytes()
            == (self.out / "online.json").read_bytes()
        )
        argv = self.apptainer_log.read_text().splitlines()
        diag_line = [line for line in argv if "eval_routed_stratified.py" in line][0]
        preview_line = [
            line for line in argv if "render_go2_depth_smoke_preview.py" in line
        ][0]
        for piece in (
            f"--checkpoint /workspace/{rel}/run/model_49.pt",
            "--protocol-checkpoint /workspace/artifacts/kit-eval-protocol/model_144179200.pt",
            "Unitree-Go2-Stairs-G1Cmd-Depth --policy depth-ppo",
            "--episodes 20 --rows 0 3 6 9",
            f"--output /workspace/{rel}/diagnostic.json",
        ):
            self.assertIn(piece, diag_line)
        for piece in (
            f"--checkpoint /workspace/{rel}/run/model_49.pt --sha256 {stage['checkpoint_sha256']}",
            "--arm b --task Unitree-Go2-Stairs-G1Cmd-Depth",
            "/workspace/configs/trudi/candidate_a_go2_depth_smoke_schema2.yaml",
            f"--output /workspace/{rel}/final.mp4",
        ):
            self.assertIn(piece, preview_line)
        receipt_line = [
            line for line in argv if "check_go2_depth_stairs_smoke.py receipt " in line
        ][0]
        check_line = [
            line for line in argv if "check_go2_depth_stairs_smoke.py check " in line
        ][0]
        for line, sub in ((receipt_line, "receipt"), (check_line, "check")):
            self.assertLess(
                line.index(".sif"),
                line.index(
                    f"scripts/check_go2_depth_stairs_smoke.py {sub} /workspace/{rel}"
                ),
            )
        self.assertLess(argv.index(receipt_line), argv.index(check_line))
        diagnostic = json.loads((self.out / "diagnostic.json").read_text())
        capture = json.loads((self.out / "final.capture.json").read_text())
        self.assertEqual(
            [
                diagnostic["checkpoint_sha256"],
                diagnostic["rows"],
                capture["schema_version"],
                capture["checkpoint_sha256"],
            ],
            [
                stage["checkpoint_sha256"],
                [0, 3, 6, 9],
                "go2-depth-smoke-preview/v2",
                stage["checkpoint_sha256"],
            ],
        )
        self.assertTrue(
            (self.out / "diagnostic.provenance.json").is_file()
            and (self.out / "final.mp4").is_file()
            and (self.out / "final.camera.png").is_file()
        )
        self.assertEqual(
            (self.out / "slurm-output.log").read_text(), self.slurm_log.read_text()
        )
        self.assertTrue(self.slurm_log.exists())
        self.assertTrue((self.out / "gpu-memory.csv").read_text().startswith("12000\n"))
        for name in (
            "launch.txt",
            "gpu-memory.csv",
            "gpu-memory.stderr",
            "input-hashes.sha256",
            "stage-result.json",
        ):
            self.assertFalse((self.scratch / name).exists(), name)
            self.assertTrue((self.out / name).is_file(), name)
        self.assertTrue(self.scratch.is_dir())
        self.assertEqual(
            len((self.out / "input-hashes.sha256").read_text().splitlines()), 3
        )
        self.assertIn("--query-gpu=memory.used --format=csv,noheader,nounits -i GPU-00000000-0000-0000-0000-000000000001 -l 1", self.nvidia_log.read_text())
        self.assertRaises(
            ProcessLookupError, os.kill, int(self.nvidia_pid.read_text()), 0
        )
        self.setUp()
        result = self.run_frame(SLURM_JOB_GPUS="3", CUDA_VISIBLE_DEVICES="0")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(" -i GPU-00000000-0000-0000-0000-000000000001 ", self.nvidia_log.read_text())
        self.assertIn("DEPTH STAIRS SMOKE ppo PASS", result.stdout)
        self.setUp()
        result = self.run_frame(SLURM_JOB_GPUS="0")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(" -i GPU-00000000-0000-0000-0000-000000000001 ", self.nvidia_log.read_text())
        self.assertIn("DEPTH STAIRS SMOKE ppo PASS", result.stdout)

    def test_missing_producer_online_evidence_refuses_before_seal_and_receipt(self):
        result = self.run_frame(NO_ONLINE="1")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("producer online evidence absent", result.stderr)
        launch = (self.out / "launch.txt").read_text()
        self.assertIn("slurm_output_copy=", launch)
        for absent in (
            "online_evidence_copy=",
            "evidence_sealed=",
            "receipt_exit_code=",
            "check_exit_code=",
            "chain_state=local_check_passed",
        ):
            self.assertNotIn(absent, launch)
        self.assertNotIn(
            "check_go2_depth_stairs_smoke.py", self.apptainer_log.read_text()
        )
        self.assertNotIn("DEPTH STAIRS SMOKE ppo PASS", result.stdout + result.stderr)
        self.assertRaises(
            ProcessLookupError, os.kill, int(self.nvidia_pid.read_text()), 0
        )

    def test_receipt_or_check_failure_refuses_rest_and_keeps_no_pass(self):
        for over, marker, receipt_code in (
            ({"RECEIPT_FAIL": "1"}, "receipt failed; refusing check", "2"),
            ({"CHECK_FAIL": "1"}, "check failed; no smoke PASS", "0"),
        ):
            self.setUp()
            result = self.run_frame(**over)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn(marker, result.stderr)
            self.assertIn("no smoke PASS", result.stderr)
            launch = (self.out / "launch.txt").read_text()
            self.assertIn(f"receipt_exit_code={receipt_code}", launch)
            self.assertIn("gpu_memory_end_utc=", launch)
            self.assertNotIn(
                "DEPTH STAIRS SMOKE ppo PASS", launch + result.stdout + result.stderr
            )
            commands = [
                line
                for line in self.apptainer_log.read_text().splitlines()
                if "check_go2_depth_stairs_smoke.py" in line
            ]
            if receipt_code == "2":
                self.assertEqual(len(commands), 1)
                self.assertIn(" receipt /workspace/", commands[0])
                self.assertNotIn("check_exit_code", launch)
            else:
                self.assertEqual(len(commands), 2)
                self.assertIn(" receipt /workspace/", commands[0])
                self.assertIn(" check /workspace/", commands[1])
                self.assertIn("check_exit_code=2", launch)
            self.assertRaises(
                ProcessLookupError, os.kill, int(self.nvidia_pid.read_text()), 0
            )

    def test_diagnostic_preview_and_stage_result_failures_stop_later_work_and_handoff(
        self,
    ):
        for over, marker in (
            ({"DIAG_FAIL": "1"}, "diagnostic failed"),
            ({"PREVIEW_FAIL": "1"}, "preview failed"),
            ({"FAKE_CHECKPOINT": "/etc/passwd"}, "stage result verification failed"),
        ):
            self.setUp()
            result = self.run_frame(**over)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn(marker, result.stderr)
            launch = (self.scratch / "launch.txt").read_text()
            self.assertNotIn("evidence_handoff", launch)
            self.assertFalse((self.out / "launch.txt").exists())
            if "DIAG_FAIL" in over:
                self.assertNotIn(
                    "render_go2_depth_smoke_preview.py", self.apptainer_log.read_text()
                )
                self.assertIn("diagnostic_exit_code=2", launch)
            if "FAKE_CHECKPOINT" in over:
                self.assertNotIn(
                    "eval_routed_stratified.py", self.apptainer_log.read_text()
                )
                self.assertIn("stage_exit_code=0", launch)
            self.assertRaises(
                ProcessLookupError, os.kill, int(self.nvidia_pid.read_text()), 0
            )

    def test_provenance_row_clock_and_input_drift_refuse_before_leg2(self):
        for attempt, (over, marker_message) in enumerate(
            (
                ({"DRIFT": "1"}, "deployed pins do not match"),
                ({"ROW_DRIFT": "1"}, "producer provenance mismatch"),
                ({"CLOCK_DRIFT": "1"}, "leg1 native guard failed"),
            )
        ):
            if attempt:
                self.setUp()
            result = self.run_frame(**over)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn(marker_message, result.stderr)
            self.assertEqual(self.leg1.read_text().count("args="), 1)
            self.assertNotIn("stage-stairs-schema2", self.apptainer_log.read_text())
            self.assertNotIn(
                "leg2_exit_code", (self.scratch / "launch.txt").read_text()
            )

    def test_leg1_failure_prevents_leg2_stage_and_leaves_no_orphan_sampler(self):
        result = self.run_frame(LEG1_EXIT="3")
        self.assertEqual(result.returncode, 3, result.stderr)
        self.assertEqual(self.leg1.read_text().count("args="), 1)
        self.assertIn("leg1_exit_code=3", (self.scratch / "launch.txt").read_text())
        self.assertNotIn("stage-stairs-schema2", self.apptainer_log.read_text())
        self.assertNotIn("leg2_exit_code", (self.scratch / "launch.txt").read_text())
        self.assertRaises(
            ProcessLookupError, os.kill, int(self.nvidia_pid.read_text()), 0
        )

    def test_stage_failure_refuses_later_work(self):
        result = self.run_frame(STAGE_FAIL="1")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("staging failed", result.stderr)
        launch = (self.scratch / "launch.txt").read_text()
        for value in ("leg1_exit_code=0", "leg2_exit_code=0", "stage_exit_code=2"):
            self.assertIn(value, launch)
        self.assertNotIn("chain_state=local_check_passed", launch)
        self.assertFalse((self.scratch / "stage-result.json").exists())
        self.assertRaises(
            ProcessLookupError, os.kill, int(self.nvidia_pid.read_text()), 0
        )

    def test_fake_apptainer_still_refuses_runtime_env_after_image(self):
        result = subprocess.run(
            [
                str(self.base / "bin/apptainer"),
                "exec",
                str(self.base / "unitree-rl-mjlab.sif"),
                "--env",
                "WANDB_MODE=online",
                "python",
                "-c",
                "pass",
            ],
            text=True,
            capture_output=True,
            env={**os.environ, "APPTAINER_LOG": str(self.apptainer_log)},
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("apptainer option after image: --env", result.stderr)

    def test_sigterm_forwards_to_training_stops_sampler_and_preserves_attempt(self):
        started = self.base / "started"
        process = subprocess.Popen(
            [
                "bash",
                str(self.root / "containers/kit-go2-depth-stairs-smoke.sbatch"),
                "kit",
                "2026-10-16-go2-depth-stairs-smoke",
                str(self.root),
            ],
            cwd=self.root,
            env=self.env(LEG1_STARTED=str(started)),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        for _ in range(300):
            if started.exists() and self.nvidia_pid.exists():
                break
            time.sleep(0.05)
        os.kill(process.pid, signal.SIGTERM)
        self.assertEqual(process.wait(timeout=30), 143)
        assert process.stderr
        process.stderr.close()
        self.assertIn("TERM", self.leg1.read_text())
        self.assertRaises(
            ProcessLookupError, os.kill, int(self.nvidia_pid.read_text()), 0
        )
        launch = (self.scratch / "launch.txt").read_text()
        self.assertIn("gpu_memory_end_utc=", launch)
        self.assertIn("chain_exit=143 reason=signal", launch)
        self.assertNotIn("leg1_exit_code", launch)
        self.assertTrue((self.scratch / "gpu-memory.csv").exists())

    def test_preflight_refusals_fail_before_sampler_and_training(self):
        cases = [
            ("downstream entrypoint absent", {"MUT": "checker"}),
            ("fixed input is missing", {"MUT": "provenance"}),
            ("refusing stale output", {"STALE": "out"}),
            ("refusing stale attempt scratch", {"STALE": "scratch"}),
            ("exactly one visible GPU", {"UUID_COUNT": "2"}),
            ("SLURM_GPUS_ON_NODE", {"SLURM_GPUS_ON_NODE": "2"}),
            ("SLURM_JOB_GPUS", {"SLURM_JOB_GPUS": "0 1"}),
            ("invalid visible GPU UUID", {"UUID_VALUE": "not-a-uuid"}),
            ("refusing to train", {"WANDB_MODE": "offline"}),
        ]
        for marker, over in cases:
            self.setUp()
            keep = None
            if over.get("MUT") == "checker":
                (self.root / "scripts/check_go2_depth_stairs_smoke.py").unlink()
            elif over.get("MUT") == "provenance":
                (self.root / "configs/trudi/managed_go2_depth_ppo_intent.yaml").unlink()
            if over.get("STALE") == "out":
                self.out.mkdir(parents=True)
                (self.out / "keep").write_text("x")
                keep = self.out / "keep"
            elif over.get("STALE") == "scratch":
                self.scratch.mkdir(parents=True)
                (self.scratch / "keep").write_text("x")
                keep = self.scratch / "keep"
            result = self.run_frame(
                **{k: v for k, v in over.items() if k not in ("MUT", "STALE")}
            )
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn(marker, result.stderr)
            self.assertFalse(self.leg1.exists())
            if over.get("WANDB_MODE") == "offline":
                self.assertIn(
                    "gpu_memory_end_utc=", (self.scratch / "launch.txt").read_text()
                )
            else:
                self.assertFalse(self.nvidia_log.exists())
            if keep:
                self.assertTrue(keep.exists())

    def test_bad_incoming_submission_pin_refuses_before_sampler_and_training(self):
        _, mjlab, digest = self.pins
        result = self.run_frame(submission_pins=("0" * 40, mjlab, digest))
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("deployed pins do not match expected values", result.stderr)
        self.assertFalse(self.leg1.exists())
        self.assertFalse(self.nvidia_log.exists())
        self.assertFalse(self.scratch.exists())
        self.assertFalse(self.out.exists())
