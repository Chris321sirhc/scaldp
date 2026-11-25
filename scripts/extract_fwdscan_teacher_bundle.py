#!/usr/bin/env python3
"""Build the selected Go2 forward-scan inference bundle from KIT checkpoints.

Only the deterministic actor MLP, actor observation normalizer, and learned action
standard deviation are retained. Action coordinates, observation inputs, and
source identities are recorded in the forward teacher manifest. The source
checkpoints are never modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

FAMILIES = {
    "stairs": (1, 1, "Unitree-Go2-Stairs-G1Cmd-FwdScan"),
    "slopes": (2, 5, "Unitree-Go2-Slopes-G1Cmd-FwdScan"),
    "rough": (1, 7, "Unitree-Go2-Rough-G1Cmd-FwdScan"),
    "waves": (0, 9, "Unitree-Go2-Waves-G1Cmd-FwdScan"),
}
CAMPAIGN = "2026-10-18-go2-fwdscan-experts"
SOURCE_PARENT = Path("logs/kit") / CAMPAIGN / "production/rsl_rl/go2_velocity"
MAX_BUNDLE_BYTES = 20_000_000
NORMALIZER_EPSILON = 0.01


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _native_actor_term_order(task_id: str) -> list[str]:
    """Use actor manager insertion order from the pinned native task config."""
    native_root = str(ROOT / "unitree_rl_mjlab")
    if native_root not in sys.path:
        sys.path.insert(0, native_root)
    import mjlab.tasks  # noqa: F401
    import src.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg

    cfg = load_env_cfg(task_id, play=False)
    return list(cfg.observations["actor"].terms)


def _plain_observation_spec(preflight: dict, identity: dict, task_id: str) -> dict:
    schema = preflight["input_schema"]
    terms = schema["manager"]["actor"]["fields"]["terms"]
    native_order = _native_actor_term_order(task_id)
    if len(native_order) != len(terms) or set(native_order) != set(terms):
        raise ValueError(
            f"native actor terms differ from source snapshot for {task_id}: "
            f"native={native_order}, snapshot={list(terms)}"
        )
    actor_terms = []
    for name in native_order:
        entry = terms[name]
        fields = entry["fields"]
        noise = fields.get("noise")
        actor_terms.append({
            "name": name,
            "function": fields["func"]["callable"],
            "params": fields.get("params", {}),
            "scale": fields.get("scale"),
            "noise": ({
                "operation": noise["fields"]["operation"],
                "n_min": noise["fields"]["n_min"],
                "n_max": noise["fields"]["n_max"],
            } if noise else None),
        })

    env = identity["baseline_config"]["env"]
    sensor = next(
        item for item in env["scene"]["sensors"]
        if item["name"] == "forward_terrain_scan"
    )
    scan = {
        key: sensor[key]
        for key in (
            "name", "frame", "pattern", "ray_alignment", "max_distance",
            "exclude_parent_body", "include_geom_groups",
        )
    }
    return {
        "profile": preflight["input_schema"].get("profile"),
        "actor_observation_dim": preflight["input_schema"]["groups"]["actor"][0],
        "history": preflight["history"]["actor"],
        "term_order": native_order,
        "terms": actor_terms,
        "sensors": [scan],
        "normalization": preflight["normalization"],
    }


def _action_coordinates(preflight: dict) -> dict:
    action = preflight["action"]
    return {
        "dimension": action["dimension"],
        "joint_order": action["joint_order"],
        "transmission_type": action["transmission_type"],
        "representation": action["representation"],
        "term": action["term"],
        "scale": action["resolved_scale"],
        "offset": action["resolved_offset"],
        "transform": "joint_target = offset + scale * actor_mean",
        "manager_input": True,
    }


def extract_actor(source: Path, target: Path) -> None:
    import torch

    saved = torch.load(source, map_location="cpu", weights_only=False)
    if set(saved) != {"actor_state_dict", "critic_state_dict", "optimizer_state_dict", "iter", "infos"}:
        raise ValueError(f"unexpected full checkpoint payload keys: {sorted(saved)}")
    actor = saved["actor_state_dict"]
    state = {
        key: value.detach().cpu().contiguous()
        for key, value in actor.items()
        if key.startswith("mlp.") or key.startswith("obs_normalizer.") or key == "distribution.std_param"
    }
    required = {
        "obs_normalizer._mean", "obs_normalizer._var", "obs_normalizer._std",
        "obs_normalizer.count", "distribution.std_param",
        "mlp.0.weight", "mlp.0.bias", "mlp.2.weight", "mlp.2.bias",
        "mlp.4.weight", "mlp.4.bias", "mlp.6.weight", "mlp.6.bias",
    }
    if set(state) != required:
        raise ValueError(f"inference state keys differ: missing={sorted(required-set(state))}, extra={sorted(set(state)-required)}")
    if tuple(state["mlp.0.weight"].shape) != (512, 388) or tuple(state["mlp.6.weight"].shape) != (12, 128):
        raise ValueError("selected actor weights do not match the 388->512->256->128->12 contract")
    if tuple(state["distribution.std_param"].shape) != (12,):
        raise ValueError("selected actor distribution std does not match the 12-D action contract")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".pt", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save({"actor_state_dict": state}, temporary)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def prove_actor_equivalence(source: Path, bundle: Path) -> None:
    import torch
    from scaldp.inference.adapters.ppo import load_ppo_actor
    from scaldp.supervision.guided_kd import teacher_action_std

    original = load_ppo_actor(
        source, "cpu", expected_contract=(388, 12), normalizer_epsilon=NORMALIZER_EPSILON
    )
    extracted = load_ppo_actor(
        bundle, "cpu", expected_contract=(388, 12), normalizer_epsilon=NORMALIZER_EPSILON
    )
    observations = torch.linspace(-3.0, 3.0, 7 * 388, dtype=torch.float32).reshape(7, 388)
    with torch.inference_mode():
        expected, actual = original(observations), extracted(observations)
    if not torch.equal(expected, actual):
        raise ValueError("extracted actor outputs differ from the selected full checkpoint")
    if teacher_action_std(source) != teacher_action_std(bundle):
        raise ValueError("extracted action std differs from the selected full checkpoint")


def build_bundle(source_root: Path, output_root: Path, manifest_path: Path) -> dict:
    import torch

    source_root = source_root.resolve()
    output_root = output_root.resolve()
    manifest_path = manifest_path.resolve()
    if manifest_path != ROOT / "configs/go2_teachers/fwdscan/artifacts.json":
        raise ValueError("the extractor only updates the canonical forward teacher manifest")

    manifest = {
        "schema_version": 1,
        "artifact_root": "artifacts/go2_teachers/fwdscan",
        "status": {
            "state": "ratified",
            "selected_on": "2026-10-20",
            "decision": "../.agent/decisions.md: 2026-10-20 — Forward-scan experts selected unclipped; final 42 at B′ on KIT + KISSKI",
            "note": "Chris ratified the four fixed unclipped play_headline teachers on 2026-10-20. Action-box readiness is tracked separately in the measurement report and remains pending.",
        },
        "source": {
            "campaign": CAMPAIGN,
            "kit_array": "7822394",
            "selection_rule": "Chris-fixed experts ranked by unclipped play_headline/return_mean",
        },
        "contract": {
            "actor_observation_dim": 388,
            "critic_observation_dim": 415,
            "action_dim": 12,
            "control_frequency_hz": 50,
        },
        "loading": {
            "format": "rsl_rl actor_state_dict",
            "state_dict_key": "actor_state_dict",
            "actor_prefix": "",
            "normalizer_prefix": "obs_normalizer.",
            "normalizer_epsilon": NORMALIZER_EPSILON,
            "actor_output": "deterministic PPO mean before joint-position scale and offset",
            "action_std_key": "distribution.std_param",
            "action_std_use": "teacher_std_centre and Gaussian KD teacher_sigma_latent",
            "activation": "ELU",
            "hidden_dims": [512, 256, 128],
        },
        "action_coordinates": None,
        "observation_spec": None,
        "specialists": {},
    }
    total = 0
    specs = []
    pending_rows = {}
    for family, (seed, cell, task_id) in FAMILIES.items():
        run_name = f"go2.g1cmd.ppo-{family}-fwdscan-uniformnoise-s{seed}-job7822394-{cell}"
        run = source_root / run_name
        source = run / "model_5086.pt"
        online = json.loads((run / "online.json").read_text())
        identity = json.loads((run / "ppo_run_identity.json").read_text())
        preflight = json.loads((run / "eval_preflight.json").read_text())
        if online["run_name"] != run_name or identity["run_name"] != run_name:
            raise ValueError(f"source run name mismatch for {family}")
        if online["wandb_run_id"] != identity["wandb_run_id"]:
            raise ValueError(f"W&B identity mismatch for {family}")
        if preflight["training_task_id"] != task_id:
            raise ValueError(f"training task mismatch for {family}")
        obs = _plain_observation_spec(preflight, identity, task_id)
        action = _action_coordinates(preflight)
        if obs["actor_observation_dim"] != 388 or action["dimension"] != 12:
            raise ValueError(f"resolved actor/action contract mismatch for {family}")
        specs.append((obs, action))

        row_key = f"go2_{family}_g1cmd"
        relative_path = f"{row_key}/model_5086_actor.pt"
        target = output_root / relative_path
        extract_actor(source, target)
        prove_actor_equivalence(source, target)
        total += target.stat().st_size
        pending_rows[row_key] = {
            "terrain_family": row_key,
            "task_id_as_trained": task_id,
            "seed": seed,
            "iterations": 5087,
            "transitions": 500072448,
            "checkpoint": {
                "path": relative_path,
                "sha256": sha256(target),
            },
            "source_checkpoint": {
                "source_checkpoint_sha256": sha256(source),
                "source_checkpoint_path": f"{SOURCE_PARENT.as_posix()}/{run_name}/model_5086.pt",
            },
            "inference_bundle": {
                "size_bytes": target.stat().st_size,
                "retained_state": "actor MLP weights, actor observation normalizer, and distribution.std_param",
            },
            "training_run": {
                "campaign": CAMPAIGN,
                "kit_job": f"7822394_{cell}",
                "run_name": run_name,
                "wandb_run": online["wandb_run_id"],
                "source_preflight_sha256": sha256(run / "eval_preflight.json"),
            },
        }
    if total > MAX_BUNDLE_BYTES:
        raise ValueError(f"inference-only bundle is {total} bytes; stop threshold is {MAX_BUNDLE_BYTES}")
    if any(spec != specs[0] for spec in specs[1:]):
        raise ValueError("the four selected runs do not share one observation/action specification")
    manifest["action_coordinates"], manifest["observation_spec"] = specs[0][1], specs[0][0]
    manifest["specialists"] = pending_rows
    manifest["bundle"] = {
        "file_count": len(pending_rows),
        "total_size_bytes": total,
        "stop_threshold_bytes": MAX_BUNDLE_BYTES,
        "actor_equivalence": "exact tensor-output equality on a deterministic 7x388 observation batch and exact teacher_action_std equality for each selected original",
    }
    payload = json.dumps(manifest, indent=2) + "\n"
    temporary = manifest_path.with_suffix(".json.tmp")
    temporary.write_text(payload)
    temporary.replace(manifest_path)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True, help="selected KIT run directory")
    parser.add_argument("--output-root", type=Path, default=ROOT / "artifacts/go2_teachers/fwdscan")
    parser.add_argument("--manifest", type=Path, default=ROOT / "configs/go2_teachers/fwdscan/artifacts.json")
    args = parser.parse_args()
    try:
        result = build_bundle(args.source_root, args.output_root, args.manifest)
    except (KeyError, OSError, ValueError, TypeError) as error:
        parser.exit(1, f"fwdscan bundle extraction FAILED: {error}\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
