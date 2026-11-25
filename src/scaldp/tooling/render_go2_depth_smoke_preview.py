"""Render an explicit, standalone preview from a saved Go2 depth policy."""

import argparse, json, os
from pathlib import Path

TASK = "Unitree-Go2-Rough-G1Cmd-Depth"
STAIRS_TASK = "Unitree-Go2-Stairs-G1Cmd-Depth"
BUDGET = {
    "b": ("go2_depth_ppo", 49, 4915200, "deterministic_mean"),
    "d": ("go2_depth_trudi", 9, 4718592, "ode"),
}


class PreviewFacade:
    """Expose grouped policy inference through the deployment recorder API."""

    def __init__(self, policy):
        self.policy, self.actor, self.actor_normalizer, self.camera = (
            policy,
            self,
            lambda x: x,
            None,
        )

    def sample(self, packed, *, sampler="ode", **_):
        if sampler != "ode" or packed.ndim != 2 or packed.shape[1] != 47 + 58 * 87:
            raise ValueError(
                "Go2 depth preview requires packed actor/camera input and ODE recorder"
            )
        groups = {
            "actor": packed[:, :47],
            "camera": packed[:, 47:].reshape(-1, 1, 58, 87),
        }
        if self.camera is None:
            self.camera = groups["camera"][0, 0].detach().cpu()
        return self.policy.act_groups(groups)


def _decode(path, fps):
    import imageio.v2 as imageio

    reader = imageio.get_reader(path)
    try:
        rate = float(reader.get_meta_data().get("fps", 0))
        frames = width = height = 0
        for frame in reader:
            if frame.ndim != 3 or frame.shape[2] != 3:
                raise ValueError("preview must decode as RGB")
            height, width = frame.shape[:2]
            frames += 1
        if frames < 1 or width < 1 or height < 1 or abs(rate - fps) > 0.1:
            raise ValueError("preview is empty or encoded at the wrong frame rate")
        return {"frames": frames, "width": width, "height": height, "encoder_fps": rate}
    finally:
        reader.close()


def resolve_protocol_config(config_path, protocol_checkpoint, task=TASK):
    import torch
    from scaldp.training_eval.eval_routed_stratified import (
        DEPTH_PROTOCOL_SOURCE_SHA256,
        derive_depth_protocol,
        protocol_digest,
    )
    from scaldp.config import load_config
    from scaldp.training_eval.depth_adapters import load_historical_depth_eval_config
    from scaldp.supervision.manifests import sha256

    source_hash = sha256(protocol_checkpoint)
    if source_hash != DEPTH_PROTOCOL_SOURCE_SHA256:
        raise ValueError("depth protocol source SHA-256 mismatch")
    source = torch.load(protocol_checkpoint, map_location="cpu", weights_only=False)
    if task == TASK:
        depth = load_historical_depth_eval_config(config_path)
    elif task == STAIRS_TASK:
        depth = load_config(config_path)
        depth.update(task_id=task, terrain_family="stairs")
    else:
        raise ValueError(f"unsupported preview task: {task}")
    config = derive_depth_protocol(source["resolved_config"], source_hash, task, depth)
    config["preview_protocol_digest"] = protocol_digest(config)
    return config


def load_preview_policy(arm, checkpoint, expected_hash, config, *, device="cuda:0"):
    from scaldp.training_eval.depth_adapters import depth_policy_schema
    from scaldp.training_eval.policy_adapters import load_go2_depth_policy

    algorithm, *_ = BUDGET[arm]
    from scaldp.actions.bounds import resolve_action_bounds

    resolve_action_bounds(config["diffusion"]["action_bounds"], 12)
    spec = {
        "task_id": config["task_id"],
        "depth_schema": depth_policy_schema(config),
        "control_frequency_hz": 50,
        "action_bounds": config["diffusion"]["action_bounds"],
        "checkpoint": {
            "path": str(Path(checkpoint).resolve()),
            "sha256": expected_hash,
        },
    }
    return load_go2_depth_policy(
        f"smoke-{arm}", spec, device=device, algorithm=algorithm
    )


def _stairs_clocks(checkpoint, config):
    import re, torch

    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    match = re.fullmatch(r"model_(\d+)\.pt", Path(checkpoint).name)
    iteration = payload.get("iter")
    if not match or type(iteration) is not int or iteration != int(match.group(1)):
        raise ValueError("stairs PPO filename and native iteration disagree")
    identity = json.loads(
        (Path(checkpoint).parent / "ppo_run_identity.json").read_text()
    )
    baseline = identity.get("baseline_config", {})
    env = baseline.get("env", {})
    agent = baseline.get("agent", {})
    envs, steps, seed = (
        env.get("scene", {}).get("num_envs"),
        agent.get("num_steps_per_env"),
        agent.get("seed"),
    )
    if (
        any(type(value) is not int or value <= 0 for value in (envs, steps))
        or type(seed) is not int
        or seed != config["seed"]
    ):
        raise ValueError(
            "stairs PPO run identity lacks matching native train dimensions/seed"
        )
    return iteration, (iteration + 1) * envs * steps, seed


def render_preview(arm, checkpoint, expected_hash, output, config, *, device="cuda:0"):
    if arm not in BUDGET:
        raise ValueError(f"preview supports only smoke arms b/d, got {arm}")
    task = config.get("task_id")
    if task not in (TASK, STAIRS_TASK) or (task == STAIRS_TASK and arm != "b"):
        raise ValueError("stairs preview requires schema-2 PPO arm b")
    from scaldp.training_eval.depth_adapters import depth_policy_schema

    algorithm, iteration, transitions, sampler = BUDGET[arm]
    seed = 0
    if task == STAIRS_TASK:
        iteration, transitions, seed = _stairs_clocks(checkpoint, config)
    schema = depth_policy_schema(config)
    policy = load_preview_policy(arm, checkpoint, expected_hash, config, device=device)
    facade = PreviewFacade(policy)
    output = Path(output).resolve()
    sidecar = output.with_suffix(".capture.json")
    temporary = output.with_name(output.stem + ".partial" + output.suffix)
    witness = output.with_name(output.stem + ".camera.png")
    witness_tmp = witness.with_name(witness.stem + ".partial.png")
    if any(
        path.exists() for path in (output, sidecar, temporary, witness, witness_tmp)
    ):
        raise FileExistsError(output)
    import copy

    preview_config = copy.deepcopy(config)
    preview_config.setdefault("diffusion", {})["deployment_seed"] = 0
    from scaldp.media.video import record_deployment_clip

    try:
        record_deployment_clip(
            facade,
            preview_config,
            device,
            temporary,
            seconds=10,
            fps=30,
            curriculum=False,
            difficulty=0.8,
            expected_contract=(47, config["contract"]["critic_observation_dim"], 12),
            expected_step_dt=0.02,
            fix_terrain=True,
        )
        decoded = _decode(temporary, 30)
        if facade.camera is None or float(facade.camera.std()) == 0:
            raise ValueError("preview recorded no observable camera input")
        import imageio.v2 as imageio

        imageio.imwrite(
            witness_tmp, ((facade.camera.clamp(-0.5, 0.5) + 0.5) * 255).byte().numpy()
        )
        from scaldp.supervision.manifests import sha256

        input_schema = json.dumps(
            schema, sort_keys=True, separators=(",", ":")
        ).encode()
        os.replace(temporary, output)
        os.replace(witness_tmp, witness)
        receipt = {
            "schema_version": "go2-depth-smoke-preview/v2"
            if task == STAIRS_TASK
            else "go2-depth-smoke-preview/v1",
            "arm": arm,
            "task_id": task,
            "iteration": iteration,
            "transitions": transitions,
            "seed": seed,
            "difficulty": 0.8,
            "seconds": 10,
            "fps": 30,
            "checkpoint_sha256": expected_hash,
            "depth_schema": schema,
            "sampler": sampler,
            "perturbed": False,
            "source_snapshot": None,
            "wandb_mode": "offline",
            "wandb_publication": "not_requested_standalone_preview",
            "protocol_source_sha256": config["depth_protocol_source"][
                "checkpoint_sha256"
            ],
            "protocol_digest": config["preview_protocol_digest"],
            "action_bounds": config["diffusion"]["action_bounds"],
            "input_schema_sha256": __import__("hashlib")
            .sha256(input_schema)
            .hexdigest(),
            "camera_input_witness": {
                "path": witness.name,
                "sha256": sha256(witness),
                "min": float(facade.camera.min()),
                "max": float(facade.camera.max()),
                "std": float(facade.camera.std()),
            },
            **decoded,
        }
        sidecar.write_text(json.dumps(receipt, sort_keys=True) + "\n")
        return receipt
    except Exception:
        for path in (temporary, witness_tmp, output, witness, sidecar):
            path.unlink(missing_ok=True)
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=BUDGET, required=True)
    p.add_argument("--task", choices=(TASK, STAIRS_TASK), default=TASK)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--protocol-checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    if not a.config.is_file() or not a.protocol_checkpoint.is_file():
        raise FileNotFoundError(
            a.config if not a.config.is_file() else a.protocol_checkpoint
        )
    config = resolve_protocol_config(a.config, a.protocol_checkpoint, a.task)
    print(
        json.dumps(
            render_preview(
                a.arm, a.checkpoint, a.sha256, a.output, config, device=a.device
            ),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
