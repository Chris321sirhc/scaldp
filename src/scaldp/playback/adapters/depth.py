"""View native Go2 depth PPO and schema-2 TruDi checkpoints in Viser."""

from __future__ import annotations

from pathlib import Path

from scaldp.playback.shared import (
    TeleopCfg,
    _patch_velocity_gui,
    deployment_generator,
    hold_command,
    make_play_env,
    play_env_cfg,
    teleop_banner,
)


def build_policy(payload, task_id: str, sampler: str, device: str):
    import torch
    from scaldp.inference.inputs import _groups
    from scaldp.checkpoints.depth import depth_policy_schema

    if sampler not in {"ode", "sde"}:
        raise ValueError("depth sampler must be ode or sde")
    stamp = (payload.get("infos") or {}).get("depth_schema")
    if stamp is not None:
        from scaldp.inference.adapters.depth import ppo_model

        model, _ = ppo_model(payload, task_id, device)
        return lambda groups: model(_groups(groups)), "go2_depth_ppo"
    config = payload.get("resolved_config")
    if config is None:
        raise ValueError("unsupported depth checkpoint layout")
    if config.get("task_id") != task_id:
        raise ValueError("depth checkpoint task does not match requested task")
    if config.get("contract", {}).get(
        "observation_schema_version"
    ) != 2 or depth_policy_schema(config) != depth_policy_schema(task_id=task_id):
        raise ValueError(
            "depth TruDi viewer requires the task's schema-2 camera/action contract (eval/adapters/depth.py:128)"
        )
    from scaldp.inference.loading import base_model

    from scaldp.observations.inputs import actor_camera_shape

    reads_camera = actor_camera_shape(config) is not None
    model, normalizer, _, _ = base_model(payload, device)
    generator = deployment_generator(config, device)

    def act(groups):
        obs = _groups(groups)
        packed = (torch.cat((obs["actor"], obs["camera"].flatten(1)), dim=1)
                  if reads_camera else obs["actor"])
        return model.sample(normalizer(packed), sampler=sampler, generator=generator)

    return act, "go2_depth_trudi"


def load_policy(checkpoint, task_id: str, sampler: str, device: str):
    from scaldp.checkpoints.io import (
        load_checkpoint,
    )
    from scaldp.checkpoints.source import sha256

    payload = load_checkpoint(checkpoint, map_location=device)
    policy, loader = build_policy(payload, task_id, sampler, device)
    return policy, loader, sha256(checkpoint)


def main(args) -> None:
    if not args.task or not args.ckpt:
        raise SystemExit("--family depth needs --task and --ckpt")
    import mjlab.tasks, src.tasks  # noqa: F401
    import torch
    import viser
    from mjlab.viewer import ViserPlayViewer
    from scaldp.tasks import get_task_spec
    from scaldp.playback.adapters.trudi import (
        find_monitor_json,
        load_curriculum_occupancy,
        narrow_play_terrain,
        pin_trained_lateral_command,
        resolve_terrain_level,
    )

    if get_task_spec(args.task).camera_shape != (1, 58, 87):
        raise SystemExit("--family depth needs a Go2 depth task")
    policy, loader, digest = load_policy(
        args.ckpt, args.task, args.sampler, args.device
    )
    teleop = TeleopCfg(args.lin_x, args.ang_z, args.lateral_max, not args.no_teleop)
    cfg = play_env_cfg(args.task)
    if args.lateral_max <= 0.0:
        pin_trained_lateral_command(cfg)
    monitor = (
        Path(args.monitor_current_json)
        if args.monitor_current_json
        else find_monitor_json(args.ckpt)
    )
    fractions = load_curriculum_occupancy(monitor) if monitor else None
    level = resolve_terrain_level(args.terrain_level, fractions)
    band = narrow_play_terrain(cfg, level) if level is not None else None
    if args.hold_command:
        hold_command(cfg, args.hold_lin_x, args.hold_ang_z)
    env = make_play_env(args.task, args.device, cfg)

    class Policy:
        def __call__(self, observation):
            with torch.inference_mode():
                groups = {
                    name: observation[name].to(args.device)
                    for name in ("actor", "camera")
                }
                return policy(groups)

    _patch_velocity_gui(teleop)
    server = viser.ViserServer(port=args.port)
    print(
        f"[depth] loader={loader} sha256={digest} sampler={args.sampler} Viser: http://localhost:{args.port}",
        flush=True,
    )
    for line in teleop_banner("depth", teleop):
        print(line, flush=True)
    if level is not None:
        print(
            f"[depth] terrain row {level}: [{band[0]:.2f}, {band[1]:.2f})", flush=True
        )
    ViserPlayViewer(env, Policy(), viser_server=server).run()
    env.close()
