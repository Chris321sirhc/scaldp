#!/usr/bin/env python3
"""Explicit local build/reset/step smoke for every task in the family registry.

Runs no campaign, logging service or cluster job. Play recipes use two envs and
a reduced 2x4 terrain grid; full unmodified recipes are covered by P0 goldens.
Failures are reported per task and make the command exit nonzero.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import tempfile
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def small_grid(cfg):
    terrain = getattr(cfg.scene, "terrain", None)
    generator = getattr(terrain, "terrain_generator", None)
    if generator:
        generator.num_rows, generator.num_cols = 2, 4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", action="append", help="default: every distinct registry task")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--train", action="store_true", help="also one Base update/save/reload and one PPO update on Ant")
    parser.add_argument("--train-only", action="store_true", help="run only the two training smokes")
    args = parser.parse_args()
    import torch
    from scaldp.runs.family_registry import FAMILIES
    from scaldp.envs.mjlab import build_mjlab_env
    from scaldp.tasks import get_task_spec

    tasks = [] if args.train_only else sorted(set(args.task or [task for row in FAMILIES for task in row.tasks]))
    failed = 0
    for task in tasks:
        env = None
        try:
            spec = get_task_spec(task)
            env = build_mjlab_env(task, 2, args.device, 0, play=True, configure_env_cfg=small_grid)
            actor, critic = env.reset()
            assert actor.shape == (2, spec.actor_transport_dim)
            assert critic.shape == (2, spec.critic_obs_dim)
            result = env.step(torch.zeros(2, spec.action_dim, device=args.device))
            assert all(torch.isfinite(value).all() for value in result[:3])
            print(json.dumps({"task": task, "status": "PASS", "actor": list(actor.shape),
                              "critic": list(critic.shape), "reward": result[2].tolist()}), flush=True)
        except Exception as error:
            failed += 1
            print(json.dumps({"task": task, "status": "FAIL", "error": f"{type(error).__name__}: {error}"}), flush=True)
        finally:
            if env is not None:
                env.close()
    if args.train or args.train_only:
        try:
            train_smoke(args.device)
        except Exception as error:
            failed += 1
            traceback.print_exc()
            print(json.dumps({"training": "FAIL", "error": f"{type(error).__name__}: {error}"}), flush=True)
    print(json.dumps({"tasks": len(tasks), "failures": failed}), flush=True)
    return int(failed != 0)


def train_smoke(device):
    import torch
    from scaldp.trainers.base import create_base_trainer, create_base_trainer_from_checkpoint
    from scaldp.checkpoints.io import (
        save_checkpoint,
        load_checkpoint,
    )
    from scaldp.config import load_config
    from scaldp.envs.mjlab import build_mjlab_env
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

    config = load_config(ROOT / "configs/trudi/ant_flat.yaml")
    config["training"].update(rollout_steps=2, epochs=1, minibatches=1)
    config["network"].update(actor_width=8, critic_width=8, critic_atoms=5, auxiliary_feature_dim=4)
    config["diffusion"].update(steps=2)
    torch.manual_seed(41)
    env = build_mjlab_env("Ant-Flat", 2, device, 0, play=True)
    try:
        trainer = create_base_trainer(config, 2, device)
        raw_actor, raw_critic = env.reset()
        for _ in range(2):
            actor, critic = trainer.normalize_collection(raw_actor, raw_critic)
            with torch.no_grad():
                action, value = trainer.action_and_value(actor, critic)
            next_actor_raw, next_critic_raw, reward, terminated, truncated, _ = env.step(action)
            next_actor, next_critic = trainer.normalize_collection(next_actor_raw, next_critic_raw)
            trainer.add_transition(actor, critic, next_actor, next_critic, action, reward,
                                   terminated, truncated, value, torch.zeros_like(value),
                                   torch.zeros(2, dtype=torch.long, device=device))
            raw_actor, raw_critic = next_actor_raw, next_critic_raw
        metrics = trainer.update()
        # Existing masked diagnostics return NaN when their population is empty.
        # Losses and all populated diagnostics must still be finite.
        empty_mask = ("violated" if metrics["kl_compliant_fraction"] == 1.0 else
                      "compliant" if metrics["kl_compliant_fraction"] == 0.0 else None)
        allowed_nan = {f"unmasked_{term}_{empty_mask}" for term in ("reward", "alpha_logp", "beta_kl")} if empty_mask else set()
        nonfinite = {key for key, value in metrics.items() if not torch.isfinite(torch.tensor(value)).item()}
        assert nonfinite <= allowed_nan, f"unexpected non-finite Base metrics: {nonfinite - allowed_nan}"
        assert all(torch.isnan(torch.tensor(metrics[key])).item() for key in nonfinite)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "base.pt"
            save_checkpoint(path, trainer.checkpoint_payload())
            restored, _ = create_base_trainer_from_checkpoint(load_checkpoint(path, device), 2, device,
                                                            load_training_state=True)
            with torch.no_grad():
                expected = trainer.actor.sample(trainer.actor_normalizer(raw_actor), sampler="ode",
                                                generator=torch.Generator(device=device).manual_seed(17))
                actual = restored.actor.sample(restored.actor_normalizer(raw_actor), sampler="ode",
                                               generator=torch.Generator(device=device).manual_seed(17))
            assert torch.equal(expected, actual), f"reload action max difference: {(expected - actual).abs().max().item()}"
        print(json.dumps({"base_update_save_reload": "PASS", "iteration": trainer.iteration,
                          "finite_losses": True, "empty_mask_diagnostics": sorted(nonfinite)}), flush=True)
    finally:
        env.close()
    cfg = load_env_cfg("Ant-Flat")
    cfg.scene.num_envs = 2
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device=device))
    try:
        agent = asdict(load_rl_cfg("Ant-Flat"))
        agent.update(num_steps_per_env=4, save_interval=100)
        agent["actor"]["hidden_dims"] = (16,)
        agent["critic"]["hidden_dims"] = (16,)
        agent["algorithm"].update(num_learning_epochs=1, num_mini_batches=1)
        with tempfile.TemporaryDirectory() as folder:
            runner = MjlabOnPolicyRunner(env, agent, folder, device)
            runner.learn(num_learning_iterations=1, init_at_random_ep_len=False)
        print(json.dumps({"ppo_update": "PASS", "iterations": 1, "transitions": 8}), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
