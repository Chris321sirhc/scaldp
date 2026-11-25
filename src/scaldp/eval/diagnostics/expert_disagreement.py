"""Static Go2 expert disagreement on first episodes of the routed protocol grid."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import time

import torch

from scaldp.eval.diagnostics.disagreement_metrics import distances, summarize

ROOT = Path(__file__).resolve().parents[4]


def main():
    from scaldp.training_eval.eval_routed_stratified import (
        _load_router,
        protocol_digest,
    )
    from scaldp.actions.bounds import resolve_action_bounds
    from scaldp.checkpoints.io import (
        load_checkpoint,
    )
    from scaldp.supervision.guided_kd import teacher_action_std
    from scaldp.config_guided import parse_guided_settings
    from scaldp.supervision.manifests import sha256
    from scaldp.training_eval.routed_stratified import (
        OracleRouterActor,
        OracleRouterTrainer,
        POSTHOC_ATTRIBUTE,
        json_safe,
    )
    from scaldp.envs.builders import build_routed_mixed_env
    from scaldp.runs.runner import CTrudiMjlabRunner
    from scaldp.training_eval.common import _evaluation_max_episode_steps

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task")
    parser.add_argument("--protocol-checkpoint", required=True)
    parser.add_argument("--expected-sha-prefix", default="21436a58")
    parser.add_argument("--output", required=True)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--rows", nargs="+", type=int, default=[0, 3, 6, 9])
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    digest = sha256(args.protocol_checkpoint)
    if not digest.startswith(args.expected_sha_prefix):
        raise ValueError(
            f"protocol sha {digest} does not match {args.expected_sha_prefix}"
        )
    payload = load_checkpoint(args.protocol_checkpoint, map_location="cpu")
    config = payload["resolved_config"]
    if args.task != "Unitree-Go2-Rough-G1Cmd" or config["task_id"] != args.task:
        raise ValueError("probe requires Go2 recipe A mixed grid")
    settings = parse_guided_settings(config)
    support = resolve_action_bounds(
        config["diffusion"]["action_bounds"], config["contract"]["action_dim"]
    )
    center = torch.tensor(support.b, device=args.device)
    half_range = torch.tensor(support.c, device=args.device)
    router = _load_router(config, args.device)
    families = list(router.families)
    entries = config["guided_distillation"]["teacher"]["experts"]
    std = torch.tensor(
        [teacher_action_std(entries[f]["path"]) for f in families], device=args.device
    )

    class ProbeActor:
        """Distance observer composed around the unchanged oracle actor."""

        def __init__(self, *args, **kwargs):
            self.actor = OracleRouterActor(*args, **kwargs)

        def reset_stats(self):
            return self.actor.reset_stats()

        def stats(self):
            return self.actor.stats()

        def bind_evaluation_env(self, env):
            self.actor.bind_evaluation_env(env)
            self._env = env
            self.pending = torch.ones(
                env.num_envs, dtype=torch.bool, device=args.device
            )
            self.elapsed = torch.zeros(env.num_envs, device=args.device)
            self.samples = {(f, g): {} for f in families for g in families if f != g}
            self.invalid = 0
            self.state_labels = []
            original_step = env.step

            def step(action):
                result = original_step(action)
                self.elapsed += 1
                self.pending &= ~(
                    result[3]
                    | result[4]
                    | (self.elapsed >= _evaluation_max_episode_steps(config))
                )
                return result

            env.step = step

        @torch.no_grad()
        def sample(self, observation, sampler=None, generator=None):
            labels = self._env.terrain_labels()
            all_actions = torch.stack(
                [router.teachers[f](observation) for f in families]
            )
            measured = distances(
                all_actions,
                std,
                center,
                half_range,
                settings.delta,
                torch.tensor(settings.teacher.action_scale, device=observation.device),
            )
            self.invalid += int((self.pending & ~labels.valid).sum())
            kept = self.pending & labels.valid
            ids = kept.nonzero().flatten()
            self.state_labels.append(
                torch.stack(
                    (
                        ids,
                        self.elapsed[kept].long(),
                        labels.labels[kept],
                        labels.rows[kept],
                        labels.columns[kept],
                    ),
                    -1,
                ).cpu()
            )
            for i, f in enumerate(families):
                selected = self.pending & labels.valid & (labels.labels == i)
                if not selected.any():
                    continue
                for j, g in enumerate(families):
                    if i == j:
                        continue
                    chunks = self.samples[f, g]
                    for name, values in measured.items():
                        chunks.setdefault(name, []).append(values[i, j, selected].cpu())
            # Preserve the evaluator's unclipped oracle rollout and its diagnostics.
            return self.actor.sample(observation, sampler, generator)

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    env = build_routed_mixed_env(
        config, 1, args.device, int(config["evaluation"]["terrain_seed"])
    )
    report = {
        "robot": "Go2",
        "task_id": args.task,
        "protocol_checkpoint": args.protocol_checkpoint,
        "protocol_checkpoint_sha256": digest,
        "protocol_digest": protocol_digest(config),
        "expert_sha256": {f: entries[f]["sha256"] for f in families},
        "teacher_std_policy_units": std.cpu().tolist(),
        "families": families,
        "action_center": support.b,
        "action_half_range": support.c,
        "projection_delta": settings.delta,
        "teacher_action_scale": list(settings.teacher.action_scale),
        "teacher_joint_order": list(settings.teacher.joint_order),
        "episodes_per_row": args.episodes,
        "rows": {},
        "sampling": "all valid first-episode states, current oracle family; state-weighted; off-grid excluded",
        "rollout_action_mode": "unclipped",
        "wandb_disabled_reason": "dedicated static diagnostic; generic oracle PPO eval identity would collide with existing eval arms",
        "metric_definition": "q=clip((a-b)/c,-1+delta,1-delta); policy difference=c*(q_off-q_on); std difference=(q_off-q_on)/(std_on/c); RMS over joints; strict > thresholds",
    }
    try:
        runner = CTrudiMjlabRunner(
            env,
            config,
            out,
            ROOT,
            expected_contract=tuple(
                config["contract"][k]
                for k in (
                    "actor_observation_dim",
                    "critic_observation_dim",
                    "action_dim",
                )
            ),
            expected_step_dt=1 / config["contract"]["control_frequency_hz"],
        )
        setattr(runner, POSTHOC_ATTRIBUTE, True)
        actor = ProbeActor(router, mode="unclipped")
        runner.trainer = OracleRouterTrainer(actor, settings)
        runner._guided_gate = None
        for row in args.rows:
            started = time.monotonic()
            evaluation = runner._evaluate_single(
                args.episodes, play_env=False, routed_row=row
            )
            import numpy as np

            np.savez_compressed(
                out / f"state-labels-row-{row}.npz",
                labels=torch.cat(actor.state_labels).numpy(),
                columns=np.array(
                    [
                        "env_id",
                        "episode_step",
                        "family_index",
                        "current_row",
                        "current_column",
                    ]
                ),
            )
            pairs = {
                f: {
                    g: {
                        "states": sum(len(x) for x in actor.samples[f, g]["std_rms"]),
                        **summarize(actor.samples[f, g]),
                    }
                    for g in families
                    if f != g
                }
                for f in families
            }
            report["rows"][str(row)] = {
                "pairs": pairs,
                "invalid_states_excluded": actor.invalid,
                "seconds": time.monotonic() - started,
                "evaluation": evaluation,
            }
            (out / "disagreement.json").write_text(
                json.dumps(json_safe(report), indent=2) + "\n"
            )
            print(
                f"[expert-disagreement] row {row} complete in {time.monotonic() - started:.1f}s",
                flush=True,
            )
    finally:
        env.close()
    write_report(report, out)


def write_report(report, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    families = report["families"]
    rows = list(report["rows"])
    fig, axes = plt.subplots(1, len(rows), figsize=(14, 3.8), constrained_layout=True)
    vmax = max(
        p["std_rms"]["mean"]
        for r in report["rows"].values()
        for ps in r["pairs"].values()
        for p in ps.values()
    )
    lines = [
        "# Go2 expert disagreement — package 1",
        "",
        "**Robot:** Go2. **Task:** `Unitree-Go2-Rough-G1Cmd` (recipe A).",
        "",
        "All four deterministic experts receive the same teacher observation. Rollouts use the unclipped oracle, matching the existing evaluator. Measurements use the exact training projection into the student box. Teacher and student use the same joint scale and order (runner contract gate); policy units are before the environment joint scale. The std denominator is the learned, unprojected on-family PPO std converted by the same box half-range. Clipping creates a non-Gaussian distribution, so these are standardized differences, not Gaussian tail probabilities.",
        "",
        "Primary distance: RMS across 12 joints. State shares use strict >1, >2 and >3 std. JSON also reports joint-target RMS in radians after the 0.25 environment scale, Euclidean norms, max-joint threshold shares, quantiles, per-pair sample counts, condition fingerprint and first-episode labels. States after each first episode ends and invalid oracle routes are excluded. Longer surviving episodes contribute more states.",
        "",
        "| Row | On-family | Off-family | States | Policy RMS | Std RMS | >1 std | >2 std | >3 std |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for ax, row in zip(axes, rows):
        matrix = torch.zeros(len(families), len(families))
        for i, f in enumerate(families):
            for j, g in enumerate(families):
                if i == j:
                    continue  # noqa: E701 -- moved verbatim from the probe script
                p = report["rows"][row]["pairs"][f][g]
                matrix[i, j] = p["std_rms"]["mean"]
                shares = p["std_rms"]["share_above"]
                lines.append(
                    f"| {row} | {f} | {g} | {p['states']} | {p['policy_rms']['mean']:.3f} | {p['std_rms']['mean']:.3f} | {shares['1']:.1%} | {shares['2']:.1%} | {shares['3']:.1%} |"
                )
        im = ax.imshow(matrix.numpy(), vmin=0, vmax=vmax, cmap="magma")
        ax.set(
            title=f"Row {row}",
            xticks=range(4),
            yticks=range(4),
            xticklabels=families,
            yticklabels=families,
        )
        ax.tick_params(axis="x", rotation=45)
        ax.set_xlabel("Off-family expert")
    axes[0].set_ylabel("On-family expert / state family")
    fig.colorbar(im, ax=list(axes), label="Mean RMS disagreement / on-family std")
    fig.savefig(out / "disagreement.png", dpi=180)
    plt.close(fig)
    lines += [
        "",
        "![Standardized disagreement by family and row](disagreement.png)",
        "",
        f"Protocol checkpoint SHA-256: `{report['protocol_checkpoint_sha256']}`.",
        "",
        "W&B disabled: the generic oracle PPO evaluation identity would collide with existing evaluation arms. This static diagnostic does not replace a return/fall-rate gate.",
        "",
        "Disagreement on expert-visited states alone does not establish conditional multimodality or a diffusion advantage. Package 2 remains gated.",
        "",
    ]
    (out / "report.md").write_text("\n".join(lines))
