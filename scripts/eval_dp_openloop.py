"""Open-loop action-reproduction eval for the G11 DiffusionPolicy (Phase 3.2).

Runs in the **lerobot-dp container** (GPU; torch 2.10 + lerobot 0.4.4). Loads the
trained DP via ``DiffusionPolicy.from_pretrained`` and the local LeRobotDataset it
was trained on, replays each sampled episode's *ground-truth* observations through
the policy open-loop, and compares the DP's predicted action to the recorded expert
action at every frame. No env / no torch-2.12 conflict — this is the cheap, immediate
"did BC converge, and per-terrain?" signal before the closed-loop bridge.

The policy maintains its internal ``n_obs_steps`` history queue across consecutive
frames within an episode (as it would in deployment); ``policy.reset()`` is called
at each episode boundary. Stratified sampling over the per-frame ``task`` tag keeps
the per-terrain comparison balanced.

Outputs ``logs/dp/openloop_metrics.json`` (per-terrain + overall MSE / abs-err
mean/median/p90, action-norm ratio, frame counts) and a matplotlib box-plot +
per-dim error bar under ``logs/dp/figures/``.

Run in the lerobot-dp container (GPU). Locally with podman:

    podman run --rm --device nvidia.com/gpu=all --ipc=host \\
      -v "$PWD:/workspace" -w /workspace lerobot-dp:latest \\
      python scripts/eval_dp_openloop.py \\
        --checkpoint logs/dp/dp_merged_locomotion/train/checkpoints/last/pretrained_model \\
        --dataset-root datasets/lerobot_dp/merged_locomotion \\
        --episodes-per-terrain 3
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy


def _argparser() -> argparse.ArgumentParser:
  p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  p.add_argument("--checkpoint", required=True,
                 help="DP pretrained_model dir (loadable by from_pretrained).")
  p.add_argument("--dataset-root", required=True,
                 help="Local LeRobotDataset root (e.g. merged_locomotion).")
  p.add_argument("--repo-id", default="scaldp/merged_locomotion")
  p.add_argument("--episodes-per-terrain", type=int, default=3,
                 help="Episodes sampled per terrain tag (default 3).")
  p.add_argument("--num-inference-steps", type=int, default=None,
                 help="Override DDPM inference timesteps (trained=100). Lower=faster.")
  p.add_argument("--device", default=None,
                 help="Defaults cuda if available, else cpu (~100x slower).")
  p.add_argument("--seed", type=int, default=42)
  p.add_argument("--out-dir", default="logs/dp")
  return p


class OpenLoopConfig:  # plain namespace for serialisation
  pass


def _set_inference_steps(policy: DiffusionPolicy, n: int) -> None:
  """Override the DDPM scheduler's inference timesteps at runtime (eval speedup).

  lerobot 0.4.4 stores the scheduler on ``policy.diffusion`` (not the policy top
  level). The trained default is 100 steps; ~10–20 is a common eval speedup.
  """
  # R9 retained: policy.config.num_inference_steps only in _set_inference_steps. Override only the
  # explicitly requested inference horizon on the already loaded policy. Never change training
  # configuration, weights, dependency ownership, or initialize this runtime from a reader import.
  policy.config.num_inference_steps = n
  diffusion = getattr(policy, "diffusion", None)
  if diffusion is None:
    return
  diffusion.num_inference_steps = n
  scheduler = getattr(diffusion, "noise_scheduler", None)
  if scheduler is None:
    return
  try:
    scheduler.set_timesteps(n)
  except Exception:
    pass


def _group_episodes_by_task(ds: LeRobotDataset) -> dict[str, list[dict]]:
  groups: dict[str, list[dict]] = {}
  for ep in ds.meta.episodes:
    tasks = ep.get("tasks") or []
    task = tasks[0] if tasks else "?"
    groups.setdefault(task, []).append({
      "episode_index": int(ep["episode_index"]),
      "from": int(ep["dataset_from_index"]),
      "to": int(ep["dataset_to_index"]),
    })
  return groups


def run(cfg: OpenLoopConfig) -> None:
  device = cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")
  torch.manual_seed(cfg.seed)
  random.seed(cfg.seed)

  print(f"[openloop] device={device} | checkpoint={cfg.checkpoint}")
  ds = LeRobotDataset(repo_id=cfg.repo_id, root=cfg.dataset_root)
  policy = DiffusionPolicy.from_pretrained(cfg.checkpoint)
  # The trained config defaults device='cuda'; align with the requested device.
  policy.to(device)
  if cfg.num_inference_steps is not None:
    _set_inference_steps(policy, cfg.num_inference_steps)
    print(f"[openloop] num_inference_steps overridden -> {cfg.num_inference_steps}")
  policy.eval()

  groups = _group_episodes_by_task(ds)
  print(f"[openloop] tasks: { {k: len(v) for k,v in groups.items()} }")

  # per-frame raw errors, keyed by terrain tag
  per_frame: dict[str, list[float]] = {t: [] for t in groups}
  per_frame_mse: dict[str, list[float]] = {t: [] for t in groups}
  pred_norm: dict[str, list[float]] = {t: [] for t in groups}
  rec_norm: dict[str, list[float]] = {t: [] for t in groups}
  # per-dimension abs error accumulator (terrain -> (D,) sum, count)
  dim_abs: dict[str, tuple[np.ndarray, int]] = {}

  def _to_batch(t: torch.Tensor) -> torch.Tensor:
    return torch.as_tensor(t).unsqueeze(0).to(device).float()

  n_total = 0
  for terrain, eps in sorted(groups.items()):
    chosen = eps[: cfg.episodes_per_terrain] if cfg.episodes_per_terrain >= len(eps) \
      else random.sample(eps, cfg.episodes_per_terrain)
    action_dim = None
    ep_global = 0
    for ep in chosen:
      policy.reset()
      ep_len = ep["to"] - ep["from"]
      for k in range(ep["from"], ep["to"]):
        frame = ds[k]
        batch = {
          "observation.images.depth": _to_batch(frame["observation.images.depth"]),
          "observation.state": _to_batch(frame["observation.state"]),
        }
        with torch.no_grad():
          pred = policy.select_action(batch)  # (1, A)
        pred_np = pred[0].float().cpu().numpy()
        rec_np = frame["action"].float().cpu().numpy()
        if action_dim is None:
          action_dim = pred_np.shape[0]
          dim_abs[terrain] = (np.zeros(action_dim, dtype=np.float64), 0)
        diff = pred_np - rec_np
        per_frame[terrain].append(float(np.abs(diff).mean()))
        per_frame_mse[terrain].append(float((diff ** 2).mean()))
        pred_norm[terrain].append(float(np.linalg.norm(pred_np)))
        rec_norm[terrain].append(float(np.linalg.norm(rec_np)))
        s, c = dim_abs[terrain]
        dim_abs[terrain] = (s + np.abs(diff), c + 1)
        n_total += 1
      ep_global += 1
      print(f"[openloop]   {terrain} ep {ep_global}/{len(chosen)}: "
            f"{ep_len} frames (cumulative abserr mean={float(np.mean(per_frame[terrain])):.4f})",
            flush=True)
    print(f"[openloop] {terrain}: {len(chosen)} eps, "
          f"mean_abserr={float(np.mean(per_frame[terrain])):.4f} "
          f"mean_mse={float(np.mean(per_frame_mse[terrain])):.5f}", flush=True)

  # Aggregate.
  def _stats(xs: list[float]) -> dict:
    a = np.asarray(xs, dtype=np.float64) if xs else np.asarray([])
    return {
      "n": int(a.size),
      "mean": float(a.mean()) if a.size else None,
      "median": float(np.median(a)) if a.size else None,
      "p90": float(np.percentile(a, 90)) if a.size else None,
    }

  metrics: dict = {"config": vars(cfg), "device": device, "total_frames": n_total,
                   "per_terrain": {}, "overall": {}}
  all_abs = [x for xs in per_frame.values() for x in xs]
  all_mse = [x for xs in per_frame_mse.values() for x in xs]
  for terrain in sorted(groups):
    metrics["per_terrain"][terrain] = {
      "abs_err": _stats(per_frame[terrain]),
      "mse": _stats(per_frame_mse[terrain]),
      "action_norm_pred": _stats(pred_norm[terrain]),
      "action_norm_recorded": _stats(rec_norm[terrain]),
      "mean_dim_abs_err": (dim_abs[terrain][0] / dim_abs[terrain][1]).tolist()
        if dim_abs[terrain][1] else None,
    }
  metrics["overall"] = {"abs_err": _stats(all_abs), "mse": _stats(all_mse)}

  out = Path(cfg.out_dir)
  (out / "figures").mkdir(parents=True, exist_ok=True)
  metrics_path = out / "openloop_metrics.json"
  metrics_path.write_text(json.dumps(metrics, indent=2))
  print(f"\n[openloop] wrote {metrics_path}")
  print(f"[openloop] OVERALL abs_err mean={metrics['overall']['abs_err']['mean']:.4f} "
        f"median={metrics['overall']['abs_err']['median']:.4f} "
        f"p90={metrics['overall']['abs_err']['p90']:.4f} | "
        f"mse mean={metrics['overall']['mse']['mean']:.5f} | "
        f"frames={n_total}")

  _plot(per_frame, out / "figures" / "openloop_abserr_by_terrain.png")


def _plot(per_frame: dict[str, list[float]], path: Path) -> None:
  try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
  except Exception as e:
    print(f"[openloop] matplotlib unavailable ({e}); skipping figure")
    return
  terrains = sorted(per_frame)
  data = [per_frame[t] for t in terrains]
  fig, ax = plt.subplots(figsize=(8, 4.5))
  ax.boxplot(data, labels=terrains, showfliers=False, showmeans=True)
  ax.set_ylabel("per-frame mean |predicted − recorded| action error")
  ax.set_xlabel("expert terrain tag (DP training subset)")
  ax.set_title("Open-loop action reproduction by terrain (DiffusionPolicy)")
  ax.tick_params(axis="x", rotation=20)
  ax.grid(axis="y", alpha=0.3)
  fig.tight_layout()
  fig.savefig(path, dpi=140)
  print(f"[openloop] wrote {path}")


def main() -> None:
  args = _argparser().parse_args()
  cfg = OpenLoopConfig()
  for k, v in vars(args).items():
    setattr(cfg, k.replace("-", "_"), v)
  run(cfg)


if __name__ == "__main__":
  main()
