"""Inference server for the G11 DiffusionPolicy (Phase 3.2 closed-loop bridge).

Runs in the **lerobot-dp container** (GPU; torch 2.10 + lerobot 0.4.4) and serves
``depth + state -> action`` over a localhost HTTP socket so the sim container
(torch 2.12, mjlab env + Viser) can roll the DP out without crossing the
torch-pin boundary in-process. This is the inference-side analogue of the
collection-time ``.npz`` seam (decision P0.3 ISOLATE): the two halves never share
a Python process.

The server loads the DP via ``DiffusionPolicy.from_pretrained`` and lets it
maintain its internal action-chunk queue across calls (it regenerates a horizon-16
chunk only when the queue drains, emitting one action per ``/act`` call — exactly
as in deployment). ``/reset`` clears the queue at episode boundaries.

Wire protocol (raw bytes, little-endian; documented for the sim-side client
``DPClient`` in scripts/eval_dp.py):

  POST /act   request : u32 batch | u32 depth_nbytes | depth bytes
                                | u32 state_nbytes | state bytes
              response: u32 action_nbytes | action bytes
  POST /reset request/response: empty (200 on success)
  GET  /health             : "ok" (used by the launcher's readiness wait)
  GET  /contract           : checkpoint-derived depth/state/action dimensions

Env depth arrives as float32 in [-0.5, 0.5] (the collect-env normalization); the
server applies the exact inverse of assemble_lerobot.py's ``--depth-as-image``
transform (clip(d+0.5, 0, 1) -> 3ch) so the DP sees its training input
distribution. ``--quantize-depth`` adds the uint8 round-trip for bit-exact
fidelity (enabled by default for exact assembly parity).

Run in the lerobot-dp container (GPU) on the podman host network:

    podman run --rm --device nvidia.com/gpu=all --ipc=host --network host \
      -v "$PWD/logs:/workspace/logs" -w /workspace lerobot-dp:latest \
      python -u scripts/dp_policy_server.py \
        --checkpoint logs/dp/dp_merged_locomotion/train/checkpoints/last/pretrained_model \
        --num-inference-steps 10 --port 8790
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot.policies.factory import make_pre_post_processors

from nav_stage1 import depth_to_policy_chw
from nav_stage1 import ACTION_DIM as NAV_ACTION_DIM, STATE_DIM as NAV_STATE_DIM
from nav_stage2 import ACTION_DIM as NAV2_ACTION_DIM, STATE_DIM as NAV2_STATE_DIM


# Assembled once at load time; the request handler reads these globals.
_POLICY: DiffusionPolicy | None = None
_PREPROCESSOR = None
_POSTPROCESSOR = None
_DEVICE: str = "cuda"
_QUANTIZE: bool = True
_LOG_EVERY: int = 0          # 0 = off; else log every Nth /act
_CALL_COUNT: int = 0
_CONTRACT: dict = {}
_MAX_BATCH: int = 1          # max simulator envs per /act (policy is batch-capable)
_POLICY_LOCK = threading.Lock()


def _argparser() -> argparse.ArgumentParser:
  p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  p.add_argument("--checkpoint", required=True)
  p.add_argument("--host", default="0.0.0.0")
  p.add_argument("--port", type=int, default=8790)
  p.add_argument("--num-inference-steps", type=int, default=None,
                 help="Override DDPM inference timesteps (trained=100). 10-20 is a "
                      "good speed/quality tradeoff at batch 1; the resnet18 encoder "
                      "dominates so there is little gain going below ~10.")
  p.add_argument("--quantize-depth", action=argparse.BooleanOptionalAction, default=True,
                 help="Round-trip depth through uint8 (default: true, matching assembly).")
  p.add_argument("--device", default=None, help="Default cuda if available.")
  p.add_argument("--log-every", type=int, default=0,
                 help="Log a per-call line every N /act calls (0 = off).")
  p.add_argument("--max-batch", type=int, default=1,
                 help="Max simulator environments per /act request (default 1). The "
                      "policy is batch-capable, but the action-chunk queue is shared "
                      "across the batch (no per-env reset), so batch>1 is intended for "
                      "lockstep multi-env visualization, not eval. Default 1 keeps "
                      "single-env sessions byte-identical to the eval contract.")
  p.add_argument("--expected-contract",
                 choices=("any", "nav_stage1", "nav_stage2", "locomotion"),
                 default="any")
  p.add_argument("--n-action-steps-override", type=int, default=None,
                 help="Inference-time override of the executed chunk length: the "
                      "action queue regenerates every N /act calls (1 = fresh "
                      "diffusion inference per tick). The checkpoint contract is "
                      "validated against --expected-contract BEFORE the override, "
                      "and both values are reported in /contract. Diagnostic use "
                      "(e.g. the P3.2 chunking probe); the checkpoint is unchanged.")
  return p


def _feature_shape(feature) -> tuple[int, ...]:
  shape = getattr(feature, "shape", None)
  if shape is None and isinstance(feature, dict):
    shape = feature.get("shape")
  if not shape:
    raise ValueError(f"checkpoint feature has no shape: {feature!r}")
  return tuple(int(value) for value in shape)


def _infer_contract(policy: DiffusionPolicy) -> dict:
  inputs = policy.config.input_features
  outputs = policy.config.output_features
  for key in ("observation.images.depth", "observation.state"):
    if key not in inputs:
      raise ValueError(f"checkpoint missing required input feature {key!r}: {list(inputs)}")
  if "action" not in outputs:
    raise ValueError(f"checkpoint missing 'action' output: {list(outputs)}")
  image_shape = _feature_shape(inputs["observation.images.depth"])
  if len(image_shape) != 3 or image_shape[0] != 3:
    raise ValueError(f"depth feature must be CHW with 3 channels, got {image_shape}")
  state_shape = _feature_shape(inputs["observation.state"])
  action_shape = _feature_shape(outputs["action"])
  if len(state_shape) != 1 or len(action_shape) != 1:
    raise ValueError(f"state/action must be vectors, got {state_shape}/{action_shape}")
  return {
    "protocol_version": 1,
    "depth_shape": [1, image_shape[1], image_shape[2]],
    "state_dim": state_shape[0],
    "action_dim": action_shape[0],
    "n_obs_steps": int(policy.config.n_obs_steps),
    "horizon": int(policy.config.horizon),
    "n_action_steps": int(policy.config.n_action_steps),
    "max_batch": 1,
    "session_semantics": "one simulator environment; POST /reset at every episode boundary",
  }


def _load_policy(args) -> None:
  global _POLICY, _PREPROCESSOR, _POSTPROCESSOR, _DEVICE, _QUANTIZE, _LOG_EVERY, _CONTRACT, _MAX_BATCH
  _DEVICE = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
  _QUANTIZE = args.quantize_depth
  _LOG_EVERY = args.log_every
  _MAX_BATCH = max(1, int(args.max_batch))
  print(f"[server] device={_DEVICE} | checkpoint={args.checkpoint}", flush=True)
  policy = DiffusionPolicy.from_pretrained(args.checkpoint)
  preprocessor, postprocessor = make_pre_post_processors(
    policy.config,
    pretrained_path=args.checkpoint,
    preprocessor_overrides={"device_processor": {"device": _DEVICE}},
  )
  policy.to(_DEVICE).eval()
  if args.num_inference_steps is not None:
    # R9 retained: policy.config.num_inference_steps only in _load_policy. Override only the
    # explicitly requested inference horizon on the already loaded policy. Never change training
    # configuration, weights, dependency ownership, or initialize this runtime from a reader import.
    policy.config.num_inference_steps = args.num_inference_steps
    diffusion = getattr(policy, "diffusion", None)
    if diffusion is not None:
      diffusion.num_inference_steps = args.num_inference_steps
      sched = getattr(diffusion, "noise_scheduler", None)
      if sched is not None:
        try:
          sched.set_timesteps(args.num_inference_steps)
        except Exception as e:
          print(f"[server] WARN: set_timesteps failed ({e})", flush=True)
    print(f"[server] num_inference_steps -> {args.num_inference_steps}", flush=True)
  _POLICY = policy
  _PREPROCESSOR = preprocessor
  _POSTPROCESSOR = postprocessor
  _CONTRACT = _infer_contract(policy)
  _CONTRACT["max_batch"] = _MAX_BATCH
  if args.expected_contract == "nav_stage1":
    if (_CONTRACT["state_dim"], _CONTRACT["action_dim"]) != (NAV_STATE_DIM, NAV_ACTION_DIM):
      raise ValueError(f"Navigation Stage-1 requires 9-D/3-D, got {_CONTRACT}")
    if (_CONTRACT["n_obs_steps"], _CONTRACT["horizon"], _CONTRACT["n_action_steps"]) != (2, 16, 1):
      raise ValueError(
        "Navigation Stage-1 requires n_obs_steps/horizon/n_action_steps=2/16/1 "
        f"for fresh 5 Hz feedback, got {_CONTRACT}"
      )
    if int(policy.config.num_train_timesteps) != 100:
      raise ValueError("Navigation Stage-1 checkpoint must use 100 training diffusion steps")
    if (
      policy.config.vision_backbone != "resnet18"
      or policy.config.pretrained_backbone_weights is not None
    ):
      raise ValueError("Navigation Stage-1 checkpoint must use resnet18 without pretrained weights")
  elif args.expected_contract in ("nav_stage2", "locomotion"):
    # The locomotion DP (P3.1/P3.2, O5 contract) and Navigation Stage 2 share one
    # tensor contract by design (98/29, 2/16/8, resnet18, 100 diffusion steps).
    label = "Navigation Stage-2" if args.expected_contract == "nav_stage2" else "Locomotion"
    if (_CONTRACT["state_dim"], _CONTRACT["action_dim"]) != (NAV2_STATE_DIM, NAV2_ACTION_DIM):
      raise ValueError(f"{label} requires 98-D/29-D, got {_CONTRACT}")
    if (_CONTRACT["n_obs_steps"], _CONTRACT["horizon"], _CONTRACT["n_action_steps"]) != (2, 16, 8):
      raise ValueError(
        f"{label} requires n_obs_steps/horizon/n_action_steps=2/16/8, got {_CONTRACT}"
      )
    if int(policy.config.num_train_timesteps) != 100:
      raise ValueError(f"{label} checkpoint must use 100 training diffusion steps")
    if (
      policy.config.vision_backbone != "resnet18"
      or policy.config.pretrained_backbone_weights is not None
    ):
      raise ValueError(f"{label} checkpoint must use resnet18 without pretrained weights")
  if args.n_action_steps_override is not None:
    steps = int(args.n_action_steps_override)
    limit = int(policy.config.horizon) - int(policy.config.n_obs_steps) + 1
    if not 1 <= steps <= limit:
      raise ValueError(f"--n-action-steps-override must be in [1, {limit}], got {steps}")
    _CONTRACT["n_action_steps_checkpoint"] = int(policy.config.n_action_steps)
    # R9 retained: policy.config.n_action_steps only in _load_policy. Override only the explicitly
    # requested inference horizon on the already loaded policy. Never change training configuration,
    # weights, dependency ownership, or initialize this runtime from a reader import.
    policy.config.n_action_steps = steps
    policy.reset()
    _CONTRACT["n_action_steps"] = steps
    print(f"[server] n_action_steps override: "
          f"{_CONTRACT['n_action_steps_checkpoint']} -> {steps}", flush=True)
  n = sum(p.numel() for p in policy.parameters())
  print(f"[server] policy loaded ({n/1e6:.1f}M params), contract={_CONTRACT}, ready",
        flush=True)


def _depth_to_dp_input(depth: np.ndarray) -> torch.Tensor:
  """(B,1,H,W) float in [-0.5,0.5] -> (B,3,H,W) float in [0,1] (DP training dist)."""
  return torch.from_numpy(np.ascontiguousarray(depth_to_policy_chw(depth, _QUANTIZE)))


class _Handler(BaseHTTPRequestHandler):
  _silent = True  # silence the default per-request logging

  def log_message(self, fmt, *args):  # noqa: ARG002 — keep stdout clean
    if not self._silent:
      BaseHTTPRequestHandler.log_message(self, fmt, *args)

  def _send_bytes(self, code: int, body: bytes, ctype: str = "application/octet-stream") -> None:
    self.send_response(code)
    self.send_header("Content-Type", ctype)
    self.send_header("Content-Length", str(len(body)))
    self.end_headers()
    self.wfile.write(body)

  def do_GET(self):  # noqa: N802
    if self.path == "/health":
      self._send_bytes(200, b"ok", ctype="text/plain")
    elif self.path == "/contract":
      self._send_bytes(200, json.dumps(_CONTRACT).encode(), ctype="application/json")
    else:
      self._send_bytes(404, b"not found", ctype="text/plain")

  def do_POST(self):  # noqa: N802
    global _CALL_COUNT
    if _POLICY is None:
      self._send_bytes(503, b"policy not loaded", ctype="text/plain")
      return
    try:
      length = int(self.headers.get("Content-Length", "0"))
      body = self.rfile.read(length) if length else b""
      if self.path == "/reset":
        with _POLICY_LOCK:
          _POLICY.reset()
          if _PREPROCESSOR is not None:
            _PREPROCESSOR.reset()
          if _POSTPROCESSOR is not None:
            _POSTPROCESSOR.reset()
        self._send_bytes(200, b"ok", ctype="text/plain")
        return
      if self.path != "/act":
        self._send_bytes(404, b"not found", ctype="text/plain")
        return
      action = self._handle_act(body)
      self._send_bytes(200, action)
      _CALL_COUNT += 1
      if _LOG_EVERY and _CALL_COUNT % _LOG_EVERY == 0:
        print(f"[server] /act #{_CALL_COUNT} served", flush=True)
    except Exception as e:  # surface the traceback to the client for debugging
      import traceback
      msg = traceback.format_exc().encode()
      print(f"[server] ERROR on {self.path}: {e}", flush=True)
      self._send_bytes(500, msg, ctype="text/plain")

  def _handle_act(self, body: bytes) -> bytes:
    off = 0
    batch = struct.unpack_from("<I", body, off)[0]; off += 4
    if batch < 1 or batch > _MAX_BATCH:
      raise ValueError(
        f"batch={batch} outside [1, max_batch={_MAX_BATCH}]; the policy is "
        "batch-capable but the action-chunk queue is shared across the batch, so "
        "batch>1 is for lockstep multi-env visualization only (default max_batch=1)."
      )
    depth_shape = tuple(_CONTRACT["depth_shape"])
    depth_nbytes = struct.unpack_from("<I", body, off)[0]; off += 4
    expected_depth_bytes = batch * int(np.prod(depth_shape)) * 4
    if depth_nbytes != expected_depth_bytes:
      raise ValueError(f"depth payload is {depth_nbytes} bytes, expected {expected_depth_bytes}")
    depth = np.frombuffer(body, dtype="<f4", count=depth_nbytes // 4, offset=off).reshape(
      batch, *depth_shape)
    off += depth_nbytes
    state_nbytes = struct.unpack_from("<I", body, off)[0]; off += 4
    expected_state_bytes = batch * _CONTRACT["state_dim"] * 4
    if state_nbytes != expected_state_bytes:
      raise ValueError(f"state payload is {state_nbytes} bytes, expected {expected_state_bytes}")
    state = np.frombuffer(body, dtype="<f4", count=state_nbytes // 4, offset=off).reshape(
      batch, _CONTRACT["state_dim"])
    off += state_nbytes
    if off != len(body):
      raise ValueError(f"request has {len(body) - off} trailing bytes")
    depth_t = _depth_to_dp_input(depth).to(_DEVICE)
    state_t = torch.from_numpy(state.copy()).to(_DEVICE).float()
    batch_dict = {
      "observation.images.depth": depth_t,
      "observation.state": state_t,
    }
    t0 = time.time()
    with _POLICY_LOCK, torch.no_grad():
      processed = _PREPROCESSOR(batch_dict)
      action = _POLICY.select_action(processed)
      action = _POSTPROCESSOR(action)
    dt = (time.time() - t0) * 1000
    if _LOG_EVERY and _CALL_COUNT % _LOG_EVERY == 0:
      print(f"[server]   inference {dt:.1f} ms (B={batch})", flush=True)
    act_np = action.float().cpu().numpy().astype("<f4", copy=False)
    expected_action_shape = (batch, _CONTRACT["action_dim"])
    if act_np.shape != expected_action_shape:
      raise ValueError(f"policy returned action {act_np.shape}, expected {expected_action_shape}")
    return struct.pack("<I", act_np.nbytes) + act_np.tobytes()


def main() -> None:
  args = _argparser().parse_args()
  _load_policy(args)
  srv = ThreadingHTTPServer((args.host, args.port), _Handler)
  print(f"[server] listening on {args.host}:{args.port} (POST /act, /reset; GET /health)",
        flush=True)
  try:
    srv.serve_forever()
  except KeyboardInterrupt:
    print("\n[server] shutting down", flush=True)
  finally:
    srv.server_close()


if __name__ == "__main__":
  main()
