"""HTTP client for ``scripts/dp_policy_server.py`` (G11 Phase 3.2 bridge, sim side).

A ``DPClient`` is a callable ``policy(obs) -> action`` that forwards the env's
depth + proprio observations to the lerobot-dp inference server over localhost and
returns the DP's predicted action. Inject it wherever an mjlab viewer/eval loop
expects an inference policy (it has the same signature as the RSL-RL
``get_inference_policy`` callable). Lives on the **sim container** side (torch 2.12);
the server lives in the lerobot-dp container (torch ≤ 2.10).

Env depth arrives in ``[-0.5, 0.5]`` (the ``camera_depth`` obs normalization); the
server applies the inverse of assemble's ``--depth-as-image`` transform. No
client-side transform is needed — pass the raw obs through.

Wire dimensions are fetched from ``GET /contract`` and checked on every call.
"""

from __future__ import annotations

import json
import struct
import time
import urllib.error
import urllib.request

import numpy as np
import torch


def _post(url: str, payload: bytes, timeout: float) -> bytes:
  req = urllib.request.Request(url, data=payload, method="POST")
  return urllib.request.urlopen(req, timeout=timeout).read()


class DPClient:
  """Callable policy bridge to the lerobot-dp inference server.

  Args:
    server_url: Base URL of the DP policy server (e.g. ``http://127.0.0.1:8790``).
    device: torch device the returned action tensor should live on (the env device).
    depth_key / state_key: obs-dict keys produced by the wrapped env.
    timeout: per-request HTTP timeout (the first call in a chunk is slow — diffusion).
  """

  def __init__(
    self,
    server_url: str = "http://127.0.0.1:8790",
    device: str | torch.device = "cuda:0",
    depth_key: str = "camera",
    state_key: str = "actor",
    timeout: float = 120.0,
    expected_state_dim: int | None = None,
    expected_action_dim: int | None = None,
  ):
    self.url = server_url.rstrip("/")
    self.device = torch.device(device)
    self.depth_key = depth_key
    self.state_key = state_key
    self.timeout = timeout
    with urllib.request.urlopen(f"{self.url}/contract", timeout=timeout) as response:
      self.contract = json.loads(response.read())
    if self.contract.get("protocol_version") != 1:
      raise ValueError(f"unsupported DP protocol contract: {self.contract}")
    if expected_state_dim is not None and self.contract["state_dim"] != expected_state_dim:
      raise ValueError(
        f"checkpoint state_dim={self.contract['state_dim']}, expected {expected_state_dim}"
      )
    if expected_action_dim is not None and self.contract["action_dim"] != expected_action_dim:
      raise ValueError(
        f"checkpoint action_dim={self.contract['action_dim']}, expected {expected_action_dim}"
      )
    self._calls = 0
    self._busy_total = 0.0
    self._latencies_ms: list[float] = []

  def health(self) -> bool:
    try:
      with urllib.request.urlopen(f"{self.url}/health", timeout=5) as r:
        return r.status == 200
    except Exception:
      return False

  def reset(self) -> None:
    """Clear the server-side action-chunk queue (call at episode boundaries)."""
    _post(f"{self.url}/reset", b"", self.timeout)

  def __call__(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
    """``obs`` -> ``(N, action_dim)`` action tensor on the env device.

    ``obs`` must contain the depth image under ``depth_key`` (shape ``(N, 1, 58, 87)``
    float in [-0.5, 0.5]) and state under ``state_key``. ``N`` is bounded by the
    server's ``max_batch`` contract (default 1; raise server ``--max-batch`` for
    lockstep multi-env visualization).
    """
    depth = obs[self.depth_key].detach()
    state = obs[self.state_key].detach()
    # Normalise shape: accept (N, 1, H, W) or (N, H, W).
    if depth.ndim == 3:
      depth = depth.unsqueeze(1)
    depth_np = depth.float().cpu().numpy().astype("<f4", copy=False)
    state_np = state.float().cpu().numpy().astype("<f4", copy=False)
    n = depth_np.shape[0]
    expected_depth = tuple(self.contract["depth_shape"])
    max_batch = int(self.contract.get("max_batch", 1))
    if n < 1 or n > max_batch:
      raise ValueError(
        f"batch={n} outside [1, server max_batch={max_batch}]; start the server with "
        "--max-batch N (>= n) for lockstep multi-env visualization."
      )
    if tuple(depth_np.shape[1:]) != expected_depth:
      raise ValueError(f"depth shape {depth_np.shape[1:]}, expected {expected_depth}")
    if state_np.shape != (n, self.contract["state_dim"]):
      raise ValueError(
        f"state shape {state_np.shape}, expected {(n, self.contract['state_dim'])}"
      )
    body = (
      struct.pack("<I", n)
      + struct.pack("<I", depth_np.nbytes) + depth_np.tobytes()
      + struct.pack("<I", state_np.nbytes) + state_np.tobytes()
    )
    t0 = time.time()
    resp = _post(f"{self.url}/act", body, self.timeout)
    elapsed = time.time() - t0
    self._busy_total += elapsed
    self._latencies_ms.append(elapsed * 1000.0)
    self._calls += 1
    (nbytes,) = struct.unpack_from("<I", resp, 0)
    act = np.frombuffer(resp, dtype="<f4", offset=4)[: nbytes // 4].reshape(n, -1).copy()
    if act.shape != (n, self.contract["action_dim"]):
      raise ValueError(
        f"action response shape {act.shape}, expected {(n, self.contract['action_dim'])}"
      )
    return torch.from_numpy(act).to(self.device)

  @property
  def stats(self) -> dict:
    latency = np.asarray(self._latencies_ms, dtype=np.float64)
    return {
      "calls": self._calls,
      "busy_s": round(self._busy_total, 2),
      "latency_ms_mean": round(float(latency.mean()), 3) if latency.size else None,
      "latency_ms_p95": round(float(np.quantile(latency, 0.95)), 3) if latency.size else None,
      "contract": self.contract,
    }
