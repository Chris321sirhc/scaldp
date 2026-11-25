"""The DP two-container bridge: policy-server container, then the sim container.

The lerobot-dp image pins torch <= 2.10 and the sim image carries torch 2.12 +
mjlab, so the DP and its viewer cannot share a container (P0.3 ISOLATE). This
module is the one implementation of the orchestration that
`scripts/view_dp_viser.sh` and `scripts/view_nav_dp_viser.sh` used to duplicate
(both deleted in Batch F2): pre-check local paths, start the policy-server
container detached, poll its `/health` endpoint until it answers *before* the
sim container starts, run the viewer container in the foreground, and tear both
containers down no matter how the viewer exits — Ctrl-C included.

Both containers share the host network: the viewer reaches the server at
127.0.0.1 and binds Viser directly on the host port (a `-p` mapping would be
ignored under host networking).

Host-side only, stdlib only: building and running the plan must not import
torch, which is what keeps `scripts/view.py --family dp --help` working on a
bare checkout.
"""

from __future__ import annotations

import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class BridgePlan:
    """Everything `run_bridge` needs; the dp/nav families assemble the payload."""

    server_name: str
    viewer_name: str
    server_args: tuple[str, ...]
    viewer_args: tuple[str, ...]
    health_url: str
    health_timeout_s: int = 90
    # (path, hint) pairs checked before any container starts, so a missing
    # checkpoint or walker fails in one line instead of inside a container.
    prechecks: tuple[tuple[Path, str], ...] = field(default_factory=tuple)


def _fail(message: str) -> None:
    print(f"[view] {message}", file=sys.stderr, flush=True)
    raise SystemExit(1)


def _podman(*args: str, check: bool = True) -> None:
    subprocess.run(["podman", *args], check=check)


def run_bridge(plan: BridgePlan) -> None:
    """Start the server container, wait for health, run the viewer, clean up."""
    for path, hint in plan.prechecks:
        if not path.exists():
            _fail(f"{path} not found; {hint}")

    def cleanup() -> None:
        print("[view] shutting down containers...", flush=True)
        _podman("rm", "-f", plan.server_name, plan.viewer_name, check=False)

    try:
        _podman("rm", "-f", plan.server_name, check=False)
        print("[view] starting DP policy server container...", flush=True)
        _podman("run", "-d", "--rm", "--name", plan.server_name, *plan.server_args)

        print(f"[view] waiting for server health on {plan.health_url}...", flush=True)
        for waited in range(1, plan.health_timeout_s + 1):
            try:
                with urllib.request.urlopen(plan.health_url, timeout=1):
                    print(f"[view] server healthy after {waited}s", flush=True)
                    break
            except OSError:
                if waited == plan.health_timeout_s:
                    print("[view] server did not become healthy; logs:", file=sys.stderr)
                    _podman("logs", plan.server_name, check=False)
                    raise SystemExit(1) from None
                time.sleep(1)

        print("[view] launching Viser viewer container...", flush=True)
        _podman("run", "--rm", "--name", plan.viewer_name, *plan.viewer_args)
    except KeyboardInterrupt:
        print("[view] interrupted", flush=True)
    finally:
        cleanup()
