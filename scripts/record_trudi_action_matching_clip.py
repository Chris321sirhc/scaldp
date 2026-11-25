#!/usr/bin/env python
"""Record one action-matching clip in a fresh process, without W&B or teachers."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT / "src"), str(REPO_ROOT), str(REPO_ROOT / 'unitree_rl_mjlab')]
os.environ.setdefault("MUJOCO_GL", "egl")

import torch  # noqa: E402

from scaldp.runs.action_matching_checkpoint import (
    load_action_matching_checkpoint,
    load_action_matching_clip_snapshot,
)
from scaldp.supervision.manifests import ordered_families  # noqa: E402
from scaldp.media.video import record_action_matching_clip  # noqa: E402


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--checkpoint", required=True)
    result.add_argument("--output", required=True)
    result.add_argument("--device", required=True)
    result.add_argument("--seconds", required=True, type=float)
    result.add_argument("--fps", type=int, default=30)
    result.add_argument("--expected-transitions", required=True, type=int)
    result.add_argument("--terrain-row", required=True, type=int)
    result.add_argument("--terrain-column", required=True, type=int)
    result.add_argument("--terrain-count", required=True, type=int)
    result.add_argument("--terrain-total", required=True, type=int)
    result.add_argument("--perturbed", action="store_true")
    return result


def checkpoint_families(config: dict[str, Any], payload: dict[str, Any]) -> tuple[str, ...]:
    configured = tuple((config.get("student") or {}).get("families") or ())
    contract = (payload.get("metadata") or {}).get("shaping_contract")
    contracted = tuple(contract.get("teacher_families") or ()) if isinstance(contract, Mapping) else ()
    if not configured or configured != contracted:
        raise ValueError("action-matching checkpoint family contract is inconsistent")
    if any(type(family) is not str or not family for family in configured):
        raise ValueError("action-matching checkpoint families must be non-empty strings")
    families = ordered_families(configured)
    if families != configured:
        raise ValueError("action-matching checkpoint families are not in canonical order")
    return families


def _partial_output(output: Path) -> Path:
    return output.with_name(f"{output.stem}.partial{output.suffix}")


def validate_selected_tile(args: argparse.Namespace) -> None:
    if not 0 <= args.terrain_row < 10 or not 0 <= args.terrain_column < 20:
        raise ValueError("action-matching clip terrain tile must be inside the 10x20 grid")
    if args.terrain_count <= 0 or args.terrain_total <= 0 or args.terrain_count > args.terrain_total:
        raise ValueError("action-matching clip terrain count/total is invalid")


def main() -> None:
    args = parser().parse_args()
    validate_selected_tile(args)
    # New callers pass the deliberately small actor-only snapshot. Keep the full
    # checkpoint route for existing manual invocations and archived run tooling.
    try:
        raw_payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    except FileNotFoundError:
        # Let the established full-checkpoint loader own its historical error
        # path (and keep callers that wrap that loader working unchanged).
        raw_payload = None
    is_clip_snapshot = (
        isinstance(raw_payload, dict)
        and raw_payload.get("format") == "trudi-action-matching-clip-snapshot/v1"
    )
    del raw_payload
    if is_clip_snapshot:
        trainer, payload = load_action_matching_clip_snapshot(args.checkpoint, args.device)
    else:
        trainer, payload = load_action_matching_checkpoint(
            args.checkpoint, args.device, num_envs=1, load_training_state=False
        )
    transitions = payload.get("global_transitions")
    if type(transitions) is not int or transitions != args.expected_transitions:
        raise ValueError(
            "action-matching checkpoint transitions do not match the requested capture step: "
            f"{transitions!r} != {args.expected_transitions}"
        )
    config = payload["resolved_config"]
    families = checkpoint_families(config, payload)
    output = Path(args.output)
    partial = _partial_output(output)
    for path in (output, partial):
        try:
            path.unlink()
        except FileNotFoundError:
            pass
    try:
        record_action_matching_clip(
            trainer,
            config,
            args.device,
            partial,
            families=families,
            seconds=args.seconds,
            fps=args.fps,
            terrain_row=args.terrain_row,
            terrain_column=args.terrain_column,
            **({"perturbed": True} if args.perturbed else {}),
        )
        if not partial.is_file():
            raise RuntimeError("action-matching clip helper returned without a partial video")
        os.replace(partial, output)
    except Exception:
        try:
            partial.unlink()
        except FileNotFoundError:
            pass
        raise


if __name__ == "__main__":
    main()
