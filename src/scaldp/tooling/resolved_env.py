"""V1 — resolved-config dump for the terrain-specialist families.

Instantiates each family's env config and serializes every resolved field, so two
submodule commits can be compared field for field instead of by reading diffs. This is
the instrument W1 item V1 specifies and the evidence D14 needs before the canonical pin
moves off `d9e1f11`.

It CONSTRUCTS configs and serializes them. It does not create a simulation, step the
physics, roll out, or train -- that boundary is what makes it container-local work under
the 2026-08-14 hold rather than compute.

Usage (inside the sim container, with PYTHONPATH pointing at the tree under test):
    python scripts/dump_resolved_env_config.py --out /tmp/resolved-<commit>.json

Scope: resolved_env CLI admission and execution; delegates learning, environment and records to their existing owners.
Non-goals: No algorithm, logging payload or evaluation changes.
Shapes: Original argparse namespace and family configuration.
Dtype/device: Original defaults and explicit device overrides.
RNG: Preserve construction, seeding and execution order.
Gradients: CLI owns no training math.
State identity: Existing profile, checkpoint and run identities.
Configuration: Original arguments, defaults and cwd-relative path resolution.
"""

from __future__ import annotations

__all__ = ['encode', 'd1_slopes_comparison', 'parser', 'main']

import argparse
import dataclasses
import enum
import importlib
import json
import pathlib
import sys

# The four terrain families of the specialist contract (W1 §A.2), by factory name.
# Modes are deliberately excluded: a mode changes exactly three fields of the actor's
# height_scan term, and V1 is about whether the SHARED contract moved.
FAMILIES = {
  "stairs": "unitree_g1_stairs_env_cfg",
  "slopes": "unitree_g1_slopes_env_cfg",
  "random_rough": "unitree_g1_random_rough_env_cfg",
  "waves": "unitree_g1_waves_env_cfg",
}
D1_SLOPES_TASK = "Unitree-G1-Slopes"
D1_BASELINE_RANGE = (0.0, 1.0)
D1_OVERRIDE_RANGE = (0.0, 0.6)


def encode(obj):
  """Serialize deterministically, and never silently drop a field.

  Anything without a JSON form becomes a tagged string rather than disappearing: a field
  that vanishes from one dump and not the other would read as an equality failure, and a
  field that vanishes from both would hide a real change.
  """
  if obj is None or isinstance(obj, (bool, int, float, str)):
    return obj
  if isinstance(obj, enum.Enum):
    return f"<enum {obj.__class__.__name__}.{obj.name}>"
  if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
    return {f.name: encode(getattr(obj, f.name, None)) for f in dataclasses.fields(obj)}
  if isinstance(obj, dict):
    return {str(k): encode(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
  if isinstance(obj, (list, tuple)):
    return [encode(v) for v in obj]
  if isinstance(obj, set):
    return sorted(encode(v) for v in obj)
  if callable(obj):
    # Functions and classes are contract-bearing here (a term's `func` IS the mode), so
    # record the qualified name. Module path included: a same-named function moving
    # modules is a change worth seeing.
    mod = getattr(obj, "__module__", "?")
    name = getattr(obj, "__qualname__", getattr(obj, "__name__", repr(obj)))
    return f"<callable {mod}.{name}>"
  try:
    import numpy as np

    if isinstance(obj, np.ndarray):
      return {"__ndarray__": {"shape": list(obj.shape), "dtype": str(obj.dtype)}}
    if isinstance(obj, np.generic):
      return encode(obj.item())
  except ImportError:
    pass
  return f"<repr {type(obj).__module__}.{type(obj).__name__} {obj!r}>"


def _diff_paths(before, after, prefix=""):
  if isinstance(before, dict) and isinstance(after, dict):
    paths = []
    for key in sorted(set(before) | set(after)):
      child = f"{prefix}.{key}" if prefix else str(key)
      if key not in before or key not in after:
        paths.append(child)
      else:
        paths.extend(_diff_paths(before[key], after[key], child))
    return paths
  if before != after:
    return [prefix]
  return []


def d1_slopes_comparison(env_cfgs):
  """Construct the D1 before/after configs without creating a simulator."""
  factory = getattr(env_cfgs, "unitree_g1_slopes_env_cfg")
  before_cfg = factory(play=False)
  after_cfg = factory(play=False)
  generator = after_cfg.scene.terrain.terrain_generator
  if not bool(getattr(generator, "curriculum", False)):
    raise RuntimeError("D1 Slopes config does not have an enabled terrain curriculum")
  baseline = tuple(float(value) for value in generator.difficulty_range)
  if baseline != D1_BASELINE_RANGE:
    raise RuntimeError(
      f"D1 baseline difficulty_range changed: expected {D1_BASELINE_RANGE!r}, got {baseline!r}"
    )
  generator.difficulty_range = D1_OVERRIDE_RANGE
  resolved = tuple(float(value) for value in generator.difficulty_range)
  if resolved != D1_OVERRIDE_RANGE:
    raise RuntimeError(
      f"D1 override was not retained: expected {D1_OVERRIDE_RANGE!r}, got {resolved!r}"
    )
  before = encode(before_cfg)
  after = encode(after_cfg)
  diff_paths = _diff_paths(before, after)
  allowed = "scene.terrain.terrain_generator.difficulty_range"
  if diff_paths != [allowed]:
    raise RuntimeError(f"D1 changed fields outside difficulty_range: {diff_paths!r}")
  return {
    "task": D1_SLOPES_TASK,
    "baseline_difficulty_range": list(D1_BASELINE_RANGE),
    "override_difficulty_range": list(D1_OVERRIDE_RANGE),
    "diff_paths": diff_paths,
    "before": before,
    "after": after,
  }


def parser() -> argparse.ArgumentParser:
  ap = argparse.ArgumentParser()
  ap.add_argument("--out", required=True, type=pathlib.Path)
  ap.add_argument("--play", action="store_true", help="dump the play variants instead")
  ap.add_argument(
    "--d1-slopes-cap0p6",
    action="store_true",
    help="construct and assert the compute-free W-0d D1 Slopes before/after diff",
  )
  return ap


def main() -> int:
  parser_instance = parser()
  args = parser_instance.parse_args()

  env_cfgs = importlib.import_module("src.tasks.velocity.config.g1.env_cfgs")

  dump = {"play": args.play, "families": {}}
  if args.d1_slopes_cap0p6:
    if args.play:
      raise SystemExit("--d1-slopes-cap0p6 cannot be combined with --play")
    dump["d1_slopes_cap0p6"] = d1_slopes_comparison(env_cfgs)
  for family, factory_name in FAMILIES.items():
    factory = getattr(env_cfgs, factory_name, None)
    if factory is None:
      # A missing factory is a finding, not a crash: I1 renames one of these.
      dump["families"][family] = {"__missing_factory__": factory_name}
      continue
    dump["families"][family] = encode(factory(play=args.play))

  args.out.parent.mkdir(parents=True, exist_ok=True)
  args.out.write_text(json.dumps(dump, indent=2, sort_keys=True) + "\n")
  print(f"wrote {args.out} ({args.out.stat().st_size} bytes)")
  return 0


if __name__ == "__main__":
  sys.exit(main())
