#!/usr/bin/env python3
"""Measure reset-time terminations on logged training recipes, without a learner.

Run in the campaign's source/native/image environment. Conditioning resets on
one row/column does not change terrain geometry or remove training reset events.
Zero manager actions isolate spawn failures; these are not policy scores.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inventory", type=Path, required=True)
    p.add_argument("--group", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--num-envs", type=int, default=200)
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--rows", default="0,1,2,3,4,5,6,7,8,9")
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--terrain-spawn-lift",
        action="store_true",
        help="set terrain.spawn_lift: true on the config before build "
        "(H-E155 smoke: the training spawn lift through the real builder)",
    )
    args = p.parse_args()
    import torch
    import yaml
    from scaldp.envs.builders import build_run_env
    from scaldp.envs.mjlab import _pin_terrain_tiles
    from scaldp.envs.instrumentation import simulator_override
    from scaldp.eval.protocols.native import config_facts

    if args.output.exists():
        p.error("output already exists; use a fresh attempt")
    args.output.mkdir(parents=True)
    inventory = json.loads(args.inventory.read_text())
    group = inventory["geometry_groups"][args.group]
    source = Path(group["representative"])
    config = yaml.safe_load(source.read_text())
    if "seed" not in config:
        config["seed"] = 0
    if args.terrain_spawn_lift:
        config.setdefault("terrain", {})["spawn_lift"] = True
    seeds = tuple(map(int, args.seeds.split(",")))
    rows = tuple(map(int, args.rows.split(",")))
    assert seeds and len(set(seeds)) == len(seeds)
    assert rows and len(set(rows)) == len(rows)
    assert args.steps > 0 and args.num_envs > 0
    started = time.monotonic()
    adapter = None
    intercepts = ExitStack()
    try:
        with torch.inference_mode():
            # Same public builder and resolved config used by launch_base.
            adapter = build_run_env(config, args.num_envs, args.device)
            env = adapter.env
            generator = env.cfg.scene.terrain.terrain_generator
            assert generator.curriculum is True
            assert generator.num_rows == 10 and generator.num_cols == 20
            assert env.cfg.sim.mujoco.ccd_iterations == 500
            assert abs(env.step_dt - 0.02) < 1e-9
            (args.output / "environment.json").write_text(json.dumps(config_facts(env.cfg), indent=2) + "\n")
            families = config.get("terrain", {}).get("families") or [
                config.get("terrain_family", "waves")
            ]
            metadata = {
                "schema": "training-spawn-probe/v1", "group": args.group,
                "task_id": config["task_id"], "families": families,
                "source_config": str(source),
                "source_config_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "terrain": config.get("terrain", {}),
                "terrain_spawn_lift": args.terrain_spawn_lift, "num_envs": args.num_envs,
                "reset_seeds": seeds, "rows": rows, "steps": args.steps,
                "action": "zero_manager_coordinates", "training": False,
                "conditioning": "pin requested training row/column after curriculum compute, before reset events",
                "curriculum_generator": generator.curriculum,
                "curriculum_terms": list(env.cfg.curriculum),
                "termination_terms": list(env.cfg.terminations),
                "reset_event_terms": list(env.cfg.events),
            }
            (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
            target = {}
            original_curriculum = env.curriculum_manager.compute

            def curriculum(*a, **kw):
                result = original_curriculum(*a, **kw)
                if target:
                    _pin_terrain_tiles(env, target["rows"], target["cols"])
                return result

            intercepts.enter_context(simulator_override(env.curriculum_manager, "compute", curriculum))
            tm = env.termination_manager
            original_terms = tm.compute
            captured = {}

            def terms(*a, **kw):
                result = original_terms(*a, **kw)
                captured["terms"] = {name: tm.get_term(name).clone() for name in tm.active_terms}
                return result

            intercepts.enter_context(simulator_override(tm, "compute", terms))
            summary = []
            raw = args.output / "resets.jsonl"
            for family in families:
                if hasattr(adapter, "column_map"):
                    columns = [c.column for c in adapter.column_map if c.family == family]
                else:
                    columns = list(range(generator.num_cols))
                assert columns and args.num_envs % len(columns) == 0
                cols = [columns[i % len(columns)] for i in range(args.num_envs)]
                for row in rows:
                    assert 0 <= row < generator.num_rows
                    all_records = []
                    for seed in seeds:
                        target.update(rows=[row] * args.num_envs, cols=cols)
                        _pin_terrain_tiles(env, target["rows"], cols)
                        env.reset(seed=seed)
                        terrain = env.scene.terrain
                        assert terrain.terrain_levels.tolist() == target["rows"]
                        assert terrain.terrain_types.tolist() == cols
                        root_z = env.scene["robot"].data.root_link_pos_w[:, 2].cpu().tolist()
                        origin_z = terrain.env_origins[:, 2].cpu().tolist()
                        active = torch.ones(args.num_envs, dtype=torch.bool, device=env.device)
                        first = torch.zeros(args.num_envs, dtype=torch.long, device=env.device)
                        first_terms = [[] for _ in range(args.num_envs)]
                        actions = torch.zeros((args.num_envs, 12), device=env.device)
                        for step in range(1, args.steps + 1):
                            _, _, terminated, truncated, _ = env.step(actions)
                            ended = active & (terminated | truncated)
                            first[ended] = step
                            for i in ended.nonzero().flatten().tolist():
                                first_terms[i] = [n for n, value in captured["terms"].items() if bool(value[i])]
                            active &= ~ended
                        first_values = first.cpu().tolist()
                        records = [{"family": family, "row": row, "seed": seed, "env_id": i,
                                    "column": cols[i], "origin_z": origin_z[i], "root_z": root_z[i],
                                    "first_end_step": first_values[i], "terms": first_terms[i]}
                                   for i in range(args.num_envs)]
                        with raw.open("a") as stream:
                            for record in records:
                                stream.write(json.dumps(record, sort_keys=True) + "\n")
                        all_records.extend(records)
                    n = len(all_records)
                    one = sum(r["first_end_step"] == 1 for r in all_records)
                    early = sum(r["first_end_step"] > 0 for r in all_records)
                    counts = Counter(name for r in all_records for name in r["terms"])
                    result = {"task_id": config["task_id"], "family": family, "row": row,
                              "resets": n, "step1_count": one, "step1_fraction": one/n,
                              "first_steps_count": early, "first_steps_fraction": early/n,
                              "term_counts": dict(counts)}
                    summary.append(result)
                    print(json.dumps(result), flush=True)
            (args.output / "summary.json").write_text(json.dumps({"complete": True,
                "seconds": time.monotonic()-started, "cells": summary,
                "spawn_lift": (
                    adapter.training_spawn_lift.record()
                    if getattr(adapter, "training_spawn_lift", None) is not None
                    else None
                )}, indent=2) + "\n")
    finally:
        intercepts.close()
        if adapter is not None:
            adapter.close()


if __name__ == "__main__":
    main()
