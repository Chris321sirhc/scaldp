"""Merge the matched per-cell evaluations and compute the G12 benchmark table.

Inputs are the per-cell JSONs written by ``eval_ppo_reference.py`` and
``eval_trudi_mjlab.py``. Both carry an ``episodes_detail`` block -- the individual
episode returns, lengths and termination flags from ``CTrudiMjlabRunner.evaluate``,
which both evaluators reuse verbatim, so the two halves are matched by construction.

The arms of the comparison are whatever the contract's ``policies:`` block declares,
in declaration order -- every declared policy is enumerated, validated, aggregated and
reported in every table; nothing here may drop or reorder an arm. The campaign this
was written for was three-way: the inherited ``ckpt_*_ft_v1`` experts, our PPO
baseline, and the C-TruDi per-terrain policies. Roles amended 2026-08-17 (see
``configs/eval_benchmark.yaml``'s ``comparison:`` block): there is no mark -- the
inherited experts are exploratory artifacts, our own PPO defines the reference level,
and the thesis contribution is the unified TruDi multi-teacher student, which this
table does not contain. Each arm is reported with a bootstrap 95% CI, plus the
differences the contract asks about -- either the explicit ``comparison.differences``
pairs (the ratified shape), or, in newer contracts, every other policy differenced
against ``statistics.reference_arm``. A contract that declares neither is refused.

Two departures from ``scripts/summarize_loco_eval.py``, which is otherwise the model:

* **Differences are unpaired.** That script subtracts elementwise, which is valid
  only because it enforces an identical ordered seed list per episode. Here two
  policies diverge on the first step and terminate at different times, and same-seed
  episodes are not reproducible across processes even for a deterministic policy.
  So each side is resampled independently and the difference of means is
  bootstrapped -- a weaker but honest comparison of aggregate rates.
* **Pooling across training seeds is stratified.** Three seeds x 100 episodes is not
  300 independent draws; resampling within each seed keeps the seed a cluster.

No acceptance gate: Chris, 2026-08-14. The contract's `ratified` flag is still
enforced, so the protocol cannot drift after the numbers are seen.

Writes ``summary.json``, ``summary.csv`` and ``summary.md`` to ``--out-root``.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

# The six metrics both evaluators produce from the shared protocol. `terminated` is
# per-episode binary; the other two are per-episode continuous. `return_std`,
# `episode_length_max` and `episodes` are recomputed here from the per-episode record
# rather than read, so the table cannot disagree with its own detail block.
BINARY_METRICS = ("terminated",)
CONTINUOUS_METRICS = ("return", "length")
# No POLICY_ORDER: the arms and their order come from the contract's `policies:` block
# (Python dicts preserve YAML declaration order). A hard-coded list here is how a
# fourth declared arm came to be validated, aggregated and then silently dropped from
# every table (fixed 2026-08-18, W4 §7.2 E6).


def _load_contract(path: Path) -> dict[str, Any]:
    import yaml

    contract = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not contract.get("ratified"):
        raise ValueError(
            f"refusing to summarize against an unratified contract: {path}. "
            "Set `ratified: true` and `ratified_on` once the protocol is fixed -- "
            "fixing it after seeing the numbers is the failure this guard exists for."
        )
    return contract


def _difference_pairs(contract: dict[str, Any], policy_order: list[str]) -> list[dict[str, Any]]:
    """The contract's difference specification, in one of two supported shapes.

    OLD (the ratified ``configs/eval_benchmark.yaml``): ``comparison.differences``
    lists ``{policy, reference}`` pairs explicitly. NEW (draft contracts): no
    ``comparison`` block; ``statistics.reference_arm`` names one declared policy and
    every OTHER policy is differenced against it, in declaration order. A contract
    that declares its differences neither way has not said what it wants compared --
    refuse it rather than guess.
    """
    comparison = contract.get("comparison")
    if comparison is not None:
        if "differences" not in comparison:
            raise ValueError(
                "contract has a comparison: block but no differences: list. Declare "
                "the pairs there, or drop the block and set statistics.reference_arm."
            )
        return comparison["differences"]
    statistics = contract.get("statistics") or {}
    if "reference_arm" in statistics:
        reference = statistics["reference_arm"]
        if reference not in policy_order:
            raise ValueError(
                f"statistics.reference_arm {reference!r} is not a declared policy "
                f"(contract declares {policy_order})."
            )
        return [
            {"policy": policy, "reference": reference}
            for policy in policy_order
            if policy != reference
        ]
    raise ValueError(
        "contract declares no differences: give comparison.differences pairs, or set "
        "statistics.reference_arm to difference every other policy against it."
    )


def _load_cell(path: Path) -> dict[str, Any]:
    """One evaluation JSON, validated down to the per-episode record."""
    report = json.loads(path.read_text(encoding="utf-8"))
    detail = report.get("episodes_detail")
    if not detail:
        raise ValueError(
            f"{path}: no `episodes_detail`. This evaluation predates the per-episode "
            "record, so it cannot carry a confidence interval. Re-run it."
        )
    counts = {key: len(values) for key, values in detail.items()}
    if len(set(counts.values())) != 1:
        raise ValueError(f"{path}: ragged episodes_detail arrays {counts}")
    return report


def _discover(root: Path, policy: str, terrain: str) -> list[Path]:
    """Every seed's JSON for one policy/terrain cell.

    Layout is ``<root>/<terrain>/<policy>-s<seed>.json``, written by the sweep
    driver. Sorted so the bootstrap's RNG consumption is deterministic.
    """
    return sorted((root / terrain).glob(f"{policy}-s*.json"))


def _validate_cell(
    policy: str, terrain: str, reports: list[dict[str, Any]], expected_seeds: list[Any], task: str
) -> None:
    """Refuse an incomplete or inconsistent cell rather than averaging what is there.

    A quietly-short cell is how a three-seed claim becomes a one-seed claim.
    """
    if not reports:
        raise ValueError(f"{policy}/{terrain}: no evaluation JSONs found")
    seeds = [report.get("training_seed") for report in reports]
    if sorted(seeds, key=lambda s: (s is None, s)) != sorted(
        expected_seeds, key=lambda s: (s is None, s)
    ):
        raise ValueError(
            f"{policy}/{terrain}: expected training seeds {expected_seeds}, got {seeds}"
        )
    tasks = {report.get("task_id") for report in reports}
    if tasks != {task}:
        # THE G1 CHECK, after the fact. The contract prevents the mismatch at launch;
        # this catches a cell assembled from a stale or hand-run evaluation.
        raise ValueError(
            f"{policy}/{terrain}: evaluated in {sorted(tasks)}, contract declares {task!r}. "
            "A clean-vs-noisy mismatch here invalidates the comparison silently."
        )
    episode_counts = {report["episodes"] for report in reports}
    if len(episode_counts) != 1:
        raise ValueError(f"{policy}/{terrain}: uneven episode counts {sorted(episode_counts)}")


def _seed_groups(reports: list[dict[str, Any]], metric: str) -> list[np.ndarray]:
    """Per-episode values for one metric, one array per training seed."""
    return [np.asarray(report["episodes_detail"][metric], dtype=float) for report in reports]


def _stratified_draw(groups: list[np.ndarray], rng: np.random.Generator, samples: int) -> np.ndarray:
    """Bootstrap means, resampling within each training seed.

    Three seeds x 100 episodes is not 300 independent draws: episodes within a seed
    share a policy, an initialisation and a training trajectory. Drawing within each
    seed and then averaging the seed means keeps the seed a cluster, so the interval
    reflects between-seed variation instead of hiding it.
    """
    per_seed = np.empty((samples, len(groups)))
    for index, values in enumerate(groups):
        draws = values[rng.integers(0, len(values), size=(samples, len(values)))]
        per_seed[:, index] = draws.mean(axis=1)
    return per_seed.mean(axis=1)


def _estimate(groups: list[np.ndarray]) -> float:
    """The point estimate: the mean of the seed means, matching the bootstrap."""
    return float(np.mean([values.mean() for values in groups]))


def _aggregate(
    reports: list[dict[str, Any]], rng: np.random.Generator, samples: int
) -> dict[str, Any]:
    aggregates: dict[str, Any] = {}
    for metric in CONTINUOUS_METRICS + BINARY_METRICS:
        groups = _seed_groups(reports, metric)
        boot = _stratified_draw(groups, rng, samples)
        aggregates[metric] = {
            "estimate": _estimate(groups),
            "ci95": [float(x) for x in np.quantile(boot, (0.025, 0.975))],
            "seed_means": [float(values.mean()) for values in groups],
        }
    lengths = np.concatenate(_seed_groups(reports, "length"))
    aggregates["length_max"] = float(lengths.max())
    aggregates["episodes_total"] = int(lengths.size)
    aggregates["seeds"] = [report.get("training_seed") for report in reports]
    # Latency is a per-policy property, not a per-episode one, so it is reported as
    # the worst p95 across the cell's seeds rather than bootstrapped.
    p95s = [report["policy_latency_p95_ms"] for report in reports if "policy_latency_p95_ms" in report]
    aggregates["latency_p95_ms_worst"] = max(p95s) if p95s else None
    return aggregates


def _difference(
    policy: list[dict[str, Any]],
    reference: list[dict[str, Any]],
    metric: str,
    rng: np.random.Generator,
    samples: int,
) -> dict[str, Any]:
    """Unpaired two-sample bootstrap on the difference of means.

    Not elementwise subtraction: the two policies' episodes do not correspond. Each
    side is resampled independently under the same stratification and the difference
    of the resampled means is taken, so the interval carries both sides' uncertainty.
    """
    policy_boot = _stratified_draw(_seed_groups(policy, metric), rng, samples)
    reference_boot = _stratified_draw(_seed_groups(reference, metric), rng, samples)
    deltas = policy_boot - reference_boot
    low, high = (float(x) for x in np.quantile(deltas, (0.025, 0.975)))
    return {
        "estimate": _estimate(_seed_groups(policy, metric)) - _estimate(_seed_groups(reference, metric)),
        "ci95": [low, high],
        # Reported, not gated: whether the interval clears zero is the question the
        # first campaign was rejected on, so it is stated rather than left to the eye.
        "excludes_zero": bool(low > 0 or high < 0),
    }


def _markdown(summary: dict[str, Any], contract: dict[str, Any], policy_order: list[str]) -> str:
    lines = [
        "# G12 matched benchmark — N-way comparison",
        "",
        f"Protocol: {contract['protocol']['episodes']} episodes, sampler "
        f"`{contract['protocol']['sampler']}`, fixed difficulty, "
        f"terrain/command seed {contract['protocol']['terrain_seed']}"
        f"/{contract['protocol']['command_seed']} — identical for every policy.",
        "",
        "Estimates are means over training seeds with a "
        f"{int(contract['statistics']['bootstrap_samples']):,}-resample, seed-stratified "
        "bootstrap 95% CI. Differences are unpaired.",
        "",
    ]
    for terrain, cell in summary["terrains"].items():
        lines += [
            f"## {terrain} — `{cell['task']}`",
            "",
            "| Policy | Seeds | Episode length | Return | Terminated | p95 latency |",
            "|---|---|---|---|---|---|",
        ]
        for policy in policy_order:
            agg = cell["policies"][policy]
            latency = agg["latency_p95_ms_worst"]
            lines.append(
                f"| {policy} | {len(agg['seeds'])} "
                f"| {agg['length']['estimate']:.1f} "
                f"[{agg['length']['ci95'][0]:.1f}, {agg['length']['ci95'][1]:.1f}] "
                f"| {agg['return']['estimate']:.2f} "
                f"[{agg['return']['ci95'][0]:.2f}, {agg['return']['ci95'][1]:.2f}] "
                f"| {agg['terminated']['estimate']:.2f} "
                f"[{agg['terminated']['ci95'][0]:.2f}, {agg['terminated']['ci95'][1]:.2f}] "
                f"| {'—' if latency is None else f'{latency:.2f} ms'} |"
            )
        lines += ["", "| Difference | Episode length | Terminated |", "|---|---|---|"]
        for name, delta in cell["differences"].items():
            row = [name]
            for metric in ("length", "terminated"):
                entry = delta[metric]
                mark = "*" if entry["excludes_zero"] else ""
                row.append(
                    f"{entry['estimate']:+.2f} "
                    f"[{entry['ci95'][0]:+.2f}, {entry['ci95'][1]:+.2f}]{mark}"
                )
            lines.append("| " + " | ".join(row) + " |")
        lines += ["", "`*` = 95% CI excludes zero.", ""]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-root", type=Path, default=Path("logs/trudi/benchmark"),
                        help="root holding <terrain>/<policy>-s<seed>.json")
    parser.add_argument("--contract", type=Path, default=Path("configs/eval_benchmark.yaml"))
    parser.add_argument("--out-root", type=Path, default=Path("logs/trudi/benchmark"))
    parser.add_argument("--bootstrap-samples", type=int)
    parser.add_argument("--bootstrap-seed", type=int)
    args = parser.parse_args()

    contract = _load_contract(args.contract)
    samples = args.bootstrap_samples or int(contract["statistics"]["bootstrap_samples"])
    rng = np.random.default_rng(args.bootstrap_seed or int(contract["statistics"]["bootstrap_seed"]))
    # The single source of arm order: the contract's declaration order. Every table
    # below iterates this, so a fourth declared arm cannot be validated and then
    # silently dropped (the E6 defect).
    policy_order = list(contract["policies"].keys())

    summary: dict[str, Any] = {
        "contract": str(args.contract),
        "protocol": contract["protocol"],
        "bootstrap": {"samples": samples, "pairing": contract["statistics"]["pairing"],
                      "pooling": contract["statistics"]["pooling"]},
        "terrains": {},
    }
    rows: list[dict[str, Any]] = []

    for entry in contract["terrains"]:
        # Old contracts key the family as `terrain`; newer drafts key it as `family`.
        # Whichever key the entry carries names the discovery directory the same way
        # the enumeration below uses it.
        terrain = entry["terrain"] if "terrain" in entry else entry["family"]
        task = entry["task"]
        loaded: dict[str, list[dict[str, Any]]] = {}
        for policy, spec in contract["policies"].items():
            paths = _discover(args.eval_root, policy, terrain)
            reports = [_load_cell(path) for path in paths]
            _validate_cell(policy, terrain, reports, list(spec["training_seeds"]), task)
            loaded[policy] = reports

        aggregates = {policy: _aggregate(reports, rng, samples) for policy, reports in loaded.items()}
        differences = {
            f"{pair['policy']} - {pair['reference']}": {
                metric: _difference(
                    loaded[pair["policy"]], loaded[pair["reference"]], metric, rng, samples
                )
                for metric in CONTINUOUS_METRICS + BINARY_METRICS
            }
            for pair in _difference_pairs(contract, policy_order)
        }
        summary["terrains"][terrain] = {
            "task": task, "policies": aggregates, "differences": differences
        }

        for policy in policy_order:
            agg = aggregates[policy]
            row: dict[str, Any] = {"terrain": terrain, "task": task, "policy": policy,
                                   "seeds": len(agg["seeds"]), "episodes": agg["episodes_total"]}
            for metric in CONTINUOUS_METRICS + BINARY_METRICS:
                row[metric] = agg[metric]["estimate"]
                row[f"{metric}_ci95_low"], row[f"{metric}_ci95_high"] = agg[metric]["ci95"]
            row["length_max"] = agg["length_max"]
            row["latency_p95_ms_worst"] = agg["latency_p95_ms_worst"]
            rows.append(row)

    args.out_root.mkdir(parents=True, exist_ok=True)
    (args.out_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (args.out_root / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out_root / "summary.md").write_text(
        _markdown(summary, contract, policy_order), encoding="utf-8"
    )

    for terrain, cell in summary["terrains"].items():
        for policy in policy_order:
            agg = cell["policies"][policy]
            print(
                f"{terrain:8s} {policy:17s} "
                f"len={agg['length']['estimate']:7.1f} "
                f"[{agg['length']['ci95'][0]:7.1f},{agg['length']['ci95'][1]:7.1f}] "
                f"term={agg['terminated']['estimate']:.2f}"
            )
    print(f"\nwrote {args.out_root}/summary.{{json,csv,md}}")


if __name__ == "__main__":
    main()
