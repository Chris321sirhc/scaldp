"""Compare the two arms and apply the gate.

Reads the eval JSON both arms write, computes IQM with a 95% stratified bootstrap
confidence interval over seeds, and emits runs/<task>/comparison.md.

The gate is the relative IQM gap at the final step, at or under 5%, AND overlapping
confidence intervals. Curve agreement is reported alongside it, because an easy task
saturates and an endpoint match there is weak evidence on its own.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SUBDIR = Path(__file__).resolve().parents[1]
GATE = 0.05
BOOTSTRAP_SAMPLES = 10_000
BOOTSTRAP_SEED = 42


@dataclass
class ArmSeries:
    arm: str
    by_seed: dict[int, dict[int, float]]  # seed -> {step: return}
    # seed -> the distinct wandb run ids found in that seed's directory. A run
    # directory carries no budget in its name, so a re-run at a different budget
    # lands its records beside the first run's and the two read as one curve. More
    # than one id in one seed directory is that collision, and nothing else: every
    # record a single run writes carries the same id.
    wandb_runs: dict[int, set] = field(default_factory=dict)

    @property
    def seeds(self) -> list[int]:
        return sorted(self.by_seed)

    def mixed_seeds(self) -> list[int]:
        return [seed for seed in self.seeds if len(self.wandb_runs.get(seed, set())) > 1]

    def common_steps(self) -> list[int]:
        if not self.by_seed:
            return []
        shared = set.intersection(*(set(series) for series in self.by_seed.values()))
        return sorted(shared)

    def at(self, step: int) -> np.ndarray:
        return np.array([self.by_seed[seed][step] for seed in self.seeds], dtype=float)


def load_arm(task: str, arm: str) -> ArmSeries:
    root = SUBDIR / "runs" / task / arm
    by_seed: dict[int, dict[int, float]] = {}
    wandb_runs: dict[int, set] = {}
    for record_path in sorted(root.glob("seed*/eval_*.json")):
        record = json.loads(record_path.read_text())
        seed = int(record["seed"])
        by_seed.setdefault(seed, {})[int(record["step"])] = float(
            record["episode_return_ode_100"]
        )
        wandb_runs.setdefault(seed, set()).add(record.get("wandb_run"))
    return ArmSeries(arm=arm, by_seed=by_seed, wandb_runs=wandb_runs)


def collision_warning(arms: list[ArmSeries]) -> list[str]:
    """Say so, loudly, when one seed directory holds records from two runs.

    Campaign 6726574 ran at 15M and extension 6730743 reruns two of its tasks at 50M
    with no LOGS override, so their records share a directory. The table below would
    average two budgets into one curve and say nothing about it. Split the directories
    and re-run; do not read a table that carries this banner.
    """
    dirty = [(arm.arm, seed, arm.wandb_runs[seed]) for arm in arms for seed in arm.mixed_seeds()]
    if not dirty:
        return []
    lines = [
        "> **STOP: this table mixes runs.** A run directory carries no budget in its "
        "name, so records from two different runs of the same (task, arm, seed) sit "
        "together and are read as one curve. Split them before believing anything below.",
        "",
    ]
    for arm, seed, ids in dirty:
        shown = ", ".join(sorted(str(i) for i in ids))
        lines.append(f"> - `{arm}/seed{seed}` holds records from {len(ids)} runs: {shown}")
    lines.append("")
    return lines


def iqm(values: np.ndarray) -> float:
    """Interquartile mean, per Agarwal et al. 2021, which the paper reports."""
    if values.size == 0:
        return float("nan")
    ordered = np.sort(values)
    low, high = int(np.floor(0.25 * ordered.size)), int(np.ceil(0.75 * ordered.size))
    core = ordered[low:high] if high > low else ordered
    return float(core.mean())


def bootstrap_ci(values: np.ndarray, samples: int = BOOTSTRAP_SAMPLES) -> tuple[float, float]:
    if values.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.choice(values, size=(samples, values.size), replace=True)
    stats = np.array([iqm(row) for row in draws])
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def overlaps(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return a[0] <= b[1] and b[0] <= a[1]


def compare(task: str) -> str:
    ours, reference = load_arm(task, "ours"), load_arm(task, "reference")
    # P9's arm. Optional on purpose: it only exists for mjlab tasks, and its absence
    # must leave the pre-registered two-arm gate untouched.
    runner = load_arm(task, "ours_runner")

    if not ours.by_seed or not reference.by_seed:
        missing = [a.arm for a in (ours, reference) if not a.by_seed]
        return f"# {task}\n\nNo comparison: no eval records for {', '.join(missing)}.\n"

    steps = sorted(set(ours.common_steps()) & set(reference.common_steps()))
    lines = [
        f"# {task}: ours against the reference",
        "",
        f"Seeds, ours: {ours.seeds}. Reference: {reference.seeds}.",
        f"Metric: `episode_return_ode_100`, the deterministic ODE at c = 1.0 that "
        f"section 4.4 of the paper evaluates with.",
        "",
    ]
    lines += collision_warning([a for a in (ours, reference, runner) if a.by_seed])

    if not steps:
        lines += [
            "**The two arms share no evaluation step**, so nothing is comparable yet.",
            f"Ours evaluated at {ours.common_steps()}; the reference at {reference.common_steps()}.",
            "",
        ]
        return "\n".join(lines)

    # The per-row marker reflects the gap alone. The interval criterion belongs to the
    # verdict, and applying it per row would mark every row of a 1-seed smoke.
    # The gate's step grid stays ours-against-reference. A third arm may never shrink
    # it, or adding P9 would silently move the number the gate is read from.
    runner_steps = set(runner.common_steps()) if runner.by_seed else set()
    runner_column = " ours_runner IQM |" if runner.by_seed else ""
    lines += [
        f"| env steps | ours IQM (95% CI) |{runner_column} reference IQM (95% CI) | "
        "rel. gap | within 5%? |",
        "|---|---|---|---|---|" + ("---|" if runner.by_seed else ""),
    ]
    verdict_gap = None
    verdict_overlap = None
    for step in steps:
        ours_values, ref_values = ours.at(step), reference.at(step)
        ours_iqm, ref_iqm = iqm(ours_values), iqm(ref_values)
        ours_ci, ref_ci = bootstrap_ci(ours_values), bootstrap_ci(ref_values)
        gap = abs(ours_iqm - ref_iqm) / max(abs(ref_iqm), 1e-9)
        within = gap <= GATE
        runner_cell = ""
        if runner.by_seed:
            runner_cell = (
                f" {iqm(runner.at(step)):.1f} |" if step in runner_steps else " - |"
            )
        lines.append(
            f"| {step:,} | {ours_iqm:.1f} ({ours_ci[0]:.1f}, {ours_ci[1]:.1f}) |{runner_cell} "
            f"{ref_iqm:.1f} ({ref_ci[0]:.1f}, {ref_ci[1]:.1f}) | {gap * 100:.1f}% | "
            f"{'yes' if within else 'no'} |"
        )
        verdict_gap, verdict_overlap = gap, overlaps(ours_ci, ref_ci)

    seeds = min(len(ours.seeds), len(reference.seeds))
    # Below three seeds the bootstrap CI is a zero-width point, so the overlap
    # criterion cannot be satisfied by construction and a PASS/FAIL verdict would be
    # an artefact of the seed count rather than a statement about the two arms.
    evaluable = seeds >= 3
    passed = verdict_gap is not None and verdict_gap <= GATE and verdict_overlap

    if not evaluable:
        lines += [
            "",
            f"## Gate: NOT EVALUABLE ({seeds} seed(s))",
            "",
            f"At the final shared step the relative IQM gap is {verdict_gap * 100:.1f}% "
            f"against a {GATE * 100:.0f}% threshold. The interval criterion is not applied: "
            f"with {seeds} seed(s) the bootstrap CI is a single point, so 'intervals overlap' "
            "could only ever be true if the two arms returned the identical number. Reporting "
            "PASS or FAIL here would describe the seed count, not the implementations.",
            "",
            f"The plan calls for 5 seeds. Read the gap column as a smoke signal and nothing more.",
            "",
        ]
    else:
        lines += [
            "",
            f"## Gate: {'PASS' if passed else 'FAIL'}",
            "",
            f"At the final shared step the relative IQM gap is {verdict_gap * 100:.1f}% "
            f"against a {GATE * 100:.0f}% threshold, and the confidence intervals "
            f"{'overlap' if verdict_overlap else 'do not overlap'}.",
            "",
        ]
        if seeds < 5:
            lines += [
                f"**Fewer seeds than the campaign.** {seeds} against the 5 the plan calls for, "
                "so the interval is wide and the verdict is provisional.",
                "",
            ]
    lines += runner_section(ours, reference, runner, steps)
    lines += [
        "Read alongside `docs/divergence-register.md`. The diffusion actor is congruent "
        "term by term (`equivalence/report.md`, 14 of 14), so a gap here points at the "
        "critic: register entries B1 (target distribution construction), B2 (missing "
        "truncation mask) and B3 (absent `zero_dist` logit prior).",
    ]
    return "\n".join(lines) + "\n"


def runner_section(
    ours: ArmSeries, reference: ArmSeries, runner: ArmSeries, steps: list[int]
) -> list[str]:
    """Read P9's arm against the other two, per P9-stack-pass-plan.md.

    Separate from the gate on purpose. The gate is pre-registered as ours against the
    reference; this answers a different question -- whether `trudi/runner.py`, the loop
    that actually produced the G1 results, lands where our transcribed loop does.
    """
    if not runner.by_seed:
        return []
    shared = sorted(set(steps) & set(runner.common_steps()))
    if not shared:
        return [
            "",
            "## P9, the runner arm",
            "",
            "`ours_runner` has records but shares no evaluation step with the other two "
            f"arms, so nothing is comparable yet. It evaluated at {runner.common_steps()}.",
            "",
        ]

    step = shared[-1]
    runner_iqm, runner_ci = iqm(runner.at(step)), bootstrap_ci(runner.at(step))
    ours_iqm, ours_ci = iqm(ours.at(step)), bootstrap_ci(ours.at(step))
    ref_iqm, ref_ci = iqm(reference.at(step)), bootstrap_ci(reference.at(step))

    vs_reference = abs(runner_iqm - ref_iqm) / max(abs(ref_iqm), 1e-9)
    vs_ours = abs(runner_iqm - ours_iqm) / max(abs(ours_iqm), 1e-9)
    ours_passes = abs(ours_iqm - ref_iqm) / max(abs(ref_iqm), 1e-9) <= GATE
    runner_passes = vs_reference <= GATE and overlaps(runner_ci, ref_ci)

    if ours_passes and runner_passes:
        verdict = (
            "**All three agree.** Our runner, our transcribed loop and the reference land "
            "in the same place. That is the strongest statement this project can make, and "
            "it removes the implementation from the list of G1 suspects."
        )
    elif ours_passes and not runner_passes:
        verdict = (
            "**`ours` matches the reference and `ours_runner` does not.** The algorithm core "
            "is faithful and `trudi/runner.py` is not: a located bug. Look at the register's "
            "collection-loop entries -- reward shaping at collection versus update, the "
            "double-counted normaliser, the unused `bootstrap_values`, the missing "
            "truncation mask."
        )
    else:
        verdict = (
            "**Neither of ours matches the reference.** P8 already said that, and P9 adds "
            "nothing to it: with the core itself off, the runner cannot be tested against it."
        )

    return [
        "",
        "## P9, the runner arm",
        "",
        f"At {step:,} env steps, seeds {runner.seeds}:",
        "",
        "| arm | IQM (95% CI) | gap to reference |",
        "|---|---|---|",
        f"| ours | {ours_iqm:.1f} ({ours_ci[0]:.1f}, {ours_ci[1]:.1f}) | "
        f"{abs(ours_iqm - ref_iqm) / max(abs(ref_iqm), 1e-9) * 100:.1f}% |",
        f"| ours_runner | {runner_iqm:.1f} ({runner_ci[0]:.1f}, {runner_ci[1]:.1f}) | "
        f"{vs_reference * 100:.1f}% |",
        f"| reference | {ref_iqm:.1f} ({ref_ci[0]:.1f}, {ref_ci[1]:.1f}) | - |",
        "",
        f"`ours_runner` against `ours`: {vs_ours * 100:.1f}%. Intervals "
        f"{'overlap' if overlaps(runner_ci, ours_ci) else 'do not overlap'}.",
        "",
        verdict,
        "",
        "This arm runs one mjlab task on our own simulator with no paper anchor. It "
        "answers \"does our runner behave like our transcribed loop\", never \"does our "
        "runner match the paper\".",
        "",
    ]


def main(task: str) -> int:
    report = compare(task)
    out_dir = SUBDIR / "runs" / task
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparison.md").write_text(report)
    print(report)
    return 0
