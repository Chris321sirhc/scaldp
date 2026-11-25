"""Describe saved November PPO replays without entering the student scopes."""

from math import fsum, isfinite

ROWS = (0, 3, 6, 9)
CONDITIONS = ("mixed", "stairs", "slopes", "rough", "waves", "mixed-noslopes")
METRICS = {"survived_to_horizon_v1": "fraction", "task_return_v1": "native_reward"}
COHORTS = (
    ("ppo-scan-even", "KIT scan PPO", "scan", "kit", "9232833", 150_208_512, 5),
    ("ppo-depth-kisski", "KISSKI depth PPO", "depth", "kisski", "9242088", 150_208_512, 3),
    ("ppo-depth-kit", "KIT depth PPO", "depth", "kit", "9247533", 983_040_000, 3),
)


def describe(table):
    """Return equal-row, equal-seed means and the exact scored cells behind them."""
    runs, evals = table["runs"], table["evals"]
    values, evidence = [], []
    for cohort, label, actor, site, array, clock, count in COHORTS:
        group = runs.loc[runs.cohort.eq(cohort)].sort_values("seed")
        if (list(group.seed) != list(range(count)) or not group.run_id.is_unique
                or not group.site.eq(site).all() or not group.observation_profile.eq(actor).all()
                or not group.evaluation_status.eq("verified").all()):
            raise ValueError(f"November PPO {cohort}: wrong or unverified producer set")
        seed_ids = dict(zip(group.run_id, map(int, group.seed)))
        selected = evals.loc[evals.run_id.isin(seed_ids) & evals.metric.isin(METRICS)]
        cells = {}
        pins = {}
        for row in selected.itertuples(index=False):
            condition = row.condition
            suite = "go2-depth-noslopes-v1" if condition == "mixed-noslopes" else "go2-depth-final-v1"
            key = (row.run_id, condition, row.terrain_row, row.metric)
            if (key in cells or row.transitions != clock or row.observation_profile != actor
                    or row.statistic != "mean" or row.unit != METRICS[row.metric]
                    or row.valid_count != 200 or row.requested_count != 200
                    or not row.source.startswith(f"{array}/{suite}/")
                    or not isfinite(row.value) or not row.checkpoint_sha256 or not row.summary_sha256):
                raise ValueError(f"November PPO {cohort}: invalid saved cell {key}")
            if pins.setdefault(row.run_id, row.checkpoint_sha256) != row.checkpoint_sha256:
                raise ValueError(f"November PPO {cohort}: multiple checkpoint pins for {row.run_id}")
            cells[key] = row.value
            evidence.append(dict(run_id=row.run_id, seed=seed_ids[row.run_id], site=site,
                                 condition=condition, row=int(row.terrain_row), metric=row.metric,
                                 value=row.value, transitions=clock, source=row.source,
                                 checkpoint_sha256=row.checkpoint_sha256,
                                 summary_sha256=row.summary_sha256, summary_path=row.summary_path))
        expected = {(run_id, condition, row, metric) for run_id in seed_ids
                    for condition in CONDITIONS for row in ROWS for metric in METRICS}
        if cells.keys() != expected:
            raise ValueError(f"November PPO {cohort}: incomplete or unexpected condition grid")
        for condition in CONDITIONS:
            means = {
                metric: fsum(fsum(cells[(run_id, condition, row, metric)] for row in ROWS) / len(ROWS)
                             for run_id in seed_ids) / count
                for metric in METRICS
            }
            values.append(dict(cohort=label, actor=actor, producer_site=site, eval_array=array,
                               transitions=clock, training_seeds=count, condition=condition,
                               survival=means["survived_to_horizon_v1"],
                               native_return=means["task_return_v1"]))
    return values, evidence
