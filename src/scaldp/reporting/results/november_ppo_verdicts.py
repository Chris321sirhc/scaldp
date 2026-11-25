"""H1 teacher-loss contrasts against the two saved depth PPO cohorts."""

import json
from math import fsum, isfinite

from ...analysis.results.stats import contrast, holm
from .november_ppo import COHORTS, ROWS
from .sections.tiers import interval_class

BUDGET_MATCHED = 150_208_512
COMPARATORS = ("vs PPO 150M", "vs PPO 983M")


def compare(model, table):
    """Use the exact H1 headline KD seeds; never replace or recompute its Base verdict."""
    runs, evals = table["runs"], table["evals"]
    records = []
    for cell in model.cells:
        if cell["panel"].panel_id != "H1":
            continue
        scope, metric = cell["scope"], cell["metric"]
        condition = scope.headline_condition
        heads = scope.tables["headline-contrasts"]
        head = heads.loc[heads.question.eq("H1 headline mixed") & heads.metric.eq(metric)
                         & heads.condition.eq(condition)
                         & heads.comparison.eq(f'{cell["student"]} KD − scratch')]
        if len(head) != 1 or cell["state"] != "verdict":
            raise ValueError(f'{cell["id"]}: missing H1 Base verdict')
        kd = head.iloc[0].a_run_ids.split(";")
        seeds = scope.tables["seed-values"]
        selected = seeds.loc[seeds.run_id.isin(kd) & seeds.metric.eq(metric)
                             & seeds.condition.eq(condition)].sort_values("seed")
        if (list(selected.seed) != [0, 1, 2] or len(set(kd)) != 3
                or not selected.transitions.eq(BUDGET_MATCHED).all()
                or not selected.requested_observations.eq(800).all()):
            raise ValueError(f'{cell["id"]}: expected three budget-matched H1 KD seeds')
        selected_ids = list(selected.run_id)
        for label, (cohort, _, actor, site, array, clock, count) in zip(COMPARATORS, COHORTS[1:]):
            ppo = runs.loc[runs.cohort.eq(cohort)].sort_values("seed")
            if (list(ppo.seed) != list(range(count)) or not ppo.run_id.is_unique
                    or not ppo.site.eq(site).all() or not ppo.observation_profile.eq(actor).all()
                    or not ppo.evaluation_status.eq("verified").all()):
                raise ValueError(f'{cell["id"]}: invalid PPO producer set for {label}')
            suite = "go2-depth-noslopes-v1" if condition == "mixed-noslopes" else "go2-depth-final-v1"
            rows = evals.loc[evals.run_id.isin(ppo.run_id) & evals.metric.eq(metric)
                             & evals.condition.eq(condition) & evals.transitions.eq(clock)]
            values, proof = [], []
            for run_id in ppo.run_id:
                grid = rows.loc[rows.run_id.eq(run_id)].sort_values("terrain_row")
                if (tuple(grid.terrain_row) != ROWS or not grid.requested_count.eq(200).all()
                        or not grid.valid_count.between(1, 200).fillna(False).all()
                        or not grid.protocol.eq("mixed_grid_v1").all()
                        or not grid.observation_profile.eq("depth").all()
                        or not grid.statistic.eq("mean").all() or not grid.unit.eq(selected.unit.iloc[0]).all()
                        or not grid.correction.eq(scope.analysis_scope.required_corrections[condition]).all()
                        or not grid.source.str.startswith(f"{array}/{suite}/").all()
                        or not all(tuple(w) == (0.25,) * 4 for w in grid.declared_row_weights)
                        or grid.checkpoint_sha256.nunique() != 1 or grid.summary_sha256.isna().any()
                        or not all(isfinite(v) for v in grid.value)):
                    raise ValueError(f'{cell["id"]}: invalid PPO condition grid for {run_id}')
                values.append(fsum(grid.value) / len(ROWS))
                proof.extend(grid[["run_id", "terrain_row", "checkpoint_sha256", "summary_sha256",
                                   "summary_path", "condition_fingerprint", "valid_count",
                                   "requested_count"]].to_dict("records"))
            result = contrast(selected.value.tolist(), values)
            word = interval_class([result["ci95_low"]], [result["ci95_high"]], model.book)
            records.append(dict(cell_id=cell["id"], student=cell["student"], scope=scope.scope_id,
                                condition=condition, metric=metric, comparator=label, ppo_transitions=clock,
                                ppo_producer_site=site, ppo_eval_array=array, student_n=3, ppo_n=count,
                                base_verdict=cell["verdict"], ppo_verdict=word, verdict_changed=word != cell["verdict"],
                                student_run_ids=";".join(selected_ids), ppo_run_ids=";".join(ppo.run_id),
                                student_summary_paths=json.dumps(list(selected.summary_paths)),
                                ppo_proof=json.dumps(proof), **result))
    for scope in model.grid.scopes:
        for metric in model.grid.metrics:
            family = [row for row in records if row["scope"] == scope and row["metric"] == metric]
            if len(family) != 4:
                raise ValueError(f"{scope}/{metric}: expected both students against both PPO budgets")
            for row, adjusted in zip(family, holm([r["exact_permutation_p"] for r in family])):
                row.update(holm_family=f"{scope}/{metric}/depth-PPO", holm_family_size=len(family),
                           holm_p=adjusted, holm_pass=adjusted < 0.05)
    return records
