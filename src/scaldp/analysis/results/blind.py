"""Declared one-seed depth minus blind contrasts; no resampling or interval."""
from dataclasses import replace

import pandas as pd

from .schema import DeclaredInputError
from .seed_values import final_seed_values
from .table import ScopedTable


def paired_values(runs, evals, scope, twins, metric):
    selected = []
    for twin in twins:
        for side, cohort, ablation, profile in (("depth", "final-42", "none", "depth"),
                                                ("blind", "ablation-blind", "blind", "blind")):
            rid = twin[f"{side}_run_id"]
            match = runs.loc[runs.run_id == rid]
            if len(match) != 1:
                raise DeclaredInputError(f"missing or duplicate {side} twin {rid}")
            row = match.iloc[0]
            expected = dict(cohort=cohort, inputs_ablation=ablation, observation_profile=profile,
                            train_terrain="mixed", spawn_regime="default")
            expected.update({k: twin[k] for k in ("student", "arm", "lambda", "seed")})
            if any(row[k] != value for k, value in expected.items()):
                raise DeclaredInputError(f"{side} twin identity mismatch: {rid}")
            selected.append(rid)
    if len(selected) != len(set(selected)):
        raise DeclaredInputError("duplicate declared twin")
    own = runs.loc[runs.run_id.isin(selected)]
    contrast_scope = replace(scope, cohorts=("final-42", "ablation-blind"),
                             conditions=(scope.headline_condition,))
    st = ScopedTable(own, evals.loc[evals.run_id.isin(selected)], pd.DataFrame(), contrast_scope, "")
    values = final_seed_values(st, [metric])
    out = []
    for twin in twins:
        pair = {}
        for side in ("depth", "blind"):
            row = values.loc[values.run_id == twin[f"{side}_run_id"]]
            if len(row) != 1 or row.iloc[0].status != "available":
                raise DeclaredInputError(f"missing or refused final {metric} for {side} twin {twin}")
            pair[side] = row.iloc[0].to_dict()
        if pair["depth"]["unit"] != pair["blind"]["unit"]:
            raise DeclaredInputError("twin metric units differ")
        out.append(dict(twin, condition=scope.headline_condition, metric=metric,
                        estimate=pair["depth"]["value"] - pair["blind"]["value"], **pair))
    return out


def paired_row_values(runs, evals, scope, twins, metrics):
    """Final descriptive pairs per scoped condition/row plus headline row mean.

    Validate every condition through the existing complete-grid final reducer
    first. Corrections apply before selecting rows. Fingerprints remain separate
    on the two sides: the declared actor ablation is not a same-condition overlay.
    """
    import json
    import math
    from .table import corrected_evals

    corrected = corrected_evals(ScopedTable(runs, evals, pd.DataFrame(), scope, ""))
    records = []
    for condition in scope.conditions:
        own_scope = replace(scope, conditions=(condition,), headline_condition=condition)
        for metric in metrics:
            pairs = paired_values(runs, evals, own_scope, twins, metric)
            for pair in pairs:
                sides = {}
                for side in ("depth", "blind"):
                    rid = pair[f"{side}_run_id"]
                    final = pair[side]["transitions"]
                    rows = corrected.loc[(corrected.run_id == rid) & (corrected.transitions == final)
                                    & (corrected.condition == condition) & (corrected.metric == metric)]
                    if rows.duplicated("terrain_row").any() or set(rows.terrain_row) != set(scope.rows):
                        raise DeclaredInputError(f"missing or duplicate final rows for {rid}/{condition}/{metric}")
                    for row in rows.to_dict("records"):
                        if (not math.isfinite(row["value"]) or row["valid_count"] <= 0
                                or not isinstance(row["condition_fingerprint"], str)
                                or not row["condition_fingerprint"]):
                            raise DeclaredInputError(f"refused metric or fingerprint for {rid}/{condition}/{metric}")
                    sides[side] = rows.set_index("terrain_row")
                if pair["depth"]["transitions"] != pair["blind"]["transitions"]:
                    raise DeclaredInputError("twin final checkpoints differ")
                for terrain_row in (*scope.rows, *(["all"] if condition == scope.headline_condition else [])):
                    record = {k: pair[k] for k in ("student", "arm", "lambda", "seed", "depth_run_id", "blind_run_id", "condition", "metric")}
                    record.update(scope_id=scope.scope_id, terrain_row=terrain_row,
                                  transitions=pair["depth"]["transitions"], unit=pair["depth"]["unit"])
                    for side in ("depth", "blind"):
                        selected = sides[side].loc[list(scope.rows)] if terrain_row == "all" else sides[side].loc[[terrain_row]]
                        record[side] = pair[side]["value"] if terrain_row == "all" else selected.iloc[0]["value"]
                        record[f"{side}_condition_fingerprints"] = json.dumps(selected.condition_fingerprint.tolist())
                        record[f"{side}_summary_paths"] = json.dumps(selected.summary_path.tolist())
                        record[f"{side}_summary_sha256"] = json.dumps(selected.summary_sha256.tolist())
                        record[f"{side}_valid_count"] = int(selected.valid_count.sum())
                        record[f"{side}_requested_count"] = int(selected.requested_count.sum())
                    record["fingerprints_match"] = record["depth_condition_fingerprints"] == record["blind_condition_fingerprints"]
                    record["estimate"] = record["depth"] - record["blind"]
                    records.append(record)
    return records
