"""Declared-weight final-return contrasts, kept separate from the weight sweep."""

from dataclasses import replace

import pandas as pd

from .schema import ARTIFACT_COLUMNS, CPE, NATIVE_RETURN
from .seed_values import final_seed_values
from .stats import contrast
from .teacher import SE_METHOD, reference_means

H1A_FAMILIES = ("stairs", "slopes", "rough", "waves")
CLASS = {"gaussian": "Gaussian", "trudi": "TruDi"}
# H1a.2 evidence questions: four-terrain and single-terrain teacher-loss gain.
H1A2_FOUR = "H1a.2"
H1A2_SINGLE = "H1a.2 single-terrain"


def selected_seeds(seeds, selection, metric=NATIVE_RETURN):
    wanted = seeds.apply(
        lambda r: r["arm"] == "zero"
        or r["lambda"] == selection["weights"][r["student"]][r["arm"]],
        axis=1,
    )
    return seeds.loc[wanted & (seeds.metric == metric)]


def seed_vector(frame):
    """Require the same complete three-seed design as the final campaign."""
    frame = frame.sort_values("seed")
    if frame.seed.tolist() != [0, 1, 2] or not frame.status.eq("available").all():
        raise ValueError("headline contrast requires available seeds 0, 1, 2")
    if frame.transitions.nunique() != 1:
        raise ValueError("headline contrast requires a common training budget")
    return frame.value.tolist()


def final_contrasts(st, seeds, selection):
    records = []

    def add(question, condition, label, a, b, *, teacher=None, metric=NATIVE_RETURN):
        if question.startswith("H1a") and (
            sorted(a.seed.tolist()) != [0, 1, 2] or sorted(b.seed.tolist()) != [0, 1, 2]
        ):
            records.append(
                dict(
                    question=question,
                    condition=condition,
                    comparison=label,
                    metric=metric,
                    estimate=None,
                    ci95_low=None,
                    ci95_high=None,
                    a_run_ids=";".join(a.run_id),
                    b_run_ids=";".join(b.run_id),
                    status="not answerable: missing H1a training seeds; no subset estimate",
                    scope_id=st.scope.scope_id,
                )
            )
            return
        av = seed_vector(a)
        if teacher is None:
            bv = seed_vector(b)
            if set(a.transitions) != set(b.transitions):
                raise ValueError("headline contrast training budgets differ")
            values = contrast(av, bv)
            b_ids = b.run_id.tolist()
        else:
            # Student training seeds resample; the teacher's equal-row mean
            # carries its own trial standard error (parametric normal resample).
            from ..seed_statistics import bootstrap_iqm_minus_reference_ci, iqm

            value, se = teacher
            ci = bootstrap_iqm_minus_reference_ci(av, value, se)
            values = dict(estimate=iqm(av) - value, ci95_low=ci[0], ci95_high=ci[1])
            b_ids = [
                f"fwdscan_oracle (equal-row mean, trial SE {se:.4f}: {SE_METHOD}; "
                "propagated by a normal parametric resample per seed-bootstrap replicate)"
            ]
        records.append(
            dict(
                question=question,
                condition=condition,
                comparison=label,
                metric=metric,
                **values,
                a_run_ids=";".join(a.run_id),
                b_run_ids=";".join(b_ids),
                status="available",
                scope_id=st.scope.scope_id,
            )
        )

    headline = st.scope.headline_condition
    # CPE rows reuse the declared return weights (H-R13): the tiered grid's CPE
    # column reads its headline from here, never from the fixed-weight sweep.
    # Every question exports both metrics through the same contrast and methods.
    metrics = [NATIVE_RETURN] + ([CPE] if CPE in set(seeds.metric) else [])
    chosen = {metric: selected_seeds(seeds, selection, metric) for metric in metrics}
    reference = reference_means(st, metrics)
    for metric in metrics:
        for student in st.scope.students:
            own = chosen[metric].loc[chosen[metric].student == student]
            for condition in st.scope.conditions:
                cell = own.loc[own.condition == condition]
                kd, am, zero = (cell.loc[cell.arm == arm] for arm in ("kd", "am", "zero"))
                if condition == headline:
                    add("H1 headline mixed", condition, f"{student} KD − scratch", kd, zero,
                        metric=metric)
                add("H1b selected weights", condition, f"{student} KD − AM", kd, am,
                    metric=metric)
        if {"trudi", "gaussian"} <= set(st.scope.students):
            cell = chosen[metric].loc[
                (chosen[metric].condition == headline) & (chosen[metric].arm == "kd")
            ]
            add(
                "H2 headline mixed",
                headline,
                "TruDi KD − Gaussian KD",
                cell.loc[cell.student == "trudi"],
                cell.loc[cell.student == "gaussian"],
                metric=metric,
            )
        for (student, arm, condition), cell in chosen[metric].groupby(
            ["student", "arm", "condition"]
        ):
            row = reference.loc[
                (reference.condition == condition) & (reference.metric == metric)
            ].iloc[0]
            teacher = (float(row["value"]), float(row["trial_se"]))
            add(
                "teacher-vs-student",
                condition,
                f"{student} {arm} − routed teacher",
                cell,
                None,
                teacher=teacher,
                metric=metric,
            )

        # H1a.2 four-terrain gain: teacher loss − Base of the mixed-trained runs,
        # scored on each family's own condition.
        for family in H1A_FAMILIES:
            if family not in st.scope.conditions:
                continue
            for student in st.scope.students:
                cell = chosen[metric].loc[
                    (chosen[metric].student == student)
                    & (chosen[metric].condition == family)
                ]
                add(
                    H1A2_FOUR,
                    family,
                    f"{CLASS.get(student, student)}: teacher loss − Base (λ = 0), four-terrain training",
                    cell.loc[cell.arm == "kd"],
                    cell.loc[cell.arm == "zero"],
                    metric=metric,
                )

    h1a = st.runs.loc[st.runs.cohort == "h1a-72"]
    # Singleton grids score their own family. Mixed/waves surface-lift corrections
    # belong to the mixed-trained final suite, not these singleton conditions.
    for family in H1A_FAMILIES:
        if family not in st.scope.conditions:
            continue
        runs = h1a.loc[h1a.train_terrain == family]
        if runs.empty:
            continue
        single_scope = replace(
            st.scope,
            cohorts=("h1a-72",),
            conditions=(family,),
            headline_condition=family,
            required_corrections={},
        )
        single_values = final_seed_values(
            replace(st, runs=runs, scope=single_scope), metrics
        )
        for metric in metrics:
            single = selected_seeds(single_values, selection, metric)
            for student in st.scope.students:
                for arm in st.scope.arms:
                    a = chosen[metric].loc[
                        (chosen[metric].student == student)
                        & (chosen[metric].arm == arm)
                        & (chosen[metric].condition == family)
                    ]
                    b = single.loc[(single.student == student) & (single.arm == arm)]
                    add(
                        "H1a.1",
                        family,
                        f"{student} {arm}: four-terrain − single-terrain",
                        a,
                        b,
                        metric=metric,
                    )
                own = single.loc[single.student == student]
                add(
                    H1A2_SINGLE,
                    family,
                    f"{CLASS.get(student, student)}: teacher loss − Base (λ = 0), single-terrain training",
                    own.loc[own.arm == "kd"],
                    own.loc[own.arm == "zero"],
                    metric=metric,
                )
    return pd.DataFrame(records, columns=ARTIFACT_COLUMNS["headline-contrasts"])
