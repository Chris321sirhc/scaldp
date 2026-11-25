import pandas as pd
import pytest

from scaldp.reporting.results.november_ppo import describe


@pytest.fixture
def ppo_table():
    runs, evals = [], []
    cohorts = (
        ("ppo-scan-even", "scan", "kit", "9232833", 150208512, 5),
        ("ppo-depth-kisski", "depth", "kisski", "9242088", 150208512, 3),
        ("ppo-depth-kit", "depth", "kit", "9247533", 983040000, 3),
    )
    for offset, (cohort, actor, site, array, clock, seeds) in enumerate(cohorts):
        for seed in range(seeds):
            run = f"{cohort}/{seed}"
            runs.append(dict(run_id=run, cohort=cohort, seed=seed, site=site,
                             observation_profile=actor, evaluation_status="verified"))
            for condition in ("mixed", "stairs", "slopes", "rough", "waves", "mixed-noslopes"):
                suite = "go2-depth-noslopes-v1" if condition == "mixed-noslopes" else "go2-depth-final-v1"
                for row in (0, 3, 6, 9):
                    attempt = f"{array}/{suite}/{seed}-{condition}-{row}"
                    for metric, unit, value in (
                        ("task_return_v1", "native_reward", offset * 10 + seed + row),
                        ("survived_to_horizon_v1", "fraction", (offset * 10 + seed + row) / 100),
                    ):
                        evals.append(dict(run_id=run, transitions=clock, condition=condition,
                                          terrain_row=row, metric=metric, statistic="mean",
                                          observation_profile=actor, unit=unit, value=value,
                                          valid_count=200, requested_count=200, source=attempt,
                                          checkpoint_sha256=run, summary_sha256=attempt,
                                          summary_path=f"{attempt}/summary.json"))
    return {"runs": pd.DataFrame(runs), "evals": pd.DataFrame(evals)}


def test_descriptive_values_keep_sites_and_clocks_separate(ppo_table):
    values, evidence = describe(ppo_table)
    mixed = [row for row in values if row["condition"] == "mixed"]
    assert [(r["producer_site"], r["transitions"], r["training_seeds"], r["native_return"])
            for r in mixed] == [("kit", 150208512, 5, 6.5), ("kisski", 150208512, 3, 15.5),
                               ("kit", 983040000, 3, 25.5)]
    assert [r["survival"] for r in mixed] == pytest.approx([0.065, 0.155, 0.255])
    assert len({r["summary_path"] for r in evidence}) == 264


def test_missing_noslopes_cell_cannot_use_a_full_suite_value(ppo_table):
    ppo_table["evals"] = ppo_table["evals"].drop(ppo_table["evals"].query(
        "condition == 'mixed-noslopes' and terrain_row == 9").index[0])
    with pytest.raises(ValueError, match="incomplete or unexpected condition grid"):
        describe(ppo_table)
