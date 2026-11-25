"""Offline tests for scripts/wandb_name_audit.py (H-E31, H-E35).

The API fetch (collect_runs) is the only networked part and is not exercised
here; everything else runs on synthetic rows and a fake API. The shapes fed
in are the real shapes from the control plane's 2026-09-25 audit of
chrismitschmiss/mjlab.
"""

from __future__ import annotations

import csv
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from scripts.wandb_name_audit import (  # noqa: E402
    apply_retag,
    audit,
    classify,
    empty_token_errors,
    load_plan,
    main,
    merge_tags,
    planned_identity,
    retag_plan,
    restore_backup,
)

# The v1 plan was poisoned through these: planning must ignore them all.
POISON_ENV = {
    "RUN_ALGO": "",
    "RUN_PROFILE": "bogus-profile",
    "RUN_CAMPAIGN": "bogus-campaign",
    "RUN_SITE": "bogus-site",
    "RUN_PURPOSE": "bogus-purpose",
    "RUN_ENV": "bogus-env",
    "RUN_KIND": "bogus-kind",
    "RUN_GROUP": "bogus-group",
    "RUN_TERRAIN": "bogus-terrain",
    "RUN_MODE": "bogus-mode",
    "SEED": "99",
}


def row(name: str, created: str, **extra) -> dict:
    return {
        "id": extra.get("id", "abc123"),
        "name": name,
        "created_at": f"{created}T02:41:18Z",
        "group": extra.get("group", ""),
        "tags": extra.get("tags", []),
        "task_id": extra.get("task_id", ""),
        "url": f"https://wandb.ai/e/p/runs/{extra.get('id', 'abc123')}",
        "config": extra.get("config", {}),
        "job_type": extra.get("job_type", ""),
        "program": extra.get("program", ""),
    }


def plan_rows() -> list[dict]:
    """The four identities the apply tests share: config-derived, name-derived
    (through the timestamp-prefix strip), task-slug-derived-but-unresolved,
    and entry-point-derived."""
    return [
        row(
            "ant.trudi-base-ant-flat-uniformnoise-s1000-job7192003-1",
            "2026-09-20",
            id="run-1",
            group="Unitree-Ant-Flat",
            tags=["team:core", "algo:ppo"],
            task_id="Ant-Flat",
            config={"algo": "trudi-base"},
        ),
        row(
            "2026-09-04_02-41-18_ppo-stairs-uniformnoise-s0-job1",
            "2026-09-04",
            id="run-2",
            group="",
            tags=[],
        ),
        row(
            "w0c-curriculum-audit-bare-unoise-rough-seed0-iter5",
            "2026-08-22",
            id="run-3",
            group="Unitree-G1-RandomRough",
            tags=["team:core"],
            config={"task_id": "Unitree-G1-RandomRough"},
        ),
        row(
            "another-ad-hoc-literal",
            "2026-08-21",
            id="run-4",
            group="",
            tags=[],
            task_id="Unitree-G1-Stairs",
            program="scripts/train.py",
        ),
    ]


def write_plan(rows: list[dict], directory: str) -> Path:
    rows, _ = audit([dict(r) for r in rows], "2026-09-26")
    out = Path(directory) / "retag-plan.csv"
    retag_plan(rows, out)
    return out


class ClassifyTests(unittest.TestCase):
    def test_the_audit_shapes(self) -> None:
        for name, shape in (
            ("go2.g1cmd.ppo-stairs-uniformnoise-s0-job7172636-3", "conforming"),
            ("smoke.trudi-base-ant-flat-uniformnoise-s1000-job7192003-1", "conforming"),
            ("eval.trudi-base-stairs-uniformnoise-s0-pid777", "conforming"),
            (
                "2026-09-25_02-41-18_go2.g1cmd.ppo-stairs-uniformnoise-s0-job7172636-3",
                "timestamp-prefix",
            ),
            (
                "trudi-base-2026-09-25-go2-base-smoke-Unitree-Go2-Stairs-G1Cmd-cell0-s0",
                "campaign-dialect",
            ),
            ("boxtest-a-stairs-job123-cell0-seed0-env4096", "ad-hoc"),
            ("w3d-kd-hiproll-250m", "ad-hoc"),
        ):
            with self.subTest(name=name):
                self.assertEqual(classify(name), shape)


class AuditTests(unittest.TestCase):
    def test_only_post_since_names_are_enforced(self) -> None:
        rows = [
            row("2026-09-04_02-41-18_ppo-stairs-uniformnoise-s0-job1", "2026-09-04"),
            row("boxtest-a-stairs-job123-cell0-seed0-env4096", "2026-09-26"),
            row("go2.g1cmd.ppo-stairs-uniformnoise-s0-job7172636-3", "2026-09-27"),
        ]
        rows, violations = audit(rows, "2026-09-26")
        self.assertEqual(
            violations,
            1,
            "the boundary day counts; the ad-hoc name is the one violation",
        )
        self.assertFalse(
            rows[0]["enforced"], "historical names are immutable, never flagged"
        )
        self.assertTrue(rows[1]["enforced"])
        self.assertFalse(rows[1]["conforming"])
        self.assertTrue(rows[2]["conforming"])

    def test_main_exits_nonzero_on_a_post_since_violation(self) -> None:
        rows = [row("boxtest-a-stairs-job123-cell0-seed0-env4096", "2026-09-27")]
        import scripts.wandb_name_audit as mod

        original = mod.collect_runs
        mod.collect_runs = lambda *a, **k: rows
        try:
            self.assertEqual(main(["--since", "2026-09-26"]), 1)
            self.assertEqual(main(["--since", "2026-09-28"]), 0)
        finally:
            mod.collect_runs = original


class PlannedIdentityTests(unittest.TestCase):
    @mock.patch.dict(os.environ, POISON_ENV)
    def test_config_algo_wins_and_the_environment_cannot_leak_in(self) -> None:
        identity, source, reason = planned_identity(plan_rows()[0])
        assert identity is not None
        self.assertEqual(source, "config")
        self.assertEqual(reason, "")
        self.assertEqual(
            identity["group"], "canonical_reverse_base-trudi-base-ant-flat-uniformnoise"
        )
        self.assertEqual(
            identity["tags"],
            [
                "algo:trudi-base",
                "terrain:ant-flat",
                "noise:uniformnoise",
                "seed:1000",
                "task:Ant-Flat",
                "robot:ant",
                "profile:canonical_reverse_base",
            ],
        )

    @mock.patch.dict(os.environ, POISON_ENV)
    def test_name_derivation_through_the_timestamp_prefix(self) -> None:
        identity, source, _ = planned_identity(plan_rows()[1])
        assert identity is not None
        self.assertEqual(source, "name")
        self.assertEqual(identity["group"], "ppo-stairs-uniformnoise")
        self.assertIn("seed:0", identity["tags"])
        self.assertIn("robot:g1", identity["tags"])
        self.assertNotIn("task:", ",".join(identity["tags"]))

    @mock.patch.dict(os.environ, POISON_ENV)
    def test_entry_point_derivation_with_task_slugs(self) -> None:
        identity, source, _ = planned_identity(plan_rows()[3])
        assert identity is not None
        self.assertEqual(source, "entry-point")
        self.assertEqual(identity["group"], "ppo-stairs-uniformnoise")
        self.assertIn("task:Unitree-G1-Stairs", identity["tags"])

    @mock.patch.dict(os.environ, POISON_ENV)
    def test_a_run_without_a_derivable_algorithm_is_unresolved(self) -> None:
        identity, source, reason = planned_identity(plan_rows()[2])
        self.assertIsNone(identity)
        self.assertEqual(source, "")
        self.assertIn("no algorithm derivable", reason)

    @mock.patch.dict(os.environ, POISON_ENV)
    def test_a_bare_timestamp_stays_unresolved(self) -> None:
        bare = row("2026-08-13_15-20-06", "2026-08-13", id="run-5")
        identity, _, reason = planned_identity(bare)
        self.assertIsNone(identity)
        self.assertIn("no algorithm derivable", reason)

    def test_derivation_order_prefers_config_over_the_name(self) -> None:
        ctrudi_named = row(
            "ctrudi-stairs-uniformnoise-s0-job6362903",
            "2026-08-20",
            id="run-6",
            config={"task_id": "Unitree-G1-Stairs", "algo": "trudi-base"},
        )
        identity, source, _ = planned_identity(ctrudi_named)
        assert identity is not None
        self.assertEqual(source, "config")
        self.assertEqual(
            identity["group"], "canonical_reverse_base-trudi-base-stairs-uniformnoise"
        )

    def test_trainer_class_maps_to_the_retained_candidate_token(self) -> None:
        kd = row(
            "some-kd-run",
            "2026-08-20",
            id="run-7",
            config={"trainer_class": "MultiTeacherStudent"},
            task_id="Unitree-G1-Waves",
        )
        identity, source, _ = planned_identity(kd)
        assert identity is not None
        self.assertEqual(source, "trainer-class")
        self.assertTrue(
            identity["group"].startswith("multi-head-kd-waves-uniformnoise")
        )

    def test_recorded_ctrudi_loader_token_maps_to_the_algorithm_label(self) -> None:
        # §4.2.2: run_algorithm carries the loader identity; §4.2.1: the tag
        # label is trudi-base, so old runs land in the new runs' groups.
        ctrudi = row(
            "ctrudi-stairs-uniformnoise-s0-job6362903",
            "2026-08-20",
            id="run-9",
            task_id="Unitree-G1-Stairs",
            config={
                "run_algorithm": "ctrudi",
                "algorithm_profile": "canonical_reverse_base",
            },
        )
        identity, source, _ = planned_identity(ctrudi)
        assert identity is not None
        self.assertEqual(source, "config")
        self.assertEqual(
            identity["group"], "canonical_reverse_base-trudi-base-stairs-uniformnoise"
        )
        self.assertIn("algo:trudi-base", identity["tags"])
        self.assertNotIn("algo:ctrudi", identity["tags"])
        self.assertIn("profile:canonical_reverse_base", identity["tags"])

    def test_ad_hoc_name_with_a_bounded_algo_segment_resolves(self) -> None:
        probe = row(
            "w0d-c1-ppo-slopes-bare-unoise-seed0-iter256",
            "2026-09-10",
            id="run-10",
            task_id="Unitree-G1-Slopes",
        )
        identity, source, _ = planned_identity(probe)
        assert identity is not None
        self.assertEqual(source, "name")
        self.assertEqual(identity["group"], "ppo-slopes-uniformnoise")

    def test_ambiguous_short_tokens_never_match_by_segment(self) -> None:
        tricky = row("abc-tagged-run-bc-extra", "2026-09-10", id="run-11")
        identity, _, reason = planned_identity(tricky)
        self.assertIsNone(identity)
        self.assertIn("no algorithm derivable", reason)

    def test_profile_priority_prefers_the_dominant_recorded_field(self) -> None:
        profiled = row(
            "ctrudi-waves-uniformnoise-s0-job6362903",
            "2026-08-20",
            id="run-12",
            task_id="Unitree-G1-Waves",
            config={
                "run_algorithm": "ctrudi",
                "algorithm_profile": "canonical_reverse_base",
                "run_labels": {"profile": "reverse-trajectory-kl"},
            },
        )
        identity, _, _ = planned_identity(profiled)
        assert identity is not None
        self.assertEqual(
            identity["group"], "canonical_reverse_base-trudi-base-waves-uniformnoise"
        )

    @mock.patch.dict(os.environ, POISON_ENV)
    def test_action_matching_identity_equals_the_live_launcher(self) -> None:
        """Control-plane review, 2026-09-26: hgnff6o5's live group is
        trudi-action-matching-stairs-teacherbox-uniformnoise. The launcher
        passes no --profile, so the recorded algorithm_profile must not
        appear in the planned group or tags."""
        teacherbox = row(
            "w0d-teacherbox-cell3",
            "2026-09-26",
            id="post-merge",
            task_id="Unitree-Go2-Stairs-G1Cmd-TeacherBox",
            job_type="trudi-action-matching",
            config={
                "run_algorithm": "trudi-action-matching",
                "algorithm_profile": "canonical_reverse_base",
                "seed": 0,
            },
        )
        identity, source, reason = planned_identity(teacherbox)
        assert identity is not None, reason
        self.assertEqual(source, "config")
        self.assertEqual(
            identity["group"], "trudi-action-matching-stairs-teacherbox-uniformnoise"
        )
        self.assertFalse(any(tag.startswith("profile:") for tag in identity["tags"]))
        self.assertIn("task:Unitree-Go2-Stairs-G1Cmd-TeacherBox", identity["tags"])
        self.assertIn("robot:go2", identity["tags"])
        self.assertIn("recipe:g1cmd", identity["tags"])
        self.assertIn("seed:0", identity["tags"])

    @mock.patch.dict(
        os.environ,
        {
            "RUN_ALGO": "trudi-base",
            "RUN_PROFILE": "canonical_reverse_base",
            "SEED": "0",
        },
    )
    def test_trudi_base_identity_matches_the_launchers_own_env_composition(
        self,
    ) -> None:
        """The planner must land where kit_export_wandb_fields lands for the
        same family today. The twin, composed the way kit-run.sh composes it
        (from environment), is the independent route to the answer."""
        from scaldp.runs import naming as kit_naming

        task = "Unitree-G1-Stairs"
        planned = row(
            "ctrudi-stairs-uniformnoise-s0-job6362903",
            "2026-08-20",
            id="parity",
            task_id=task,
            config={"run_algorithm": "ctrudi", "seed": 0},
        )
        identity, _, reason = planned_identity(planned)
        assert identity is not None, reason
        live = kit_naming.wandb_fields(task)
        self.assertEqual(identity["group"], live["group"])
        self.assertEqual(identity["tags"], live["tags"])


class MergeCutoffTests(unittest.TestCase):
    def test_retag_plan_excludes_runs_at_or_after_the_merge(self) -> None:
        rows = [
            row("w0d-one-ppo-slopes", "2026-08-20", id="pre"),
            row("w0d-two-ppo-slopes", "2026-08-20", id="at-cutoff"),
            row("w0d-three-ppo-slopes", "2026-08-20", id="post"),
        ]
        rows[0]["created_at"] = "2026-09-25T23:08:30Z"  # one second before
        rows[1]["created_at"] = "2026-09-25T23:08:31Z"  # the commit instant
        rows[2]["created_at"] = "2026-09-26T01:08:31Z"
        rows, _ = audit(rows, "2026-09-26")
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "plan.csv"
            planned = retag_plan(rows, out)
            with out.open(newline="", encoding="utf-8") as handle:
                written = [w["run_id"] for w in csv.DictReader(handle)]
        self.assertEqual(planned, 1)
        self.assertEqual(written, ["pre"])


class EmptyTokenTests(unittest.TestCase):
    def test_the_validator_catches_every_empty_slot(self) -> None:
        self.assertIn("empty token", empty_token_errors("-rough-uniformnoise", [])[0])
        self.assertIn("empty token", empty_token_errors("algo--stairs", [])[0])
        self.assertTrue(
            any(
                "algo:" in error
                for error in empty_token_errors("ppo-stairs-uniformnoise", ["algo:"])
            )
        )
        self.assertTrue(
            any(
                "terrain" in error
                for error in empty_token_errors(
                    "ppo-stairs-uniformnoise", ["terrain: "]
                )
            )
        )

    def test_well_formed_strings_pass(self) -> None:
        self.assertEqual(
            empty_token_errors("ppo-stairs-uniformnoise", ["algo:ppo", "robot:g1"]), []
        )

    @mock.patch.dict(os.environ, POISON_ENV)
    def test_no_planned_row_ever_carries_an_empty_token(self) -> None:
        """The v1 defect: 93 planned groups started with a dash and 93 tags
        were a bare `algo:`. Every identity this generator emits must be
        clean, resolved or not."""
        for source in plan_rows():
            with self.subTest(run=source["id"]):
                identity, _, reason = planned_identity(source)
                if identity is None:
                    self.assertTrue(reason)
                    continue
                self.assertEqual(
                    empty_token_errors(identity["group"], identity["tags"]), []
                )


class RetagPlanTests(unittest.TestCase):
    def test_plan_records_status_source_and_reason_without_applying(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            out = write_plan(plan_rows(), temp)
            with out.open(newline="", encoding="utf-8") as handle:
                written = list(csv.DictReader(handle))
        self.assertEqual(
            [w["run_id"] for w in written],
            ["run-4", "run-3", "run-2", "run-1"],
            "ordered by created_at",
        )
        by_id = {w["run_id"]: w for w in written}
        resolved = by_id["run-1"]
        self.assertEqual(resolved["status"], "resolved")
        self.assertEqual(resolved["algo_source"], "config")
        self.assertIn("algo:trudi-base", resolved["tags_planned"].split(","))
        self.assertEqual(
            resolved["group_planned"],
            "canonical_reverse_base-trudi-base-ant-flat-uniformnoise",
        )
        # unresolved: no group change, no planned tags, reason recorded
        unresolved = by_id["run-3"]
        self.assertEqual(unresolved["status"], "unresolved")
        self.assertEqual(unresolved["group_planned"], unresolved["group_now"])
        self.assertEqual(unresolved["tags_planned"], "")
        self.assertTrue(unresolved["unresolved_reason"])
        self.assertEqual(by_id["run-2"]["algo_source"], "name")
        self.assertEqual(by_id["run-4"]["algo_source"], "entry-point")


class LoadPlanTests(unittest.TestCase):
    def test_rejects_a_plan_without_the_required_columns(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad.csv"
            path.write_text("run_id,name\nx,y\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_plan(path)

    def test_rejects_duplicate_run_ids_and_duplicate_planned_tag_keys(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            header = "run_id,name,shape,status,group_now,tags_now,group_planned,tags_planned\n"
            path = Path(temp) / "dupes.csv"
            path.write_text(
                header + 'a,n,s,resolved,g,t,g2,"algo:ppo,algo:trudi-base"\n',
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_plan(path)
            path.write_text(
                header
                + "a,n,s,resolved,g,t,g2,algo:ppo\na,n,s,resolved,g,t,g2,algo:ppo\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_plan(path)


class TagMergeTests(unittest.TestCase):
    def test_add_replace_keep(self) -> None:
        merged, added, removed = merge_tags(
            ["team:core", "algo:ppo", "solo-tag"],
            [
                "algo:trudi-base",
                "terrain:stairs",
                "noise:uniformnoise",
                "seed:0",
                "task:T",
                "robot:g1",
            ],
        )
        self.assertIn("team:core", merged, "unrelated tags are kept")
        self.assertIn(
            "solo-tag", merged, "a tag without a colon has no key clash and is kept"
        )
        self.assertNotIn("algo:ppo", merged)
        self.assertEqual(removed, ["algo:ppo"], "each removed tag is recorded")
        self.assertEqual(
            added,
            [
                "algo:trudi-base",
                "terrain:stairs",
                "noise:uniformnoise",
                "seed:0",
                "task:T",
                "robot:g1",
            ],
        )
        self.assertEqual(merged, ["team:core", "solo-tag"] + added)

    def test_same_key_same_value_is_a_no_op(self) -> None:
        merged, added, removed = merge_tags(["algo:ppo"], ["algo:ppo"])
        self.assertEqual((merged, added, removed), (["algo:ppo"], [], []))


class FakeRun:
    def __init__(
        self, run_id: str, name: str, group: str = "", tags: list[str] | None = None
    ) -> None:
        self.id, self.name, self.group = run_id, name, group
        self.tags = list(tags or [])
        self.updates = 0

    def update(self) -> None:
        """wandb 0.30.0's only persist path; a write without this call is a
        silent no-op, which the tests must be able to catch."""
        self.updates += 1


class FakeApi:
    def __init__(self, runs: list[FakeRun]) -> None:
        self.runs = {run.id: run for run in runs}

    def run(self, entity: str, project: str, run_id: str) -> FakeRun:
        if run_id not in self.runs:
            raise KeyError(f"no such run {entity}/{project}/runs/{run_id}")
        return self.runs[run_id]


class ApplyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.plan = load_plan(write_plan(plan_rows(), self.temp.name))
        self.runs = [
            FakeRun(
                "run-1",
                "ant.trudi-base-…",
                group="Unitree-Ant-Flat",
                tags=["team:core", "algo:ppo"],
            ),
            FakeRun("run-2", "2026-09-04_02-41-18_ppo-…", group="", tags=[]),
            FakeRun(
                "run-3",
                "w0c-curriculum-…",
                group="Unitree-G1-RandomRough",
                tags=["team:core"],
            ),
            FakeRun("run-4", "another-ad-hoc-literal", group="", tags=[]),
        ]
        self.api = FakeApi(self.runs)

    def test_dry_run_writes_nothing_and_makes_no_backup(self) -> None:
        out = io.StringIO()
        backup = Path(self.temp.name) / "backup.json"
        summary = apply_retag(
            self.plan, self.api, "e", "p", backup_path=backup, execute=False, out=out
        )
        self.assertEqual(summary["changed"], 3)
        self.assertEqual(summary["unresolved"], 1)
        self.assertFalse(backup.exists())
        self.assertIsNone(summary["backup"])
        self.assertEqual(self.runs[0].group, "Unitree-Ant-Flat")
        self.assertEqual(self.runs[0].tags, ["team:core", "algo:ppo"])
        self.assertIn("dry run: nothing was written", out.getvalue())
        self.assertIn("UNRESOLVED", out.getvalue())

    def test_execute_backs_up_every_run_before_writing(self) -> None:
        backup = Path(self.temp.name) / "backup" / "b.json"
        summary = apply_retag(
            self.plan,
            self.api,
            "e",
            "p",
            backup_path=backup,
            execute=True,
            out=io.StringIO(),
        )
        self.assertEqual(summary["backup"], str(backup))
        data = json.loads(backup.read_text(encoding="utf-8"))
        self.assertEqual(data["entity"], "e")
        self.assertEqual(
            sorted(entry["run_id"] for entry in data["runs"]),
            ["run-1", "run-2", "run-3", "run-4"],
        )
        by_id = {entry["run_id"]: entry for entry in data["runs"]}
        # the backup holds the pre-write state, including the unresolved run
        self.assertEqual(by_id["run-1"]["group"], "Unitree-Ant-Flat")
        self.assertEqual(by_id["run-1"]["tags"], ["team:core", "algo:ppo"])
        self.assertEqual(by_id["run-3"]["tags"], ["team:core"])

    def test_execute_writes_group_and_merged_tags_and_leaves_unresolved_runs(
        self,
    ) -> None:
        apply_retag(
            self.plan,
            self.api,
            "e",
            "p",
            backup_path=Path(self.temp.name) / "b.json",
            execute=True,
            out=io.StringIO(),
        )
        self.assertEqual(
            self.runs[0].group,
            "canonical_reverse_base-trudi-base-ant-flat-uniformnoise",
        )
        self.assertEqual(
            self.runs[0].tags,
            [
                "team:core",
                "algo:trudi-base",
                "terrain:ant-flat",
                "noise:uniformnoise",
                "seed:1000",
                "task:Ant-Flat",
                "robot:ant",
                "profile:canonical_reverse_base",
            ],
        )
        self.assertEqual(self.runs[1].group, "ppo-stairs-uniformnoise")
        self.assertEqual(
            self.runs[2].group, "Unitree-G1-RandomRough", "unresolved: no group change"
        )
        self.assertEqual(self.runs[2].tags, ["team:core"], "unresolved: no tag change")
        self.assertEqual(self.runs[3].group, "ppo-stairs-uniformnoise")
        # every changed run was persisted exactly once; untouched runs never
        # hit the write path
        self.assertEqual([run.updates for run in self.runs], [1, 1, 0, 1])

    def test_a_missing_run_aborts_before_any_write_or_backup(self) -> None:
        rows = [dict(r) for r in self.plan] + [dict(self.plan[0], run_id="ghost")]
        with self.assertRaises(RuntimeError) as caught:
            apply_retag(
                rows,
                self.api,
                "e",
                "p",
                backup_path=Path(self.temp.name) / "b.json",
                execute=True,
                out=io.StringIO(),
            )
        self.assertIn("ghost", str(caught.exception))
        self.assertEqual(self.runs[0].group, "Unitree-Ant-Flat", "no write happened")
        self.assertFalse(
            (Path(self.temp.name) / "b.json").exists(), "no backup was written"
        )

    def test_execute_skips_runs_that_drifted_from_the_plan(self) -> None:
        """Control-plane go, 2026-09-26: a run whose live state no longer
        matches the plan's before-columns is skipped and listed, not written
        blind, and left out of the backup."""
        self.runs[0].tags = ["team:core", "someone-else-added"]
        backup = Path(self.temp.name) / "b.json"
        out = io.StringIO()
        summary = apply_retag(
            self.plan, self.api, "e", "p", backup_path=backup, execute=True, out=out
        )
        self.assertEqual(summary["skipped"], ["run-1"])
        self.assertEqual(
            self.runs[0].group, "Unitree-Ant-Flat", "a drifted run is not written"
        )
        self.assertEqual(self.runs[0].tags, ["team:core", "someone-else-added"])
        self.assertEqual(self.runs[0].updates, 0, "a drifted run is never persisted")
        data = json.loads(backup.read_text(encoding="utf-8"))
        self.assertNotIn("run-1", [entry["run_id"] for entry in data["runs"]])
        self.assertEqual(
            self.runs[1].group,
            "ppo-stairs-uniformnoise",
            "the other runs still execute",
        )
        self.assertIn("SKIPPED", out.getvalue())
        self.assertIn("skipped, drifted from the plan: run-1", out.getvalue())

    def test_dry_run_does_not_flag_drift(self) -> None:
        summary = apply_retag(
            self.plan, self.api, "e", "p", execute=False, out=io.StringIO()
        )
        self.assertEqual(summary["skipped"], [])

    def test_restore_puts_the_backed_up_state_back(self) -> None:
        backup = Path(self.temp.name) / "b.json"
        apply_retag(
            self.plan,
            self.api,
            "e",
            "p",
            backup_path=backup,
            execute=True,
            out=io.StringIO(),
        )
        restore_backup(backup, self.api, execute=True, out=io.StringIO())
        self.assertEqual(self.runs[0].group, "Unitree-Ant-Flat")
        self.assertEqual(self.runs[0].tags, ["team:core", "algo:ppo"])
        self.assertEqual(self.runs[1].group, "")
        self.assertEqual(self.runs[2].tags, ["team:core"])

    def test_restore_dry_run_writes_nothing(self) -> None:
        backup = Path(self.temp.name) / "b.json"
        apply_retag(
            self.plan,
            self.api,
            "e",
            "p",
            backup_path=backup,
            execute=True,
            out=io.StringIO(),
        )
        changed = [run.group for run in self.runs]
        restore_backup(backup, self.api, execute=False, out=io.StringIO())
        self.assertEqual([run.group for run in self.runs], changed)


if __name__ == "__main__":
    unittest.main()
