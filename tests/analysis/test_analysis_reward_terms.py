"""Contract acceptance tests 12, 13, 14, and 15: reward composition
arithmetic, the contract's masked-objective example, exact-term/engine-loss
ambiguity, and action stages with typed Ant assets.

Needs the full env (numpy/mathlib figure rendering).
"""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _analysis_support as support


def _term_frames(out: Path, analysis: str, run_id: str, artifact: str) -> list[dict]:
    table = support.artifact_path(out, analysis, run_id, None, artifact, "json")
    return support.load_json(table)["frames"]


def _term_options(path: Path, analysis: str, **params) -> Path:
    path.write_text(json.dumps({analysis: params}), encoding="utf-8")
    return path


@support.REQUIRES_FULL_ENV
class RewardCompositionArithmeticTests(support.TempCase):
    def _run_composition(self, rows: list[dict], milestones: list[int] | None = None):
        run = self.tmp / "run-a"
        run.mkdir(exist_ok=True)
        support.write_trainer_out(run, rows)
        manifest = support.write_manifest(
            self.tmp, [support.run_record(run, "run-a", [support.trainer_source()])]
        )
        options = _term_options(
            self.tmp / "options.json",
            "reward_composition",
            milestones=milestones or [15_000_000],
        )
        out = self.tmp / "out"
        result = support.run_cli(
            "--analysis",
            "reward_composition",
            "--runs-json",
            manifest,
            "--analysis-options-json",
            options,
            "--output-dir",
            out,
        )
        return result, out

    def test_signed_terms_panels_and_labeled_shares(self) -> None:
        result, out = self._run_composition(
            [support.g1_trainer_row(t) for t in support.G1_TRANSITIONS]
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        frames = _term_frames(out, "reward_composition", "run-a", "reward-terms")

        # signed per-step values: episode_sum * 20 s / episode_length_mean
        pose = support.one_frame(
            frames, "reward_term:pose", derived_requested_milestone=15_000_000
        )
        self.assertEqual(pose["value"], 0.30 * 20.0 / 500.0)
        rate = support.one_frame(
            frames, "reward_term:action_rate_l2", derived_requested_milestone=15_000_000
        )
        self.assertEqual(rate["value"], -0.20 * 20.0 / 500.0)

        # absolute shares labeled with their denominator, summing to 1
        denominator = 0.012 + 0.008 + 0.002  # abs per-step terms (after conversion)
        shares = {
            name: support.one_frame(
                frames, f"reward_share:{name}", derived_requested_milestone=15_000_000
            )
            for name in ("pose", "action_rate_l2", "is_terminated")
        }
        self.assertAlmostEqual(sum(s["value"] for s in shares.values()), 1.0, places=12)
        for name, share in shares.items():
            self.assertEqual(share["derived"]["denominator"], "sum_abs_weighted_terms")
            self.assertAlmostEqual(share["derived"]["denominator_value"], denominator)
            self.assertEqual(share["statistic"], "share")

    def test_zero_denominator_is_unavailable_with_reason(self) -> None:
        rows = [support.g1_trainer_row(t) for t in support.G1_TRANSITIONS]
        zero_row = support.g1_trainer_row(15_000_000)
        for key in list(zero_row):
            if key.startswith("env/Episode_Reward/"):
                zero_row[key] = 0.0
        rows[-1] = zero_row
        result, out = self._run_composition(rows)
        self.assertEqual(result.returncode, 0, result.stderr)
        table = support.load_json(
            support.artifact_path(
                out, "reward_composition", "run-a", None, "reward-terms", "json"
            )
        )
        gaps = [
            g
            for g in table.get("coverage", [])
            if g["canonical_metric"].startswith("reward_share:")
        ]
        self.assertTrue(gaps)
        self.assertEqual(gaps[0]["reason"], "zero denominator")
        self.assertEqual(
            [
                f
                for f in table["frames"]
                if f["canonical_metric"].startswith("reward_share:")
            ],
            [],
        )

    def test_cancellation_visible_but_shares_on_abs(self) -> None:
        rows = []
        for t in support.G1_TRANSITIONS:
            row = support.g1_trainer_row(t)
            row["env/Episode_Reward/pose"] = 0.10
            row["env/Episode_Reward/action_rate_l2"] = -0.10
            del row["env/Episode_Reward/is_terminated"]
            rows.append(row)
        result, out = self._run_composition(rows)
        self.assertEqual(result.returncode, 0, result.stderr)
        frames = _term_frames(out, "reward_composition", "run-a", "reward-terms")
        signed_sum = sum(
            support.one_frame(
                frames, f"reward_term:{name}", derived_requested_milestone=15_000_000
            )["value"]
            for name in ("pose", "action_rate_l2")
        )
        self.assertAlmostEqual(signed_sum, 0.0, places=12)  # full cancellation
        shares = sorted(
            s["value"]
            for s in frames
            if s["canonical_metric"].startswith("reward_share:")
        )
        self.assertEqual(shares, [0.5, 0.5])  # abs shares, not signed shares

    def test_episode_reward_conversion_declared_and_not_reweighted(self) -> None:
        result, out = self._run_composition(
            [support.g1_trainer_row(t) for t in support.G1_TRANSITIONS]
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        frames = _term_frames(out, "reward_composition", "run-a", "reward-terms")
        pose = support.one_frame(
            frames, "reward_term:pose", derived_requested_milestone=15_000_000
        )
        # exactly the declared producer mapping: raw * episode_seconds / length
        self.assertAlmostEqual(pose["value"], 0.30 * 20.0 / 500.0, places=15)
        self.assertEqual(pose["derived"]["weight"], "producer")
        self.assertEqual(
            pose["derived"]["normalization"],
            "episode_sum * episode_seconds / episode_length_mean",
        )
        self.assertEqual(pose["derived"]["episode_seconds"], 20.0)
        # the per-step mean scalars are never episode-sum re-weighted either
        task = support.one_frame(
            frames, "reward:task_reward", derived_requested_milestone=15_000_000
        )
        self.assertEqual(task["value"], 1.0 + 15_000_000 / 1e7)
        self.assertEqual(task["derived"]["value_scope"], "per_step_mean")


@support.REQUIRES_FULL_ENV
class MaskedObjectiveTests(support.TempCase):
    """Contract test 13: Q=[2,4], alpha_logp=[1,3], betaKL=[5,7], v=[0,1].

    The masked terms are -1, 0.5, 3.5 and the actor target 3. The mean-based
    reconstructions (-3, 2, 6) are different numbers, and the runner must
    never emit them under a masked-term/actor name.
    """

    MASKED_TERMS = (-1.0, 0.5, 3.5)
    MEAN_RECONSTRUCTIONS = (-3.0, 2.0, 6.0)
    ACTOR_TARGET = 3.0

    def test_contract_reference_arithmetic(self) -> None:
        q, alpha_logp, beta_kl, v = [2.0, 4.0], [1.0, 3.0], [5.0, 7.0], [0, 1]
        one_minus_v = [1 - flag for flag in v]
        term_q = sum(-(m * x) for m, x in zip(one_minus_v, q)) / len(q)
        term_alpha = sum(m * a for m, a in zip(one_minus_v, alpha_logp)) / len(q)
        term_beta = sum(flag * b for flag, b in zip(v, beta_kl)) / len(q)
        self.assertAlmostEqual(term_q, self.MASKED_TERMS[0])
        self.assertAlmostEqual(term_alpha, self.MASKED_TERMS[1])
        self.assertAlmostEqual(term_beta, self.MASKED_TERMS[2])
        self.assertAlmostEqual(term_q + term_alpha + term_beta, self.ACTOR_TARGET)
        # and the means cannot reconstruct any of them
        for mean in (sum(q) / 2, sum(alpha_logp) / 2, sum(beta_kl) / 2):
            self.assertNotIn(round(mean, 9), [round(t, 9) for t in self.MASKED_TERMS])

    def test_runner_emits_no_mean_based_reconstruction(self) -> None:
        rows = []
        for t in support.G1_TRANSITIONS:
            row = support.g1_trainer_row(t)
            # the logged scalars ARE the means of the contract's example
            row["mean_q"] = 3.0  # mean(Q)
            row["mean_alpha_logp"] = 2.0  # mean(alpha*logp)
            row["mean_beta_kl"] = 6.0  # mean(beta*KL)
            rows.append(row)
        run = self.tmp / "run-a"
        run.mkdir(exist_ok=True)
        support.write_trainer_out(run, rows)
        manifest = support.write_manifest(
            self.tmp, [support.run_record(run, "run-a", [support.trainer_source()])]
        )
        options = _term_options(
            self.tmp / "options.json", "term_sizes", milestones=[15_000_000]
        )
        out = self.tmp / "out"
        result = support.run_cli(
            "--analysis",
            "term_sizes",
            "--runs-json",
            manifest,
            "--analysis-options-json",
            options,
            "--output-dir",
            out,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        table = support.load_json(
            support.artifact_path(
                out, "term_sizes", "run-a", None, "term-sizes", "json"
            )
        )
        canonical = {frame["canonical_metric"] for frame in table["frames"]}
        for banned in ("term:exact", "actor_target", "exact_term", "masked"):
            self.assertFalse(
                any(banned in name for name in canonical),
                f"term_sizes emitted a reconstruction-style metric: {canonical}",
            )
        values = {round(frame["value"], 9) for frame in table["frames"]}
        for reconstruction in self.MEAN_RECONSTRUCTIONS:
            self.assertNotIn(reconstruction, values)
        for masked in self.MASKED_TERMS:
            self.assertNotIn(masked, values)
        # and the emitted term set is the declared diagnostic set only
        allowed_prefixes = (
            "term:task_reward",
            "term:matching_penalty",
            "term:pen_over_gross",
            "term:episode_task_return",
            "term:episode_shaped_return",
            "term:size:",
            "term:n_terms_bigger_than_penalty",
            "term:zero_cross_transitions",
            "term:family_penalty:",
        )
        self.assertTrue(canonical)
        for name in canonical:
            self.assertTrue(
                any(name.startswith(prefix) for prefix in allowed_prefixes),
                f"unexpected canonical metric {name!r}",
            )

    def test_requesting_an_exact_term_panel_is_refused(self) -> None:
        run = self.tmp / "run-a"
        run.mkdir(exist_ok=True)
        support.write_trainer_out(
            run, [support.g1_trainer_row(t) for t in support.G1_TRANSITIONS]
        )
        manifest = support.write_manifest(
            self.tmp, [support.run_record(run, "run-a", [support.trainer_source()])]
        )
        options = _term_options(
            self.tmp / "options.json", "term_sizes", exact_terms={"panel": "actor"}
        )
        result = support.run_cli(
            "--analysis",
            "term_sizes",
            "--runs-json",
            manifest,
            "--analysis-options-json",
            options,
            "--output-dir",
            self.tmp / "out",
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("unknown parameters", result.stderr)
        self.assertIn("exact_terms", result.stderr)


@support.REQUIRES_FULL_ENV
class ExactTermBoundaryTests(support.TempCase):
    def test_registry_declares_exact_term_logging_optional(self) -> None:
        from scaldp.analysis.registry import REGISTRY

        spec = REGISTRY["term_sizes"]
        self.assertIn("exact_term_logging", spec.optional_capabilities)
        self.assertNotIn("exact_term_logging", spec.required_capabilities)

    def test_no_exact_terms_or_engine_claims_in_outputs(self) -> None:
        run = support.make_g1_run(self.tmp, "run-a", samples=0)
        manifest = support.write_manifest(
            self.tmp,
            [
                support.run_record(
                    run, "run-a", [support.trainer_source(), support.action_source()]
                )
            ],
        )
        out = self.tmp / "out"
        result = support.run_cli(
            "--analysis",
            "term_sizes",
            "--analysis",
            "action_distributions",
            "--runs-json",
            manifest,
            "--output-dir",
            out,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        bundle_text = json.dumps(support.load_json(out / "analyses.json"))
        for table in out.rglob("tables/*.json"):
            bundle_text += table.read_text(encoding="utf-8")
        low = bundle_text.lower()
        self.assertNotIn("gradient norm", low)
        self.assertNotIn("causal", low)
        self.assertNotIn("actor_loss was the actor-only target", low)
        # nothing claims an exact objective split is available
        self.assertNotIn('"exact_available": true', low)

    def test_engine_total_loss_is_ambiguity_not_actor_target(self) -> None:
        # the trainer rows carry the engine's actor_loss; no output may
        # present it as the actor-only masked target
        rows = []
        for t in support.G1_TRANSITIONS:
            row = support.g1_trainer_row(t)
            row["actor_loss"] = 3.0  # engine total; the masked target is also 3 here
            rows.append(row)
        run = self.tmp / "run-a"
        run.mkdir(exist_ok=True)
        support.write_trainer_out(run, rows)
        manifest = support.write_manifest(
            self.tmp, [support.run_record(run, "run-a", [support.trainer_source()])]
        )
        options = _term_options(
            self.tmp / "options.json", "term_sizes", milestones=[15_000_000]
        )
        out = self.tmp / "out"
        result = support.run_cli(
            "--analysis",
            "term_sizes",
            "--runs-json",
            manifest,
            "--analysis-options-json",
            options,
            "--output-dir",
            out,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        table = support.load_json(
            support.artifact_path(
                out, "term_sizes", "run-a", None, "term-sizes", "json"
            )
        )
        self.assertFalse(
            [f for f in table["frames"] if f["raw_key"] == "actor_loss"],
            "the engine total loss leaked into the term diagnostics",
        )


@support.REQUIRES_FULL_ENV
class ActionStageTests(support.TempCase):
    def test_all_declared_stages_available_for_unbound_ctrudi_cell(self) -> None:
        cell = support.action_cell(
            support.G1_JOINTS,
            policy_kind="ctrudi",
            clip=1.0,
            over_clip=0.0,
            targets=True,
            samples=3,
        )
        run = self.tmp / "g1-stage"
        run.mkdir(exist_ok=True)
        (run / "action_cell.json").write_text(json.dumps(cell) + "\n", encoding="utf-8")
        manifest = support.write_manifest(
            self.tmp, [support.run_record(run, "g1-stage", [support.action_source()])]
        )
        out = self.tmp / "out"
        for stage, expected_records, expected_note in (
            ("raw", "action_statistics.per_joint (pre-clip policy output)", None),
            ("pre_clip", "action_statistics.per_joint (pre-clip policy output)", None),
            ("post_clip", "action_statistics.per_joint", "clip never bound"),
            ("tanh", "action_statistics.per_joint (tanh-bounded policy output)", None),
            (
                "physical",
                "action_statistics.per_joint_target (post-scale joint target)",
                None,
            ),
        ):
            options = _term_options(
                self.tmp / f"opt-{stage}.json", "action_distributions", stage=stage
            )
            result = support.run_cli(
                "--analysis",
                "action_distributions",
                "--runs-json",
                manifest,
                "--analysis-options-json",
                options,
                "--output-dir",
                out,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            table = support.load_json(
                support.artifact_path(
                    out,
                    "action_distributions",
                    "g1-stage",
                    None,
                    "action-distributions",
                    "json",
                )
            )
            frames = table["frames"]
            self.assertTrue(frames, stage)
            for frame in frames:
                self.assertEqual(frame["canonical_metric"], f"action:{stage}")
                self.assertEqual(frame["derived"]["stage"], stage)
                self.assertEqual(frame["derived"]["source_records"], expected_records)
                if expected_note is None:
                    self.assertNotIn("note", frame["derived"])
                else:
                    self.assertIn(expected_note, frame["derived"]["note"])

    def test_clip_binding_and_tanh_saturation_are_distinct(self) -> None:
        bound_ppo = support.action_cell(
            support.G1_JOINTS, policy_kind="ppo_reference", clip=1.0, over_clip=0.13
        )
        run = self.tmp / "ppo-cell"
        run.mkdir(exist_ok=True)
        (run / "action_cell.json").write_text(
            json.dumps(bound_ppo) + "\n", encoding="utf-8"
        )
        manifest = support.write_manifest(
            self.tmp, [support.run_record(run, "ppo-cell", [support.action_source()])]
        )
        out = self.tmp / "out"

        # post-clip is unavailable: only the pre-clip distribution exists and
        # the clip bound
        options = _term_options(
            self.tmp / "opt-post.json", "action_distributions", stage="post_clip"
        )
        result = support.run_cli(
            "--analysis",
            "action_distributions",
            "--runs-json",
            manifest,
            "--analysis-options-json",
            options,
            "--output-dir",
            out,
        )
        self.assertEqual(result.returncode, 1, result.stderr)
        bundle = support.load_json(out / "analyses.json")
        entry = bundle["analyses"][0]
        self.assertEqual(entry["status"], "unavailable")
        self.assertIn("fraction_dimsteps_over_clip=0.13", entry["reason"])
        self.assertIn("not in the asset", entry["reason"])

        # tanh saturation does not apply to a non-tanh policy either
        options = _term_options(
            self.tmp / "opt-tanh.json", "action_distributions", stage="tanh"
        )
        result = support.run_cli(
            "--analysis",
            "action_distributions",
            "--runs-json",
            manifest,
            "--analysis-options-json",
            options,
            "--output-dir",
            out,
        )
        self.assertEqual(result.returncode, 1)
        entry = support.load_json(out / "analyses.json")["analyses"][0]
        self.assertEqual(entry["status"], "unavailable")
        self.assertIn("tanh-bounded policies", entry["reason"])

        # the raw stage still works and keeps the pre-clip provenance
        options = _term_options(
            self.tmp / "opt-raw.json", "action_distributions", stage="raw"
        )
        result = support.run_cli(
            "--analysis",
            "action_distributions",
            "--runs-json",
            manifest,
            "--analysis-options-json",
            options,
            "--output-dir",
            out,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        table = support.load_json(
            support.artifact_path(
                out,
                "action_distributions",
                "ppo-cell",
                None,
                "action-distributions",
                "json",
            )
        )
        self.assertTrue(table["frames"])
        self.assertEqual(
            {f["derived"]["source_records"] for f in table["frames"]},
            {"action_statistics.per_joint (pre-clip policy output)"},
        )

    def test_ant_fixture_uses_its_own_typed_asset_not_g1_json(self) -> None:
        g1_cell = support.action_cell(support.G1_JOINTS)
        ant_cell = support.action_cell(
            support.ANT_JOINTS, policy_kind="ppo_reference", task_id="Ant-Flat"
        )
        g1_run = self.tmp / "g1-ant"
        ant_run = self.tmp / "ant-typed"
        g1_run.mkdir()
        ant_run.mkdir()
        (g1_run / "g1_cell.json").write_text(
            json.dumps(g1_cell) + "\n", encoding="utf-8"
        )
        (ant_run / "ant_cell.json").write_text(
            json.dumps(ant_cell) + "\n", encoding="utf-8"
        )
        manifest = support.write_manifest(
            self.tmp,
            [
                support.run_record(
                    g1_run, "g1-ant", [support.action_source("g1_cell.json", "cell-g1")]
                ),
                support.run_record(
                    ant_run,
                    "ant-typed",
                    [support.action_source("ant_cell.json", "cell-ant")],
                    meta=support.ANT_META,
                ),
            ],
        )
        out = self.tmp / "out"
        result = support.run_cli(
            "--analysis",
            "action_distributions",
            "--runs-json",
            manifest,
            "--output-dir",
            out,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        g1_table = support.load_json(
            support.artifact_path(
                out,
                "action_distributions",
                "g1-ant",
                None,
                "action-distributions",
                "json",
            )
        )
        ant_table = support.load_json(
            support.artifact_path(
                out,
                "action_distributions",
                "ant-typed",
                None,
                "action-distributions",
                "json",
            )
        )
        self.assertEqual(
            {f["joint"] for f in ant_table["frames"]}, set(support.ANT_JOINTS)
        )
        self.assertEqual(len({f["joint"] for f in ant_table["frames"]}), 8)
        # the ant frames never carry a G1 joint name
        self.assertFalse(
            {f["joint"] for f in ant_table["frames"]} & set(support.G1_JOINTS)
        )
        # bundle provenance lists every prepared input; the ant run's own
        # source (not the G1 cell) is what fed its frames
        ant_inputs = {e["resolved_path"] for e in ant_table["provenance"]["inputs"]}
        self.assertIn(str((ant_run / "ant_cell.json").resolve()), ant_inputs)

    def test_no_replay_import_in_a_fresh_interpreter(self) -> None:
        probe = f"""
import json, sys
sys.path.insert(0, {str(support.ROOT)!r})
sys.path.insert(0, {str(support.ROOT / "src")!r})
import scaldp.analysis.adapters
import scaldp.analysis.analyses.action_distributions
import scaldp.analysis.analyses.g1_monitor_occupancy
forbidden = {{"action_distribution_probe", "action_angle_probe", "torch",
              "mjlab", "trudi", "pickle", "wandb", "mujoco"}}
print(json.dumps(sorted(m for m in sys.modules if m.split(".")[0] in forbidden)))
"""
        result = support.run_python(probe, cwd=self.tmp)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout.strip().splitlines()[-1]), [])


if __name__ == "__main__":
    unittest.main()
