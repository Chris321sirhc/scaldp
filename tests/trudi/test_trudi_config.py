from __future__ import annotations

import copy
import unittest
from pathlib import Path

from scaldp.config import (
    ACTION_VARIANT_TASKS,
    LEGACY_FAMILIES,
    MODE_SUFFIXES,
    NON_G1_TASKS,
    TASKS,
    TERRAIN_FAMILIES,
    default_shared_path,
    load_config,
    validate_config,
    verify_artifacts,
)
from scaldp.supervision.action_matching_config import (
    load_action_matching_config,
)
from scaldp.trainers.base.reverse import (
    ReverseBaseTrainer as CTrudiTrainer,
)


ROOT = Path(__file__).resolve().parents[2]


class TrudiHostConfigTests(unittest.TestCase):
    def test_locked_task_mapping_and_dimensions(self) -> None:
        # Only the BARE ids are config-backed; every mode variant shares its
        # terrain's config, because the noise model is a property of the
        # environment rather than a training hyperparameter.
        for task, family in TERRAIN_FAMILIES.items():
            config = load_config(ROOT / f"configs/trudi/{family}.yaml")
            self.assertEqual(config["task_id"], task)
            self.assertEqual(config["teacher"], family)
            self.assertEqual(
                (
                    config["contract"]["actor_observation_dim"],
                    config["contract"]["critic_observation_dim"],
                    config["contract"]["action_dim"],
                ),
                (285, 300, 29),
            )

    def test_every_terrain_carries_every_mode_in_the_same_family(self) -> None:
        # Four families x four observation modes. The bare id is the `Unoise`
        # headline contract, -Clean is noise-free, -Noisy/-Noisy2 are v1/v2.
        # A missing cell would make the robustness table ragged rather than loud.
        self.assertEqual(len(TERRAIN_FAMILIES), 4)
        self.assertEqual(MODE_SUFFIXES, ("", "-Clean", "-Noisy", "-Noisy2"))
        for task, family in TERRAIN_FAMILIES.items():
            for suffix in MODE_SUFFIXES:
                self.assertEqual(
                    TASKS.get(f"{task}{suffix}"), family, f"{task}{suffix}"
                )
        # Action variants carry no mode suffixes by design, so they count once each
        # and never grow a -Clean/-Noisy cell. A non-G1 action variant (H-E32's Go2
        # teacherbox) is also a non-G1 campaign task, so the categories overlap
        # there and the row is counted once.
        for task, family in ACTION_VARIANT_TASKS.items():
            self.assertIn(family, TERRAIN_FAMILIES.values(), task)
            for suffix in MODE_SUFFIXES[1:]:
                self.assertNotIn(f"{task}{suffix}", TASKS, f"{task}{suffix}")
        overlap = set(ACTION_VARIANT_TASKS) & set(NON_G1_TASKS)
        self.assertEqual(
            len(TASKS),
            (len(TERRAIN_FAMILIES) + len(LEGACY_FAMILIES)) * len(MODE_SUFFIXES)
            + len(NON_G1_TASKS)
            + len(ACTION_VARIANT_TASKS)
            - len(overlap),
        )

    def test_the_pre_rename_id_still_resolves(self) -> None:
        # RoughOnly -> RandomRough (approval item 2.1). Manifests and run records
        # written before the rename still carry the old id; dropping it would make
        # historical records unloadable, which is the records cost the rename was
        # accepted with, not an invitation to break them.
        for suffix in MODE_SUFFIXES:
            self.assertEqual(TASKS.get(f"Unitree-G1-RoughOnly{suffix}"), "rough")
        self.assertEqual(TASKS["Unitree-G1-RandomRough"], TASKS["Unitree-G1-RoughOnly"])

    def test_archive_and_checkpoint_hashes(self) -> None:
        # The retired wave_transfer bundle (D27, 2026-08-18). Its digests are still valid;
        # retirement is about which set is CURRENT, not about the hashes going stale.
        manifest_path = ROOT / "configs/trudi/artifacts.json"
        self.assertEqual(len(verify_artifacts(manifest_path, ROOT)), 7)


class ActionBoundsConfigTests(unittest.TestCase):
    """W-0f section 6.6: action_bounds resolves only where an overlay says so."""

    def test_batch_d_base_campaigns_pin_the_algorithm(self) -> None:
        for campaign in (
            "2026-08-26-action-bounds",
            "2026-08-24-p5-support",
            "2026-08-24-b1-slopes",
        ):
            with self.subTest(campaign=campaign):
                env = (ROOT / f"containers/kit/campaigns/{campaign}.env").read_text()
                self.assertIn('export RUN_ALGO="trudi-base"', env)

    def test_existing_overlays_resolve_without_an_action_bounds_key(self) -> None:
        # Pins the "no key added to any existing resolved config" invariant: the
        # default lives in the code, never in shared.yaml.
        for family in ("stairs", "slopes", "rough", "waves"):
            config = load_config(ROOT / f"configs/trudi/{family}.yaml")
            self.assertNotIn("action_bounds", config["diffusion"], family)

    def test_bounds_overlays_resolve_and_keep_the_base_entropy_guards(self) -> None:
        one = load_config(ROOT / "configs/campaigns/2026-08-26-action-bounds-s1.yaml")
        self.assertEqual(one["diffusion"]["action_bounds"], 1.0)
        scaled = load_config(
            ROOT / "configs/campaigns/2026-08-26-action-bounds-s3p5.yaml"
        )
        self.assertEqual(scaled["diffusion"]["action_bounds"], 3.5)
        for config in (one, scaled):
            # config.py:174-179 must still bind: the correction is applied inside the
            # actor, not by moving the config's entropy constants.
            self.assertEqual(config["diffusion"]["entropy_start"], 0.01)
            self.assertEqual(29 * config["diffusion"]["entropy_target_mult"], 116.0)

    def test_action_bounds_must_be_finite_and_positive(self) -> None:
        config = load_config(ROOT / "configs/trudi/stairs.yaml")
        for value in (0.0, -1.0, float("nan")):
            with self.subTest(value=value):
                invalid = copy.deepcopy(config)
                invalid["diffusion"]["action_bounds"] = value
                with self.assertRaisesRegex(ValueError, "action_bounds"):
                    validate_config(invalid)

    def test_campaign_overlays_resolve_250m_and_s35(self) -> None:
        # W-0f section 9.2: the four campaign arms. Each resolves through the real
        # load_config (validate_config included), carries the bound and the budget,
        # and differs from its family's base overlay in exactly the two keys the
        # launcher header claims -- verified leaf by leaf, not by assertion.
        campaign_tasks = {
            "stairs": "Unitree-G1-Stairs",
            "slopes": "Unitree-G1-Slopes",
            "rough": "Unitree-G1-RandomRough",
            "waves": "Unitree-G1-Waves",
        }

        def leaf_keys(base, overlay, prefix=""):
            changed = set()
            for key in set(base) | set(overlay):
                path = f"{prefix}{key}"
                if key not in base or key not in overlay or base[key] != overlay[key]:
                    if isinstance(base.get(key), dict) and isinstance(
                        overlay.get(key), dict
                    ):
                        changed |= leaf_keys(base[key], overlay[key], f"{path}.")
                    else:
                        changed.add(path)
            return changed

        for family, task_id in campaign_tasks.items():
            with self.subTest(family=family):
                base = load_config(ROOT / f"configs/trudi/{family}.yaml")
                # The campaign overlays live under configs/campaigns/ now; the
                # shared task default stays in configs/trudi/, so name it.
                campaign = load_config(
                    ROOT
                    / f"configs/campaigns/2026-08-26-base250m-bounds-{family}.yaml",
                    ROOT / "configs/trudi/shared.yaml",
                )
                self.assertEqual(campaign["task_id"], task_id)
                self.assertEqual(campaign["diffusion"]["action_bounds"], 3.5)
                self.assertEqual(campaign["training"]["total_transitions"], 250000000)
                # The budget-matched arm differs in exactly two leaves; anything else
                # would leak into the W0e comparison or the estate's other runs.
                self.assertEqual(
                    leaf_keys(base, campaign),
                    {"training.total_transitions", "diffusion.action_bounds"},
                )


class ReimplementationConfigTests(unittest.TestCase):
    def test_named_reference_actor_switches_and_critic_switches_round_trip(
        self,
    ) -> None:
        config = load_config(ROOT / "configs/trudi/stairs.yaml")
        network = config["network"]
        self.assertEqual(network["actor_layers"], 2)
        self.assertEqual(network["score_activation"], "gelu")
        self.assertEqual(network["time_embedding"], "fourier_mlp")
        self.assertEqual(network["score_output_clip"], 1e4)
        self.assertEqual(network["auxiliary_feature_dim"], 512)
        self.assertEqual(network["critic_target_mode"], "hl_gauss")
        self.assertTrue(network["critic_zero_dist"])
        self.assertTrue(config["training"]["critic_truncation_mask"])
        self.assertEqual(config["training"]["normalizer_chan_delta"], "pre")

    def test_engine_refuses_unknown_critic_target_mode(self) -> None:
        config = load_config(ROOT / "configs/trudi/stairs.yaml")
        config["training"].update(rollout_steps=1, epochs=1, minibatches=1)
        config["network"].update(
            actor_width=4,
            critic_width=4,
            critic_atoms=3,
            auxiliary_feature_dim=3,
            critic_target_mode="unknown",
        )
        with self.assertRaisesRegex(ValueError, "target_mode"):
            CTrudiTrainer(config, 1, "cpu")


class AntFlatConfigTests(unittest.TestCase):
    """Ant-Flat joins the config surface without touching the G1 contracts."""

    def test_the_overlay_loads_and_validates(self) -> None:
        config = load_config(ROOT / "configs/trudi/ant_flat.yaml")
        self.assertEqual(config["task_id"], "Ant-Flat")
        self.assertEqual(config["terrain_family"], "flat")
        self.assertEqual(
            (
                config["contract"]["actor_observation_dim"],
                config["contract"]["critic_observation_dim"],
                config["contract"]["action_dim"],
                config["contract"]["control_frequency_hz"],
            ),
            (48, 48, 8, 60),
        )
        # Gridless task: no evaluation conditions, no monitor, explicit identity box.
        self.assertEqual(config["evaluation"]["conditions"], [])
        self.assertFalse(config["monitor_current"]["enabled"])
        self.assertNotIn("teacher", config)
        self.assertEqual(
            config["diffusion"]["action_bounds"]["c"],
            [1, 1, 1, 1, 1, 1, 1, 1],
        )
        self.assertEqual(len(config["diffusion"]["action_bounds"]["b"]), 8)
        self.assertEqual(len(config["diffusion"]["action_bounds"]["joints"]), 8)

    def test_ant_flat_has_no_noise_mode_suffixes(self) -> None:
        self.assertNotIn("Ant-Flat-Clean", TASKS)
        self.assertNotIn("Ant-Flat-Noisy", TASKS)
        self.assertEqual(TASKS["Ant-Flat"], "flat")

    def test_a_wrong_contract_on_ant_flat_is_refused(self) -> None:
        config = load_config(ROOT / "configs/trudi/ant_flat.yaml")
        for key, value in (
            ("actor_observation_dim", 285),
            ("critic_observation_dim", 300),
            ("action_dim", 29),
            ("control_frequency_hz", 50),
        ):
            with self.subTest(key=key):
                broken = copy.deepcopy(config)
                broken["contract"][key] = value
                with self.assertRaisesRegex(ValueError, "Ant-Flat"):
                    validate_config(broken)

    def test_evaluation_conditions_on_ant_flat_are_refused(self) -> None:
        config = load_config(ROOT / "configs/trudi/ant_flat.yaml")
        for conditions in (["play_headline"], ["play_headline", "training_bridge"]):
            with self.subTest(conditions=conditions):
                broken = copy.deepcopy(config)
                broken["evaluation"]["conditions"] = conditions
                with self.assertRaisesRegex(ValueError, "no terrain grid"):
                    validate_config(broken)

    def test_a_wrong_g1_contract_is_still_refused(self) -> None:
        config = load_config(ROOT / "configs/trudi/stairs.yaml")
        for key, value in (
            ("actor_observation_dim", 48),
            ("action_dim", 8),
            ("control_frequency_hz", 60),
        ):
            with self.subTest(key=key):
                broken = copy.deepcopy(config)
                broken["contract"][key] = value
                with self.assertRaisesRegex(ValueError, "Unitree-G1-Stairs"):
                    validate_config(broken)


class CampaignSharedDefaultTests(unittest.TestCase):
    """Campaign overlays in configs/campaigns/ merge onto configs/trudi/shared.yaml."""

    def test_campaign_overlay_falls_back_to_the_trudi_shared_block(self) -> None:
        overlay = ROOT / "configs/campaigns/2026-09-01-base100m-identity-stairs.yaml"
        self.assertEqual(
            default_shared_path(overlay), ROOT / "configs/trudi/shared.yaml"
        )
        self.assertEqual(
            load_config(overlay),
            load_config(overlay, ROOT / "configs/trudi/shared.yaml"),
        )

    def test_sibling_shared_block_still_wins(self) -> None:
        overlay = ROOT / "configs/trudi/stairs.yaml"
        self.assertEqual(default_shared_path(overlay), overlay.with_name("shared.yaml"))

    def test_action_matching_loader_uses_the_same_default(self) -> None:
        path = ROOT / "configs/trudi/action_matching_stairs.yaml"
        self.assertEqual(default_shared_path(path), path.with_name("shared.yaml"))
        load_action_matching_config(path)


if __name__ == "__main__":
    unittest.main()
