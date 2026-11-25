"""Post-hoc clip planning: tile choice, paths, keys and the one-tile snapshot."""

import unittest
from pathlib import Path

from scaldp.media import posthoc
from scaldp.training_eval.monitor import select_training_current_terrain


class PosthocPlanTests(unittest.TestCase):
    def test_rows_spread_and_single_clip_sits_mid_grid(self):
        self.assertEqual(posthoc.tile_rows(1), [5])
        self.assertEqual(posthoc.tile_rows(2), [0, 9])
        self.assertEqual(posthoc.tile_rows(3), [0, 4, 9])
        with self.assertRaises(ValueError):
            posthoc.tile_rows(0)

    def test_plan_covers_each_family_and_cycles_columns(self):
        columns = {"stairs": (0, 1), "slopes": (5,), "rough": (9,), "waves": (14, 15)}
        plan = posthoc.plan_tiles(columns, posthoc.TERRAIN_FAMILIES, 3)
        self.assertEqual(len(plan), 12)
        stairs = [t for t in plan if t["family"] == "stairs"]
        self.assertEqual([t["column"] for t in stairs], [0, 1, 0])
        self.assertEqual([t["row"] for t in stairs], [0, 4, 9])
        with self.assertRaises(ValueError):
            posthoc.plan_tiles({"stairs": (0,)}, ["rough"], 1)

    def test_keys_and_paths_follow_the_authority(self):
        tile = {"family": "waves", "row": 5, "column": 14}
        self.assertEqual(posthoc.clip_key(False), "media/clip")
        self.assertEqual(posthoc.clip_key(True), "media/clip_perturbed")
        self.assertEqual(
            posthoc.clip_path(Path("run"), tile, 150000000, True),
            Path("run/videos/clip_perturbed_posthoc_waves_150000000_r5c14.mp4"),
        )

    def test_teacher_clips_are_named_apart_and_land_in_out_dir(self):
        tile = {"family": "stairs", "row": 5, "column": 0}
        self.assertEqual(
            posthoc.clip_path(Path("run"), tile, 150208512, False, "ppo", Path("renders")),
            Path("renders/clip_teacher_posthoc_stairs_150208512_r5c0.mp4"),
        )
        self.assertEqual(posthoc.PRODUCERS, ("student", "ppo"))

    def test_teacher_config_enables_only_the_forward_scan_group(self):
        config = {"contract": {"teacher_kind": "actor_camera", "action_dim": 12}, "seed": 0}
        paired = posthoc.teacher_config(config)
        self.assertEqual(paired["contract"], {"teacher_kind": "fwdscan_actor", "action_dim": 12})
        self.assertEqual(config["contract"]["teacher_kind"], "actor_camera")

    def test_producer_and_teacher_must_agree(self):
        with self.assertRaises(ValueError):
            posthoc.render_posthoc_clips(Path("c"), Path("r"), device="cpu", producer="ppo")
        with self.assertRaises(ValueError):
            posthoc.render_posthoc_clips(Path("c"), Path("r"), device="cpu", producer="nope")

    def test_teacher_clips_never_upload(self):
        records = [{"status": "ok", "producer": "ppo", "path": "x.mp4", "key": posthoc.TEACHER_CLIP_LABEL}]
        with self.assertRaises(ValueError):
            posthoc.upload_clips(records, Path("r"), project="p", wandb_run_id="i", transitions=1, config={})

    def test_snapshot_selects_exactly_the_requested_tile(self):
        selected = select_training_current_terrain(posthoc.tile_snapshot(7, 13))
        self.assertEqual((selected["row"], selected["column"]), (7, 13))
        self.assertEqual(selected["live_count"], 1)


if __name__ == "__main__":
    unittest.main()


def _student_reset_loop_sidecar(episodes: int) -> dict:
    """The H-E148 slopes sidecar's shape: every step a terminal event, then a reset event."""
    events = []
    for episode in range(1, episodes):
        events.append({"episode": episode, "event": "terminated", "kind": "terminated", "step": episode})
        events.append({"episode": episode + 1, "event": "reset", "kind": "reset", "step": episode})
    return {"media_key": posthoc.CLIP_KEY, "episode_count": episodes, "termination_events": events}


class ClipEpisodeCheckTests(unittest.TestCase):
    """H-E153: clips that reset every step passed verify_clips as clean."""

    def test_student_clip_that_resets_every_step_is_rejected(self):
        problems = posthoc.clip_episode_problems(_student_reset_loop_sidecar(501))
        self.assertIn("501 episodes in one clip (at most 1)", problems)
        self.assertIn("500 episode(s) ended on their first step", problems)

    def test_teacher_clip_that_resets_every_step_is_rejected(self):
        sidecar = {
            "episodes": 501,
            "termination_events": [
                {"episode": step, "step": step, "status": "TERMINATED"} for step in range(1, 501)
            ],
        }
        problems = posthoc.clip_episode_problems(sidecar)
        self.assertEqual(len(problems), 2)

    def test_single_step_one_termination_is_rejected_on_its_own(self):
        sidecar = {"episode_count": 2, "termination_events": [{"kind": "terminated", "step": 1}]}
        self.assertEqual(
            posthoc.clip_episode_problems(sidecar, max_episodes=2),
            ["1 episode(s) ended on their first step"],
        )

    def test_one_walking_episode_passes(self):
        self.assertEqual(
            posthoc.clip_episode_problems({"episode_count": 1, "termination_events": []}), []
        )
        self.assertEqual(posthoc.clip_episode_problems({"episodes": 1}), [])

    def test_a_real_fall_passes_when_the_caller_allows_two_episodes(self):
        sidecar = {
            "episode_count": 2,
            "termination_events": [
                {"kind": "fall", "event": "fall", "step": 180},
                {"kind": "reset", "event": "reset", "step": 180},
            ],
        }
        self.assertEqual(posthoc.clip_episode_problems(sidecar, max_episodes=2), [])
        self.assertEqual(
            posthoc.clip_episode_problems(sidecar), ["2 episodes in one clip (at most 1)"]
        )

    def test_verify_clips_reads_the_sidecar_and_fails_the_reset_loop(self):
        import json
        import tempfile

        import imageio.v2 as imageio
        import numpy as np

        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as directory:
            records = []
            for family, sidecar in (
                ("stairs", {"media_key": posthoc.CLIP_KEY, "episode_count": 1, "termination_events": []}),
                ("slopes", _student_reset_loop_sidecar(501)),
            ):
                path = Path(directory) / f"{family}.mp4"
                with imageio.get_writer(path, fps=30, macro_block_size=1) as writer:
                    for _ in range(3):
                        writer.append_data(rng.integers(0, 255, (32, 32, 3), dtype=np.uint8))
                path.with_suffix(".metadata.json").write_text(json.dumps(sidecar))
                records.append(
                    {"family": family, "row": 5, "column": 0, "status": "ok",
                     "path": str(path), "key": posthoc.CLIP_KEY, "producer": "student"}
                )
            manifest = Path(directory) / "manifest.json"
            manifest.write_text(json.dumps({"records": records}))
            problems = posthoc.verify_clips(manifest)
        self.assertTrue(problems)
        self.assertTrue(all(problem.startswith("slopes r5c0: ") for problem in problems))
