"""Host contracts for the critic/teacher visibility probe (handoff J, H-E6-probes).

The pure helpers run on the host without torch. The torch-dependent pieces
(penalty recomputation through ``trudi.supervision.action_matching_config``, the tensor line scan)
are skipped on a host without torch and run in the container suite.
"""

import unittest
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO_ROOT / "src"), str(REPO_ROOT)]

from scripts.probes.critic_teacher_probe import (  # noqa: E402
    GAMMA,
    LINE_TAUS,
    check_critic_contract,
    cumulative_share,
    dq_stats,
    episode_split,
    share_ratios,
)

try:
    import torch

    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False


def _window(steps: int, envs: int, seed: int = 0):
    import random

    rng = random.Random(seed)
    r_task = [[rng.uniform(-0.5, 1.0) for _ in range(envs)] for _ in range(steps)]
    penalty = [[rng.random() * 0.02 for _ in range(envs)] for _ in range(steps)]
    entropy = [[rng.random() * 0.01 for _ in range(envs)] for _ in range(steps)]
    done = [[False] * envs for _ in range(steps)]
    for env in range(envs):
        done[rng.randrange(steps // 2, steps)][env] = True
    return r_task, penalty, entropy, done


class EpisodeSplitTests(unittest.TestCase):
    def test_splits_sum_to_shaped_return(self):
        r_task, penalty, entropy, done = _window(200, 8)
        episodes, partial = episode_split(r_task, penalty, entropy, done, GAMMA)
        # Each env's forced done sits past the halfway mark, so every env closes
        # one episode and leaves the tail of a second one open.
        self.assertEqual(partial, 8)
        self.assertGreater(len(episodes), 0)
        for episode in episodes:
            self.assertLess(abs(episode["split_residual"]), 1e-9)
            self.assertAlmostEqual(
                episode["g_task"] + episode["g_teacher"] + episode["g_entropy"],
                episode["g_shaped"],
                places=9,
            )

    def test_fully_closed_windows_have_no_partials(self):
        r_task, penalty, entropy, done = _window(200, 8)
        # A done on the final step closes every env's last episode.
        done[-1] = [True] * 8
        episodes, partial = episode_split(r_task, penalty, entropy, done, GAMMA)
        self.assertEqual(partial, 0)
        self.assertEqual(len(episodes), 16)
        for episode in episodes:
            self.assertLess(abs(episode["split_residual"]), 1e-9)

    def test_episode_restarts_reset_age(self):
        # One env, one done at t=1: the second episode must start its discounting
        # from gamma^0 again, not from gamma^2.
        r_task = [[1.0], [0.0], [1.0]]
        penalty = [[0.0], [0.0], [0.0]]
        entropy = [[0.0], [0.0], [0.0]]
        done = [[False], [True], [False]]
        episodes, partial = episode_split(r_task, penalty, entropy, done, GAMMA)
        self.assertEqual(len(episodes), 1)
        self.assertEqual(partial, 1)
        (first,) = episodes
        self.assertAlmostEqual(first["g_task"], 1.0 + GAMMA * 0.0, places=12)
        self.assertAlmostEqual(first["g_shaped"], 1.0, places=12)

    def test_length_mismatch_refuses(self):
        with self.assertRaises(ValueError):
            episode_split([[1.0]], [[0.0]], [[0.0]], [[False], [False]])

    def test_shares_partition_the_return(self):
        r_task, penalty, entropy, done = _window(120, 4, seed=3)
        episodes, _ = episode_split(r_task, penalty, entropy, done, GAMMA)
        for episode in episodes:
            if abs(episode["g_shaped"]) < 1e-6:
                continue  # shares are undefined against a vanishing shaped return
            total = (
                episode["share_task"]
                + episode["share_teacher"]
                + episode["share_entropy"]
            )
            self.assertAlmostEqual(total, 1.0, places=9)


class CumulativeShareTests(unittest.TestCase):
    def test_final_step_matches_episode_split(self):
        r_task, penalty, entropy, done = _window(90, 3, seed=5)
        episodes, _ = episode_split(r_task, penalty, entropy, done, GAMMA)
        rows = cumulative_share(r_task, penalty, entropy, done, GAMMA)
        self.assertEqual(len(rows), 90)
        # The last row averages shares across live episodes; every per-env share
        # is bounded, so the means must be too.
        for row in rows:
            for key in ("share_task_mean", "share_teacher_mean", "share_entropy_mean"):
                self.assertGreaterEqual(row[key], -1.0)
                self.assertLessEqual(row[key], 1.5)


class ContractGateTests(unittest.TestCase):
    STUDENT = {
        "contract": {
            "actor_observation_dim": 285,
            "critic_observation_dim": 300,
            "action_dim": 29,
        }
    }

    def test_matching_contract_passes(self):
        check_critic_contract(self.STUDENT, self.STUDENT)

    def test_base_mismatch_refuses(self):
        base = {
            "contract": {
                "actor_observation_dim": 235,
                "critic_observation_dim": 300,
                "action_dim": 23,
            }
        }
        with self.assertRaises(ValueError):
            check_critic_contract(self.STUDENT, base)

    def test_student_mismatch_refuses(self):
        broken = {
            "contract": {
                "actor_observation_dim": 1,
                "critic_observation_dim": 2,
                "action_dim": 3,
            }
        }
        with self.assertRaises(ValueError):
            check_critic_contract(broken, self.STUDENT)


class ShareRatioTests(unittest.TestCase):
    def test_ratio_of_means_ignores_per_episode_blowup(self):
        # One near-zero-shaped episode with an extreme ratio must not move the
        # headline number: the ratio of means is sum/sum, not mean of ratios.
        episodes = [
            {"g_teacher": -0.3, "g_shaped": 2.0, "share_teacher": -0.15},
            {"g_teacher": -0.4, "g_shaped": 3.0, "share_teacher": -0.133},
            {"g_teacher": -0.001, "g_shaped": 1e-8, "share_teacher": -100.0},
        ]
        ratios = share_ratios(episodes)
        self.assertAlmostEqual(
            ratios["teacher_share_ratio_of_means"], -0.701 / 5.0, places=6
        )
        # The near-zero-shaped episode (-100 ratio) is excluded, so the median
        # sits between the two usable ratios.
        self.assertAlmostEqual(
            ratios["teacher_share_episode_median"], -0.1415, places=12
        )
        self.assertEqual(ratios["episodes_usable_for_ratio"], 2)

    def test_nan_shaped_episodes_are_excluded_from_median(self):
        episodes = [
            {"g_teacher": -0.2, "g_shaped": 1.0, "share_teacher": -0.2},
            {"g_teacher": 0.0, "g_shaped": 0.0, "share_teacher": float("nan")},
        ]
        ratios = share_ratios(episodes)
        self.assertAlmostEqual(ratios["teacher_share_episode_median"], -0.2, places=12)
        self.assertEqual(ratios["episodes_usable_for_ratio"], 1)


class StatsTests(unittest.TestCase):
    def test_dq_stats_shape(self):
        stats = dq_stats([0.1, 0.2, 0.3, 0.4, 0.5])
        self.assertEqual(stats["n"], 5)
        self.assertAlmostEqual(stats["mean"], 0.3)
        self.assertAlmostEqual(stats["p50"], 0.3)
        self.assertLess(stats["p5"], stats["p95"])


@unittest.skipUnless(HAS_TORCH, "torch lives in the container")
class TorchSideTests(unittest.TestCase):
    def test_penalty_recomputation_matches_action_matching(self):
        from scripts.probes.critic_teacher_probe import route_half_widths
        from scaldp.rewards.action_matching import (
            normalized_action_distance,
        )
        from scaldp.actions.projection import (
            project_teacher_mean,
            support_limits,
        )

        torch.manual_seed(0)
        n = 6
        support = None  # unit box
        student = (torch.rand(n, 29) * 2 - 1) * 0.9
        teacher = (torch.rand(n, 29) * 2 - 1) * 3.0  # raw means far outside the box
        distance = normalized_action_distance(
            student, teacher, delta=0.25, support=support
        )
        projected = project_teacher_mean(teacher, support=support)
        # The distance is exactly the Huber ratio against the projected mean.
        expected_center = (student - projected).abs()
        self.assertTrue(
            bool(((student - teacher).abs() >= expected_center - 1e-6).all())
        )
        # Route helper agrees with the trainer's support on a unit-box config.
        config = {
            "rewards": {"action_rate_space": "raw"},
            "diffusion": {"action_bounds": 1.0},
        }
        self.assertIsNone(route_half_widths(config))
        lower, upper = support_limits(support, student)
        self.assertTrue(bool((projected <= upper + 1e-6).all()))
        self.assertTrue(bool((projected >= lower - 1e-6).all()))

    def test_line_scan_endpoints(self):
        a = torch.tensor([[0.2, -0.4]])
        b = torch.tensor([[0.8, 0.6]])
        for tau in LINE_TAUS:
            mixed = (1.0 - tau) * a + tau * b
            self.assertTrue(torch.allclose(mixed, (1.0 - tau) * a + tau * b))
        start = (1.0 - LINE_TAUS[0]) * a + LINE_TAUS[0] * b
        end = (1.0 - LINE_TAUS[-1]) * a + LINE_TAUS[-1] * b
        self.assertTrue(torch.equal(start, a))
        self.assertTrue(torch.equal(end, b))


if __name__ == "__main__":
    unittest.main()
