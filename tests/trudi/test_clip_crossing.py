import unittest
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
from scaldp.media.crossing import (
    capture_clock,
    crossing_route,
    crossing_evidence,
    slope_spawn,
)


class CrossingTests(unittest.TestCase):
    def test_clock_real_time_and_rounding(self):
        for dt, requested in [(0.02, 30), (0.02, 25), (0.01, 30), (0.02, 60)]:
            c = capture_clock(10, dt, requested)
            self.assertAlmostEqual(c["frames"] / c["fps"], c["seconds"])
            self.assertLessEqual(abs(c["seconds"] - 10), 1 / c["fps"])
            self.assertEqual(c["steps"], c["frames"] * c["stride"])
        self.assertEqual(capture_clock(10, 0.02, 30)["fps"], 25)
        for bad in (0, -1, float("nan")):
            with self.assertRaises(ValueError):
                capture_clock(bad, 0.02, 30)

    @unittest.skipUnless(
        shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg/ffprobe required"
    )
    def test_encoded_duration_matches_simulation_clock(self):
        clock = capture_clock(1.03, 0.02, 30)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "clock.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    f"color=size=64x64:rate={clock['fps']}",
                    "-frames:v",
                    str(clock["frames"]),
                    str(path),
                ],
                check=True,
            )
            result = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "json",
                    str(path),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            duration = float(json.loads(result.stdout)["format"]["duration"])
            self.assertLessEqual(abs(duration - clock["seconds"]), 1 / clock["fps"])

    def test_slope_pose_preserves_foot_clearance_in_the_local_plane(self):
        for gradient in (0, 0.65, -0.65):
            pose = slope_spawn(0.35, 2, 0.32, gradient)
            # Transform neutral feet at x=+-0.2,z=-height to world; both
            # should lie on the slope instead of the uphill foot intersecting it.
            pitch = pose["pitch"]
            root_z = 2 + 0.32 + pose["z"]
            for foot_x in (-0.2, 0.2):
                x = math.cos(pitch) * foot_x - math.sin(pitch) * 0.32
                z = root_z - math.sin(pitch) * foot_x - math.cos(pitch) * 0.32
                self.assertAlmostEqual(z, 0.35 + gradient * x)
        with self.assertRaises(ValueError):
            slope_spawn(0, 0, 0, 0.65)

    def test_stairs_approach_and_three_edges(self):
        route = crossing_route(
            "stairs", NS(border_width=1, step_width=0.3, platform_width=3), (8, 8)
        )
        self.assertEqual(route["start_xy"], [-2.85, 0])
        self.assertEqual(len(route["step_edges_x"]), 6)
        self.assertAlmostEqual(route["target_x"], -2.0)

        def point(x, y=0):
            return dict(tile_x=x, tile_y=y, root_z=0.3)

        self.assertFalse(
            crossing_evidence(route, [point(-2.85), point(-2.5)])["crosses"]
        )
        with self.assertRaises(ValueError):
            crossing_evidence(route, [point(0), point(1)])
        result = crossing_evidence(route, [point(-2.85), point(-1.99)])
        self.assertTrue(result["crosses"])
        self.assertEqual(result["step_edges_crossed"], 3)
        self.assertFalse(
            crossing_evidence(route, [point(-2.85), point(-3, 2), point(0)])["crosses"]
        )

    def test_slope_face_ends_at_bilinear_clipping_boundary(self):
        route = crossing_route(
            "slopes",
            NS(border_width=0.25, horizontal_scale=0.1, platform_width=2),
            (8, 8),
        )
        self.assertAlmostEqual(route["target_x"], -3.75 + 0.1 * 28**2 / 38 + 0.15)
        self.assertLess(route["start_xy"][0], route["target_x"])

    def test_inverted_slope_starts_level_on_the_flat_bottom_platform(self):
        terrain = NS(
            border_width=0.25, horizontal_scale=0.1, platform_width=2, inverted=True
        )
        route = crossing_route("slopes", terrain, (8, 8))
        face = 3.75 - 0.1 * 28**2 / 38
        self.assertTrue(route["level_platform_start"])
        self.assertAlmostEqual(route["start_xy"][0], face - 0.5)
        self.assertLess(route["start_xy"][0] + 0.2, face)
        self.assertAlmostEqual(route["target_x"], 3.25)
        self.assertGreater(route["target_x"], face)

    def test_rough_and_wave_routes_fit_and_cover_obstacle(self):
        rough = crossing_route("rough", NS(border_width=0), (8, 8))
        wave = crossing_route(
            "waves", NS(border_width=0.25, horizontal_scale=0.1, num_waves=4), (8, 8)
        )
        self.assertEqual(rough["target_x"] - rough["start_xy"][0], 3)
        self.assertAlmostEqual(wave["target_x"] - wave["start_xy"][0], 1.9)
        self.assertGreater(wave["start_xy"][0], -4)
        with self.assertRaises(ValueError):
            crossing_route("unknown", NS(), (8, 8))


if __name__ == "__main__":
    unittest.main()
