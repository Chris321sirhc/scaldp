"""Reset-tile choice for the routed TruDi viewer (brief BR): choice -> tile -> origin."""

from types import SimpleNamespace
import random
import unittest

import torch

from scripts.viewers.tiles import (
    RANDOM,
    TileChooser,
    TileResetEnv,
    choose_tile,
    family_columns,
    place_env_on_tile,
)
from scaldp.envs.terrain import build_column_map, tile_from_world_position

ROWS, COLS, SIZE = 10, 20, 8.0
# The KD run's uniform allocation (canda-investigate report §1): stairs 0-4,
# slopes 5-9, rough 10-14, waves 15-19.
SUB_TERRAINS = {
    "pyramid_stairs": 3,
    "pyramid_stairs_inv": 2,
    "hf_pyramid_slope": 3,
    "hf_pyramid_slope_inv": 2,
    "random_rough": 5,
    "wave_terrain": 5,
}
COLUMN_MAP = build_column_map(SUB_TERRAINS, COLS)


def grid_origins():
    # Tile centres of the centred generator grid, plus a per-row height.
    rows = torch.arange(ROWS, dtype=torch.float)
    cols = torch.arange(COLS, dtype=torch.float)
    origins = torch.zeros(ROWS, COLS, 3)
    origins[..., 0] = (rows[:, None] + 0.5) * SIZE - ROWS * SIZE / 2
    origins[..., 1] = (cols[None, :] + 0.5) * SIZE - COLS * SIZE / 2
    origins[..., 2] = 0.05 * rows[:, None]
    return origins


def fake_terrain():
    # What mjlab's one-env build leaves: column 0, a row in 0..2.
    origins = grid_origins()
    return SimpleNamespace(
        terrain_origins=origins,
        terrain_levels=torch.tensor([1]),
        terrain_types=torch.tensor([0]),
        env_origins=origins[1, 0].clone()[None],
    )


class FakeControl:
    def __init__(self, value):
        self.value = value

    def on_update(self, callback):
        self.callback = callback
        return callback

    def select(self, value):
        self.value = value
        self.callback(SimpleNamespace(target=self))


class FakeGui:
    def __init__(self):
        self.controls = {}

    def add_dropdown(self, label, *, options, initial_value):
        self.controls[label] = FakeControl(initial_value)
        self.controls[label].options = options
        return self.controls[label]

    def add_markdown(self, content):
        self.readout = SimpleNamespace(content=content)
        return self.readout


class TileChoiceTests(unittest.TestCase):
    def test_family_columns_match_the_run_map(self):
        self.assertEqual(
            family_columns(COLUMN_MAP),
            {
                "stairs": (0, 1, 2, 3, 4),
                "slopes": (5, 6, 7, 8, 9),
                "rough": (10, 11, 12, 13, 14),
                "waves": (15, 16, 17, 18, 19),
            },
        )

    def test_family_and_row_land_on_that_tile(self):
        rng = random.Random(0)
        for family, columns in family_columns(COLUMN_MAP).items():
            for row in (0, 9):
                with self.subTest(family=family, row=row):
                    terrain = fake_terrain()
                    tile_row, column = choose_tile(COLUMN_MAP, ROWS, family, row, rng)
                    self.assertEqual(tile_row, row)
                    self.assertIn(column, columns)
                    origin = place_env_on_tile(terrain, tile_row, column)
                    self.assertTrue(torch.equal(terrain.env_origins[0], origin))
                    self.assertEqual(int(terrain.terrain_levels[0]), row)
                    self.assertEqual(int(terrain.terrain_types[0]), column)
                    tile = tile_from_world_position(
                        float(origin[0]),
                        float(origin[1]),
                        num_rows=ROWS,
                        num_cols=COLS,
                        size_x=SIZE,
                        size_y=SIZE,
                    )
                    self.assertEqual((tile.row, tile.col), (row, column))
                    self.assertEqual(COLUMN_MAP[column].family, family)

    def test_random_covers_every_family_and_row(self):
        rng = random.Random(1)
        draws = [choose_tile(COLUMN_MAP, ROWS, RANDOM, RANDOM, rng) for _ in range(400)]
        self.assertEqual(
            {COLUMN_MAP[col].family for _, col in draws},
            {"stairs", "slopes", "rough", "waves"},
        )
        self.assertEqual({row for row, _ in draws}, set(range(ROWS)))
        self.assertGreater(len(set(draws)), 50)

    def test_bad_choices_fail(self):
        with self.assertRaises(ValueError):
            choose_tile(COLUMN_MAP, ROWS, "flat", 0)
        with self.assertRaises(ValueError):
            choose_tile(COLUMN_MAP, ROWS, "stairs", 10)
        with self.assertRaises(RuntimeError):
            place_env_on_tile(SimpleNamespace(terrain_origins=None), 0, 0)


class ResetProxyTests(unittest.TestCase):
    def test_gui_choice_drives_the_next_reset(self):
        gui, terrain = FakeGui(), fake_terrain()
        chooser = TileChooser(gui, terrain, COLUMN_MAP, ROWS, rng=random.Random(2))
        self.assertEqual(
            gui.controls["Reset family"].options,
            (RANDOM, "stairs", "slopes", "rough", "waves"),
        )
        self.assertEqual(gui.controls["Reset row"].options[:2], (RANDOM, "0"))
        seen = []

        class Env:
            num_envs = 1

            def reset(self):
                seen.append(terrain.env_origins[0].clone())
                return "obs"

        env = TileResetEnv(Env(), chooser, lambda: seen[-1].tolist())
        gui.controls["Reset family"].select("waves")
        gui.controls["Reset row"].select("9")
        self.assertEqual(env.reset(), "obs")
        row, column = chooser.last_tile
        self.assertEqual(row, 9)
        self.assertIn(column, range(15, 20))
        # The origin was written before the wrapped reset ran.
        self.assertTrue(torch.equal(seen[-1], terrain.terrain_origins[9, column]))
        self.assertIn("family `waves`, sub-terrain `wave_terrain`", gui.readout.content)
        self.assertIn(f"row 9, column {column}", gui.readout.content)
        self.assertEqual(env.num_envs, 1)

        gui.controls["Reset row"].select(RANDOM)
        gui.controls["Reset family"].select(RANDOM)
        tiles = set()
        for _ in range(60):
            env.reset()
            tiles.add(chooser.last_tile)
        # A plain reset no longer repeats the tile.
        self.assertGreater(len(tiles), 20)


if __name__ == "__main__":
    unittest.main()
