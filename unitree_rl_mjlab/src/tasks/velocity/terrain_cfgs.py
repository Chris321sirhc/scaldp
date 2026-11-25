"""Terrain configurations for the velocity task.

Ported from the karam_mjlab upstream fork (velocity/terrain_cfgs.py) to unblock the
depth-perception (`g1_perception`) family, whose env factory needs
``ISAACLAB_ROUGH_TERRAINS_CFG``. Both the IsaacLab-style rough mix and the harder
PARKOUR mix are carried verbatim so this file tracks upstream; the upstream
``__main__`` viewer demo is intentionally omitted. All referenced terrain cfg
classes are exported by our pinned ``mjlab.terrains`` (mjlab==1.2.0).
"""

import mjlab.terrains as terrain_gen
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg

PARKOUR_TERRAINS_CFG = TerrainGeneratorCfg(
  size=(8.0, 8.0),
  border_width=20.0,
  num_rows=10,
  num_cols=20,
  sub_terrains={
    "pyramid_stairs": terrain_gen.BoxPyramidStairsTerrainCfg(
      proportion=0.15,
      step_height_range=(0.05, 0.23),
      step_width=0.3,
      platform_width=3.0,
      border_width=1.0,
    ),
    "pyramid_stairs_high": terrain_gen.BoxPyramidStairsTerrainCfg(
      proportion=0.10,
      step_height_range=(0.05, 0.45),
      step_width=0.3,
      platform_width=3.0,
      border_width=1.0,
    ),
    "pyramid_stairs_inv": terrain_gen.BoxInvertedPyramidStairsTerrainCfg(
      proportion=0.10,
      step_height_range=(0.05, 0.23),
      step_width=0.3,
      platform_width=3.0,
      border_width=1.0,
    ),
    "open_stairs": terrain_gen.BoxOpenStairsTerrainCfg(
      proportion=0.10,
      step_height_range=(0.1, 0.3),
      step_width_range=(0.3, 0.7),
      platform_width=1.0,
      border_width=0.25,
    ),
    "random_stairs": terrain_gen.BoxRandomStairsTerrainCfg(
      proportion=0.10,
      step_width=0.8,
      step_height_range=(0.1, 0.35),
      platform_width=1.0,
      border_width=0.25,
    ),
    "stepping_stones": terrain_gen.BoxSteppingStonesTerrainCfg(
      proportion=0.10,
      stone_size_range=(0.4, 0.8),
      stone_distance_range=(0.2, 0.6),
      stone_height=0.2,
      stone_height_variation=0.15,
      stone_size_variation=0.2,
      displacement_range=0.1,
      floor_depth=2.0,
      platform_width=1.0,
      border_width=0.25,
    ),
    "discrete_obstacles": terrain_gen.HfDiscreteObstaclesTerrainCfg(
      proportion=0.10,
      obstacle_width_range=(0.3, 1.0),
      obstacle_height_range=(0.05, 0.35),
      num_obstacles=50,
      border_width=0.25,
    ),
    "narrow_beams": terrain_gen.BoxNarrowBeamsTerrainCfg(
      proportion=0.05,
      num_beams=12,
      beam_width_range=(0.15, 0.7),
      beam_height=0.2,
      spacing=0.8,
      platform_width=1.0,
      border_width=0.25,
      floor_depth=2.0,
    ),
    "random_spread_boxes": terrain_gen.BoxRandomSpreadTerrainCfg(
      proportion=0.05,
      num_boxes=100,
      box_width_range=(0.1, 1.0),
      box_length_range=(0.1, 2.0),
      box_height_range=(0.05, 0.3),
      platform_width=1.0,
      border_width=0.25,
    ),
    "tilted_grid": terrain_gen.BoxTiltedGridTerrainCfg(
      proportion=0.05,
      grid_width=0.8,
      tilt_range_deg=25.0,
      height_range=0.3,
      platform_width=1.0,
      border_width=0.25,
      floor_depth=2.0,
    ),
    "perlin_noise": terrain_gen.HfPerlinNoiseTerrainCfg(
      proportion=0.05,
      height_range=(0.0, 1.2),
      octaves=4,
      persistence=0.3,
      lacunarity=2.0,
      scale=10.0,
      horizontal_scale=0.1,
      border_width=0.50,
    ),
    "hf_pyramid_slope_inv": terrain_gen.HfPyramidSlopedTerrainCfg(
      proportion=0.05,
      slope_range=(0.0, 1.2),
      platform_width=2.0,
      border_width=0.25,
      inverted=True,
    ),
  },
  add_lights=True,
)


ISAACLAB_ROUGH_TERRAINS_CFG = TerrainGeneratorCfg(
  size=(8.0, 8.0),
  border_width=20.0,
  num_rows=10,
  num_cols=20,
  sub_terrains={
    "pyramid_stairs": terrain_gen.BoxPyramidStairsTerrainCfg(
      proportion=0.2,
      step_height_range=(0.05, 0.23),
      step_width=0.3,
      platform_width=3.0,
      border_width=1.0,
    ),
    "pyramid_stairs_inv": terrain_gen.BoxInvertedPyramidStairsTerrainCfg(
      proportion=0.2,
      step_height_range=(0.05, 0.23),
      step_width=0.3,
      platform_width=3.0,
      border_width=1.0,
    ),
    "boxes": terrain_gen.BoxRandomGridTerrainCfg(
      proportion=0.2,
      grid_width=0.45,
      grid_height_range=(0.05, 0.2),
      platform_width=2.0,
    ),
    "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
      proportion=0.2,
      noise_range=(0.02, 0.10),
      noise_step=0.02,
      border_width=0.25,
    ),
    "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
      proportion=0.1,
      slope_range=(0.0, 0.4),
      platform_width=2.0,
      border_width=0.25,
    ),
    "hf_pyramid_slope_inv": terrain_gen.HfPyramidSlopedTerrainCfg(
      proportion=0.1,
      slope_range=(0.0, 0.4),
      platform_width=2.0,
      border_width=0.25,
      inverted=True,
    ),
  },
  add_lights=True,
)
