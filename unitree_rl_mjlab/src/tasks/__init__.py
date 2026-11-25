from mjlab.utils.lab_api.tasks.importer import import_packages

# The `g1_perception` depth-vision family (upstream karam) is now enabled: its
# `unitree_g1_isaaclab_rough_env_cfg` dependency is ported (see
# src/tasks/velocity/{terrain_cfgs.py,config/g1/env_cfgs.py}). Registers
# `Unitree-G1-Perception` + the distillation/collection env.
_BLACKLIST_PKGS = ["utils", ".mdp"]

import_packages(__name__, _BLACKLIST_PKGS)
