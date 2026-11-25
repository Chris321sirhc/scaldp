"""Contract checks for H1a single-terrain and final mixed campaign cells.

Authority: planning/handoffs/2026-11-02-h1a-names-brief.md (Step 2 rework requirement 3)
CPU contract test:
1. For every cell of every campaign env whose config declares one family
   (recipe_parameters.scope: h1a or terrain.families of length 1), the declared
   RUN_TERRAIN must equal naming.recipe_terrain(config); multi-family configs must not declare one.
2. Cells 0, 18, 36, 54 of 2026-10-18-go2-depth-h1a.env produce names with
   -stairs-, -slopes-, -rough-, -waves-; mixed cell 0 of final-mixed yields -mixed-.
"""

from __future__ import annotations

import glob
import os
from pathlib import Path
import re
import subprocess
import unittest

import yaml

from scaldp.runs.naming import recipe_terrain

ROOT = Path(__file__).resolve().parents[2]
KIT_NAMING = ROOT / "containers/kit-naming.sh"
H1A_ENV = ROOT / "containers/kit/campaigns/2026-10-18-go2-depth-h1a.env"
FINAL_MIXED_ENV = ROOT / "containers/kit/campaigns/2026-10-17-go2-depth-final-mixed.env"


def _parse_env_cells(env_path: Path) -> tuple[dict[str, str], list[int]]:
    env_vars: dict[str, str] = {}
    with env_path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if stripped.startswith("export "):
                stripped = stripped[7:]
            for match in re.finditer(r"([A-Za-z0-9_]+)=([^\s]+)", stripped):
                k, v = match.group(1), match.group(2).strip("\"'")
                env_vars[k] = v
    cell_ids = set()
    for k in env_vars:
        m = re.match(r"CELL_(\d+)_", k)
        if m:
            cell_ids.add(int(m.group(1)))
    return env_vars, sorted(cell_ids)


def _resolve_shell_cell_name(env_file: Path, cell_id: int) -> tuple[str, str | None]:
    cmd = f"""
set -euo pipefail
REPO="{ROOT}"
cd "$REPO"
export NUM_ENVS=4096
export H1A_TRUDI_KD_LAMBDA=0.01
export H1A_TRUDI_AM_LAMBDA=1.0
export H1A_GAUSSIAN_KD_LAMBDA=0.01
export H1A_GAUSSIAN_AM_LAMBDA=1.0
source "{KIT_NAMING}"
source "{env_file}"
SLURM_ARRAY_TASK_ID="{cell_id}"
per_task="CELL_{cell_id}_TASK"
per_cfg="CELL_{cell_id}_CONFIG"
per_algo="CELL_{cell_id}_RUN_ALGO"
per_seed="CELL_{cell_id}_SEED"
per_terrain="CELL_{cell_id}_RUN_TERRAIN"
TASK="${{!per_task:-$TASK}}"
CONFIG="${{!per_cfg:-$CONFIG}}"
RUN_ALGO="${{!per_algo:-$RUN_ALGO}}"
SEED="${{!per_seed:-$SEED}}"
RUN_TERRAIN="${{!per_terrain:-${{RUN_TERRAIN:-}}}}"
[ "$RUN_PURPOSE" = none ] && RUN_PURPOSE=""
[ -n "$RUN_TERRAIN" ] && export RUN_TERRAIN
RUN_NAME="$(kit_run_name "$TASK")"
printf 'TERRAIN=%s\\nNAME=%s\\n' "$RUN_TERRAIN" "$RUN_NAME"
"""
    proc = subprocess.run(
        ["bash", "-c", cmd],
        capture_output=True,
        text=True,
        check=True,
        cwd=ROOT,
    )
    lines = dict(line.split("=", 1) for line in proc.stdout.strip().splitlines() if "=" in line)
    terrain = lines.get("TERRAIN") or None
    name = lines.get("NAME", "")
    return name, terrain


class CampaignCellNamingTests(unittest.TestCase):
    def test_campaign_env_single_family_and_multi_family_contract(self) -> None:
        """Every single-family cell must declare RUN_TERRAIN equal to recipe_terrain;
        multi-family configs must not declare one."""
        env_files = sorted(Path(p) for p in glob.glob(str(ROOT / "containers/kit/campaigns/*.env")))
        single_checked = 0
        multi_checked = 0

        for env_file in env_files:
            env_vars, cell_ids = _parse_env_cells(env_file)
            default_cfg = env_vars.get("CONFIG")
            default_terrain = env_vars.get("RUN_TERRAIN")
            if not cell_ids and default_cfg:
                cell_ids = [0]
            for cid in cell_ids:
                cfg = env_vars.get(f"CELL_{cid}_CONFIG", default_cfg)
                declared_terrain = env_vars.get(f"CELL_{cid}_RUN_TERRAIN", default_terrain)
                if not cfg:
                    continue
                cfg_path = ROOT / cfg
                if not cfg_path.is_file():
                    continue
                with cfg_path.open("r", encoding="utf-8") as f:
                    data = yaml.safe_load(f)
                if not isinstance(data, dict):
                    continue

                params = data.get("recipe_parameters") or {}
                terrain_block = data.get("terrain") or {}
                fams = terrain_block.get("families")
                is_single = (params.get("scope") == "h1a") or (
                    isinstance(fams, (list, tuple)) and len(fams) == 1
                )
                is_multi = isinstance(fams, (list, tuple)) and len(fams) > 1

                if is_single:
                    expected_terrain = recipe_terrain(data)
                    self.assertIsNotNone(expected_terrain)
                    self.assertEqual(
                        declared_terrain,
                        expected_terrain,
                        f"{env_file.name} cell {cid}: declared RUN_TERRAIN={declared_terrain!r} != recipe_terrain={expected_terrain!r} ({cfg})",
                    )
                    single_checked += 1
                elif is_multi:
                    self.assertFalse(
                        declared_terrain,
                        f"{env_file.name} cell {cid}: multi-family cell must not declare RUN_TERRAIN (got {declared_terrain!r})",
                    )
                    multi_checked += 1

        self.assertGreaterEqual(single_checked, 72)
        self.assertGreaterEqual(multi_checked, 42)

    def test_h1a_cells_carry_family_token_in_run_name(self) -> None:
        cells = [
            (0, "stairs"),
            (18, "slopes"),
            (36, "rough"),
            (54, "waves"),
        ]
        for cell_id, expected_family in cells:
            with self.subTest(cell=cell_id, family=expected_family):
                name, resolved_terrain = _resolve_shell_cell_name(H1A_ENV, cell_id)
                self.assertIn(f"-{expected_family}-", name)
                self.assertEqual(resolved_terrain, expected_family)

    def test_final_mixed_cell_yields_mixed(self) -> None:
        name, resolved_terrain = _resolve_shell_cell_name(FINAL_MIXED_ENV, 0)
        self.assertIn("-mixed-", name)
        self.assertIsNone(resolved_terrain)
