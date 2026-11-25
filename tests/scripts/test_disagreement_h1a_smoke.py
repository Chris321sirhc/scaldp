"""The bounded collector smoke retains the admitted H1a recipe contracts."""
import importlib.util
from pathlib import Path
import json
from scaldp.config import load_config, enforce_scope_env_counts, require_recipe_launch_parameters


def test_smoke_overlay_resolves_h1a_forward_teacher_contract(tmp_path):
    root = Path(__file__).resolve().parents[2]
    module_spec = importlib.util.spec_from_file_location("h1a_smoke", root / "scripts/probes/smoke_disagreement_h1a.py")
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    recipe = root / "configs/trudi/h1a_go2_depth_rough_gaussian_kd_selected.yaml"
    (tmp_path / "shared.yaml").symlink_to(root / "configs/trudi/shared.yaml")
    (tmp_path / "recipe.yaml").symlink_to(recipe)
    overlay = tmp_path / "smoke.yaml"
    overlay.write_text(json.dumps(module.smoke_overlay(recipe)))
    config = load_config(overlay)
    enforce_scope_env_counts(config, 2048)
    require_recipe_launch_parameters(config)
    assert config["terrain"]["families"] == ["rough"]
    assert config["contract"]["teacher_kind"] == "fwdscan_actor"
    assert config["contract"]["teacher_observation_dim"] == 388
    assert config["training"]["total_transitions"] == 2 * 2048 * config["training"]["rollout_steps"]


def test_generated_training_directory_passes_run_identity_admission(tmp_path, monkeypatch):
    from scaldp.runs.identity import prepare_run
    root = Path(__file__).resolve().parents[2]
    module_spec = importlib.util.spec_from_file_location("h1a_smoke", root / "scripts/probes/smoke_disagreement_h1a.py")
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setenv("RUN_PURPOSE", "smoke")
    command, directory = module.student_command(root, tmp_path / "overlay.yaml", tmp_path)
    name = command[command.index("--run-name") + 1]
    assert command[command.index("--run-dir") + 1] == str(directory)
    assert ".smoke.trudi-base-rough-" in name
    identity = prepare_run(directory, {"training": {"total_transitions": 16384}}, requested_name=name)
    assert identity["checkpoint"] is None
