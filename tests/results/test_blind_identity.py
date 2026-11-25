"""Campaign actor identities come from saved contracts, never run basenames."""
import json
from types import SimpleNamespace

import pytest
import yaml

from scaldp.reporting.thesis import run_table_inputs, runs_manifest


def _admit(tmp_path, monkeypatch, config):
    (tmp_path / "resolved_config.yaml").write_text(yaml.safe_dump(config))
    (tmp_path / "run_identity.json").write_text(json.dumps({"baseline_config": config}))
    monkeypatch.setattr(runs_manifest, "build", lambda *a, **k: SimpleNamespace(
        runs=[SimpleNamespace(record={}, run_dir=tmp_path, notes=[])], excluded=[]))
    return run_table_inputs.campaign_records(tmp_path, [])[0][0]["run_table"]


def test_blind_identity_admitted(tmp_path, monkeypatch):
    config = {"contract": {"actor_inputs": ["proprio"], "actor_reads_camera": False},
              "observations": {"inputs": {"actor": ["proprio"]},
                               "streams": {"proprio": {"group": "actor"}}}}
    meta = _admit(tmp_path, monkeypatch, config)
    assert (meta["observation_profile"], meta["inputs_ablation"], meta["cohort"]) == (
        "blind", "blind", "ablation-blind")


def test_depth_identity_unchanged(tmp_path, monkeypatch):
    meta = _admit(tmp_path, monkeypatch, {"contract": {
        "observation_schema_version": 2, "camera_shape": [1, 58, 87]}})
    assert meta == dict(robot="go2", family=None, observation_profile="depth", site=None,
                        cohort="final-42", train_terrain="mixed", inputs_ablation="none",
                        spawn_regime="default")


@pytest.mark.parametrize("contract", [{}, {"actor_reads_camera": False},
    {"actor_inputs": ["proprio"], "camera_shape": [1, 58, 87], "observation_schema_version": 2}])
def test_missing_actor_identity_refused(tmp_path, monkeypatch, contract):
    with pytest.raises(ValueError, match="actor input identity"):
        _admit(tmp_path, monkeypatch, {"contract": contract})
