"""The real CLI routes recorded sources without starting Viser for description."""

import json

import pytest
import torch

from scripts import view


def test_describe_derives_ant_and_exposes_capability_limits(tmp_path, capsys):
    checkpoint = tmp_path / "model_10.pt"
    torch.save(
        {
            "actor": {},
            "profile": "canonical_reverse_base",
            "format_version": 3,
            "resolved_config": {"task_id": "Ant-Flat", "contract": {"action_dim": 8}},
        },
        checkpoint,
    )
    view.main(["--checkpoint", str(checkpoint), "--describe"])
    result = json.loads(capsys.readouterr().out)
    assert result["robot"] == "ant"
    assert result["loader"] == "ctrudi"
    assert result["registry"]["family"] == "trudi"
    assert result["command_controls"] is False
    assert result["terrain_controls"] is False


@pytest.mark.parametrize(
    "extra",
    [
        ["--family", "ppo"],
        ["--download"],
        ["--clip", "1"],
        ["--terrain-level", "4"],
        ["--num-envs", "4"],
    ],
)
def test_unsupported_source_flag_combinations_refuse_before_loading(extra):
    with pytest.raises(SystemExit):
        view.main(["--checkpoint", "/missing.pt", *extra])


def test_profile_conflict_refuses(tmp_path):
    checkpoint = tmp_path / "model_1.pt"
    torch.save(
        {
            "actor": {},
            "profile": "canonical_reverse_base",
            "resolved_config": {"task_id": "Ant-Flat"},
        },
        checkpoint,
    )
    with pytest.raises(ValueError, match="profile"):
        view.main(
            [
                "--checkpoint",
                str(checkpoint),
                "--describe",
                "--profile",
                "forward_trajectory_kl_base",
            ]
        )


def test_initial_terrain_selection_is_visible_in_controls():
    from scaldp.playback.tiles import TileChooser
    from tests.trudi.test_viewer_tiles import FakeGui, fake_terrain, COLUMN_MAP, ROWS

    gui = FakeGui()
    chooser = TileChooser(gui, fake_terrain(), COLUMN_MAP, ROWS, family="waves", row=4)
    assert gui.controls["Reset family"].value == "waves"
    assert gui.controls["Reset row"].value == "4"
    assert chooser.before_reset()[0] == 4


def test_wandb_download_uses_read_api_and_resolves_recorded_checkpoint(
    tmp_path, monkeypatch, capsys
):
    import io
    import sys
    from types import SimpleNamespace

    checkpoint_bytes = io.BytesIO()
    torch.save(
        {"actor": {}, "resolved_config": {"task_id": "Ant-Flat"}}, checkpoint_bytes
    )
    contents = {
        "model_2.pt": checkpoint_bytes.getvalue(),
        "model_12.pt": checkpoint_bytes.getvalue(),
        "run_identity.json": json.dumps(
            {"wandb_run_id": "abc123", "baseline_config": {"task_id": "Ant-Flat"}}
        ).encode(),
    }
    downloads = []

    class File:
        def __init__(self, name):
            self.name = name

        def download(self, root, **kwargs):
            target = __import__("pathlib").Path(root) / self.name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(contents[self.name])
            downloads.append(self.name)

    def run(identity):
        assert identity == "entity/project/abc123"
        return SimpleNamespace(files=lambda: [File(name) for name in contents])

    monkeypatch.setitem(
        sys.modules, "wandb", SimpleNamespace(Api=lambda: SimpleNamespace(run=run))
    )
    view.main(
        [
            "--wandb-run",
            "entity/project/abc123",
            "--download",
            "--cache",
            str(tmp_path),
            "--describe",
        ]
    )
    result = json.loads(capsys.readouterr().out)
    assert result["run_id"] == "abc123"
    assert result["checkpoint"].endswith("model_12.pt")
    assert downloads == ["run_identity.json", "model_12.pt"]
