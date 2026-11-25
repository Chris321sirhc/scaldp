"""Exact run-table selection and pair process isolation contracts."""

import json

import pandas as pd
import pytest
import torch

from scripts import view
from scaldp.analysis.results.synthetic import synthetic_frames
from scaldp.playback.selection import pair_arguments
from scripts.playback_source import resolve_run_ids


@pytest.fixture
def run_table(tmp_path):
    frames = synthetic_frames()
    runs = frames["runs"].iloc[:2].copy()
    for index in runs.index:
        directory = tmp_path / str(index)
        directory.mkdir()
        torch.save(
            {"actor": {}, "resolved_config": {"task_id": "Ant-Flat"}},
            directory / "model_1.pt",
        )
        runs.loc[index, "run_dir"] = str(directory)
    frames["runs"] = runs
    path = tmp_path / "runs.pkl"
    pd.to_pickle(frames, path)
    return path, frames


def test_run_id_describe_uses_explicit_table_over_environment(run_table, monkeypatch, capsys):
    path, frames = run_table
    monkeypatch.setenv("SCALDP_RUN_TABLE", "/missing.pkl")
    row = frames["runs"].iloc[0]
    view.main(["--run-id", row.run_id, "--run-table", str(path), "--describe"])
    described = json.loads(capsys.readouterr().out)
    assert described["checkpoint"] == row.run_dir + "/model_1.pt"
    assert described["task_id"] == "Ant-Flat"  # records, not table task metadata


def test_run_id_uses_results_environment(run_table, monkeypatch):
    path, frames = run_table
    monkeypatch.setenv("SCALDP_RUN_TABLE", str(path))
    row = frames["runs"].iloc[1]
    assert resolve_run_ids([row.run_id]) == [row.run_dir]


def test_unknown_id_refuses_instead_of_prefix_matching(run_table):
    path, frames = run_table
    with pytest.raises(ValueError, match="unknown run-table id"):
        resolve_run_ids([frames["runs"].iloc[0].run_id[:-1]], path)


def test_ambiguous_id_refuses_even_when_directory_matches(run_table):
    path, frames = run_table
    frames["runs"] = pd.concat([frames["runs"], frames["runs"].iloc[:1]])
    pd.to_pickle(frames, path)
    with pytest.raises(ValueError, match="ambiguous run-table id"):
        resolve_run_ids([frames["runs"].iloc[0].run_id], path)


@pytest.mark.parametrize("port", [8100, 65534])
def test_pair_ports_and_sources_are_independent_without_mutating_parent(run_table, port):
    path, frames = run_table
    ids = frames["runs"].run_id.tolist()
    args = view.build_parser().parse_args(
        ["--pair", *ids, "--run-table", str(path), "--port", str(port),
         "--terrain-family", "waves", "--terrain-row", "4"]
    )
    children = pair_arguments(args, resolve_run_ids(ids, path))
    assert [child.port for _, child in children] == [port, port + 1]
    assert [child.run for _, child in children] == frames["runs"].run_dir.tolist()
    assert all(child.pair is None and child.run_id is None for _, child in children)
    assert all(child.terrain_row == 4 and child.terrain_family == "waves" for _, child in children)
    assert args.pair == ids and args.run is None and args.port == port


@pytest.mark.parametrize("port", [0, 65535])
def test_pair_port_range_refuses_before_launch(port):
    args = view.build_parser().parse_args(["--pair", "a", "b", "--port", str(port)])
    with pytest.raises(ValueError, match="base --port"):
        pair_arguments(args, ["/a", "/b"])
