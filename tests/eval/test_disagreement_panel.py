"""Raw panel writer and first-episode collection contracts without a simulator."""

from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from scaldp.eval.diagnostics.disagreement_metrics import mean_pairwise_box_rms
from scaldp.eval.diagnostics.disagreement_panel import PanelWriter, validate_records
from scaldp.eval.diagnostics.collect_disagreement import collect_batch, teacher_inputs
from scaldp.eval.interfaces import ObservationBatch


def metadata(kind="headline"):
    return dict(
        panel_id="tiny",
        panel_kind=kind,
        families=["stairs", "slopes", "rough", "waves"],
        action_center=[0.0] * 12,
        action_half_range=[1.0] * 12,
        projection_delta=0.01,
        joint_order=[f"j{i}" for i in range(12)],
        sources={},
        observation_dim=388,
        condition={},
        suite={},
        controller={},
        cell_id="cell" if kind == "student" else None,
        seed=0 if kind == "student" else None,
    )


def records(n=2):
    return dict(
        state_id=np.arange(n),
        episode_id=np.arange(n),
        episode_step=np.zeros(n, dtype=int),
        env_id=np.arange(n),
        family_index=np.arange(n),
        row=np.zeros(n, dtype=int),
        column=np.arange(n),
        valid=np.ones(n, dtype=bool),
        observations=np.zeros((n, 388), dtype=np.float32),
        expert_actions=np.zeros((n, 4, 12), dtype=np.float32),
    )


def test_six_unordered_pairs_and_projection():
    actions = torch.tensor([0.0, 1.0, 2.0, -2.0]).view(1, 4, 1).expand(1, 4, 12)
    value = mean_pairwise_box_rms(actions, [0.0] * 12, [1.0] * 12, 0.1)
    assert value.item() == pytest.approx((0.9 + 0.9 + 0.9 + 0 + 1.8 + 1.8) / 6)
    with pytest.raises(ValueError):
        mean_pairwise_box_rms(actions, [0.0] * 12, [0.0] * 12, 0.1)


def test_writer_preserves_raw_actions_and_ids(tmp_path):
    writer = PanelWriter(tmp_path / "panel", metadata())
    raw = records()
    raw["expert_actions"][0, 0] = 50
    writer.append(raw)
    with pytest.raises(ValueError, match="sequential"):
        writer.append(raw)
    report = writer.finish()
    assert report["state"] == "complete"
    assert report["summary"][0]["mean_pairwise_box_rms"] == pytest.approx(0.495)
    with np.load(writer.path / report["chunks"][0]["path"]) as saved:
        assert saved["expert_actions"][0, 0, 0] == 50
    with pytest.raises(FileExistsError):
        PanelWriter(writer.path, metadata())


def test_schema_rejects_bad_shapes_and_nonfinite():
    raw = records()
    raw["observations"] = np.zeros((2, 47))
    with pytest.raises(ValueError, match="388"):
        validate_records(raw, metadata()["families"], 12, 388)
    raw = records()
    raw["expert_actions"][0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        validate_records(raw, metadata()["families"], 12, 388)


def test_student_requires_metadata_and_action(tmp_path):
    writer = PanelWriter(tmp_path / "student", metadata("student"))
    with pytest.raises(ValueError, match="presence"):
        writer.append(records())
    raw = records()
    raw["student_actions"] = np.zeros((2, 12), dtype=np.float32)
    writer.append(raw)
    assert writer.finish()["panel_kind"] == "student"


def test_depth_input_refuses_camera_bridge():
    runtime = NS(task_spec=NS(camera_shape=(1, 58, 87)))
    description = NS(
        observation={"profile": "scan", "groups": {"actor": [388]}}
    )
    with pytest.raises(ValueError, match="no camera/critic bridge"):
        teacher_inputs(runtime, None, description)


def test_historical_scan_input_uses_source_metadata_width():
    scan = torch.full((2, 234), 2.0)
    runtime = NS(num_envs=2, task_spec=NS(camera_shape=None))
    observation = NS(groups={"actor": scan})
    description = NS(
        observation={"profile": "scan", "groups": {"actor": [234]}}
    )
    assert torch.equal(teacher_inputs(runtime, observation, description), scan)


def test_depth_input_uses_forward_provider_metadata_not_critic():
    signature = {"profile": "scan", "groups": {"actor": [388]}}
    scan = torch.full((2, 388), 3.0)
    runtime = NS(
        num_envs=2,
        task_spec=NS(camera_shape=(1, 58, 87)),
        diagnostic_teacher_observation=lambda: (signature, scan),
    )
    observation = NS(
        groups={
            "actor": torch.zeros(2, 47),
            "camera": torch.zeros(2, 1, 58, 87),
            "critic": torch.full((2, 1222), -7.0),
        }
    )
    description = NS(observation=signature)
    assert torch.equal(teacher_inputs(runtime, observation, description), scan)

    wrong_description = NS(
        observation={"profile": "scan", "groups": {"actor": [234]}}
    )
    with pytest.raises(ValueError, match="contract differs"):
        teacher_inputs(runtime, observation, wrong_description)


def test_collection_records_only_first_episodes(tmp_path):
    class Runtime:
        num_envs = 2
        task_spec = NS(camera_shape=None)

        def __init__(self):
            self.frame = 0
            self.closed = False
            data = NS(
                **{
                    name: torch.zeros(2, 3)
                    for name in (
                        "root_link_pos_w",
                        "root_link_quat_w",
                        "root_link_lin_vel_w",
                        "root_link_ang_vel_w",
                        "joint_pos",
                        "joint_vel",
                    )
                }
            )
            self.env = NS(
                device="cpu",
                scene={"robot": NS(data=data)},
                command_manager=NS(get_term=lambda _: NS(command=torch.zeros(2, 3))),
            )
            self.oracle = NS(
                families=tuple(metadata()["families"]),
                labels=lambda _: NS(
                    labels=torch.tensor([0, 1]),
                    rows=torch.tensor([0, 0]),
                    columns=torch.tensor([0, 1]),
                    valid=torch.tensor([True, False]),
                ),
            )

        def reset(self, seed):
            return ObservationBatch({"actor": torch.zeros(2, 388)}, (0, 1))

        def actor_inputs(self, requested):
            return {}

        def step(self, actions):
            self.frame += 1
            return NS(
                terminated=(True, self.frame == 2),
                truncated=(False, False),
                observations=self.reset(0),
            )

        def close(self):
            self.closed = True

    runtime = Runtime()
    trial = NS(
        runtime_factory=lambda n, s: runtime,
        cell=NS(id="tiny", condition=NS(horizon_steps=10)),
        policy=NS(required_capabilities=()),
    )
    controller = NS(reset=lambda ids: None, act=lambda obs, ctx: torch.zeros(2, 12))
    families = tuple(metadata()["families"])
    teachers = NS(
        families=families,
        teachers={f: lambda obs: torch.zeros(2, 12) for f in families},
    )
    batch = NS(num_envs=2, env_seed=0, actor_seed=0, start_trial_id=0)
    writer = PanelWriter(tmp_path / "panel", metadata())
    teacher_description = NS(
        observation={"profile": "scan", "groups": {"actor": [388]}}
    )
    collect_batch(trial, controller, teachers, teacher_description, batch, writer)
    result = writer.finish()
    from scaldp.analysis.adapters.disagreement import read_panel
    assert read_panel(writer.path)["table"][0]["states"] == 1
    assert runtime.closed
    assert [c["states"] for c in result["chunks"]] == [2, 1]
    assert sum(r["states"] for r in result["summary"]) == 1
    with np.load(writer.path / result["chunks"][1]["path"]) as raw:
        assert raw["episode_id"].tolist() == [1]
        assert raw["episode_step"].tolist() == [1]


@pytest.mark.parametrize("manifest_path", ["configs/go2_teachers/artifacts.json", "configs/go2_teachers/fwdscan/artifacts.json"])
def test_expert_declaration_cannot_swap_family_names(tmp_path, manifest_path):
    import json
    from scaldp.eval.diagnostics.collect_disagreement import verify_experts
    from scaldp.eval.diagnostics.disagreement_panel import file_hash
    from scaldp.eval.interfaces import FileRef

    manifest = json.loads(Path(manifest_path).read_text())
    entries = list(manifest["specialists"].values())
    families = ["stairs", "slopes", "rough", "waves"]
    experts = [
        {
            "family": f,
            "training_task_id": e["task_id_as_trained"],
            "checkpoint": {"sha256": e["checkpoint"]["sha256"]},
        }
        for f, e in zip(families, entries)
    ]
    declaration = tmp_path / "oracle.json"
    declaration.write_text(json.dumps({"experts": experts}))
    ref = NS(checkpoint=FileRef(declaration, file_hash(declaration)))
    assert len(verify_experts(ref, manifest_path)) == 4
    experts[0]["family"], experts[1]["family"] = (
        experts[1]["family"],
        experts[0]["family"],
    )
    declaration.write_text(json.dumps({"experts": experts}))
    ref = NS(checkpoint=FileRef(declaration, file_hash(declaration)))
    with pytest.raises(ValueError, match="trained terrain family"):
        verify_experts(ref, manifest_path)


@pytest.mark.parametrize("spec_name", ["go2-disagreement-smoke-cu126.yaml", "go2-disagreement-fwdscan.yaml"])
def test_shipped_specs_pin_forward_teachers_and_box(spec_name):
    import json
    from scaldp.eval.spec import load_spec, load_suite
    from scaldp.eval.diagnostics.collect_disagreement import verify_experts
    root = Path(__file__).resolve().parents[2]
    spec = load_spec(root / "eval/configs/comparisons" / spec_name)
    oracle = spec.policies["fwdscan_oracle"]
    experts = verify_experts(oracle, root / "configs/go2_teachers/fwdscan/artifacts.json")
    assert all(e["training_task_id"].endswith("-FwdScan") for e in experts)
    with pytest.raises(ValueError, match="ratified Go2"):
        verify_experts(oracle, root / "configs/go2_teachers/artifacts.json")
    suite = load_suite(spec.suite.path)
    assert suite.conditions["mixed"].observation_profiles["depth"]["diagnostic_teacher"] == "fwdscan_actor"
    box = json.loads((root / "eval/configs/disagreement/fwdscan-box.json").read_text())
    record = json.loads((root / "configs/action-boxes/go2-fwdscan-v1.json").read_text())["action_bounds"]
    assert box["action_center"] == record["b"]
    assert box["action_half_range"] == record["c"]
    assert box["joint_order"] == record["joints"]
