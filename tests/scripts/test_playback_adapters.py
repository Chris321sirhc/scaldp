"""Real actor reconstruction and action parity across interactive policy classes."""

from pathlib import Path
import copy

import pytest
import torch

from scaldp.playback.sources import resolve_source
from scaldp.inference.interactive import load_interactive_actor

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("reads_camera", [False, True])
def test_same_depth_task_exposes_only_actor_consumed_camera(tmp_path, reads_camera):
    from scaldp.config import load_config
    from scaldp.trainers.base import create_base_trainer

    config = load_config(
        ROOT / "configs/trudi/candidate_a_go2_depth_stairs_kd001.yaml"
    )
    if not reads_camera:
        config["contract"]["actor_reads_camera"] = False
        config["contract"]["actor_inputs"] = ["proprio"]
    config["training"].update(rollout_steps=2, epochs=1, minibatches=1)
    config["network"].update(
        actor_width=8, critic_width=8, auxiliary_feature_dim=4, critic_atoms=5
    )
    config["guided_distillation"]["smoothing_std"] = 0.1
    trainer = create_base_trainer(config, 1, "cpu")
    path = tmp_path / "model_0.pt"
    torch.save(trainer.checkpoint_payload(), path)
    actor = load_interactive_actor(resolve_source(checkpoint=path))
    assert bool(actor.camera_shape) is reads_camera
    groups = {"actor": torch.zeros(1, 47)}
    if reads_camera:
        groups["camera"] = torch.zeros(1, *actor.camera_shape)
    assert actor(groups).shape == (1, 12)
    if not reads_camera:
        groups["camera"] = torch.full((1, 1, 58, 87), float("nan"))
        assert torch.isfinite(actor(groups)).all()


@pytest.mark.parametrize(
    "name",
    [
        "stairs.yaml",
        "forward.yaml",
        "ant_flat.yaml",
        "candidate_a_go2_depth_stairs_kd001.yaml",
        "candidate_a_go2_depth_stairs_privileged_php_window_kd001.yaml",
        "candidate_a_go2_depth_stairs_privileged_gaussian_php_kd001.yaml",
        "candidate_a_go2_mixed_gaussian_zero_kd.yaml",
    ],
)
def test_base_adapter_reconstructs_and_matches_shared_actor(tmp_path, name):
    from scaldp.config import load_config
    from scaldp.trainers.base import create_base_trainer
    from scaldp.inference.loading import base_model
    from scaldp.policies.specs import actor_spec_from_checkpoint
    from scaldp.inference.window import WindowEvalPredictor
    from scaldp.playback.shared import prepare_repo_paths

    prepare_repo_paths()
    config = load_config(ROOT / "configs/trudi" / name)
    config["training"].update(rollout_steps=2, epochs=1, minibatches=1)
    config["network"].update(
        actor_width=8, critic_width=8, auxiliary_feature_dim=4, critic_atoms=5
    )
    if config.get("guided_distillation") is not None and not config[
        "guided_distillation"
    ].get("teacher", {}).get("families"):
        config["guided_distillation"]["smoothing_std"] = 0.1
    if config.get("guided_distillation", {}).get("teacher", {}).get("families"):
        config["guided_distillation"]["smoothing_std"] = {
            f: 0.1 for f in ("stairs", "slopes", "rough", "waves")
        }
    trainer = create_base_trainer(config, 1, "cpu")
    path = tmp_path / "model_0.pt"
    torch.save(trainer.checkpoint_payload(), path)
    source = resolve_source(checkpoint=path)
    actor = load_interactive_actor(source)
    reference, normalizer, _, _ = base_model(source.payload, "cpu")
    camera = config["contract"].get("camera_shape")
    groups = {
        "actor": torch.zeros(
            1, 47 if camera else config["contract"]["actor_observation_dim"]
        )
    }
    if camera:
        groups["camera"] = torch.zeros(1, *camera)
    window = actor_spec_from_checkpoint(source.payload).window
    generator = torch.Generator().manual_seed(
        int(config["diffusion"].get("deployment_seed", 0))
    )
    if window:
        predict = WindowEvalPredictor(
            reference, normalizer, window, sampler="ode", generator=generator
        )
        expected = predict(groups)
    else:
        packed = (
            torch.cat((groups["actor"], groups["camera"].flatten(1)), dim=1)
            if camera
            else groups["actor"]
        )
        expected = reference.sample(
            normalizer(packed), sampler="ode", generator=generator
        )
    actual = actor(groups)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actor.reset((0,))
    assert torch.isfinite(actor(groups)).all()
    if "gaussian" in source.loader:
        with pytest.raises(ValueError, match="deterministic"):
            load_interactive_actor(source, sampler="sde")


@pytest.mark.parametrize(
    "relative,task",
    [
        ("karam_specialists/stairs/model_1999.pt", "Unitree-G1-Stairs"),
        ("go2_teachers/go2_stairs_g1cmd/model_9999.pt", "Unitree-Go2-Stairs-G1Cmd"),
        (
            "go2_depth_ppo/go2-depth.g1cmd.ppo-stairs-uniformnoise-s0-job16542297/model_5086.pt",
            None,
        ),
        ("go2_privileged_smoke/model_2.pt", None),
    ],
)
def test_available_real_checkpoint_actions(relative, task):
    path = ROOT / "artifacts" / relative
    if not path.is_file():
        pytest.skip("local checkpoint unavailable: " + relative)
    from scaldp.playback.shared import prepare_repo_paths

    prepare_repo_paths()
    source = resolve_source(checkpoint=path, task=task)
    actor = load_interactive_actor(source)
    from scaldp.tasks import get_task_spec

    spec = get_task_spec(source.task_id)
    if source.loader == "go2_depth_privileged_ppo":
        groups = {"critic": torch.zeros(1, 1222)}
    elif spec.camera_shape:
        groups = {
            "actor": torch.zeros(1, 47),
            "camera": torch.zeros(1, *spec.camera_shape),
        }
    else:
        groups = {"actor": torch.zeros(1, spec.actor_obs_dim)}
    output = actor(groups)
    assert output.shape == (1, spec.action_dim)
    assert torch.isfinite(output).all()
    torch.testing.assert_close(actor(groups), output, rtol=0, atol=0)


def test_action_matching_uses_marked_loader_without_teacher(tmp_path):
    from scaldp.config_action_matching import load_action_matching_config
    from scaldp.trainers.action_matching import ActionMatchingTrainer

    config = load_action_matching_config(
        ROOT / "configs/trudi/action_matching_student.yaml"
    )
    config["training"].update(rollout_steps=2, epochs=1, minibatches=1)
    config["network"].update(
        actor_width=8, critic_width=8, auxiliary_feature_dim=4, critic_atoms=5
    )
    trainer = ActionMatchingTrainer(config, 1, "cpu")
    path = tmp_path / "model_0.pt"
    from scaldp.config_action_matching import (
        shaping_contract,
        shaping_contract_digest,
        action_contract_digest,
    )
    from scaldp.playback.shared import prepare_repo_paths

    prepare_repo_paths()
    from scaldp.inference.adapters.native import source_recipe
    from types import SimpleNamespace

    _, _, _, action = source_recipe(
        SimpleNamespace(
            provenance={"training_task_id": config["task_id"]},
            observation_profile="scan",
        )
    )
    scaling = {
        "coordinate": "post_tanh_pre_action_scale",
        "dimension": 29,
        "scale": action["resolved_scale"],
        "offset": action["resolved_offset"],
        "joint_order": action["joint_order"],
    }
    scaling["sha256"] = action_contract_digest(scaling)
    families = config["student"]["families"]
    shaping = shaping_contract(
        config,
        action_contract=scaling,
        families=families,
        teacher_hashes={f: "0" * 64 for f in families},
    )
    torch.save(
        trainer.checkpoint_payload(
            {
                "shaping_contract": shaping,
                "shaping_contract_sha256": shaping_contract_digest(shaping),
            }
        ),
        path,
    )
    source = resolve_source(checkpoint=path)
    assert source.loader == "trudi_student"
    actor = load_interactive_actor(source)
    output = actor({"actor": torch.zeros(1, 285)})
    assert output.shape == (1, 29)
    assert torch.isfinite(output).all()
    bad = copy.deepcopy(source.payload)
    bad["objective"] = "wrong-objective"
    torch.save(bad, path)
    with pytest.raises(ValueError, match="action-matching"):
        load_interactive_actor(resolve_source(checkpoint=path))


def test_dagger_uses_frozen_student_without_experts(tmp_path):
    import yaml
    from scaldp.config import _merge, default_shared_path
    from scaldp.supervision.guided_kd import resolve_guided_config
    from scaldp.checkpoints.depth import dagger_schemas
    from scaldp.inference.loading import make_dagger_student
    from scaldp.inference.inputs import _groups
    from tests.trudi.test_go2_depth_dagger import _fixture
    from scaldp.checkpoints.source import sha256

    _fixture(tmp_path)
    overlay_path = ROOT / "configs/trudi/candidate_a_go2_depth_smoke_schema2.yaml"
    overlay = yaml.safe_load(overlay_path.read_text())
    local = tmp_path / "depth.yaml"
    local.write_text(yaml.safe_dump(overlay))
    config = _merge(
        yaml.safe_load(default_shared_path(overlay_path).read_text()), overlay
    )
    config["guided_distillation"]["teacher"]["manifest"] = "configs/fake.json"
    resolve_guided_config(config, None, tmp_path)
    tc = config["guided_distillation"]["teacher"]
    teachers = dict(
        manifest=tc["manifest"],
        manifest_sha256=sha256(tmp_path / tc["manifest"]),
        experts=[{"family": f, **tc["experts"][f]} for f in tc["families"]],
    )
    groups = {"actor": torch.zeros(1, 47), "camera": torch.zeros(1, 1, 58, 87)}
    student = make_dagger_student(_groups(groups), "cpu").eval()
    payload = dict(
        format_version=1,
        algorithm="routed_depth_dagger",
        resolved_config=config,
        schemas=dagger_schemas(config, teachers),
        student=student.state_dict(),
        optimizer={},
        rng={},
        clocks=dict(completed_cycles=0, optimizer_steps=0, transitions=0),
        storage={"cursor": 0},
    )
    path = tmp_path / "model_0.pt"
    torch.save(payload, path)
    source = resolve_source(checkpoint=path)
    assert source.loader == "go2_depth_dagger"
    actor = load_interactive_actor(source)
    torch.testing.assert_close(actor(groups), student(_groups(groups)), rtol=0, atol=0)
    from scaldp.checkpoints.depth import validate_dagger_payload

    with pytest.raises(ValueError):
        validate_dagger_payload(payload)  # current producer admission remains blocked


def test_changed_checkpoint_bytes_refuse_before_actor_construction(tmp_path):
    path = tmp_path / "model_0.pt"
    torch.save({"actor": {}, "resolved_config": {"task_id": "Ant-Flat"}}, path)
    source = resolve_source(checkpoint=path)
    path.write_bytes(b"changed bytes")
    with pytest.raises(ValueError, match="changed"):
        load_interactive_actor(source)


@pytest.mark.parametrize("eps", [0.02, None])
def test_native_scan_ppo_uses_producer_normalization_epsilon(tmp_path, eps):
    path = tmp_path / "model_0.pt"
    first = torch.zeros(16, 48)
    first[0, 0] = 1
    last = torch.zeros(8, 16)
    last[:, 0] = 1
    state = {
        "mlp.0.weight": first,
        "mlp.0.bias": torch.zeros(16),
        "mlp.2.weight": last,
        "mlp.2.bias": torch.zeros(8),
        "obs_normalizer._mean": torch.ones(1, 48),
        "obs_normalizer._var": torch.full((1, 48), 4.0),
        "obs_normalizer._std": torch.full((1, 48), 2.0),
        "obs_normalizer.count": torch.tensor(10.0),
    }
    if eps is None:
        state = {k: v for k, v in state.items() if not k.startswith("obs_normalizer.")}
    torch.save(
        {
            "actor_state_dict": state,
            "task_id": "Ant-Flat",
            "infos": {
                "eval_preflight": {
                    "normalization": {"kind": "EmpiricalNormalization" if eps is not None else "Identity", "eps": eps}
                }
            },
        },
        path,
    )
    actor = load_interactive_actor(resolve_source(checkpoint=path))
    result = actor({"actor": torch.full((1, 48), 3.0)})
    torch.testing.assert_close(
        result,
        torch.full((1, 8), (3.0 - 1.0) / (2.0 + eps) if eps is not None else 3.0),
        rtol=0,
        atol=0,
    )
