"""Observable contracts for playback policy gating and routed reset choices."""

from types import SimpleNamespace

import pytest
import torch

from scaldp.playback.session import ControlPolicy
from scaldp.playback.session import SessionEnv
from scaldp.playback.tiles import choose_tile


class CountingActor:
    def __init__(self, action_factory):
        self.action_factory = action_factory
        self.inputs = []
        self.reset_calls = []

    def __call__(self, groups):
        self.inputs.append(groups)
        return self.action_factory(groups)

    def reset(self, env_ids):
        self.reset_calls.append(tuple(env_ids))


def _groups(batch=2):
    return {"actor": torch.ones(batch, 3)}


def test_zero_action_bypasses_actor_and_has_requested_batch_and_width():
    actor = CountingActor(lambda groups: torch.full((len(groups["actor"]), 2), 7.0))
    policy = ControlPolicy(actor, action_dim=2, device="cpu")
    policy.set_zero(True)

    action = policy(_groups(batch=4))

    assert action.shape == (4, 2)
    assert torch.equal(action, torch.zeros(4, 2))
    assert actor.inputs == []


def test_returning_from_zero_resets_actor_carry_once():
    actor = CountingActor(lambda groups: torch.ones(len(groups["actor"]), 2))
    policy = ControlPolicy(actor, action_dim=2, device="cpu")
    policy.set_zero(True)
    policy(_groups())
    policy(_groups())

    policy.set_zero(False)
    policy.set_zero(False)
    first = policy(_groups())
    second = policy(_groups())

    assert first.shape == second.shape == (2, 2)
    assert len(actor.inputs) == 2
    assert actor.reset_calls == [(0,)]


def test_reset_forwards_selected_environment_ids_to_actor():
    actor = CountingActor(lambda groups: torch.ones(len(groups["actor"]), 2))
    policy = ControlPolicy(actor, action_dim=2, device="cpu")

    policy.reset(env_ids=(1, 3))

    assert actor.reset_calls == [(1, 3)]


def test_camera_callback_receives_camera_group_not_privileged_critic():
    camera = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3)
    critic = torch.full((2, 5), -1.0)
    callback_inputs = []
    actor = CountingActor(lambda groups: torch.ones(len(groups["actor"]), 2))

    def camera_callback(consumed_camera):
        callback_inputs.append(consumed_camera)
        return consumed_camera

    policy = ControlPolicy(
        actor, action_dim=2, device="cpu", camera_callback=camera_callback
    )
    policy({"actor": torch.ones(2, 3), "camera": camera, "critic": critic})

    assert len(callback_inputs) == 1
    assert callback_inputs[0] is camera
    assert callback_inputs[0] is not critic
    assert actor.inputs[0]["camera"] is camera


def test_zero_mode_keeps_camera_callback_and_still_bypasses_actor():
    camera = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3)
    callback_inputs = []
    actor = CountingActor(lambda groups: torch.ones(len(groups["actor"]), 2))
    policy = ControlPolicy(
        actor,
        action_dim=2,
        device="cpu",
        camera_callback=lambda consumed: callback_inputs.append(consumed),
    )
    policy.set_zero(True)

    action = policy({"actor": torch.ones(2, 3), "camera": camera})

    assert torch.equal(action, torch.zeros(2, 2))
    assert len(callback_inputs) == 1
    assert callback_inputs[0] is camera
    assert actor.inputs == []


class RecordingPolicy:
    def __init__(self):
        self.reset_calls = []

    def reset(self, env_ids=(0,)):
        self.reset_calls.append(tuple(env_ids))


class FakeEnv:
    def __init__(self, step_result=None):
        self.reset_calls = []
        self.step_result = step_result

    def reset(self, *args, **kwargs):
        self.reset_calls.append((args, kwargs))
        return "reset-observation"

    def step(self, actions):
        return self.step_result


def test_session_env_manual_reset_resets_environment_and_policy():
    env = FakeEnv()
    policy = RecordingPolicy()
    session = SessionEnv(env, policy)

    observation = session.reset(seed=17)

    assert observation == "reset-observation"
    assert env.reset_calls == [((), {"seed": 17})]
    assert policy.reset_calls == [(0,)]


def test_session_env_resets_policy_for_naturally_done_environment_ids():
    observation = torch.zeros(4, 3)
    reward = torch.ones(4)
    dones = torch.tensor([False, True, False, True])
    extras = {"source": "fake-wrapper"}
    result = (observation, reward, dones, extras)
    env = FakeEnv(step_result=result)
    policy = RecordingPolicy()
    session = SessionEnv(env, policy)

    returned = session.step(torch.zeros(4, 2))

    assert returned is result
    assert policy.reset_calls == [(1, 3)]


@pytest.mark.parametrize(
    "action_factory",
    [
        lambda groups: torch.ones(len(groups["actor"]), 3),
        lambda groups: torch.full((len(groups["actor"]), 2), float("nan")),
    ],
)
def test_invalid_actor_actions_are_rejected(action_factory):
    actor = CountingActor(action_factory)
    policy = ControlPolicy(actor, action_dim=2, device="cpu")

    with pytest.raises(ValueError):
        policy(_groups())


def test_tile_selection_rejects_unknown_family_and_out_of_range_row():
    columns = (SimpleNamespace(family="stairs", column=0),)

    with pytest.raises(ValueError, match="family"):
        choose_tile(columns, num_rows=3, family="waves", row=0)
    with pytest.raises(ValueError, match="row"):
        choose_tile(columns, num_rows=3, family="stairs", row=3)


def test_depth_display_produces_rgb_without_changing_consumed_camera():
    from scaldp.playback.session import depth_display_image

    camera = torch.tensor([[[[-0.5, 0.0, 0.5]]]])
    before = camera.clone()
    pixels = depth_display_image(camera)
    assert pixels.shape == (1, 3, 3)
    assert pixels.tolist() == [[[0, 0, 0], [127, 127, 127], [255, 255, 255]]]
    assert torch.equal(camera, before)
