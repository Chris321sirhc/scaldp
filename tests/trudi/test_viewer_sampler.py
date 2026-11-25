"""Host-only contracts for the TruDi viewer's live sampler control."""

from types import SimpleNamespace
import unittest

from scripts.viewers.trudi import LiveSampler


class FakeControl:
    def __init__(self, value):
        self.value = value

    def on_update(self, callback):
        self.callback = callback
        return callback

    def select(self, value):
        self.value = value
        self.callback(SimpleNamespace(target=self))


class FakeGui:
    def add_dropdown(self, label, *, options, initial_value):
        self.label = label
        self.options = options
        self.control = FakeControl(initial_value)
        return self.control

    def add_markdown(self, content):
        self.status = SimpleNamespace(content=content)
        return self.status


class FakeActor:
    def __init__(self):
        self.calls = []
        self.during_sample = None

    def sample(self, observation, *, sampler, generator):
        self.calls.append((observation, sampler, generator))
        if self.during_sample:
            self.during_sample()
        return sampler


class LiveSamplerTests(unittest.TestCase):
    def setUp(self):
        self.gui = FakeGui()
        self.generator = object()
        self.sampler = LiveSampler(self.gui, self.generator)
        self.actor = FakeActor()
        self.observation = object()

    def test_default_and_switch_sde_and_back(self):
        self.assertEqual(self.gui.label, "Sampler")
        self.assertEqual(self.gui.options, ("ode", "sde"))
        for mode in ("ode", "sde", "ode"):
            if self.actor.calls:
                self.gui.control.select(mode)
            self.assertEqual(self.gui.control.value, mode)
            self.assertEqual(self.gui.status.content, f"Selected sampler: `{mode}`")
            self.assertEqual(self.sampler.sample(self.actor, self.observation), mode)
            observation, actual_mode, generator = self.actor.calls[-1]
            self.assertIs(observation, self.observation)
            self.assertEqual(actual_mode, mode)
            self.assertIs(generator, self.generator)

    def test_update_during_sample_applies_to_next_call(self):
        self.actor.during_sample = lambda: self.gui.control.select("sde")
        self.assertEqual(self.sampler.sample(self.actor, self.observation), "ode")
        self.assertEqual(self.gui.status.content, "Selected sampler: `sde`")
        self.actor.during_sample = None
        self.assertEqual(self.sampler.sample(self.actor, self.observation), "sde")
        self.assertTrue(all(call[2] is self.generator for call in self.actor.calls))


if __name__ == "__main__":
    unittest.main()
