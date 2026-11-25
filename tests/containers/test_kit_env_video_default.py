"""CR: kit-env's video default is the v2 transition clock, not the stale step budget."""

import unittest
from pathlib import Path

KIT_ENV = Path(__file__).resolve().parents[2] / "containers" / "kit-env.sh"


class KitEnvVideoDefaultTests(unittest.TestCase):
    def test_default_interval_is_the_registered_50m_transition_clock(self):
        text = KIT_ENV.read_text()
        self.assertIn('VIDEO_INTERVAL="${VIDEO_INTERVAL:-50000000}"', text)

    def test_kisski_uses_the_same_transition_cadence(self):
        text = KIT_ENV.with_name("kisski-env.sh").read_text()
        self.assertIn('VIDEO_INTERVAL="${VIDEO_INTERVAL:-50000000}"', text)
        self.assertNotIn(":-119950", text)

    def test_the_stale_step_budget_default_is_gone(self):
        text = KIT_ENV.read_text()
        self.assertNotIn(":-119950", text)
        self.assertNotIn("480000/4", text)


if __name__ == "__main__":
    unittest.main()
