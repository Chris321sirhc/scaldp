"""Source contracts for evaluator naming variables delivered by eval.sbatch."""

from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "containers/kit/eval.sbatch"


class EvalSbatchNamingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = EVAL.read_text(encoding="utf-8")

    def test_apptainer_receives_site_and_campaign_identity(self):
        self.assertIn('--env RUN_SITE="${RUN_SITE:-kit}"', self.source)
        self.assertIn('--env RUN_CAMPAIGN="$CAMPAIGN"', self.source)

    def test_none_purpose_is_cleared_after_fail_closed_validation(self):
        validate = self.source.index(
            "for var in CAMPAIGN TASK ENTRY_POINT PARTITION TIME RUN_PURPOSE; do"
        )
        clear = self.source.index('[ "$RUN_PURPOSE" = none ] && RUN_PURPOSE=""')
        apptainer = self.source.index("apptainer exec --nv")
        self.assertLess(validate, clear)
        self.assertLess(clear, apptainer)
        self.assertIn('--env RUN_PURPOSE="$RUN_PURPOSE"', self.source)


if __name__ == "__main__":
    unittest.main()
