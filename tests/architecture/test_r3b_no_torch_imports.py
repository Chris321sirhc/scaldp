"""Fresh interpreters keep namespace and validation imports host-light."""
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
IMPORT_PROBES = (
    "trudi.runs.naming", "scaldp.runs.naming",
    "trudi.evaluation.stratified", "scaldp.training_eval.stratified",
    "trudi.trainers.base.registry", "scaldp.trainers.base.registry",
    "trudi.registry", "scaldp.registry",
    "trudi.policies", "scaldp.policies",
    "trudi.observations", "scaldp.observations",
    "trudi.actions", "scaldp.actions",
    "trudi.checkpoints", "scaldp.checkpoints",
    "trudi.envs", "scaldp.envs",
)


class NoTorchImportTests(unittest.TestCase):
    def run_probe(self, source, *args):
        env = dict(os.environ)
        env["PYTHONPATH"] = ":".join((str(ROOT / "src"), str(ROOT), str(ROOT / "unitree_rl_mjlab")))
        result = subprocess.run([sys.executable, "-c", source, *args], cwd=ROOT,
                                env=env, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr or result.stdout)

    def test_old_and_canonical_namespace_imports_do_not_load_torch(self):
        source = "import importlib,sys; importlib.import_module(sys.argv[1]); assert 'torch' not in sys.modules, sys.argv[1]"
        for module in IMPORT_PROBES:
            with self.subTest(module=module):
                self.run_probe(source, module)

    def test_malformed_config_validation_stays_torch_free_on_both_paths(self):
        source = '''import importlib,sys
module=sys.argv[1]
validate=importlib.import_module(module).validate_base_checkpoint_payload
payload={"format_version":3,"profile":"canonical_reverse_base","action_bounds":1.0,
         "resolved_config":{"algorithm_profile":"canonical_reverse_base","diffusion":{"action_bounds":3.5}}}
try: validate(payload)
except ValueError as error: assert "action_bounds" in str(error),error
else: raise AssertionError("inconsistent action bounds were accepted")
assert "torch" not in sys.modules
assert "scaldp.trainers.base.reverse" not in sys.modules
assert "trudi.trainers.base.reverse" not in sys.modules
'''
        for module in ("trudi.trainers.base.registry", "scaldp.trainers.base.registry"):
            with self.subTest(module=module):
                self.run_probe(source, module)


if __name__ == "__main__":
    unittest.main()
