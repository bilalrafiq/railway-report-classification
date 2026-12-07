"""Regression checks for interrupted preflight commits. No model packages/data."""
import copy
import importlib.util
from pathlib import Path
import tempfile
import unittest

HERE = Path(__file__).resolve().parent


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, HERE / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


driver = load('_driver_metadata_checks', 'railway_train_independent_20261207.py')
io = load('_driver_atomic_checks', 'dependencies/pilot_support.py')


class PreflightMetadataTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.out = Path(self.temporary.name)
        self.env = {'python': '3.8.20', 'backend': {'device': 'synthetic'},
                    'packages': {'torch': 'recorded'}, 'total_gpu_bytes': 24,
                    'free_gpu_bytes': 20, 'free_disk_bytes': 100}
        self.verification = {'private_artifacts_rebuilt_and_hash_matched': 5,
                             'test_model_scoring_performed': False}

    def tearDown(self):
        self.temporary.cleanup()

    def test_interruption_after_protocol_recovers_both_missing_metadata_files(self):
        io.atomic_json(self.out / 'run_protocol.json', {'committed': True})
        before = (self.out / 'run_protocol.json').read_bytes()
        driver.commit_preflight_metadata(self.out, self.env, self.verification, io)
        self.assertEqual(driver.read(self.out / 'environment.json'), self.env)
        self.assertEqual(driver.read(self.out / 'input_verification.json'), self.verification)
        self.assertEqual(before, (self.out / 'run_protocol.json').read_bytes())

    def test_interruption_after_environment_recovers_only_verification(self):
        io.atomic_json(self.out / 'environment.json', self.env)
        before = (self.out / 'environment.json').read_bytes()
        driver.commit_preflight_metadata(self.out, self.env, self.verification, io)
        self.assertEqual(before, (self.out / 'environment.json').read_bytes())
        self.assertEqual(driver.read(self.out / 'input_verification.json'), self.verification)

    def test_changed_resource_availability_is_allowed_without_overwriting_metadata(self):
        driver.commit_preflight_metadata(self.out, self.env, self.verification, io)
        before = {p.name: p.read_bytes() for p in self.out.iterdir()}
        current = dict(self.env, free_gpu_bytes=4, free_disk_bytes=21)
        driver.commit_preflight_metadata(self.out, current, self.verification, io)
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.out.iterdir()})

    def test_changed_scientific_environment_or_verification_stops_read_only(self):
        driver.commit_preflight_metadata(self.out, self.env, self.verification, io)
        before = {p.name: p.read_bytes() for p in self.out.iterdir()}
        changed = copy.deepcopy(self.env)
        changed['packages']['torch'] = 'changed'
        with self.assertRaisesRegex(ValueError, 'environment metadata differs'):
            driver.commit_preflight_metadata(self.out, changed, self.verification, io)
        with self.assertRaisesRegex(ValueError, 'input-verification metadata differs'):
            driver.commit_preflight_metadata(self.out, self.env, dict(self.verification, test_model_scoring_performed=True), io)
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.out.iterdir()})


if __name__ == '__main__':
    unittest.main(verbosity=2)
