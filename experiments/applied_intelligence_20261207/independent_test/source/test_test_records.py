"""Synthetic held-out-stage records/export checks. No real reviews or model loading."""
from contextlib import redirect_stdout
import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
import zipfile

HERE = Path(__file__).resolve().parent


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


records = load('_test_frozen_records', 'test_records.py')
exporter = load('_test_frozen_exporter', 'railway_export_test_20261207.py')
analysis = load('_test_frozen_analysis', 'test_analysis.py')


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


def identities(split):
    count = 176 if split == 'test' else 175
    offset = 10000 if split == 'test' else 0
    return [(str(offset + i), hashlib.sha256((split + ':' + str(i % count)).encode()).hexdigest())
            for i in range(3396)]


TRUTH = [0] * 615 + [1] * 2781
VAL_PROBS = [[.9, .1] if y == 0 else [.1, .9] for y in TRUTH]


class RecordTests(unittest.TestCase):
    def test_partition_groups_are_distinct_and_csv_is_immutable(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / 'predictions.csv'
            records.write_predictions(path, identities('validation'), TRUTH, VAL_PROBS, split='validation')
            self.assertEqual(records.saved_predictions(path, split='validation')['truth'], TRUTH)
            before = path.read_bytes()
            with self.assertRaises(FileExistsError):
                records.write_predictions(path, identities('validation'), TRUTH, VAL_PROBS, split='validation')
            with self.assertRaisesRegex(ValueError, 'group count'):
                records.saved_predictions(path, split='test')
            self.assertEqual(path.read_bytes(), before)

    def test_binary_zero_predictions_ties_and_nonfinite_probabilities(self):
        result = records.metrics([0, 1], [[0., 1.], [0., 1.]])
        self.assertEqual(result['classwise'][0]['precision'], 0.)
        self.assertAlmostEqual(result['macro_f1'], 1 / 3)
        self.assertEqual(records.metrics([0, 1], [[.5, .5]] * 2)['confusion_matrix'], [[1, 0], [1, 0]])
        for values in ([[float('nan'), 1.]], [[-.1, 1.1]], [[.1, .1]], [[.1, .2, .7]]):
            with self.assertRaises(ValueError):
                records.metrics([0], values)
        for bad in ([True], [2], [.0]):
            with self.assertRaises(ValueError):
                records.metrics(bad, [[.5, .5]])

    def test_repeated_identity_bad_group_and_wrong_support_rejected(self):
        ids = identities('test')
        ids[1] = ids[0]
        with self.assertRaisesRegex(ValueError, 'Repeated'):
            records.check_identities(ids)
        ids = identities('test')
        ids[0] = (ids[0][0], 'invalid')
        with self.assertRaises(ValueError):
            records.check_identities(ids)
        with tempfile.TemporaryDirectory() as name:
            with self.assertRaisesRegex(ValueError, 'class support'):
                records.write_predictions(Path(name) / 'bad.csv', identities('test'), [1] * 3396, [[0., 1.]] * 3396)

    def test_references_reject_escape_symlinks_and_changed_bytes(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / 'data.json').write_text('{}')
            ref = records.ref(root, root / 'data.json')
            self.assertEqual(records.checked_ref(root, ref), root / 'data.json')
            for path in ('../outside', '/absolute', 'directory\\file'):
                with self.assertRaises(ValueError):
                    records.safe_file(root, path)
            (root / 'link').symlink_to(root / 'data.json')
            with self.assertRaises(ValueError):
                records.safe_file(root, 'link')
            (root / 'data.json').write_text('{"changed":true}')
            with self.assertRaisesRegex(ValueError, 'hash differs'):
                records.checked_ref(root, ref)

    def test_nested_metric_comparison_rejects_hidden_changes(self):
        score = records.metrics([0, 1], [[.9, .1], [.1, .9]])
        records.check_scores(score, copy.deepcopy(score))
        wrong = copy.deepcopy(score)
        wrong['classwise'][0]['recall'] = .9
        with self.assertRaises(ValueError):
            records.check_scores(score, wrong)


class Fixture:
    """A full frozen 32-predictor record graph with placeholder model bytes."""
    def __init__(self, root):
        self.root = root
        self.stage, self.training, self.package = (root / name for name in ('stage', 'training', 'package'))
        for path in (self.stage, self.training, self.package):
            path.mkdir()
        (self.stage / 'test.lock').touch()
        self.old_validation = {}
        for key in records.NEURAL_KEYS:
            seed_text, mode = key.split('/')
            seed = int(seed_text[5:])
            path = self.training / key / 'selected_predictions.csv'
            path.parent.mkdir(parents=True)
            records.write_predictions(path, identities('validation'), TRUTH, VAL_PROBS, split='validation')
            self.old_validation[key] = records.ref(self.training, path)
            cp = self.training / key / 'checkpoints' / 'selected.pt'
            cp.parent.mkdir()
            cp.write_bytes(('SYNTHETIC_CHECKPOINT:' + key).encode())
            save(self.training / key / 'initialization.json', {'synthetic': True, 'seed': seed})
            fit = {'status': 'CLOTHING_FIT_COMPLETE', 'seed': seed, 'mode': mode,
                   'run_protocol_sha256': None, 'test_evaluated': False, 'best_epoch': 3,
                   'best_checkpoint': records.ref(self.training, cp),
                   'initialization': records.ref(self.training, self.training / key / 'initialization.json'),
                   'best_validation_predictions': self.old_validation[key]}
            save(self.training / key / 'completion.json', fit)
        # Prior dependency bytes are authenticated, never executed in this fixture.
        dep = self.package / 'training_dependency'
        dep.mkdir()
        (dep / 'old_source.py').write_text('# synthetic prior dependency\n')
        old_manifest = {'files': {'old_source.py': {'sha256': records.sha(dep / 'old_source.py'),
                                                  'size_bytes': (dep / 'old_source.py').stat().st_size}}}
        save(dep / 'SOURCE_MANIFEST.json', old_manifest)
        old_protocol = {'code_sha256': {'old_source.py': records.sha(dep / 'old_source.py')},
                        'source_manifest_sha256': records.sha(dep / 'SOURCE_MANIFEST.json'),
                        'input_sha256': {'synthetic/private_data/test.jsonl': hashlib.sha256(b'SYNTHETIC_PRIVATE_TEST_FILE_NOT_EXPORTED').hexdigest()}}
        save(self.training / 'run_protocol.json', old_protocol)
        self.old_sha = records.sha(self.training / 'run_protocol.json')
        fit_refs, selected_models = {}, {}
        for key in records.NEURAL_KEYS:
            seed_text, mode = key.split('/')
            seed = int(seed_text[5:])
            path = self.training / key / 'completion.json'
            fit = records.read(path); fit['run_protocol_sha256'] = self.old_sha; save(path, fit)
            ref = records.ref(self.training, path)
            fit_refs.setdefault(str(seed), {})[mode] = ref
            selected_models[key] = {'seed': seed, 'mode': mode, 'checkpoint': fit['best_checkpoint'],
                'training_completion': ref, 'initialization': fit['initialization'],
                'selected_validation_predictions': fit['best_validation_predictions'], 'best_epoch': 3}
        cpu = self.training / 'classical_baselines'; cpu.mkdir()
        baseline_results = {}
        for mode in ('majority', 'structured_logistic'):
            probabilities = [[0., 1.]] * 3396 if mode == 'majority' else [[.2, .8]] * 3396
            path = cpu / (mode + '_predictions.csv')
            records.write_predictions(path, identities('validation'), TRUTH, probabilities, split='validation')
            self.old_validation['baseline/' + mode] = records.ref(self.training, path)
            baseline_results[mode] = {'predictions': records.ref(self.training, path), 'metrics': records.metrics(TRUTH, probabilities)}
        (cpu / 'model.joblib').write_bytes(b'SYNTHETIC_JOBLIB_NOT_DESERIALIZED')
        baseline = {'status': 'CLASSICAL_BASELINES_COMPLETE', 'test_evaluated': False,
                    'majority_class_from_training': 1, 'model_bundle': records.ref(self.training, cpu / 'model.joblib'),
                    'results': baseline_results}
        save(cpu / 'completion.json', baseline)
        old_done = {'status': 'INDEPENDENT_TASK_TRAINING_COMPLETE', 'fits_completed': 30, 'test_evaluated': False,
                    'fit_receipts': fit_refs, 'classical_baselines': records.ref(self.training, cpu / 'completion.json')}
        save(self.training / 'completion.json', old_done)
        save(self.training / 'validation_summary.json', {'synthetic': True})
        for name in ('run_protocol.json', 'completion.json', 'validation_summary.json', 'classical_baselines/completion.json'):
            target = self.package / 'accepted_training' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.training / name, target)
        old_files = {p.relative_to(self.training).as_posix(): {'sha256': records.sha(p), 'size_bytes': p.stat().st_size}
                     for p in self.training.rglob('*') if p.is_file() and p.suffix in ('.json', '.csv')}
        cps = {choice['checkpoint']['path']: {'sha256': choice['checkpoint']['sha256']}
               for choice in selected_models.values()}
        accepted = {'status': 'INDEPENDENT_TASK_REVIEW_EXPORT_COMPLETE', 'fits': 30,
                    'test_data_scored': False, 'run_protocol_sha256': self.old_sha,
                    'source_files': old_files, 'checkpoint_bytes_verified': cps}
        save(self.package / 'ACCEPTED_TRAINING_EXPORT.json', accepted)
        for name in ('test_records.py', 'test_analysis.py', 'railway_export_test_20261207.py'):
            shutil.copyfile(HERE / name, self.package / name)
        save(self.package / 'TEST_EVALUATION_PROTOCOL.json', {'synthetic': True, 'fixed': True,
             'test_artifact_sha256': hashlib.sha256(b'SYNTHETIC_PRIVATE_TEST_FILE_NOT_EXPORTED').hexdigest()})
        code = {p.relative_to(self.package).as_posix(): {'sha256': records.sha(p), 'size_bytes': p.stat().st_size}
                for p in self.package.rglob('*') if p.is_file()}
        save(self.package / 'SOURCE_MANIFEST.json', {'files': code})
        raw_test = root / 'test.jsonl'; raw_test.write_bytes(b'SYNTHETIC_PRIVATE_TEST_FILE_NOT_EXPORTED')
        self.protocol = {'source_manifest_sha256': records.sha(self.package / 'SOURCE_MANIFEST.json'),
            'code_sha256': {k: v['sha256'] for k, v in code.items()},
            'design': records.read(self.package / 'TEST_EVALUATION_PROTOCOL.json'),
            'design_sha256': records.sha(self.package / 'TEST_EVALUATION_PROTOCOL.json'),
            'training_folder': str(self.training), 'training_protocol_sha256': self.old_sha,
            'selected_models': selected_models,
            'selected_baselines': {'majority': {'model_reference': old_done['classical_baselines'], 'class': 1,
                                       'selected_validation_predictions': baseline_results['majority']['predictions']},
                                   'structured_logistic': {'model_reference': baseline['model_bundle'],
                                       'selected_validation_predictions': baseline_results['structured_logistic']['predictions']}},
            'input_sha256': {str(raw_test): records.sha(raw_test)},
            'test_artifact': {'path': str(raw_test), 'sha256': records.sha(raw_test), 'size_bytes': raw_test.stat().st_size}}
        self.protocol['registry_path'] = str(root / ('independent_clothing_holdout_' + records.sha(raw_test) + '.json'))
        save(self.stage / 'run_protocol.json', self.protocol)
        self.protocol_sha = records.sha(self.stage / 'run_protocol.json')
        save(self.stage / 'environment.json', {'synthetic': True})
        save(self.stage / 'input_verification.json', {'synthetic': True})
        pretest_refs, test_refs, parsed = {}, {}, {}
        for index, key in enumerate(records.MODEL_KEYS):
            frozen = (selected_models[key]['checkpoint'] if key in records.NEURAL_KEYS
                      else self.protocol['selected_baselines'][key.split('/')[1]]['model_reference'])
            old = records.saved_predictions(records.checked_ref(self.training, self.old_validation[key]), split='validation')
            receipt = self.generation('pretest_validation', key, old['probabilities'], split='validation')
            receipt.update(status='PRETEST_VALIDATION_REPLAY_PASSED', frozen_model=frozen,
                saved_validation_predictions=self.old_validation[key], maximum_probability_absolute_error=0.,
                changed_classes=0, atol=1e-6, rtol=1e-5, completed_at_utc='2026-12-07T00:01:00+00:00')
            if key in records.NEURAL_KEYS:
                receipt['checkpoint'] = frozen
            path = self.stage / 'pretest_validation' / key / 'completion.json'
            save(path, receipt); pretest_refs[key] = records.ref(self.stage, path)
            if key == 'baseline/majority':
                probs = [[0., 1.]] * 3396
            elif key == 'baseline/structured_logistic':
                probs = [[.2, .8]] * 3396
            else:
                probs = []
                for i, y in enumerate(TRUTH):
                    predicted = 1 - y if i < 5 + index or i >= 3396 - (index % 7) else y
                    probs.append([.8, .2] if predicted == 0 else [.2, .8])
            receipt = self.generation('test_predictions', key, probs, split='test')
            receipt.update(status='FROZEN_TEST_PREDICTIONS_COMPLETE', frozen_model=frozen,
                           test_evaluated=True, completed_at_utc='2026-12-07T00:04:00+00:00')
            path = self.stage / 'test_predictions' / key / 'completion.json'
            save(path, receipt); test_refs[key] = records.ref(self.stage, path)
            parsed[key] = records.saved_predictions(records.checked_ref(self.stage, receipt['predictions']))
        barrier = {'status': 'ALL_THIRTY_PRETEST_VALIDATION_REPLAYS_PASSED',
            'run_protocol_sha256': self.protocol_sha, 'replays_completed': 30, 'baseline_replays_completed': 2,
            'receipts': {k: pretest_refs[k] for k in records.NEURAL_KEYS},
            'baseline_receipts': {k: pretest_refs[k] for k in records.BASELINE_KEYS},
            'completed_at_utc': '2026-12-07T00:02:00+00:00'}
        save(self.stage / 'pretest_validation/completion.json', barrier)
        barrier_ref = records.ref(self.stage, self.stage / 'pretest_validation/completion.json')
        exposure = {'status': 'TEST_SCORING_STARTED', 'run_protocol_sha256': self.protocol_sha,
            'pretest_validation': barrier_ref, 'first_scoring_started_at_utc': '2026-12-07T00:03:00+00:00',
            'frozen_model_count': 32, 'no_training_or_reselection': True}
        registry = {'status': 'FROZEN_TEST_EXPOSURE_REGISTERED', 'format_version': 1,
            'test_artifact_sha256': self.protocol['test_artifact']['sha256'],
            'training_protocol_sha256': self.old_sha, 'evaluation_protocol_sha256': self.protocol_sha,
            'output_folder': str(self.stage.resolve()), 'started_at_utc': exposure['first_scoring_started_at_utc']}
        save(Path(self.protocol['registry_path']), registry)
        exposure.update(registry_path=self.protocol['registry_path'], registry_record=registry,
                        registry_sha256=records.sha(Path(self.protocol['registry_path'])))
        save(self.stage / 'TEST_EXPOSURE.json', exposure)
        summary = dict(analysis.analyze(parsed), run_protocol_sha256=self.protocol_sha, result_receipts=test_refs)
        save(self.stage / 'test_summary.json', summary)
        final = {'status': 'INDEPENDENT_TEST_EVALUATION_COMPLETE', 'test_predictions_completed': 32,
            'run_protocol_sha256': self.protocol_sha, 'test_evaluated': True, 'training_performed': False,
            'test_summary': records.ref(self.stage, self.stage / 'test_summary.json'),
            'pretest_validation': barrier_ref, 'test_exposure': records.ref(self.stage, self.stage / 'TEST_EXPOSURE.json'),
            'completed_at_utc': '2026-12-07T00:05:00+00:00'}
        save(self.stage / 'completion.json', final)

    def generation(self, prefix, key, probabilities, split):
        folder = self.stage / prefix / key; folder.mkdir(parents=True)
        tag = hashlib.sha256((prefix + ':' + key).encode()).hexdigest()[:12]
        predictions, metric = (folder / ('generation_' + tag + ending)
                               for ending in ('_predictions.csv', '_metrics.json'))
        records.write_predictions(predictions, identities(split), TRUTH, probabilities, split=split)
        values = records.metrics(TRUTH, probabilities); save(metric, values)
        return {'run_protocol_sha256': self.protocol_sha, 'model_key': key,
                'predictions': records.ref(self.stage, predictions), 'metrics_artifact': records.ref(self.stage, metric),
                'metrics': values}


class ExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.fixture = Fixture(Path(cls.temporary.name))

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_complete_32_predictor_export_is_read_only_and_excludes_weights(self):
        f = self.fixture
        before = {p.relative_to(f.root).as_posix(): records.sha(p) for p in f.root.rglob('*') if p.is_file()}
        orphan = f.stage / 'test_predictions/seed_65/text/generation_ffffffffffff_predictions.csv'
        orphan.write_bytes(b'incomplete preserved orphan')
        output = f.root / 'review.zip'
        try:
            with redirect_stdout(io.StringIO()):
                exporter.export(f.stage, output, f.package)
            with zipfile.ZipFile(output) as archive:
                self.assertIsNone(archive.testzip())
                self.assertFalse(any(name.endswith(('.pt', '.joblib', '.jsonl')) for name in archive.namelist()))
                report = json.loads(archive.read('EXPORT_REPORT.json'))
                self.assertEqual(report['test_predictors'], 32)
                self.assertEqual(report['pretest_validation_replays'], 32)
                self.assertEqual(len(report['selected_model_bytes_verified']), 31)
                self.assertIn(orphan.relative_to(f.stage).as_posix(), report['uncommitted_records_excluded'])
                self.assertNotIn('study/' + orphan.relative_to(f.stage).as_posix(), archive.namelist())
            for name, digest in before.items():
                self.assertEqual(records.sha(f.root / name), digest)
        finally:
            orphan.unlink()
            if output.exists(): output.unlink()

    def test_changed_selection_source_and_checkpoint_bytes_are_rejected(self):
        f = self.fixture
        wrong = copy.deepcopy(f.protocol)
        wrong['selected_models']['seed_65/text']['best_epoch'] += 1
        with self.assertRaisesRegex(ValueError, 'selection differs'):
            exporter._training_selection(wrong, f.package, records)
        wrong = copy.deepcopy(f.protocol)
        wrong['selected_baselines']['structured_logistic']['selected_validation_predictions'] = \
            wrong['selected_models']['seed_65/text']['selected_validation_predictions']
        with self.assertRaisesRegex(ValueError, 'baseline selection differs'):
            exporter._training_selection(wrong, f.package, records)
        path = f.package / 'test_records.py'; original = path.read_bytes()
        try:
            path.write_bytes(original + b'\n# changed\n')
            with self.assertRaisesRegex(ValueError, 'source differs'):
                exporter.verify_package(f.protocol, f.package)
        finally:
            path.write_bytes(original)
        cp = f.training / f.protocol['selected_models']['seed_65/text']['checkpoint']['path']
        original = cp.read_bytes()
        try:
            cp.write_bytes(b'changed checkpoint bytes')
            with self.assertRaisesRegex(ValueError, 'hash differs'):
                exporter._training_selection(f.protocol, f.package, records)
        finally:
            cp.write_bytes(original)

    def test_missing_exposure_and_incomplete_barrier_are_rejected(self):
        f = self.fixture
        path = f.stage / 'TEST_EXPOSURE.json'; original = path.read_bytes()
        try:
            path.unlink()
            with self.assertRaisesRegex(ValueError, 'Missing artifact'):
                exporter.verify_completed_study(f.stage, f.package)
        finally:
            path.write_bytes(original)
        barrier_path = f.stage / 'pretest_validation/completion.json'; original = barrier_path.read_bytes()
        try:
            value = records.read(barrier_path); value['baseline_replays_completed'] = 1; save(barrier_path, value)
            with self.assertRaisesRegex(ValueError, 'hash differs'):
                exporter.verify_completed_study(f.stage, f.package)
        finally:
            barrier_path.write_bytes(original)

    def test_pretest_replay_metrics_and_probabilities_are_verified(self):
        parsed = {'identities': [('1', 'g')], 'truth': [0], 'predicted': [0], 'probabilities': [[.8, .2]]}
        old = copy.deepcopy(parsed)
        receipt = {'changed_classes': 0, 'maximum_probability_absolute_error': 0., 'atol': 1e-6, 'rtol': 1e-5}
        exporter._check_replay(parsed, old, receipt, records)
        parsed['probabilities'] = [[.7, .3]]
        with self.assertRaisesRegex(ValueError, 'error record'):
            exporter._check_replay(parsed, old, receipt, records)

    def test_artifact_allowlist_excludes_private_data_and_unplanned_predictors(self):
        for name in ('test.jsonl', 'private_data/raw.csv', 'test_predictions/seed_70/text/completion.json',
                     'test_predictions/seed_65/new_mode/generation_000000000000_predictions.csv'):
            self.assertFalse(exporter._allowed(name, records))
        self.assertTrue(exporter._allowed('pretest_validation/baseline/majority/completion.json', records))

    def test_exposure_registry_binds_stage_and_embedded_bytes(self):
        f = self.fixture
        exposure = records.read(f.stage / 'TEST_EXPOSURE.json')
        exporter.verify_exposure_registry(f.protocol, exposure, f.protocol_sha, f.stage)
        wrong = copy.deepcopy(exposure)
        wrong['registry_record']['output_folder'] = str(f.root / 'another_stage')
        with self.assertRaisesRegex(ValueError, 'identity differs'):
            exporter.verify_exposure_registry(f.protocol, wrong, f.protocol_sha, f.stage)
        wrong = copy.deepcopy(exposure); wrong['registry_sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'registry hash differs'):
            exporter.verify_exposure_registry(f.protocol, wrong, f.protocol_sha, f.stage)

    def test_external_registry_tampering_is_rejected_but_explicit_metadata_review_is_supported(self):
        f = self.fixture
        exposure = records.read(f.stage / 'TEST_EXPOSURE.json')
        path = Path(f.protocol['registry_path']); original = path.read_bytes()
        try:
            path.write_bytes(b'changed registry bytes')
            with self.assertRaisesRegex(ValueError, 'immutable test exposure registry differs'):
                exporter.verify_exposure_registry(f.protocol, exposure, f.protocol_sha, f.stage)
            exporter.verify_exposure_registry(f.protocol, exposure, f.protocol_sha, f.stage, check_bytes=False)
        finally:
            path.write_bytes(original)


if __name__ == '__main__':
    unittest.main(verbosity=2)
