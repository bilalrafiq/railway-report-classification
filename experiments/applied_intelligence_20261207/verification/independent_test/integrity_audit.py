"""Independent held-out metadata/source/selection audit; never loads model weights."""
import ast
from datetime import datetime
import hashlib
import json
from pathlib import Path, PurePosixPath
import zipfile

ROOT = Path(__file__).resolve().parent
STUDY = ROOT / 'study'
SOURCE = ROOT / 'source'
TRAINING = ROOT.parent / 'independent_results_review_20261207' / 'study'
TRAIN_SOURCE = ROOT.parent / 'independent_results_review_20261207' / 'source'
DELIVERY = ROOT.parent / 'Railway_Independent_Test_20261207.zip'
DELIVERY_SHA = '24ba12a7c5649b821cfd17aa5f9bc4405f5f520920dc025bbeafe5d1bcea4cde'
MODES = ('text', 'concat', 'gated', 'ungated', 'scalar', 'published_attention')
SEEDS = tuple(range(65, 70))
NEURAL = tuple('seed_{}/{}'.format(seed, mode) for seed in SEEDS for mode in MODES)
BASELINES = ('baseline/majority', 'baseline/structured_logistic')
KEYS = NEURAL + BASELINES


def need(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def safe(root, relative):
    q = PurePosixPath(relative)
    need(q.parts and not q.is_absolute() and '..' not in q.parts and '\\' not in relative,
         'Unsafe relative path')
    p = root
    for part in q.parts:
        p = p / part
        need(not p.is_symlink(), 'Symlinked artifact')
    need(p.is_file(), 'Absent file: ' + str(p))
    return p


def ref(root, value):
    need(set(value) == {'path', 'sha256'}, 'Invalid reference')
    p = safe(root, value['path'])
    need(sha(p) == value['sha256'], 'Reference hash differs: ' + value['path'])
    return p


def utc(value):
    t = datetime.fromisoformat(value.replace('Z', '+00:00'))
    need(t.tzinfo is not None, 'Timestamp lacks timezone')
    return t


def run():
    export = read(ROOT / 'EXPORT_REPORT.json')
    protocol = read(STUDY / 'run_protocol.json')
    protocol_sha = sha(STUDY / 'run_protocol.json')
    done = read(STUDY / 'completion.json')
    summary = read(ref(STUDY, done['test_summary']))
    need(export['status'] == 'INDEPENDENT_TEST_REVIEW_EXPORT_COMPLETE'
         and export['run_protocol_sha256'] == protocol_sha == done['run_protocol_sha256']
         == summary['run_protocol_sha256'], 'Completion/protocol identity')
    need(done['status'] == 'INDEPENDENT_TEST_EVALUATION_COMPLETE'
         and done['test_predictions_completed'] == 32 and done['test_evaluated'] is True
         and done['training_performed'] is False
         and done['models_or_hyperparameters_selected_from_test'] is False,
         'Completed evaluation scope differs')
    for name, item in export['source_files'].items():
        p = safe(STUDY, name)
        need(sha(p) == item['sha256'] and p.stat().st_size == item['size_bytes'],
             'Study artifact differs: ' + name)
    actual_study = {p.relative_to(STUDY).as_posix() for p in STUDY.rglob('*') if p.is_file()}
    need(actual_study == set(export['source_files']), 'Unexpected or absent exported study object')
    need(export['uncommitted_records_excluded'] == {}, 'Unexpected uncommitted records')
    need(sha(DELIVERY) == DELIVERY_SHA, 'Original delivered ZIP differs')
    with zipfile.ZipFile(DELIVERY) as z:
        original = {n.split('/', 1)[1]: z.read(n) for n in z.namelist() if '/' in n and not n.endswith('/')}
    actual_source = {p.relative_to(SOURCE).as_posix(): p for p in SOURCE.rglob('*') if p.is_file()}
    need(set(actual_source) == set(original), 'Source inventory differs from original delivery')
    for name, p in actual_source.items():
        need(p.read_bytes() == original[name], 'Delivered source bytes differ: ' + name)
    manifest = read(SOURCE / 'SOURCE_MANIFEST.json')
    need(sha(SOURCE / 'SOURCE_MANIFEST.json') == protocol['source_manifest_sha256'], 'Source manifest anchor')
    need(set(manifest['files']) == set(protocol['code_sha256']) == set(export['source_code_sha256']),
         'Code commitment inventory')
    for name, expected in protocol['code_sha256'].items():
        p = safe(SOURCE, name)
        need(sha(p) == expected == export['source_code_sha256'][name]
             == manifest['files'][name]['sha256']
             and p.stat().st_size == manifest['files'][name]['size_bytes'], 'Source commitment differs')
    need(export['exporter_sha256'] == sha(SOURCE / 'railway_export_test_20261207.py'), 'Exporter source anchor')
    design = read(SOURCE / 'TEST_EVALUATION_PROTOCOL.json')
    need(design == protocol['design'] and sha(SOURCE / 'TEST_EVALUATION_PROTOCOL.json')
         == protocol['design_sha256'], 'Design commitment')
    old_protocol = read(TRAINING / 'run_protocol.json')
    old_done = read(TRAINING / 'completion.json')
    old_summary = read(TRAINING / 'validation_summary.json')
    old_baselines = read(TRAINING / 'classical_baselines/completion.json')
    need(sha(TRAINING / 'run_protocol.json') == protocol['training_protocol_sha256']
         == design['accepted_training_protocol_sha256'], 'Training protocol changed')
    for name in ('run_protocol.json', 'completion.json', 'validation_summary.json',
                 'classical_baselines/completion.json'):
        need(safe(SOURCE / 'accepted_training', name).read_bytes() == safe(TRAINING, name).read_bytes(),
             'Accepted training metadata differs')
    train_files = [p for p in TRAIN_SOURCE.rglob('*') if p.is_file()]
    for p in train_files:
        n = p.relative_to(TRAIN_SOURCE).as_posix()
        need(p.read_bytes() == safe(SOURCE / 'training_dependency', n).read_bytes(),
             'Preserved training dependency differs: ' + n)
    need(design['frozen_training_plan'] == old_protocol['design']['planned_later_evaluation'],
         'Original pretraining test plan changed')
    need(design['analysis']['bootstrap_replicates'] == summary['bootstrap']['replicates'] == 20000
         and design['analysis']['bootstrap_seed'] == summary['bootstrap']['seed'] == 20261207
         and design['analysis']['percentile_quantiles'] == [.005, .995]
         and design['analysis']['primary_contrasts'] == old_protocol['design']['planned_later_evaluation']['primary_contrasts']
         == summary['bootstrap']['primary_contrasts'], 'Frozen statistical plan differs')
    need(protocol['training_performed'] is False and protocol['test_model_loader_before_barrier'] is False
         and protocol['test_models_frozen_before_exposure'] is True
         and protocol['test_integrity_reconstruction'] is True
         and protocol['prior_historical_railway_test_access'] is True, 'Exposure/scope declarations')
    need(set(protocol['selected_models']) == set(NEURAL)
         and set(protocol['selected_baselines']) == {'majority', 'structured_logistic'}, 'Predictor set changed')
    expected_weight_bytes = {}
    for key in NEURAL:
        seed_text, mode = key.split('/')
        seed = int(seed_text[5:])
        old = read(ref(TRAINING, old_done['fit_receipts'][str(seed)][mode]))
        need(old == old_summary['results'][str(seed)][mode], 'Original training completion/summary')
        choice = {'seed': seed, 'mode': mode, 'best_epoch': old['best_epoch'],
            'checkpoint': old['best_checkpoint'], 'initialization': old['initialization'],
            'selected_validation_predictions': old['best_validation_predictions'],
            'training_completion': old_done['fit_receipts'][str(seed)][mode]}
        need(protocol['selected_models'][key] == choice, 'Model or checkpoint reselected: ' + key)
        idx = read(TRAINING / key / 'checkpoint_index.json')
        entries = {x['path']: x for x in idx['created']}
        cp = entries[choice['checkpoint']['path']]
        need(cp['sha256'] == choice['checkpoint']['sha256'], 'Checkpoint index anchor')
        expected_weight_bytes[cp['path']] = {'sha256': cp['sha256'], 'size_bytes': cp['size_bytes']}
    classical = protocol['selected_baselines']
    need(classical['majority'] == {'class': 1, 'model_reference': old_done['classical_baselines'],
         'selected_validation_predictions': old_baselines['results']['majority']['predictions']},
         'Majority predictor changed')
    need(classical['structured_logistic'] == {'model_reference': old_baselines['model_bundle'],
         'selected_validation_predictions': old_baselines['results']['structured_logistic']['predictions']},
         'Structured baseline changed')
    original_train_export = read(ROOT.parent / 'independent_results_review_20261207' / 'EXPORT_REPORT.json')
    for name, item in expected_weight_bytes.items():
        old_receipt = original_train_export['checkpoint_bytes_verified'][name]
        need(old_receipt['sha256'] == item['sha256'] and old_receipt['size_bytes'] == item['size_bytes'],
             'Old checkpoint-byte receipt differs')
    # The old export records the joblib digest but not its size. The new server
    # byte receipt supplies that size; only the known digest can be cross-bound.
    bundle = old_baselines['model_bundle']
    new_bundle = export['selected_model_bytes_verified'][bundle['path']]
    need(new_bundle['sha256'] == bundle['sha256'] and type(new_bundle['size_bytes']) is int
         and new_bundle['size_bytes'] > 0, 'Baseline weight-byte receipt differs')
    expected_weight_bytes[bundle['path']] = new_bundle
    need(export['selected_model_bytes_verified'] == expected_weight_bytes, 'Selected weight inventory differs')
    barrier = read(ref(STUDY, done['pretest_validation']))
    exposure = read(ref(STUDY, done['test_exposure']))
    need(barrier['status'] == 'ALL_THIRTY_PRETEST_VALIDATION_REPLAYS_PASSED'
         and barrier['replays_completed'] == 30 and barrier['baseline_replays_completed'] == 2
         and set(barrier['receipts']) == set(NEURAL) and set(barrier['baseline_receipts']) == set(BASELINES)
         and barrier['test_evaluated'] is False, 'Pretest barrier incomplete')
    registry = exposure['registry_record']
    canonical = (json.dumps(registry, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + '\n').encode()
    need(hashlib.sha256(canonical).hexdigest() == exposure['registry_sha256'], 'Embedded registry digest')
    need(registry == {'evaluation_protocol_sha256': protocol_sha, 'format_version': 1,
        'output_folder': str(Path(protocol['registry_path']).parent / 'independent_test_ai_20261207_151232_652092027'),
        'started_at_utc': exposure['first_scoring_started_at_utc'], 'status': 'FROZEN_TEST_EXPOSURE_REGISTERED',
        'test_artifact_sha256': protocol['test_artifact']['sha256'],
        'training_protocol_sha256': protocol['training_protocol_sha256']}, 'Registry selection/output binding')
    need(exposure['registry_path'] == protocol['registry_path']
         == str(PurePosixPath(registry['output_folder']).parent / ('independent_clothing_holdout_' + protocol['test_artifact']['sha256'] + '.json'))
         and exposure['status'] == 'TEST_SCORING_STARTED'
         and exposure['run_protocol_sha256'] == protocol_sha and exposure['frozen_model_count'] == 32
         and exposure['no_training_or_reselection'] is True and exposure['pretest_validation'] == done['pretest_validation'],
         'Exposure/registry/barrier binding')
    protocol_time, barrier_time, exposure_time, complete_time = [utc(x) for x in
        (protocol['created_at_utc'], barrier['completed_at_utc'], registry['started_at_utc'], done['completed_at_utc'])]
    need(protocol_time <= barrier_time <= exposure_time <= complete_time, 'Global phase chronology')
    need(set(done['result_receipts']) == set(summary['result_receipts']) == set(KEYS), 'Final predictor set incomplete')
    replay_times, test_times, replay_errors = [], [], []
    for key in KEYS:
        replay_ref = (barrier['receipts'] if key in NEURAL else barrier['baseline_receipts'])[key]
        replay = read(ref(STUDY, replay_ref))
        model_ref = (protocol['selected_models'][key]['checkpoint'] if key in NEURAL else
                     classical[key.split('/')[1]]['model_reference'])
        old_prediction = (protocol['selected_models'][key]['selected_validation_predictions'] if key in NEURAL else
                          classical[key.split('/')[1]]['selected_validation_predictions'])
        need(replay['status'] == 'PRETEST_VALIDATION_REPLAY_PASSED'
             and replay['run_protocol_sha256'] == protocol_sha and replay['model_key'] == key
             and replay['frozen_model'] == model_ref and replay['saved_validation_predictions'] == old_prediction
             and replay['changed_classes'] == 0 and replay['maximum_probability_absolute_error'] == 0
             and replay['atol'] == 1e-6 and replay['rtol'] == 1e-5
             and replay['test_evaluated'] is False, 'Pretest model identity or replay differs')
        ref(STUDY, replay['predictions']);ref(STUDY, replay['metrics_artifact']);ref(TRAINING, old_prediction)
        replay_times.append(utc(replay['completed_at_utc']));replay_errors.append(replay['maximum_probability_absolute_error'])
        need(protocol_time <= replay_times[-1] <= barrier_time, 'Pretest replay after exposure/barrier')
        need(done['result_receipts'][key] == summary['result_receipts'][key], 'Test receipt map differs')
        test = read(ref(STUDY, done['result_receipts'][key]))
        need(test['status'] == 'FROZEN_TEST_PREDICTIONS_COMPLETE' and test['model_key'] == key
             and test['run_protocol_sha256'] == protocol_sha and test['frozen_model'] == model_ref
             and test['test_evaluated'] is True and test['training_performed'] is False, 'Test predictor identity differs')
        ref(STUDY, test['predictions']);ref(STUDY, test['metrics_artifact'])
        test_times.append(utc(test['completed_at_utc']))
        need(exposure_time <= test_times[-1] <= complete_time, 'Test completion outside exposure phase')
    env = read(STUDY / 'environment.json')
    need(protocol['packages'] == env['packages'] == old_protocol['packages']
         and protocol['backend'] == env['backend'] == old_protocol['backend']
         and protocol['python'] == env['python'] == old_protocol['python']
         and protocol['torch_threads'] == env['torch_threads'] == 2, 'Execution environment changed')
    verification = read(STUDY / 'input_verification.json')
    need(verification == read(TRAINING / 'input_verification.json'), 'Input reconstruction record changed')
    need(verification['private_artifacts_rebuilt_and_hash_matched'] == 5
         and verification['test_jsonl_loaded_as_model_records'] is False
         and verification['test_model_scoring_performed'] is False, 'Structural preflight scope')
    # Input paths with locally available old training metadata can be rehashed;
    # the remaining physical model/data/backbone inputs are server receipts.
    local_input_hashes = 0
    for absolute, digest in protocol['input_sha256'].items():
        prefix = protocol['training_folder'] + '/'
        if absolute.startswith(prefix):
            rel = absolute[len(prefix):]
            candidate = TRAINING / rel
            if candidate.is_file():
                need(sha(candidate) == digest, 'Local prior-input digest differs');local_input_hashes += 1
    code = ast.parse((SOURCE / 'railway_evaluate_independent_20261207.py').read_text())
    forbidden = {'fit', 'backward', 'step', 'zero_grad', 'AdamW', 'Optimizer'}
    calls = {n.func.attr for n in ast.walk(code) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
    need(not calls & forbidden, 'Evaluation runner contains an executed training/optimizer call')
    need(not list(STUDY.rglob('*.pt')) and not list(STUDY.rglob('*.joblib'))
         and not list(STUDY.rglob('*.jsonl')), 'Unexpected weight/dataset payload')
    need(export['new_training'] is False and export['checkpoint_deserialization'] is False
         and export['checkpoint_bytes_included'] is False and export['raw_narratives_included'] is False
         and export['test_dataset_included'] is False, 'Review export scope differs')
    result = {'status': 'HELDOUT_SOURCE_SELECTION_EXPOSURE_AND_RECORD_INTEGRITY_PASSED',
        'original_delivered_zip_sha256': DELIVERY_SHA,
        'source_files_match_original_delivery': len(actual_source),
        'code_commitments_verified': len(protocol['code_sha256']),
        'study_artifact_hashes_and_sizes_verified': len(export['source_files']),
        'frozen_neural_checkpoint_selections_verified': len(NEURAL),
        'fixed_cpu_baseline_selections_verified': len(BASELINES),
        'selected_server_model_byte_receipts_consistent': len(expected_weight_bytes),
        'preserved_training_source_files_verified': len(train_files),
        'pretest_validation_receipts_verified': len(replay_times),
        'maximum_recorded_pretest_probability_error': max(replay_errors),
        'test_completion_receipts_verified': len(test_times),
        'locally_available_prior_input_hashes_verified': local_input_hashes,
        'bootstrap_specification_unchanged_from_pretraining_plan': True,
        'embedded_exposure_registry_canonical_hash_verified': True,
        'actual_server_exposure_registry_file_available_locally': False,
        'recorded_environment_matches_training': True,
        'no_optimizer_or_training_call_in_evaluation_driver': True,
        'times_utc': {'protocol_created': protocol_time.isoformat(),
            'earliest_pretest_replay_completed': min(replay_times).isoformat(),
            'latest_pretest_replay_completed': max(replay_times).isoformat(),
            'barrier_completed': barrier_time.isoformat(), 'test_exposure_registered': exposure_time.isoformat(),
            'earliest_test_predictor_completed': min(test_times).isoformat(),
            'latest_test_predictor_completed': max(test_times).isoformat(),
            'evaluation_completed': complete_time.isoformat()},
        'limitations': ['Model weights, raw CSV, private prepared datasets and the external lab registry are absent locally; their byte identity/reconstruction/exclusive-write behavior is supported by matching execution code and consistent server receipts, not independently repeated here.',
            'This audit rehashes exported records and cross-binds frozen choices to the previous accepted training artifacts; separate numerical auditing checks CSV predictions and bootstrap calculations.',
            'Source and record consistency cannot establish execution beyond the supplied provenance evidence or full-training bitwise repeatability.']}
    (ROOT / 'integrity_verified.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    run()
