"""Independent held-out prediction and component-bootstrap audit, without models."""
from pathlib import Path
import csv
import hashlib
import json
import statistics

import numpy as np

ROOT = Path(__file__).resolve().parent
STUDY = ROOT / 'study'
OLD = ROOT.parent / 'independent_results_review_20261207' / 'study'
MODES = ('text', 'concat', 'gated', 'ungated', 'scalar', 'published_attention')
SEEDS = (65, 66, 67, 68, 69)
KEYS = tuple('seed_{}/{}'.format(seed, mode) for seed in SEEDS for mode in MODES) + (
    'baseline/majority', 'baseline/structured_logistic')
COMPARATORS = ('ungated', 'scalar', 'concat', 'text', 'published_attention')
FIELDS = ['example_id', 'group_id', 'true', 'predicted', 'p0', 'p1']


def need(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reference(root, item):
    path = root / item['path']
    need(root.resolve() in path.resolve().parents and not path.is_symlink(), 'Invalid reference path')
    need(sha(path) == item['sha256'], 'Prediction or metric hash differs')
    return path


def close(actual, expected, atol=1e-12):
    if isinstance(expected, dict):
        need(set(actual) == set(expected), 'Dictionary fields differ')
        for key in expected:
            close(actual[key], expected[key], atol)
    elif isinstance(expected, (list, tuple)):
        need(len(actual) == len(expected), 'Array length differs')
        for a, b in zip(actual, expected):
            close(a, b, atol)
    elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
        need(np.isfinite(actual) and abs(actual - expected) <= atol, 'Numerical value differs')
    else:
        need(actual == expected, 'Non-numerical value differs')


def scores(confusion):
    cm = np.asarray(confusion, dtype=np.int64)
    rows, cols, tp = cm.sum(1), cm.sum(0), np.diag(cm)
    p = np.divide(tp, cols, out=np.zeros(2), where=cols != 0)
    r = np.divide(tp, rows, out=np.zeros(2), where=rows != 0)
    f = np.divide(2 * tp, rows + cols, out=np.zeros(2), where=(rows + cols) != 0)
    return {'macro_f1': float(f.mean()), 'accuracy': float(tp.sum() / cm.sum()),
            'confusion_matrix': cm.tolist(), 'classwise': [
                {'label': k, 'support': int(rows[k]), 'precision': float(p[k]),
                 'recall': float(r[k]), 'f1': float(f[k])} for k in (0, 1)]}


def parse(path, expected_groups):
    with path.open(encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        need(reader.fieldnames == FIELDS, 'Unexpected prediction fields')
        rows = list(reader)
    need(len(rows) == 3396 and all(None not in r and None not in r.values() for r in rows),
         'Prediction row count/shape differs')
    identities = [(r['example_id'], r['group_id']) for r in rows]
    need(len({x[0] for x in identities}) == 3396
         and all(a and all(c in '0123456789' for c in a)
                 and len(b) == 64 and all(c in '0123456789abcdef' for c in b)
                 for a, b in identities), 'Prediction identifiers are invalid')
    need(len({x[1] for x in identities}) == expected_groups, 'Group count differs')
    need(all(r['true'] in ('0', '1') and r['predicted'] in ('0', '1') for r in rows),
         'Class encoding differs')
    truth = np.array([int(r['true']) for r in rows], dtype=np.int64)
    prediction = np.array([int(r['predicted']) for r in rows], dtype=np.int64)
    probability = np.array([[float(r['p0']), float(r['p1'])] for r in rows])
    need(np.bincount(truth, minlength=2).tolist() == [615, 2781], 'Class support differs')
    need(np.isfinite(probability).all() and (probability >= 0).all() and (probability <= 1).all()
         and np.max(np.abs(probability.sum(1) - 1)) <= 1e-5
         and np.array_equal(prediction, probability.argmax(1)), 'Probabilities/argmax differ')
    confusion = np.bincount(2 * truth + prediction, minlength=4).reshape(2, 2)
    return {'identities': identities, 'truth': truth, 'predicted': prediction,
            'probability': probability, 'metrics': scores(confusion)}


def describe(values):
    return {'values': values, 'mean': statistics.mean(values),
            'sample_standard_deviation': statistics.stdev(values)}


def main():
    summary = read(STUDY / 'test_summary.json')
    results, fits, common_test, common_val = {}, [], None, None
    replay_errors, replay_changed, byte_identical = [], [], 0
    validation_seconds, test_seconds = 0., 0.
    for key in KEYS:
        done = read(STUDY / 'test_predictions' / key / 'completion.json')
        need(done['model_key'] == key and done['test_evaluated'] is True
             and done['training_performed'] is False, 'Held-out receipt scope differs')
        test_path = reference(STUDY, done['predictions'])
        saved = parse(test_path, 176)
        if common_test is None:
            common_test = saved['identities'], saved['truth']
        need(saved['identities'] == common_test[0] and np.array_equal(saved['truth'], common_test[1]),
             'Test identities/truth differ across models')
        close(done['metrics'], saved['metrics'])
        close(read(reference(STUDY, done['metrics_artifact'])), saved['metrics'])
        close(summary['per_predictor'][key], saved['metrics'])
        pre = read(STUDY / 'pretest_validation' / key / 'completion.json')
        new_path = reference(STUDY, pre['predictions'])
        old_path = reference(OLD, pre['saved_validation_predictions'])
        validation = parse(new_path, 175)
        old = parse(old_path, 175)
        if common_val is None:
            common_val = validation['identities'], validation['truth']
        need(validation['identities'] == common_val[0] == old['identities']
             and np.array_equal(validation['truth'], common_val[1])
             and np.array_equal(validation['truth'], old['truth']), 'Pretest validation identities differ')
        error = float(np.abs(validation['probability'] - old['probability']).max())
        changed = int(np.count_nonzero(validation['predicted'] != old['predicted']))
        need(error == pre['maximum_probability_absolute_error'] == 0
             and changed == pre['changed_classes'] == 0, 'Pretest probabilities or classes differ')
        need(new_path.read_bytes() == old_path.read_bytes(), 'Pretest CSV bytes differ from training selection')
        byte_identical += 1
        close(validation['metrics'], pre['metrics'])
        close(read(reference(STUDY, pre['metrics_artifact'])), validation['metrics'])
        replay_errors.append(error); replay_changed.append(changed)
        validation_seconds += pre['inference_seconds']; test_seconds += done['inference_seconds']
        results[key] = saved
        fits.append({'model_key': key, **saved['metrics'], 'inference_seconds': done['inference_seconds'],
                     'prediction_sha256': sha(test_path)})
    test_ids, test_groups = {a for a, b in common_test[0]}, {b for a, b in common_test[0]}
    val_ids, val_groups = {a for a, b in common_val[0]}, {b for a, b in common_val[0]}
    need(not test_ids & val_ids and not test_groups & val_groups, 'Validation/test overlap')

    conditions = {}
    for mode in MODES:
        per_seed = [results['seed_{}/{}'.format(seed, mode)]['metrics'] for seed in SEEDS]
        conditions[mode] = {**describe([d['macro_f1'] for d in per_seed]),
            'accuracy': describe([d['accuracy'] for d in per_seed]),
            'mean_classwise': [{**{'label': k, 'support': (615, 2781)[k]},
                **{metric: statistics.mean(d['classwise'][k][metric] for d in per_seed)
                   for metric in ('precision', 'recall', 'f1')}} for k in (0, 1)]}
        for field in ('values', 'mean', 'sample_standard_deviation', 'accuracy', 'mean_classwise'):
            close(conditions[mode][field], summary['conditions'][mode][field])
    baselines = {}
    for key in ('majority', 'structured_logistic'):
        d = results['baseline/' + key]
        close(d['metrics'], summary['baselines'][key])
        baselines[key] = {**d['metrics'], 'predicted_class_counts': np.bincount(d['predicted'], minlength=2).tolist(),
                         'p0_range': [float(d['probability'][:, 0].min()), float(d['probability'][:, 0].max())]}

    # Independent reproduction: one complete PCG64 draw tensor, then a separate
    # bincount implementation of component multiplicities, rather than the
    # shipped source's draw-chunk/add.at loop.
    groups = sorted(test_groups)
    group_map = {name: i for i, name in enumerate(groups)}
    group_indices = np.array([group_map[b] for a, b in common_test[0]], dtype=np.int64)
    counts = np.zeros((32, 176, 2, 2), dtype=np.int64)
    for index, key in enumerate(KEYS):
        row = results[key]
        np.add.at(counts[index], (group_indices, row['truth'], row['predicted']), 1)
    rng = np.random.Generator(np.random.PCG64(20261207))
    draws = rng.integers(0, 176, size=(20000, 176), dtype=np.int64)
    draw_sha = hashlib.sha256(draws.astype('<i8', copy=False).tobytes()).hexdigest()
    need(draw_sha == summary['bootstrap']['component_draws_sha256_little_endian_int64'],
         'Frozen component draws differ')
    multiplicities = np.bincount((draws + 176 * np.arange(20000)[:, None]).reshape(-1),
                                minlength=20000 * 176).reshape(20000, 176)
    need(np.all(multiplicities.sum(1) == 176), 'Component sample counts differ')
    sampled = (multiplicities.astype(np.float64) @ counts.transpose(1, 0, 2, 3).reshape(176, 128)).reshape(20000, 32, 2, 2)
    # Independently verify seven whole-component draws by explicit row duplication.
    row_members = [np.flatnonzero(group_indices == i) for i in range(176)]
    for b in range(7):
        selected_rows = np.concatenate([row_members[g] for g in draws[b]])
        for m, key in enumerate(KEYS):
            actual = np.bincount(2 * results[key]['truth'][selected_rows]
                                + results[key]['predicted'][selected_rows], minlength=4).reshape(2, 2)
            need(np.array_equal(sampled[b, m], actual), 'Component resampling differs from explicit row duplication')
    tp = np.stack((sampled[:, :, 0, 0], sampled[:, :, 1, 1]), axis=-1)
    denom = sampled.sum(-1) + sampled.sum(-2)
    class_f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom != 0)
    predictor_f1 = class_f1.mean(-1)
    sampled_means = {mode: predictor_f1[:, [KEYS.index('seed_{}/{}'.format(seed, mode)) for seed in SEEDS]].mean(1)
                     for mode in MODES}
    contrasts = {}
    for mode in COMPARATORS:
        key = 'gated_minus_' + mode
        differences = [a - b for a, b in zip(conditions['gated']['values'], conditions[mode]['values'])]
        interval = np.quantile(sampled_means['gated'] - sampled_means[mode], [.005, .995], method='linear')
        expected = summary['primary_contrasts'][key]
        close(differences, expected['paired_seed_differences'])
        close(float(statistics.mean(differences)), expected['mean_difference'])
        close(interval.tolist(), [expected['bootstrap_interval_nominal_99'][q] for q in ('lower', 'upper')])
        contrasts[key] = {'values_pp': [100 * d for d in differences],
            'mean_difference_pp': 100 * statistics.mean(differences),
            'sample_sd_difference_pp': 100 * statistics.stdev(differences),
            'positive_seed_differences': sum(d > 0 for d in differences),
            'negative_seed_differences': sum(d < 0 for d in differences),
            'nominal_99_component_bootstrap_interval_pp': (100 * interval).tolist(),
            'interval_entirely_below_zero': bool(interval[1] < 0)}

    out = {'status': 'INDEPENDENT_HELDOUT_METRICS_AND_FROZEN_BOOTSTRAP_VERIFIED',
        'coverage': {'test_predictors': 32, 'neural_predictors': 30, 'cpu_baselines': 2,
            'pretest_validation_replays': 32, 'prediction_csv_files': 64, 'prediction_rows': 217344,
            'test_cases': 3396, 'test_components': 176, 'validation_components': 175,
            'class_support': [615, 2781], 'test_validation_id_overlap': 0, 'test_validation_component_overlap': 0,
            'pretest_csvs_byte_identical_to_training_selection': byte_identical,
            'pretest_maximum_probability_error': max(replay_errors), 'pretest_changed_classes': sum(replay_changed)},
        'conditions': conditions, 'baselines': baselines, 'primary_contrasts': contrasts,
        'bootstrap': {'replicates': 20000, 'seed': 20261207, 'resampling_unit': 'whole frozen connected component',
            'draws_per_replicate': 176, 'draw_sha256_little_endian_int64': draw_sha,
            'draws_explicitly_checked_by_row_duplication': 7, 'paired_across_all_predictors': True,
            'seed_aggregation': 'macro-F1 separately per fitted seed before mean of five',
            'quantiles': [.005, .995], 'method': 'linear', 'replicates_dropped': 0,
            'nominal_interval_confidence': .99, 'primary_contrasts': 5,
            'conditional_scope': 'This fixed test split and these fitted seeds; no training-seed resampling or universal population coverage guarantee'},
        'pretest_validation_inference_seconds_total': validation_seconds,
        'test_inference_seconds_total': test_seconds, 'fits': fits,
        'limitations': ['Checkpoint weights and private raw/prepared data are absent; no local tensor replay or private-data reconstruction was performed.',
            'The two below-zero planned intervals apply conditionally to this fixed test split and fitted seeds; their upper bounds are close to zero.',
            'Intervals including zero do not demonstrate equivalence. The results do not prove universal VCF inferiority.',
            'Grouped recommendation-label classification is not prospective railway prediction; exact matching does not detect all near duplicates.']}
    (ROOT / 'metrics_verified.json').write_text(json.dumps(out, indent=2, allow_nan=False) + '\n')
    with (ROOT / 'metrics_test_predictors.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['model_key','macro_f1','accuracy','class0_precision','class0_recall','class0_f1','class1_precision','class1_recall','class1_f1','inference_seconds'])
        for row in fits:
            writer.writerow([row['model_key'], row['macro_f1'], row['accuracy'],
                             *[row['classwise'][k][metric] for k in (0, 1) for metric in ('precision', 'recall', 'f1')], row['inference_seconds']])
    with (ROOT / 'metrics_primary_contrasts.csv').open('w', newline='') as f:
        writer = csv.writer(f); writer.writerow(['contrast','mean_pp','lower_nominal99_pp','upper_nominal99_pp','positive_seeds','negative_seeds'])
        for key, row in contrasts.items():
            writer.writerow([key, row['mean_difference_pp'], *row['nominal_99_component_bootstrap_interval_pp'], row['positive_seed_differences'], row['negative_seed_differences']])
    print(json.dumps({k: v for k, v in out.items() if k not in ('fits', 'conditions', 'baselines')}, indent=2))


if __name__ == '__main__':
    main()
