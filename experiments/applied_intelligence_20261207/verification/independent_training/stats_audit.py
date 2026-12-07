"""Independent validation CSV/selection/statistics audit; no model package imports."""
from pathlib import Path
import csv
import hashlib
import itertools
import json
import math
import re
import statistics

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE / 'study'
MODES = ('text', 'concat', 'gated', 'ungated', 'scalar', 'published_attention')
SEEDS = (65, 66, 67, 68, 69)
FIELDS = ['example_id', 'group_id', 'true', 'predicted', 'p0', 'p1']
read = lambda p: json.loads(p.read_text(encoding='utf-8'))


def need(ok, message):
    if not ok:
        raise AssertionError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def checked_ref(ref):
    path = STUDY / ref['path']
    need(STUDY.resolve() in path.resolve().parents, 'Reference outside study')
    need(path.is_file() and sha(path.read_bytes()) == ref['sha256'], 'Reference hash: ' + str(path))
    return path


BASE_IDENTITIES = None
CACHE = {}


def prediction_metrics(path):
    global BASE_IDENTITIES
    path = path.resolve()
    if path in CACHE:
        return CACHE[path]
    raw = path.read_bytes()
    with path.open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        need(reader.fieldnames == FIELDS, 'Unexpected CSV header: ' + str(path))
        rows = list(reader)
    need(len(rows) == 3396 and all(None not in r and None not in r.values() for r in rows),
         'Incomplete CSV: ' + str(path))
    ids = []
    y, pred, probability = [], [], []
    for r in rows:
        eid, gid = r['example_id'], r['group_id']
        need(re.fullmatch('[0-9]+', eid) is not None and re.fullmatch('[0-9a-f]{64}', gid) is not None,
             'Invalid example/group ID')
        need(r['true'] in ('0', '1') and r['predicted'] in ('0', '1'), 'Nonbinary class')
        ids.append((eid, gid, int(r['true'])))
        y.append(int(r['true'])); pred.append(int(r['predicted']))
        probability.append([float(r['p0']), float(r['p1'])])
    need(len({r[0] for r in ids}) == 3396 and len({r[1] for r in ids}) == 175, 'ID/group support')
    if BASE_IDENTITIES is None:
        BASE_IDENTITIES = ids
    need(ids == BASE_IDENTITIES, 'Validation identity/order/labels changed')
    y, pred, probability = np.array(y), np.array(pred), np.array(probability)
    need(np.array_equal(np.bincount(y, minlength=2), [615, 2781]), 'Class support')
    need(np.isfinite(probability).all() and (probability >= 0).all() and (probability <= 1).all()
         and np.max(np.abs(probability.sum(1) - 1)) <= 1e-5, 'Invalid probabilities')
    need(np.array_equal(probability.argmax(1), pred), 'Argmax mismatch')
    cm = np.zeros((2, 2), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    tp = np.diag(cm)
    support, positive = cm.sum(1), cm.sum(0)
    precision = np.divide(tp, positive, out=np.zeros(2), where=positive != 0)
    recall = tp / support
    f1 = 2 * tp / (support + positive)
    classwise = [dict(label=k, support=int(support[k]), precision=float(precision[k]),
                      recall=float(recall[k]), f1=float(f1[k])) for k in range(2)]
    result = dict(sha256=sha(raw), macro_f1=float(f1.mean()), accuracy=float(tp.sum()/3396),
                  confusion_matrix=cm.tolist(), classwise=classwise,
                  identities=[(r[0], r[1]) for r in ids], truth=y.tolist(), predicted=pred.tolist(),
                  probabilities=probability)
    CACHE[path] = result
    return result


def compare_metrics(actual, expected):
    for key in ('macro_f1', 'accuracy'):
        need(abs(actual[key] - expected[key]) <= 1e-12, 'Metric mismatch: ' + key)
    need(actual['confusion_matrix'] == expected['confusion_matrix'], 'Confusion mismatch')
    if 'classwise' in expected:
        need(len(actual['classwise']) == len(expected['classwise']) == 2, 'Classwise length differs')
        for a, b in zip(actual['classwise'], expected['classwise']):
            need(a['label'] == b['label'] and a['support'] == b['support'], 'Classwise support')
            for key in ('precision', 'recall', 'f1'):
                need(abs(a[key] - b[key]) <= 1e-12, 'Classwise mismatch: ' + key)


def describe(values):
    return dict(values=values, mean=statistics.mean(values), sample_standard_deviation=statistics.stdev(values))


def contrast(a, b):
    d = [x-y for x, y in zip(a, b)]
    m, sd = statistics.mean(d), statistics.stdev(d)
    half = 2.7764451051977987 * sd / math.sqrt(5)
    obs = abs(sum(d))
    p = sum(abs(sum(s*x for s, x in zip(sign, d))) >= obs - 1e-14
            for sign in itertools.product((-1, 1), repeat=5)) / 32
    return dict(values_pp=[100*x for x in d], mean_difference_pp=100*m,
                sample_sd_difference_pp=100*sd, exploratory_t95_pp=[100*(m-half), 100*(m+half)],
                exact_two_sided_signflip=p, wins=sum(x > 0 for x in d), losses=sum(x < 0 for x in d))


def audit():
    summary = read(STUDY / 'validation_summary.json')
    study_done = read(STUDY / 'completion.json')
    need(study_done['fits_completed'] == 30 and study_done['test_evaluated'] is False,
         'Study not complete or test scored')
    results, epochs, orders = [], [], {}
    max_replay_error, changed_replay = 0., 0
    epoch_count = 0
    for seed in SEEDS:
        for mode in MODES:
            fit = STUDY / ('seed_' + str(seed)) / mode
            done = read(fit / 'completion.json')
            need(done['seed'] == seed and done['mode'] == mode and done['test_evaluated'] is False,
                 'Fit identity or test exposure')
            history = read(checked_ref(done['history']))['epochs']
            best, best_epoch, stale = None, None, 0
            for i, entry in enumerate(history, 1):
                need(entry['epoch'] == i and entry['training_records'] == 15850
                     and entry['training_minibatches'] == 1982, 'Epoch support')
                need(math.isfinite(entry['training_loss']) and entry['training_loss'] >= 0
                     and all(math.isfinite(entry[k]) and entry[k] > 0
                             for k in ('train_seconds', 'validation_seconds')), 'Invalid loss/timing')
                got = prediction_metrics(checked_ref(entry['validation_predictions']))
                compare_metrics(got, entry)
                improved = best is None or got['macro_f1'] > best
                if improved:
                    best, best_epoch, stale = got['macro_f1'], i, 0
                else:
                    stale += 1
                stop = 'EARLY_STOPPED' if i >= 5 and stale >= 3 else ('CAP_REACHED' if i == 20 else None)
                ctl = dict(best_epoch=best_epoch, best_f1=best, improved=improved, last_epoch=i,
                           stale=stale, stop_reason=stop)
                need(entry['control'] == ctl, 'Selection control differs')
                if i < len(history):
                    need(stop is None, 'Continued past stopping rule')
                key = (seed, i)
                fingerprint = entry['training_order_sha256']
                need(re.fullmatch('[0-9a-f]{64}', fingerprint) is not None, 'Invalid order hash')
                need(orders.setdefault(key, fingerprint) == fingerprint, 'Paired sample order differs')
                epochs.append(dict(seed=seed, mode=mode, epoch=i, macro_f1=got['macro_f1'],
                    accuracy=got['accuracy'], training_loss=entry['training_loss'],
                    train_seconds=entry['train_seconds'], validation_seconds=entry['validation_seconds']))
                epoch_count += 1
            need(stop is not None and len(history) == done['last_epoch'] and best_epoch == done['best_epoch']
                 and stop == done['stop_reason'], 'Fit summary selection')
            selected = prediction_metrics(checked_ref(done['best_validation_predictions']))
            compare_metrics(selected, dict(macro_f1=done['best_validation_macro_f1'],
                 accuracy=done['best_validation_accuracy'], confusion_matrix=done['confusion_matrix'],
                 classwise=done['classwise']))
            need(done['best_validation_predictions'] == history[best_epoch-1]['validation_predictions'],
                 'Selected predictions not strict maximum')
            replay = read(checked_ref(done['best_checkpoint_replay']))
            repeated = prediction_metrics(checked_ref(replay['replayed_predictions']))
            error = float(np.max(np.abs(selected['probabilities']-repeated['probabilities'])))
            changed = int(np.count_nonzero(np.array(selected['predicted']) != repeated['predicted']))
            need(changed == replay['changed_classes'] == 0 and error == replay['maximum_probability_absolute_error']
                 and np.allclose(selected['probabilities'], repeated['probabilities'], atol=1e-6, rtol=1e-5),
                 'Replay error')
            need(replay['saved_selected_predictions'] == done['best_validation_predictions']
                 and replay['checkpoint'] == done['best_checkpoint'], 'Replay anchors')
            max_replay_error = max(max_replay_error, error); changed_replay += changed
            train_seconds = sum(e['train_seconds'] for e in history)
            val_seconds = sum(e['validation_seconds'] for e in history)
            need(abs(train_seconds-done['training_seconds']) <= 1e-9
                 and abs(val_seconds-done['validation_seconds']) <= 1e-9, 'Timing summary')
            need(summary['results'][str(seed)][mode] == done, 'Summary fit differs')
            results.append(dict(seed=seed, mode=mode, best_epoch=best_epoch, last_epoch=len(history),
                 stop_reason=stop, macro_f1=selected['macro_f1'], accuracy=selected['accuracy'],
                 classwise=selected['classwise'], confusion_matrix=selected['confusion_matrix'],
                 training_seconds=train_seconds, validation_seconds=val_seconds,
                 max_replay_probability_error=error, changed_replay_classes=changed))
    baseline_done = read(STUDY / 'classical_baselines/completion.json')
    baselines = {}
    for name, item in baseline_done['results'].items():
        got = prediction_metrics(checked_ref(item['predictions']))
        compare_metrics(got, item['metrics'])
        baselines[name] = {k: got[k] for k in ('macro_f1', 'accuracy', 'confusion_matrix', 'classwise')}
        baselines[name]['predicted_class_counts'] = [got['predicted'].count(k) for k in (0, 1)]
        baselines[name]['p0_range'] = [float(got['probabilities'][:,0].min()), float(got['probabilities'][:,0].max())]
    conditions = {}
    for mode in MODES:
        items = [r for r in results if r['mode'] == mode]
        values = [r['macro_f1'] for r in items]
        conditions[mode] = describe(values)
        need(values == summary['conditions'][mode]['values'], 'Condition values')
        for key in ('mean', 'sample_standard_deviation'):
            need(abs(conditions[mode][key]-summary['conditions'][mode][key]) <= 1e-15, 'Condition aggregate')
        conditions[mode]['accuracy'] = describe([r['accuracy'] for r in items])
        conditions[mode]['mean_classwise'] = [dict(label=k,
            **{field: statistics.mean(r['classwise'][k][field] for r in items)
               for field in ('precision', 'recall', 'f1')}) for k in (0, 1)]
        conditions[mode]['selected_last_epochs'] = [[r['best_epoch'],r['last_epoch']] for r in items]
    contrasts = {mode: contrast(conditions['gated']['values'], conditions[mode]['values'])
                 for mode in MODES if mode != 'gated'}
    need(epoch_count == 193 and len(CACHE) == 225, 'Unexpected audit coverage')
    report = dict(status='INDEPENDENT_VALIDATION_CSV_AND_SELECTION_AUDIT_PASSED',
        coverage=dict(fits=30, epoch_csvs=epoch_count, replay_csvs=30, baseline_csvs=2,
            unique_csv_files=len(CACHE), prediction_rows=len(CACHE)*3396, validation_cases=3396,
            validation_groups=175, class_support=[615,2781], unique_seed_epoch_order_keys=len(orders)),
        conditions=conditions, gated_minus_comparator=contrasts, baselines=baselines, fits=results,
        stopping=dict(early_stopped=sum(r['stop_reason']=='EARLY_STOPPED' for r in results),
                      cap_reached=sum(r['stop_reason']=='CAP_REACHED' for r in results)),
        training_hours=sum(r['training_seconds'] for r in results)/3600,
        validation_hours=sum(r['validation_seconds'] for r in results)/3600,
        replay=dict(max_probability_absolute_error=max_replay_error, changed_classes=changed_replay),
        test_scored=False, prior_historical_railway_test_access=True,
        limitations=['All reported model metrics are selected validation outcomes, not held-out test results.',
                    'Five-seed paired intervals/sign-flips are exploratory and conditional on reused validation.',
                    'Export lacks checkpoint weights; no independent tensor loading or replay inference was performed locally.',
                    'Repeated prediction rows do not increase independent validation sample size; grouped rows are dependent.',
                    'Timing is observational and excludes setup/checkpoint/replay overhead; no controlled efficiency ranking.'])
    (HERE/'stats_verified.json').write_text(json.dumps(report,indent=2)+'\n')
    with (HERE/'stats_selected_fits.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['seed','mode','best_epoch','last_epoch','stop_reason','macro_f1','accuracy',
            'class0_precision','class0_recall','class0_f1','class1_precision','class1_recall','class1_f1'])
        writer.writeheader()
        for r in results:
            row={k:r[k] for k in writer.fieldnames if k in r}
            for k in (0,1):
                for field in ('precision','recall','f1'):row['class'+str(k)+'_'+field]=r['classwise'][k][field]
            writer.writerow(row)
    with (HERE/'stats_epochs.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(epochs[0]));writer.writeheader();writer.writerows(epochs)
    print(json.dumps({k:v for k,v in report.items() if k not in ('fits','conditions')},indent=2))
    print('CONDITIONS',json.dumps(conditions,indent=2))


if __name__ == '__main__':
    audit()
