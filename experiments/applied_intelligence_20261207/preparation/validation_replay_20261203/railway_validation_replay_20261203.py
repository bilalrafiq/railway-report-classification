#!/usr/bin/env python3
"""Replay nine archived validation checkpoints. Never fits or scores test data.

Python 3.8; intended environment: zyrailway, torch 2.0.0+cu118,
transformers 4.46.3, numpy 1.24.4. All outputs go into one new directory.
"""
import argparse
from collections.abc import Mapping
import csv
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace


NUM = ['TEMP', 'TRNSPD', 'TONS', 'CARS']
CAT = ['STATE', 'VISIBLTY', 'WEATHER', 'TRKCLAS', 'TYPTRK', 'PASSTRN', 'TRNDIR']
MODES = ('text', 'concat', 'gated')
SEEDS = (62, 63, 64)
EXPECTED_COMMIT = '2eb0c9a7363c7889ef74ad90409f761f6ca79321'
EXPECTED_CASES = 6188
EXPECTED_SUPPORT = [2556, 2511, 1121]
TOLERANCES = {'probability_atol': 1e-6, 'probability_rtol': 1e-5,
              'row_sum_atol': 1e-5, 'metric_atol': 1e-12}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    before = path.stat()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    after = path.stat()
    require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
            'File changed while hashing: {}'.format(path))
    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save_json(path, data):
    # Each receipt is a new file; preserve any existing run instead of replacing it.
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')


def verified_hash(path, expected, identities):
    actual = sha(path)
    require(actual == expected, 'SHA256 mismatch: {}'.format(path))
    identities[str(path)] = actual


def git_read(repo, *args):
    result = subprocess.run(['git', '--no-optional-locks', '-c', 'core.fsmonitor=false',
                             '-C', str(repo)] + list(args), check=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return result.stdout.strip()


def read_prediction_csv(path):
    import numpy as np
    with path.open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames == ['incident_id', 'true', 'predicted', 'p0', 'p1', 'p2'],
                'Unexpected archived validation CSV columns: {}'.format(path))
        rows = list(reader)
    require(len(rows) == EXPECTED_CASES, 'Wrong archived validation size: {}'.format(path))
    ids = [r['incident_id'] for r in rows]
    require(len(set(ids)) == len(ids), 'Duplicate archived incident IDs: {}'.format(path))
    truth = np.asarray([int(r['true']) for r in rows], dtype=np.int64)
    pred = np.asarray([int(r['predicted']) for r in rows], dtype=np.int64)
    prob = np.asarray([[float(r[k]) for k in ('p0', 'p1', 'p2')] for r in rows], dtype=np.float64)
    validate_probabilities(prob)
    require(np.array_equal(pred, prob.argmax(1)), 'Archived predicted/argmax mismatch: {}'.format(path))
    require(np.isin(truth, [0, 1, 2]).all(), 'Invalid archived labels')
    return ids, truth, pred, prob


def validate_probabilities(prob):
    import numpy as np
    require(prob.shape == (EXPECTED_CASES, 3), 'Wrong probability dimensions')
    require(np.isfinite(prob).all(), 'Nonfinite probability')
    require(((prob >= 0) & (prob <= 1)).all(), 'Probability outside [0,1]')
    require(np.allclose(prob.sum(1), 1, rtol=0, atol=TOLERANCES['row_sum_atol']),
            'Probability rows do not sum to one')


def calculate_metrics(truth, pred):
    import numpy as np
    require(np.isin(truth, [0, 1, 2]).all() and np.isin(pred, [0, 1, 2]).all(), 'Invalid class')
    cm = np.zeros((3, 3), dtype=np.int64)
    np.add.at(cm, (truth, pred), 1)
    denominator = cm.sum(0) + cm.sum(1)
    f1 = np.divide(2.0 * cm.diagonal(), denominator,
                   out=np.zeros(3, dtype=np.float64), where=denominator != 0)
    return {'macro_f1': float(f1.mean()), 'accuracy': float(cm.trace() / cm.sum()),
            'confusion_matrix': cm.tolist()}


def metrics_match(actual, expected):
    return (actual['confusion_matrix'] == expected['confusion_matrix']
            and abs(actual['macro_f1'] - expected['macro_f1']) <= TOLERANCES['metric_atol']
            and abs(actual['accuracy'] - expected['accuracy']) <= TOLERANCES['metric_atol'])


def compare_replay(ids, truth, prob, reference, expected_metrics):
    import numpy as np
    ref_ids, ref_truth, ref_pred, ref_prob = reference
    validate_probabilities(prob)
    pred = prob.argmax(1)
    close = np.isclose(prob, ref_prob, atol=TOLERANCES['probability_atol'],
                       rtol=TOLERANCES['probability_rtol'])
    changed = np.flatnonzero(pred != ref_pred)
    bad_prob_rows = np.flatnonzero(~close.all(1))
    actual_metrics = calculate_metrics(truth, pred)
    checks = {'incident_order_equal': ids == ref_ids,
              'incident_sets_equal': set(ids) == set(ref_ids),
              'labels_equal': bool(np.array_equal(truth, ref_truth)),
              'predicted_classes_equal': len(changed) == 0,
              'probabilities_within_fixed_tolerance': bool(close.all()),
              'metrics_match': metrics_match(actual_metrics, expected_metrics)}
    diagnostic_rows = sorted(set(changed.tolist()) | set(bad_prob_rows.tolist()))[:25]
    return {'passed': all(checks.values()), 'checks': checks,
            'metrics': actual_metrics, 'expected_metrics': {
                k: expected_metrics[k] for k in ('macro_f1', 'accuracy', 'confusion_matrix')},
            'probability_max_absolute_error': float(np.max(np.abs(prob - ref_prob))),
            'probability_values_outside_tolerance': int((~close).sum()),
            'probability_rows_outside_tolerance': int(len(bad_prob_rows)),
            'changed_class_count': int(len(changed)),
            'probabilities_exactly_equal': bool(np.array_equal(prob, ref_prob)),
            'first_disagreements': [{'incident_id': ids[i], 'saved_class': int(ref_pred[i]),
                                     'replayed_class': int(pred[i]),
                                     'saved_probabilities': ref_prob[i].tolist(),
                                     'replayed_probabilities': prob[i].tolist()}
                                    for i in diagnostic_rows]}


def write_predictions(path, ids, truth, prob):
    with path.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['incident_id', 'true', 'predicted', 'p0', 'p1', 'p2'])
        writer.writerows([gid, int(y), int(p.argmax())] + p.tolist()
                         for gid, y, p in zip(ids, truth, prob))


def run(args, out):
    # These are process-local settings; no package installation or configuration edit.
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ.setdefault(name, '2')
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    sys.dont_write_bytecode = True
    import numpy as np
    import torch
    import transformers
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoTokenizer

    expected_versions = {'torch': '2.0.0+cu118', 'transformers': '4.46.3', 'numpy': '1.24.4',
                         'scikit-learn': '1.3.2', 'tokenizers': '0.20.3'}
    actual_versions = {'torch': str(torch.__version__), 'transformers': transformers.__version__,
                       'numpy': np.__version__, 'scikit-learn': importlib.metadata.version('scikit-learn'),
                       'tokenizers': importlib.metadata.version('tokenizers')}
    save_json(out / 'environment.json', {'python': sys.version, 'packages': actual_versions,
              'torch_file': torch.__file__, 'transformers_file': transformers.__file__,
              'numpy_file': np.__file__, 'cuda_runtime': torch.version.cuda})
    require(actual_versions == expected_versions, 'Scientific package versions differ; inspect environment.json')
    require(torch.cuda.is_available(), 'CUDA is unavailable; no CPU fallback for this replay')
    repo, work = args.repo.resolve(), args.work.resolve()
    require(git_read(repo, 'rev-parse', 'HEAD') == EXPECTED_COMMIT, 'Unexpected repository commit')
    require(not git_read(repo, 'status', '--porcelain=v1'), 'Repository has local changes')
    source = work / 'results/development_v10_20261115_132741_435856'
    plm = work / 'pretrained_models/roberta-base-v10'
    original = repo / 'src/original_model'
    runs = {62: work / 'results/neural_development_v10_seed62_20261115_143518',
            63: work / 'results/neural_repeat_v10_20261115_170240/seed_63',
            64: work / 'results/neural_repeat_v10_20261115_170240/seed_64'}
    archives = {62: repo / 'results/neural_seed62',
                63: repo / 'results/neural_repeats/neural_repeat_v10_20261115_170240/seed_63',
                64: repo / 'results/neural_repeats/neural_repeat_v10_20261115_170240/seed_64'}
    frozen = read_json(repo / 'results/final/frozen_protocol.json')
    identities = {str(repo / 'results/final/frozen_protocol.json'): sha(repo / 'results/final/frozen_protocol.json')}
    protocols, processors, references, expected = {}, {}, {}, {}
    print('Checking all inputs and archived validation references before model loading.', flush=True)
    for seed in SEEDS:
        run_dir, archived = runs[seed], archives[seed]
        for name in ('protocol.json', 'processor.json', 'completion.json'):
            require(read_json(run_dir / name) == read_json(archived / name),
                    'Run/archive metadata mismatch: seed {} {}'.format(seed, name))
            identities[str(run_dir / name)] = sha(run_dir / name)
            identities[str(archived / name)] = sha(archived / name)
        p = protocols[seed] = read_json(run_dir / 'protocol.json')
        require(p['seed'] == seed and p['batch_size'] == 8 and p['max_length'] == 256,
                'Unexpected seed, batch size or truncation')
        done = read_json(run_dir / 'completion.json')
        require(done['status'] == 'NEURAL_DEVELOPMENT_COMPLETE' and done['test_evaluated'] is False,
                'Unexpected historical run completion')
        processor = processors[seed] = read_json(run_dir / 'processor.json')
        require(processor['numeric'] == NUM and processor['categorical'] == CAT,
                'Processor field order mismatch')
        require(all(np.isfinite(processor[n]).all() for n in ('median', 'mean', 'std'))
                and (np.asarray(processor['std']) > 0).all(), 'Invalid processor statistics')
        for mode in MODES:
            name = '{}_seed{}'.format(mode, seed)
            verified_hash(run_dir / (mode + '_best.pt'), frozen['checkpoint_hashes']['{}/{}'.format(seed, mode)], identities)
            for suffix in ('_predictions.csv', '_best_metrics.json'):
                verified_hash(run_dir / (mode + suffix), sha(archived / (mode + suffix)), identities)
                identities[str(archived / (mode + suffix))] = sha(archived / (mode + suffix))
            reference = references[name] = read_prediction_csv(archived / (mode + '_predictions.csv'))
            expected[name] = read_json(archived / (mode + '_best_metrics.json'))
            require(metrics_match(calculate_metrics(reference[1], reference[2]), expected[name]),
                    'Archived CSV does not reproduce its metrics: ' + name)
        print('  seed {}: checkpoint identities and archived validation records verified'.format(seed), flush=True)
    common = protocols[62]
    for seed in SEEDS:
        require(all(protocols[seed][key] == common[key] for key in
                    ('source_hashes', 'original_hashes', 'pretrained_hashes')), 'Run input hash maps differ')
        require(processors[seed] == processors[62], 'Processors differ across seeds')
    for name in ('model.py', 'model_zoo.py'):
        verified_hash(original / name, common['original_hashes'][name], identities)
    for name, digest in common['pretrained_hashes'].items():
        require(Path(name).name == name, 'Unexpected backbone manifest path')
        verified_hash(plm / name, digest, identities)
    # Only model-ready validation examples are read. Training data and raw CSV are unnecessary here.
    for name in ('validation.jsonl', 'protocol.json'):
        verified_hash(source / name, common['source_hashes'][name], identities)
    verified_hash(source / 'split_manifest.csv', frozen['split_manifest_sha256'], identities)
    source_protocol = read_json(source / 'protocol.json')
    require(source_protocol['selected_counts']['validation'] == EXPECTED_CASES, 'Unexpected validation protocol size')
    rows = [json.loads(line) for line in (source / 'validation.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    ids = [r['incident_id'] for r in rows]
    truth = np.asarray([r['label'] for r in rows], dtype=np.int64)
    require(len(rows) == EXPECTED_CASES and len(set(ids)) == EXPECTED_CASES, 'Wrong/duplicate validation cases')
    require(all(2018 <= int(r['date'][:4]) <= 2020 for r in rows), 'Record outside validation years')
    require([int((truth == k).sum()) for k in (0, 1, 2)] == EXPECTED_SUPPORT, 'Unexpected class supports')
    for name, reference in references.items():
        require(ids == reference[0] and np.array_equal(truth, reference[1]),
                'Validation ID/order/label mismatch: ' + name)

    device = torch.device('cuda:0')
    manifest = {'status': 'VALIDATION_REPLAY_PROTOCOL_FIXED_BEFORE_INFERENCE',
                'created_at_utc': datetime.now(timezone.utc).isoformat(),
                'archive_commit': EXPECTED_COMMIT, 'script_sha256': sha(Path(__file__)),
                'cases': EXPECTED_CASES, 'class_support': EXPECTED_SUPPORT, 'years': '2018-2020',
                'seeds': list(SEEDS), 'modes': list(MODES), 'batch_size': 8, 'max_length': 256,
                'shuffle': False, 'workers': 0, 'dtype': 'float32', 'autocast': False,
                'eval_mode': True, 'gradient_context': 'torch.no_grad',
                'tolerances': TOLERANCES, 'test_predictions_or_labels_read': False,
                'new_training': False, 'prior_historical_test_access': True,
                'input_sha256': identities, 'packages': actual_versions,
                'device': torch.cuda.get_device_name(device), 'cuda_runtime': torch.version.cuda,
                'cuda_matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
                'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
                'cudnn_benchmark': torch.backends.cudnn.benchmark,
                'cudnn_deterministic': torch.backends.cudnn.deterministic,
                'interpretation': 'Later checkpoint validation replay, not retraining or a fresh test.'}
    save_json(out / 'replay_protocol.json', manifest)
    tokenizer = AutoTokenizer.from_pretrained(str(plm), local_files_only=True)
    sys.path.insert(0, str(original))
    model_module = importlib.import_module('model')
    require(Path(model_module.__file__).resolve() == (original / 'model.py').resolve(), 'Unexpected model import')
    RailwayDualExpertModel = model_module.RailwayDualExpertModel

    class Reports(Dataset):
        # The archived Reports transformations, with the saved processor and no fitting.
        def __init__(self, records, processor):
            self.rows = records
            array = np.asarray([[np.nan if r['features'][k] is None else float(r['features'][k])
                                 for k in NUM] for r in records], dtype=np.float64)
            array = np.where(np.isfinite(array), array, np.asarray(processor['median']))
            self.nums = torch.tensor((array - np.asarray(processor['mean'])) / np.asarray(processor['std']), dtype=torch.float32)
            self.cats = torch.tensor([[processor['maps'][k].get(str(r['features'][k]), 0)
                                      for k in CAT] for r in records], dtype=torch.long)

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, i):
            return self.nums[i], self.cats[i], self.rows[i]['text']

    def collate(batch):
        nums, cats, texts = zip(*batch)
        encoded = tokenizer(list(texts), padding=True, truncation=True, max_length=256, return_tensors='pt')
        return torch.stack(nums), torch.stack(cats), encoded['input_ids'], encoded['attention_mask']

    all_results = {}
    for seed in SEEDS:
        processor = processors[seed]
        loader = DataLoader(Reports(rows, processor), batch_size=8, shuffle=False,
                            num_workers=0, collate_fn=collate)
        cfg = SimpleNamespace(D_MODEL=128, STRUCT_DROPOUT=0.1, TRANSFORMER_LAYERS=2,
                              PLM_PATH=str(plm), GATE_BIAS=-3.0)
        for mode in MODES:
            name = '{}_seed{}'.format(mode, seed)
            print('START {}'.format(name), flush=True)
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
            model = RailwayDualExpertModel(len(NUM), {k: len(processor['maps'][k]) for k in CAT}, cfg)
            checkpoint = runs[seed] / (mode + '_best.pt')
            # Hash again on the SAME open handle immediately before restricted deserialization.
            with checkpoint.open('rb') as stream:
                digest = hashlib.sha256()
                for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                    digest.update(chunk)
                require(digest.hexdigest() == frozen['checkpoint_hashes']['{}/{}'.format(seed, mode)], 'Checkpoint changed before load')
                stream.seek(0)
                state = torch.load(stream, map_location='cpu', weights_only=True)
            require(isinstance(state, Mapping), 'Checkpoint is not a direct state dictionary')
            current = model.state_dict()
            require(set(state) == set(current), 'Checkpoint/model key mismatch: ' + name)
            for key, value in state.items():
                require(torch.is_tensor(value) and value.shape == current[key].shape
                        and value.dtype == current[key].dtype, 'Checkpoint tensor mismatch: ' + key)
            model.load_state_dict(state, strict=True)
            del state, current
            if mode != 'gated':
                for key, param in model.fusion.named_parameters():
                    if not key.startswith('norm.'):
                        param.requires_grad = False
            if mode == 'text':
                for param in model.struct_expert.parameters():
                    param.requires_grad = False
            model = model.to(device).eval()
            torch.cuda.reset_peak_memory_stats(device)
            probabilities = []
            torch.cuda.synchronize(device)
            started = time.perf_counter()
            with torch.no_grad():
                for batch_no, batch in enumerate(loader, 1):
                    nums, cats, input_ids, mask = [x.to(device) for x in batch]
                    hidden = model.text_adapter(model.plm(input_ids=input_ids, attention_mask=mask).last_hidden_state)
                    vt = hidden[:, 0]
                    vs = torch.zeros_like(vt) if mode == 'text' else model.struct_expert(nums, cats)
                    # Calling model.forward for text or concat would incorrectly activate VCF.
                    fused = (model.fusion(hidden, vs, vt, mask)[0] if mode == 'gated'
                             else model.fusion.norm(torch.cat([vs, vt], -1)))
                    probabilities.append(model.classifier(fused).softmax(-1).cpu().numpy())
                    if batch_no == 1 or batch_no % 100 == 0 or batch_no == len(loader):
                        print('  {} batch {}/{}'.format(name, batch_no, len(loader)), flush=True)
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - started
            prob = np.concatenate(probabilities).astype(np.float64)
            result = compare_replay(ids, truth, prob, references[name], expected[name])
            result.update({'seed': seed, 'mode': mode, 'selected_epoch': expected[name]['epoch'],
                           'validation_inference_seconds': elapsed,
                           'peak_gpu_allocated_bytes': int(torch.cuda.max_memory_allocated(device)),
                           'cost_scope': 'Replay diagnostic only; includes tokenization/copies, excludes model loading. Not a controlled efficiency benchmark.'})
            prediction_path = out / (name + '_predictions.csv')
            write_predictions(prediction_path, ids, truth, prob)
            result['prediction_sha256'] = sha(prediction_path)
            save_json(out / (name + '_comparison.json'), result)
            print('{} {} macro_f1={:.12f} changed_classes={} max_prob_error={:.3g}'.format(
                'PASS' if result['passed'] else 'FAIL', name, result['metrics']['macro_f1'],
                result['changed_class_count'], result['probability_max_absolute_error']), flush=True)
            all_results[name] = result
            del model, loader, hidden, vt, vs, fused, nums, cats, input_ids, mask, batch, probabilities, prob
            torch.cuda.empty_cache()
            require(result['passed'], 'Validation replay disagreement: ' + name)
            # Recreate the identical deterministic validation loader for the next mode.
            loader = DataLoader(Reports(rows, processor), batch_size=8, shuffle=False,
                                num_workers=0, collate_fn=collate)
    save_json(out / 'comparisons.json', all_results)
    save_json(out / 'completion.json', {'status': 'VALIDATION_REPLAY_COMPLETE',
              'models': len(all_results), 'cases': EXPECTED_CASES, 'all_nine_passed': True,
              'test_evaluated': False, 'new_training': False,
              'completed_at_utc': datetime.now(timezone.utc).isoformat(),
              'script_sha256': sha(Path(__file__)), 'comparisons_sha256': sha(out / 'comparisons.json'),
              'replay_protocol_sha256': sha(out / 'replay_protocol.json'),
              'bitwise_reproducibility_claimed': False})
    print('VALIDATION_REPLAY_COMPLETE: all nine archived validation runs matched.', flush=True)
    print('RESULTS={}'.format(out), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path('/home/lab2439/railway-upload-VOJogJ'))
    parser.add_argument('--work', type=Path, default=Path('/home/lab2439/Work/bilal/railway_revision'))
    parser.add_argument('--out', type=Path, required=True, help='New, nonexistent output directory under work/results')
    args = parser.parse_args()
    out = args.out.resolve()
    work = args.work.resolve()
    require(out.name.startswith('validation_replay_ai_'), 'Output name must start validation_replay_ai_')
    require((work / 'results').resolve() in out.parents, 'Output must be inside the railway working results directory')
    require(args.repo.resolve() not in out.parents, 'Output must be outside the Git checkout')
    out.mkdir(parents=True, exist_ok=False)
    print('OUTPUT={}'.format(out), flush=True)
    print('Validation replay only: 6188 incidents, nine checkpoints; no fitting or test scoring.', flush=True)
    try:
        run(args, out)
        return 0
    except BaseException as exc:
        failure = {'status': 'VALIDATION_REPLAY_FAILED', 'error_type': type(exc).__name__,
                   'message': str(exc), 'test_evaluated': False, 'new_training': False,
                   'failed_at_utc': datetime.now(timezone.utc).isoformat()}
        if not (out / 'failure.json').exists():
            save_json(out / 'failure.json', failure)
        traceback.print_exc()
        print('STOPPED; preserve this folder and send the log: {}'.format(out), flush=True)
        return 2


if __name__ == '__main__':
    sys.exit(main())
