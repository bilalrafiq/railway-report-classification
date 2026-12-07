#!/usr/bin/env python3
"""Bounded training-throughput diagnostic, never a full training experiment.

Python 3.8; run in the archived zyrailway environment. Verifies a completed
nine-model validation replay, then performs exactly 35 temporary optimizer
updates per mode (5 warmup, 30 measured) on 280 fixed-order training records.
No historical best checkpoint is loaded and no profiling weights are saved.
No validation/test inference, scoring, model selection, or processor fitting.
All receipts go into one new output directory; all other files are read only.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace


EXPECTED_COMMIT = '2eb0c9a7363c7889ef74ad90409f761f6ca79321'
ARCHIVED_TRAINER_SHA256 = 'ee4ba617732c27510766febd0ec9907f5cdcf7aa23417f3387147d9762274f83'
REVIEWED_DATASET_HELPER_SHA256 = 'cc6a32385c3be0099bd062c5b6dbc1c0387da8882ffca56c9117040f671ca027'
PROFILER_REVISION = 'v2'
EXPECTED_VERSIONS = {'torch': '2.0.0+cu118', 'transformers': '4.46.3',
                     'numpy': '1.24.4', 'scikit-learn': '1.3.2', 'tokenizers': '0.20.3'}
NUM = ['TEMP', 'TRNSPD', 'TONS', 'CARS']
CAT = ['STATE', 'VISIBLTY', 'WEATHER', 'TRKCLAS', 'TYPTRK', 'PASSTRN', 'TRNDIR']
MODES = ('text', 'concat', 'gated')
SEEDS = (62, 63, 64)
SEED = 62
BATCH_SIZE = 8
WARMUP_STEPS = 5
MEASURED_STEPS = 30
TOTAL_STEPS = WARMUP_STEPS + MEASURED_STEPS
SUBSET_CASES = BATCH_SIZE * TOTAL_STEPS
TRAIN_CASES = 99784
TRAIN_STEPS_PER_EPOCH = 12473
VALIDATION_CASES = 6188
REPLAY_TOLERANCES = {'probability_atol': 1e-6, 'probability_rtol': 1e-5,
                     'row_sum_atol': 1e-5, 'metric_atol': 1e-12}
REPLAY_CHECKS = {'incident_order_equal', 'incident_sets_equal', 'labels_equal',
                 'predicted_classes_equal', 'probabilities_within_fixed_tolerance',
                 'metrics_match'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    before = path.stat()
    h = hashlib.sha256()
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
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')


def verified_hash(path, expected, identities):
    actual = sha(path)
    require(actual == expected, 'SHA256 mismatch: {}'.format(path))
    identities[str(path)] = actual
    return actual


def git_read(repo, *args):
    result = subprocess.run(['git', '--no-optional-locks', '-c', 'core.fsmonitor=false',
                             '-C', str(repo)] + list(args), check=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return result.stdout.strip()


def finite_number(value, label, positive=False):
    require(isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and (value > 0 if positive else value >= 0),
            'Invalid {}: {!r}'.format(label, value))
    return float(value)


def verify_replay(folder, identities):
    """Verify receipts only; do not read or score any prediction CSV."""
    completion_path = folder / 'completion.json'
    completion = read_json(completion_path)
    identities[str(completion_path)] = sha(completion_path)
    require(completion.get('status') == 'VALIDATION_REPLAY_COMPLETE'
            and completion.get('models') == 9
            and completion.get('cases') == VALIDATION_CASES
            and completion.get('all_nine_passed') is True
            and completion.get('test_evaluated') is False
            and completion.get('new_training') is False,
            'Replay completion is not an all-nine-passed validation replay')
    comparisons_path = folder / 'comparisons.json'
    protocol_path = folder / 'replay_protocol.json'
    verified_hash(comparisons_path, completion['comparisons_sha256'], identities)
    verified_hash(protocol_path, completion['replay_protocol_sha256'], identities)
    comparisons, protocol = read_json(comparisons_path), read_json(protocol_path)
    require(protocol.get('status') == 'VALIDATION_REPLAY_PROTOCOL_FIXED_BEFORE_INFERENCE'
            and protocol.get('archive_commit') == EXPECTED_COMMIT
            and protocol.get('cases') == VALIDATION_CASES
            and protocol.get('seeds') == list(SEEDS)
            and protocol.get('modes') == list(MODES)
            and protocol.get('batch_size') == BATCH_SIZE
            and protocol.get('test_predictions_or_labels_read') is False
            and protocol.get('new_training') is False
            and protocol.get('prior_historical_test_access') is True,
            'Unexpected replay protocol')
    require(protocol.get('script_sha256') == completion.get('script_sha256')
            and isinstance(protocol.get('script_sha256'), str)
            and len(protocol['script_sha256']) == 64, 'Replay script identity differs between receipts')
    require(protocol.get('packages') == EXPECTED_VERSIONS
            and protocol.get('tolerances') == REPLAY_TOLERANCES,
            'Replay packages or fixed comparison tolerances differ')
    names = {'{}_seed{}'.format(mode, seed) for seed in SEEDS for mode in MODES}
    require(set(comparisons) == names, 'Replay comparisons do not contain exactly the nine expected runs')
    maximum_error = 0.0
    validation_seconds = {}
    for seed in SEEDS:
        for mode in MODES:
            name = '{}_seed{}'.format(mode, seed)
            result = comparisons[name]
            checks = result.get('checks', {})
            require(result.get('passed') is True and result.get('seed') == seed
                    and result.get('mode') == mode and set(checks) == REPLAY_CHECKS
                    and all(value is True for value in checks.values()),
                    'Replay run did not pass all checks: ' + name)
            require(result.get('changed_class_count') == 0
                    and result.get('probability_values_outside_tolerance') == 0
                    and result.get('probability_rows_outside_tolerance') == 0,
                    'Replay disagreement counts are nonzero: ' + name)
            maximum_error = max(maximum_error, finite_number(
                result.get('probability_max_absolute_error'), name + ' probability error'))
            duration = finite_number(result.get('validation_inference_seconds'),
                                     name + ' validation duration', positive=True)
            if seed == SEED:
                validation_seconds[mode] = duration
    print('REPLAY VERIFIED: all nine validation runs passed; aggregate maximum probability error={:.9g}'.format(
        maximum_error), flush=True)
    return {'folder': str(folder), 'models': 9, 'cases': VALIDATION_CASES,
            'maximum_probability_absolute_error': maximum_error,
            'seed62_validation_seconds': validation_seconds,
            'prediction_csvs_read_or_scored': False,
            'script_sha256': protocol['script_sha256']}


def percentile(values, fraction):
    ordered = sorted(values)
    require(bool(ordered) and 0 <= fraction <= 1, 'Invalid percentile input')
    at = (len(ordered) - 1) * fraction
    low, high = int(math.floor(at)), int(math.ceil(at))
    return float(ordered[low] + (ordered[high] - ordered[low]) * (at - low))


def length_summary(batches):
    lengths = [b['padded_length'] for b in batches]
    require(bool(lengths), 'No minibatch lengths recorded')
    return {'batches': len(batches), 'records': sum(b['records'] for b in batches),
            'minimum': min(lengths), 'maximum': max(lengths),
            'mean': sum(lengths) / len(lengths), 'median': percentile(lengths, 0.5),
            'p90': percentile(lengths, 0.9),
            'total_padded_tokens': sum(b['padded_tokens'] for b in batches),
            'total_nonpadding_tokens': sum(b['nonpadding_tokens'] for b in batches)}


def conditional_projection(seconds_per_step, validation_seconds):
    train_seconds = TRAIN_STEPS_PER_EPOCH * seconds_per_step
    epoch_seconds = train_seconds + validation_seconds
    return {'training_minibatches_per_epoch': TRAIN_STEPS_PER_EPOCH,
            'training_seconds_per_epoch': train_seconds,
            'recorded_seed62_validation_seconds_per_epoch': validation_seconds,
            'training_plus_validation_seconds_per_epoch': epoch_seconds,
            'cap_seconds': {str(cap): cap * epoch_seconds for cap in (10, 15)},
            'assumptions': 'Constant measured step time for all training records; one validation pass per epoch. '
                           'Excludes initialization, checkpoint I/O, failures, tuning, and queue time. '
                           'The first 280 records and only 30 measured steps may not represent a full epoch.'}


def verify_source_inputs(repo, work, identities):
    run_dir = work / 'results/neural_development_v10_seed62_20261115_143518'
    archived = repo / 'results/neural_seed62'
    source = work / 'results/development_v10_20261115_132741_435856'
    original = repo / 'src/original_model'
    plm = work / 'pretrained_models/roberta-base-v10'
    for name in ('protocol.json', 'processor.json', 'completion.json'):
        require(read_json(run_dir / name) == read_json(archived / name),
                'Seed-62 run/archive metadata mismatch: ' + name)
        identities[str(run_dir / name)] = sha(run_dir / name)
        identities[str(archived / name)] = sha(archived / name)
    protocol = read_json(run_dir / 'protocol.json')
    processor = read_json(run_dir / 'processor.json')
    complete = read_json(run_dir / 'completion.json')
    require(complete.get('status') == 'NEURAL_DEVELOPMENT_COMPLETE'
            and complete.get('test_evaluated') is False, 'Unexpected historical training completion')
    require(protocol.get('seed') == SEED and protocol.get('batch_size') == BATCH_SIZE
            and protocol.get('max_length') == 256
            and protocol.get('learning_rate') == 0.0001
            and protocol.get('weight_decay') == 0.01
            and protocol.get('trainable_plm_layers') == [10, 11],
            'Unexpected archived training configuration')
    require(processor.get('numeric') == NUM and processor.get('categorical') == CAT,
            'Saved processor field order differs')
    trainer = repo / 'src/neural_run.py'
    require(protocol.get('script_sha256') == ARCHIVED_TRAINER_SHA256,
            'Archived neural trainer hash differs from the reviewed source')
    # The committed helper changed only a missing-backbone diagnostic after the
    # historical training run. Its Reports/numeric/NUM/CAT implementation is
    # identical. Pin that separately reviewed current file; retain the original
    # run's historical script identity above, plus every model/data hash check.
    verified_hash(trainer, REVIEWED_DATASET_HELPER_SHA256, identities)
    print('DATASET HELPER VERIFIED: current committed helper {}; historical trainer {}'.format(
        REVIEWED_DATASET_HELPER_SHA256, ARCHIVED_TRAINER_SHA256), flush=True)
    for name in ('model.py', 'model_zoo.py'):
        verified_hash(original / name, protocol['original_hashes'][name], identities)
    for name, digest in protocol['pretrained_hashes'].items():
        require(Path(name).name == name, 'Unexpected backbone manifest path')
        verified_hash(plm / name, digest, identities)
    for name in ('train.jsonl', 'protocol.json'):
        verified_hash(source / name, protocol['source_hashes'][name], identities)
    source_protocol = read_json(source / 'protocol.json')
    require(source_protocol['selected_counts']['train'] == TRAIN_CASES,
            'Unexpected archived training population')
    require((TRAIN_CASES + BATCH_SIZE - 1) // BATCH_SIZE == TRAIN_STEPS_PER_EPOCH,
            'Training steps-per-epoch constant is inconsistent')
    records = []
    with (source / 'train.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                records.append(json.loads(line))
                if len(records) == SUBSET_CASES:
                    break
    require(len(records) == SUBSET_CASES, 'Fewer than 280 training records available')
    ids = [record['incident_id'] for record in records]
    require(len(set(ids)) == SUBSET_CASES, 'Duplicate IDs within the profiling subset')
    require(all(int(record['date'][:4]) <= 2017 and record['label'] in (0, 1, 2)
                for record in records), 'Profiling subset is not entirely historical training data')
    print('INPUTS VERIFIED: training file, saved processor, archived trainer, model source, and backbone.', flush=True)
    return records, processor, trainer, original, plm, {
        'selection': 'First 280 nonblank train.jsonl records, original file order; no shuffle',
        'records': SUBSET_CASES, 'training_population': TRAIN_CASES,
        'incident_ids': ids,
        'incident_order_sha256': hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode('utf-8')).hexdigest()}


def import_verified_trainer(path):
    spec = importlib.util.spec_from_file_location('_railway_archived_neural_trainer_for_profile', str(path))
    require(spec is not None and spec.loader is not None, 'Cannot create archived trainer import')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    require(Path(module.__file__).resolve() == path.resolve(), 'Unexpected archived trainer import')
    # The verified file guards main() with __name__ == '__main__'; this import never fits a model.
    require(hasattr(module, 'Reports'), 'Archived Reports dataset is missing')
    return module


def initial_state_sha256(model, torch):
    """Hash fresh CPU state without saving weights or making a full byte copy."""
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        require(tensor.device.type == 'cpu', 'Fingerprint requires fresh CPU state')
        require(not tensor.is_floating_point() or tensor.dtype == torch.float32,
                'Fresh model has a non-FP32 floating tensor: ' + name)
        array = tensor.detach().contiguous().numpy()
        h.update(name.encode('utf-8') + b'\0')
        h.update(str(tensor.dtype).encode('ascii') + b'\0')
        h.update(json.dumps(list(tensor.shape)).encode('ascii') + b'\0')
        h.update(memoryview(array).cast('B'))
    return h.hexdigest()


def freeze_for_mode(model, mode):
    if mode != 'gated':
        for name, parameter in model.fusion.named_parameters():
            if not name.startswith('norm.'):
                parameter.requires_grad = False
    if mode == 'text':
        for parameter in model.struct_expert.parameters():
            parameter.requires_grad = False
    for name, parameter in model.plm.named_parameters():
        should_train = any('encoder.layer.{}.'.format(i) in name for i in (10, 11))
        require(parameter.requires_grad == should_train,
                'Unexpected pretrained-layer freezing: ' + name)


def forward_for_mode(model, mode, nums, cats, input_ids, mask, torch):
    # Exact mode-dependent computation from the hash-verified archived trainer.
    hidden = model.text_adapter(model.plm(input_ids=input_ids, attention_mask=mask).last_hidden_state)
    vt = hidden[:, 0]
    vs = torch.zeros_like(vt) if mode == 'text' else model.struct_expert(nums, cats)
    fused = (model.fusion(hidden, vs, vt, mask)[0] if mode == 'gated'
             else model.fusion.norm(torch.cat([vs, vt], -1)))
    return model.classifier(fused)


def run(args, out):
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ.setdefault(name, '2')
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    sys.dont_write_bytecode = True
    repo, work, replay = args.repo.resolve(), args.work.resolve(), args.replay.resolve()
    require(git_read(repo, 'rev-parse', 'HEAD') == EXPECTED_COMMIT, 'Unexpected repository commit')
    require(not git_read(repo, 'status', '--porcelain=v1'), 'Repository has local changes')
    require(replay.is_dir(), 'Replay directory does not exist')
    identities = {}
    replay_summary = verify_replay(replay, identities)
    records, processor, trainer_path, original, plm, subset = verify_source_inputs(repo, work, identities)

    import numpy as np
    import torch
    import transformers
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer
    actual_versions = {'torch': str(torch.__version__), 'transformers': transformers.__version__,
                       'numpy': np.__version__, 'scikit-learn': importlib.metadata.version('scikit-learn'),
                       'tokenizers': importlib.metadata.version('tokenizers')}
    save_json(out / 'environment.json', {
        'python': sys.version, 'packages': actual_versions, 'torch_file': torch.__file__,
        'transformers_file': transformers.__file__, 'numpy_file': np.__file__,
        'cuda_runtime': torch.version.cuda})
    require(actual_versions == EXPECTED_VERSIONS, 'Scientific package versions differ; inspect environment.json')
    require(torch.cuda.is_available(), 'CUDA unavailable; no CPU fallback for this diagnostic')
    require(torch.get_default_dtype() == torch.float32, 'Default dtype is not float32')
    for name in ('median', 'mean', 'std'):
        value = np.asarray(processor[name])
        require(value.shape == (len(NUM),) and np.isfinite(value).all(),
                'Invalid saved numeric processor: ' + name)
    require((np.asarray(processor['std']) > 0).all(), 'Nonpositive saved processor standard deviation')
    device = torch.device('cuda:0')
    protocol = {'status': 'BOUNDED_TRAINING_PROFILE_FIXED_BEFORE_UPDATES',
                'created_at_utc': datetime.now(timezone.utc).isoformat(),
                'archive_commit': EXPECTED_COMMIT, 'script_sha256': sha(Path(__file__)),
                'profiler_revision': PROFILER_REVISION,
                'archived_trainer_sha256': ARCHIVED_TRAINER_SHA256,
                'imported_dataset_helper_sha256': REVIEWED_DATASET_HELPER_SHA256,
                'dataset_helper_review': 'At commit 2eb0c9a only the missing-backbone error text changed; '
                                        'Reports, numeric, NUM and CAT are source/AST-identical to the historical trainer.',
                'replay': replay_summary, 'input_sha256': identities,
                'subset': subset, 'modes': list(MODES), 'seed': SEED, 'batch_size': BATCH_SIZE,
                'warmup_steps_per_mode': WARMUP_STEPS, 'measured_steps_per_mode': MEASURED_STEPS,
                'total_optimizer_updates_per_mode': TOTAL_STEPS, 'shuffle': False, 'workers': 0,
                'max_length': 256, 'dtype': 'float32', 'autocast': False,
                'model_train_mode': True, 'frozen_plm_dropout_active': True,
                'pretrained_layers_with_gradients': [10, 11],
                'optimizer': 'AdamW', 'learning_rate': 0.0001, 'weight_decay': 0.01,
                'loss': 'Unweighted cross entropy, no smoothing', 'gradient_clip_norm': 1.0,
                'finite_loss_and_all_finite_gradient_checks': 'Same checks as archived trainer',
                'fresh_pretrained_base_and_seeded_random_heads_each_mode': True,
                'historical_best_checkpoint_loading': False, 'weights_saved': False,
                'temporary_optimizer_updates': True, 'processor_fitting': False,
                'validation_or_test_inference': False, 'validation_or_test_scoring': False,
                'model_selection': False, 'performance_estimation': False,
                'prior_historical_test_access': True, 'packages': actual_versions,
                'device': torch.cuda.get_device_name(device), 'cuda_runtime': torch.version.cuda,
                'cuda_matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
                'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
                'cudnn_benchmark': torch.backends.cudnn.benchmark,
                'cudnn_deterministic': torch.backends.cudnn.deterministic,
                'timing_scope': 'Includes minibatch collation/tokenization, host-to-device copies, forward, '
                                'unweighted loss, backward, archived finite-gradient checks, clipping, '
                                'optimizer steps, loss diagnostics, and occasional progress output. '
                                'Excludes initialization and the first five warmup updates.',
                'interpretation': 'Short resource diagnostic, not a full experiment or an efficiency comparison.'}
    save_json(out / 'profile_protocol.json', protocol)
    tokenizer = AutoTokenizer.from_pretrained(str(plm), local_files_only=True)
    archived_trainer = import_verified_trainer(trainer_path)
    require(archived_trainer.NUM == NUM and archived_trainer.CAT == CAT,
            'Archived dataset field order differs')
    sys.path.insert(0, str(original))
    for module_name in ('model', 'model_zoo'):
        if module_name in sys.modules:
            require(Path(sys.modules[module_name].__file__).resolve()
                    == (original / (module_name + '.py')).resolve(),
                    'Unexpected preloaded module: ' + module_name)
    model_module = importlib.import_module('model')
    require(Path(model_module.__file__).resolve() == (original / 'model.py').resolve(),
            'Unexpected model import')
    model_class = model_module.RailwayDualExpertModel

    def collate(batch):
        nums, cats, texts, labels, ids = zip(*batch)
        encoded = tokenizer(list(texts), padding=True, truncation=True, max_length=256,
                            return_tensors='pt')
        return (torch.stack(nums), torch.stack(cats), encoded['input_ids'],
                encoded['attention_mask'], torch.tensor(labels), list(ids))

    profiles, common_initial_state = {}, None
    for mode in MODES:
        print('START {}: 5 warmup + 30 measured training updates, seed 62, batch 8.'.format(mode), flush=True)
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        cfg = SimpleNamespace(D_MODEL=128, STRUCT_DROPOUT=0.1, TRANSFORMER_LAYERS=2,
                              PLM_PATH=str(plm), GATE_BIAS=-3.0)
        model = model_class(len(NUM), {k: len(processor['maps'][k]) for k in CAT}, cfg)
        require(Path(sys.modules['model_zoo'].__file__).resolve()
                == (original / 'model_zoo.py').resolve(), 'Unexpected model_zoo import')
        initial_hash = initial_state_sha256(model, torch)
        if common_initial_state is None:
            common_initial_state = initial_hash
        require(initial_hash == common_initial_state, 'Fresh initial model states differ across modes')
        freeze_for_mode(model, mode)
        total_parameters = sum(p.numel() for p in model.parameters())
        active_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
        model = model.to(device)
        model.train()
        require(model.training and model.plm.training, 'Model/dropout is not in training mode')
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                     lr=0.0001, weight_decay=0.01)
        loader = DataLoader(archived_trainer.Reports(records, processor), batch_size=BATCH_SIZE,
                            shuffle=False, num_workers=0, collate_fn=collate,
                            generator=torch.Generator().manual_seed(SEED))
        require(len(loader) == TOTAL_STEPS, 'Profiling loader is not exactly 35 full minibatches')
        iterator = iter(loader)
        batches, losses = [], []
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        warmup_started = time.perf_counter()
        warmup_seconds, warmup_peak, timed_started = None, None, None
        for step in range(TOTAL_STEPS):
            if step == WARMUP_STEPS:
                torch.cuda.synchronize(device)
                warmup_seconds = time.perf_counter() - warmup_started
                warmup_peak = int(torch.cuda.max_memory_allocated(device))
                print('  {} warmup complete: {:.3f}s; optimizer state is allocated.'.format(
                    mode, warmup_seconds), flush=True)
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
                timed_started = time.perf_counter()
            batch = next(iterator)
            phase = 'warmup' if step < WARMUP_STEPS else 'measured'
            require(len(batch[5]) == BATCH_SIZE, 'Incomplete profiling minibatch')
            begin = step * BATCH_SIZE
            require(batch[5] == subset['incident_ids'][begin:begin + BATCH_SIZE],
                    'Profiling minibatch order changed')
            batches.append({'step': step + 1, 'phase': phase, 'records': len(batch[5]),
                            'padded_length': int(batch[2].shape[1]),
                            'padded_tokens': int(batch[2].numel()),
                            'nonpadding_tokens': int(batch[3].sum().item())})
            nums, cats, input_ids, mask, labels = [value.to(device) for value in batch[:5]]
            optimizer.zero_grad(set_to_none=True)
            logits = forward_for_mode(model, mode, nums, cats, input_ids, mask, torch)
            loss = torch.nn.functional.cross_entropy(logits, labels)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite loss: {} step {}'.format(mode, step + 1))
            loss.backward()
            if not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
                raise ValueError('Nonfinite gradients: {} step {}'.format(mode, step + 1))
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.item()))
            measured_done = step + 1 - WARMUP_STEPS
            if measured_done in (10, 20):
                print('  {} measured update {}/{}'.format(mode, measured_done, MEASURED_STEPS), flush=True)
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - timed_started
        finite_number(elapsed, mode + ' measured duration', positive=True)
        seconds_per_step = elapsed / MEASURED_STEPS
        measured_batches = [batch_info for batch_info in batches if batch_info['phase'] == 'measured']
        projection = conditional_projection(seconds_per_step, replay_summary['seed62_validation_seconds'][mode])
        result = {'mode': mode, 'seed': SEED, 'status': 'BOUNDED_PROFILE_COMPLETE',
                  'fresh_initial_state_sha256': initial_hash,
                  'fresh_initial_state_equal_across_modes': True,
                  'total_parameters': total_parameters, 'trainable_parameters': active_parameters,
                  'warmup_steps': WARMUP_STEPS, 'warmup_seconds': warmup_seconds,
                  'warmup_peak_gpu_allocated_bytes': warmup_peak,
                  'measured_steps': MEASURED_STEPS, 'measured_seconds': elapsed,
                  'seconds_per_training_step': seconds_per_step,
                  'measured_peak_gpu_allocated_bytes': int(torch.cuda.max_memory_allocated(device)),
                  'measured_peak_gpu_reserved_bytes': int(torch.cuda.max_memory_reserved(device)),
                  'lengths_all': length_summary(batches),
                  'lengths_warmup': length_summary(batches[:WARMUP_STEPS]),
                  'lengths_measured': length_summary(measured_batches), 'minibatches': batches,
                  'loss_diagnostics_only': {'all_finite': True, 'values': losses,
                                            'not_a_performance_estimate': True},
                  'temporary_optimizer_updates': TOTAL_STEPS,
                  'weights_saved': False, 'historical_best_checkpoint_loaded': False,
                  'validation_or_test_scored': False,
                  'conditional_epoch_projection': projection}
        save_json(out / (mode + '_profile.json'), result)
        profiles[mode] = result
        print('DONE {}: {:.6f} s/step; timed peak {:.3f} GiB; padded lengths min/mean/max={}/{:.1f}/{}.'.format(
            mode, seconds_per_step, result['measured_peak_gpu_allocated_bytes'] / (1024 ** 3),
            result['lengths_measured']['minimum'], result['lengths_measured']['mean'],
            result['lengths_measured']['maximum']), flush=True)
        print('  Conditional train+validation epoch: {:.3f} hours; 10/15 caps: {:.3f}/{:.3f} hours.'.format(
            projection['training_plus_validation_seconds_per_epoch'] / 3600,
            projection['cap_seconds']['10'] / 3600, projection['cap_seconds']['15'] / 3600), flush=True)
        del optimizer, model, loader, iterator, logits, loss, nums, cats, input_ids, mask, labels, batch
        torch.cuda.empty_cache()
    aggregate = {'status': 'ALL_THREE_BOUNDED_PROFILES_COMPLETE', 'profiles': profiles,
                 'fresh_initial_state_sha256': common_initial_state,
                 'initial_states_equal': True, 'replay': replay_summary,
                 'conditional_three_condition_cap_seconds': {
                     str(cap): sum(profiles[mode]['conditional_epoch_projection']['cap_seconds'][str(cap)]
                                   for mode in MODES) for cap in (10, 15)},
                 'warning': 'Conditional resource projection only, not a completion-date promise or an efficiency claim. '
                            'Short fixed-order minibatches may not represent the full training population. '
                            'No full pilot was run; these temporary weights are discarded.'}
    save_json(out / 'profiles.json', aggregate)
    save_json(out / 'completion.json', {'status': 'TRAINING_THROUGHPUT_PROFILE_COMPLETE',
              'profiler_revision': PROFILER_REVISION,
              'modes': list(MODES), 'models': 3, 'records_per_mode': SUBSET_CASES,
              'warmup_steps_per_mode': WARMUP_STEPS, 'measured_steps_per_mode': MEASURED_STEPS,
              'temporary_optimizer_updates_per_mode': TOTAL_STEPS,
              'temporary_optimizer_updates_total': TOTAL_STEPS * len(MODES),
              'weights_saved': False, 'historical_best_checkpoint_loading': False,
              'validation_or_test_scoring': False, 'new_full_training_experiment': False,
              'prior_historical_test_access': True,
              'completed_at_utc': datetime.now(timezone.utc).isoformat(),
              'script_sha256': sha(Path(__file__)), 'profiles_sha256': sha(out / 'profiles.json'),
              'profile_protocol_sha256': sha(out / 'profile_protocol.json')})
    for cap in (10, 15):
        hours = aggregate['conditional_three_condition_cap_seconds'][str(cap)] / 3600
        print('CONDITIONAL {}-epoch cap, all three conditions at seed 62: {:.3f} hours.'.format(cap, hours), flush=True)
    print('These projections are conditional; no full pilot, validation/test scoring, or efficiency comparison was run.', flush=True)
    print('TRAINING_THROUGHPUT_PROFILE_COMPLETE; temporary weights discarded. RESULTS={}'.format(out), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path('/home/lab2439/railway-upload-VOJogJ'))
    parser.add_argument('--work', type=Path, default=Path('/home/lab2439/Work/bilal/railway_revision'))
    parser.add_argument('--replay', type=Path, required=True,
                        help='Completed validation_replay_ai_* directory containing the three replay receipts')
    parser.add_argument('--out', type=Path, required=True,
                        help='New, nonexistent training_profile_ai_* directory under work/results')
    args = parser.parse_args()
    out, work, repo = args.out.resolve(), args.work.resolve(), args.repo.resolve()
    require(out.name.startswith('training_profile_ai_'), 'Output name must start training_profile_ai_')
    require((work / 'results').resolve() in out.parents, 'Output must be under work/results')
    require(repo not in out.parents, 'Output must be outside the Git checkout')
    require(args.replay.resolve() != out and args.replay.resolve() not in out.parents,
            'Output must be outside the preserved replay directory')
    out.mkdir(parents=True, exist_ok=False)
    print('OUTPUT={}'.format(out), flush=True)
    print('PROFILER_REVISION={}'.format(PROFILER_REVISION), flush=True)
    print('Bounded resource diagnostic: 35 temporary training updates per mode; no validation/test scoring.', flush=True)
    try:
        run(args, out)
        return 0
    except BaseException as exc:
        failure = {'status': 'TRAINING_THROUGHPUT_PROFILE_FAILED',
                   'error_type': type(exc).__name__, 'message': str(exc),
                   'temporary_optimizer_updates_may_have_occurred': True,
                   'weights_saved': False, 'historical_best_checkpoint_loading': False,
                   'validation_or_test_scoring': False,
                   'failed_at_utc': datetime.now(timezone.utc).isoformat()}
        if not (out / 'failure.json').exists():
            save_json(out / 'failure.json', failure)
        traceback.print_exc()
        print('STOPPED; preserve this new folder and send the log: {}'.format(out), flush=True)
        return 2


if __name__ == '__main__':
    sys.exit(main())
