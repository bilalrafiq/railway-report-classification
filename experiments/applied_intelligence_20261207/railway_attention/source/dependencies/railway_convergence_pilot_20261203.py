#!/usr/bin/env python3
"""Fresh seed-62 convergence pilot: text, concat, VCF; training/validation only.

Run from the supplied bundle in the recorded zyrailway environment. Every
completed epoch has an immutable full-state checkpoint and validation outputs.
Resume is explicit and starts at the last fully committed epoch boundary.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time
import traceback
import uuid
from types import SimpleNamespace


PROFILE_HELPER_SHA256 = 'e08691bc2cc13813d32a9f911b4069cdfeaf5f00d0a1db8eebab76a40598aeb3'
SUPPORT_SHA256 = '86bb2c72a6b7b1079a07bb31fc8bd21134ddb66e31d4b3f447b7d2df503be853'
DESIGN_SHA256 = 'f20febf4ed485343ad91aaebc98f8ef751923e91047b2738aed3818b51bc07a2'
MODES = ('text', 'concat', 'gated')
SEED, BASE_CAP, EXTENDED_CAP = 62, 10, 15
MIN_EPOCHS, PATIENCE = 5, 3
TRAIN_CASES, VAL_CASES, BATCH_SIZE = 99784, 6188, 8
HERE = Path(__file__).resolve().parent


def need(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def checked_import(name, path, expected):
    need(digest(path) == expected, 'Bundle file hash mismatch: {}'.format(path))
    spec = importlib.util.spec_from_file_location(name, str(path))
    need(spec is not None and spec.loader is not None, 'Cannot import ' + str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextmanager
def job_lock(out):
    with (out / 'pilot.lock').open('a') as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('This pilot already has an active driver; do not launch a second process.')
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def verify_profile(folder, profiler):
    done = read(folder / 'completion.json')
    need(done.get('status') == 'TRAINING_THROUGHPUT_PROFILE_COMPLETE'
         and done.get('profiler_revision') == 'v2' and done.get('models') == 3
         and done.get('modes') == list(MODES)
         and done.get('temporary_optimizer_updates_total') == 105
         and done.get('weights_saved') is False
         and done.get('validation_or_test_scoring') is False,
         'Profile is not the successful bounded v2 profile')
    need(done.get('script_sha256') == PROFILE_HELPER_SHA256, 'Unexpected profiler implementation')
    need(digest(folder / 'profile_protocol.json') == done['profile_protocol_sha256']
         and digest(folder / 'profiles.json') == done['profiles_sha256'], 'Profile receipt hash mismatch')
    protocol, profiles = read(folder / 'profile_protocol.json'), read(folder / 'profiles.json')
    need(protocol['script_sha256'] == PROFILE_HELPER_SHA256
         and protocol['profiler_revision'] == 'v2'
         and protocol['warmup_steps_per_mode'] == 5
         and protocol['measured_steps_per_mode'] == 30
         and protocol['seed'] == SEED and protocol['batch_size'] == BATCH_SIZE,
         'Unexpected profile settings')
    need(profiles['status'] == 'ALL_THREE_BOUNDED_PROFILES_COMPLETE'
         and profiles['initial_states_equal'] is True, 'Incomplete profile or unequal starting states')
    initial = profiles['fresh_initial_state_sha256']
    need(isinstance(initial, str) and len(initial) == 64, 'Missing initial-state identity')
    for mode in MODES:
        item = profiles['profiles'][mode]
        need(item['status'] == 'BOUNDED_PROFILE_COMPLETE'
             and item['fresh_initial_state_sha256'] == initial
             and item['temporary_optimizer_updates'] == 35
             and item['weights_saved'] is False, 'Incomplete mode profile: ' + mode)
    # Recheck the small original replay receipts; no predictions are scored.
    identities = {}
    replay = profiler.verify_replay(Path(protocol['replay']['folder']), identities)
    return protocol, profiles, initial, identities, {
        'folder': str(folder), 'completion_sha256': digest(folder / 'completion.json'),
        'profile_protocol_sha256': done['profile_protocol_sha256'],
        'profiles_sha256': done['profiles_sha256'], 'verified_validation_replay': replay}


def load_rows(path, count, first_year, last_year, np):
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    need(len(rows) == count and len({r['incident_id'] for r in rows}) == count,
         'Unexpected count or duplicate IDs: ' + str(path))
    need(all(first_year <= int(r['date'][:4]) <= last_year and r['label'] in (0, 1, 2)
             and isinstance(r['text'], str) and r['text'].strip() for r in rows),
         'Unexpected dates/labels/narratives: ' + str(path))
    return rows


def metrics(truth, prob):
    import numpy as np
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    need(prob.shape == (VAL_CASES, 3) and np.isfinite(prob).all()
         and ((prob >= 0) & (prob <= 1)).all()
         and np.allclose(prob.sum(1), 1, atol=1e-5, rtol=0), 'Invalid validation probabilities')
    pred = prob.argmax(1)
    return {'macro_f1': float(f1_score(truth, pred, labels=[0, 1, 2], average='macro', zero_division=0)),
            'accuracy': float(accuracy_score(truth, pred)),
            'confusion_matrix': confusion_matrix(truth, pred, labels=[0, 1, 2]).tolist()}


def save_predictions(path, rows, prob):
    import csv
    with path.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['incident_id', 'date', 'true', 'predicted', 'p0', 'p1', 'p2'])
        writer.writerows([r['incident_id'], r['date'], r['label'], int(p.argmax())] + p.tolist()
                         for r, p in zip(rows, prob))
        stream.flush()
        os.fsync(stream.fileno())


def ref(out, path):
    return {'path': str(path.relative_to(out)), 'sha256': digest(path)}


def checked_ref(out, reference):
    path = (out / reference['path']).resolve()
    need(out in path.parents, 'Receipt path is outside the pilot')
    need(digest(path) == reference['sha256'], 'Pilot artifact hash mismatch: ' + str(path))
    return path


def check_checkpoint_model(model, state, torch):
    expected = model.state_dict()
    need(set(state) == set(expected), 'Resumed model keys differ')
    for key, value in state.items():
        need(torch.is_tensor(value) and value.shape == expected[key].shape
             and value.dtype == expected[key].dtype, 'Resumed tensor shape/dtype differs: ' + key)
    model.load_state_dict(state, strict=True)


def resume_self_test(out, support, torch, np):
    """Tiny CPU dropout/AdamW restart test, including all RNGs and loader order."""
    from torch.utils.data import DataLoader, TensorDataset
    folder = out / ('resume_self_test_' + uuid.uuid4().hex[:12])
    folder.mkdir()

    def setup():
        random.seed(812); np.random.seed(812); torch.manual_seed(812); torch.cuda.manual_seed_all(812)
        model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Dropout(.2), torch.nn.Linear(8, 3))
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        generator = torch.Generator().manual_seed(421)
        x = torch.arange(80, dtype=torch.float32).reshape(20, 4) / 80
        y = torch.arange(20) % 3
        data = TensorDataset(x, y, torch.arange(20))
        loader = DataLoader(data, batch_size=4, shuffle=True, generator=generator, num_workers=0)
        val = DataLoader(data, batch_size=4, shuffle=False, num_workers=0)
        return model, optimizer, generator, loader, val

    def epoch(model, optimizer, loader, val):
        model.train(); order = []; trace = []
        for x, y, ids in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(x), y)
            loss.backward(); optimizer.step()
            order.extend(ids.tolist())
            trace.append([float(loss.item()), random.random(), float(np.random.rand()),
                          torch.rand(3, device='cuda').cpu().tolist()])
        model.eval()
        with torch.no_grad():
            for x, _, _ in val:
                model(x)
        return order, trace

    def equal(a, b):
        if torch.is_tensor(a):
            return torch.is_tensor(b) and a.dtype == b.dtype and torch.equal(a, b)
        if isinstance(a, dict):
            return isinstance(b, dict) and set(a) == set(b) and all(equal(a[k], b[k]) for k in a)
        if isinstance(a, (list, tuple)):
            return type(a) is type(b) and len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
        return a == b

    model, optimizer, generator, loader, val = setup()
    epoch(model, optimizer, loader, val)
    path = folder / 'boundary.pt'
    snapshot = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                'rng': support.capture_rng(torch, np, generator)}
    checkpoint_sha = support.save_checkpoint(path, snapshot, torch)
    expected_order, expected_trace = epoch(model, optimizer, loader, val)
    expected_model = {k: v.detach().clone() for k, v in model.state_dict().items()}
    expected_optimizer = optimizer.state_dict()
    expected_rng = support.capture_rng(torch, np, generator)
    restored, restored_optimizer, restored_generator, restored_loader, restored_val = setup()
    checkpoint = support.load_checkpoint(path, checkpoint_sha, torch)
    restored.load_state_dict(checkpoint['model'], strict=True)
    restored_optimizer.load_state_dict(checkpoint['optimizer'])
    support.restore_rng(checkpoint['rng'], torch, np, restored_generator)
    order, trace = epoch(restored, restored_optimizer, restored_loader, restored_val)
    checks = {'sample_order': order == expected_order, 'loss_and_random_trace': trace == expected_trace,
              'model': equal(expected_model, restored.state_dict()),
              'optimizer': equal(expected_optimizer, restored_optimizer.state_dict()),
              'rng': equal(expected_rng, support.capture_rng(torch, np, restored_generator))}
    support.atomic_json(folder / 'result.json', {'checks': checks, 'passed': all(checks.values()),
                        'checkpoint_sha256': checkpoint_sha, 'scope': 'Small serialization/restart self-test; not full-training reproducibility.'})
    need(all(checks.values()), 'Checkpoint/resume self-test failed before full pilot: ' + str(checks))
    print('RESUME SELF-TEST PASSED: sample order, model, optimizer, losses and all RNG states.', flush=True)


def run(args, out, support, profiler, design, code_hashes):
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ.setdefault(name, '2')
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    sys.dont_write_bytecode = True
    repo, work, profile = args.repo.resolve(), args.work.resolve(), args.profile.resolve()
    need(profiler.git_read(repo, 'rev-parse', 'HEAD') == profiler.EXPECTED_COMMIT, 'Unexpected Git commit')
    need(not profiler.git_read(repo, 'status', '--porcelain=v1'), 'Git checkout has local changes')
    pp, profiles, initial_hash, identities, profile_identity = verify_profile(profile, profiler)
    _, processor, trainer_path, original, plm, subset = profiler.verify_source_inputs(repo, work, identities)
    for path, value in identities.items():
        if path in pp['input_sha256']:
            need(pp['input_sha256'][path] == value, 'Input differs from successful profile: ' + path)
    source = work / 'results/development_v10_20261115_132741_435856'
    saved_training_protocol = read(work / 'results/neural_development_v10_seed62_20261115_143518/protocol.json')
    profiler.verified_hash(source / 'validation.jsonl', saved_training_protocol['source_hashes']['validation.jsonl'], identities)
    frozen = read(repo / 'results/final/frozen_protocol.json')
    profiler.verified_hash(source / 'split_manifest.csv', frozen['split_manifest_sha256'], identities)

    import numpy as np
    import torch
    import transformers
    import importlib.metadata
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer
    versions = {'torch': str(torch.__version__), 'transformers': transformers.__version__,
                'numpy': np.__version__, 'scikit-learn': importlib.metadata.version('scikit-learn'),
                'tokenizers': importlib.metadata.version('tokenizers')}
    need(versions == profiler.EXPECTED_VERSIONS, 'Scientific package versions differ from the verified environment')
    need(torch.cuda.is_available() and torch.get_default_dtype() == torch.float32, 'CUDA/FP32 requirement failed')
    device = torch.device('cuda:0')
    resume_self_test(out, support, torch, np)
    backend = {'cuda_matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
               'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
               'cudnn_benchmark': torch.backends.cudnn.benchmark,
               'cudnn_deterministic': torch.backends.cudnn.deterministic,
               'cuda_device_count': torch.cuda.device_count(),
               'device_name': torch.cuda.get_device_name(device)}
    train = load_rows(source / 'train.jsonl', TRAIN_CASES, 1982, 2017, np)
    validation = load_rows(source / 'validation.jsonl', VAL_CASES, 2018, 2020, np)
    train_ids, val_ids = {r['incident_id'] for r in train}, [r['incident_id'] for r in validation]
    need(not train_ids.intersection(val_ids), 'Training/validation incident overlap')
    truth = np.asarray([r['label'] for r in validation], dtype=np.int64)
    need([int((truth == k).sum()) for k in (0, 1, 2)] == [2556, 2511, 1121], 'Wrong validation class support')
    runtime = {'design_sha256': DESIGN_SHA256, 'design': design, 'code_sha256': code_hashes,
               'profile_identity': profile_identity, 'input_sha256': identities,
               'fresh_initial_state_sha256': initial_hash, 'packages': versions, 'backend': backend,
               'test_read_by_this_run': False, 'prior_historical_test_access': True,
               'checkpoint_policy': 'Retain immutable full-state generation for every completed epoch; atomic current/best pointers.',
               'training_records': TRAIN_CASES, 'validation_records': VAL_CASES}
    protocol_path = out / 'run_protocol.json'
    if args.resume:
        need(protocol_path.is_file() and read(protocol_path) == runtime,
             'Resume protocol/code/input/environment differs; preserve this run')
    else:
        need(shutil.disk_usage(out).free >= 50 * 1024**3,
             'Pilot retains all epoch states; at least 50 GiB free disk is required at launch')
        support.atomic_json(protocol_path, runtime)
        support.atomic_json(out / 'environment.json', {'python': sys.version, 'packages': versions,
                            'backend': backend, 'cuda_runtime': torch.version.cuda,
                            'torch_file': torch.__file__, 'transformers_file': transformers.__file__})
    protocol_sha = digest(protocol_path)
    if (out / 'completion.json').exists():
        completion = read(out / 'completion.json')
        need(completion.get('status') == 'CONVERGENCE_PILOT_COMPLETE'
             and completion.get('run_protocol_sha256') == protocol_sha, 'Unexpected completion receipt')
        for mode in MODES:
            checked_ref(out, completion['results'][mode]['best_checkpoint'])
            checked_ref(out, completion['results'][mode]['last_checkpoint'])
        print('ALREADY COMPLETE: {}'.format(out), flush=True)
        return
    tokenizer = AutoTokenizer.from_pretrained(str(plm), local_files_only=True)
    trainer = profiler.import_verified_trainer(trainer_path)
    need(trainer.NUM == profiler.NUM and trainer.CAT == profiler.CAT, 'Dataset field order differs')
    sys.path.insert(0, str(original))
    model_module = importlib.import_module('model')
    need(Path(model_module.__file__).resolve() == (original / 'model.py').resolve(), 'Unexpected model module')
    train_data, val_data = trainer.Reports(train, processor), trainer.Reports(validation, processor)

    def collate(batch):
        nums, cats, texts, labels, ids = zip(*batch)
        encoded = tokenizer(list(texts), padding=True, truncation=True, max_length=256, return_tensors='pt')
        return (torch.stack(nums), torch.stack(cats), encoded['input_ids'], encoded['attention_mask'],
                torch.tensor(labels), list(ids))

    def load_mode_state(mode):
        folder = out / mode
        state_path = folder / 'state.json'
        if not state_path.exists():
            return None
        state = read(state_path)
        need(state['mode'] == mode and state['run_protocol_sha256'] == protocol_sha, 'Mode receipt identity differs')
        checked_ref(out, state['checkpoint'])
        if state['best_checkpoint'] is not None:
            checked_ref(out, state['best_checkpoint'])
        return state

    def train_to_cap(mode, cap):
        folder = out / mode
        (folder / 'checkpoints').mkdir(parents=True, exist_ok=True)
        (folder / 'epochs').mkdir(exist_ok=True)
        receipt = load_mode_state(mode)
        if cap > BASE_CAP:
            need(receipt is not None and (folder / 'base_stage.json').is_file(),
                 'Extension requires the preserved last state and completed base-stage receipt: ' + mode)
            base_receipt = read(folder / 'base_stage.json')
            need(base_receipt['control']['stop_reason'] == 'CAP_REACHED'
                 and base_receipt['control']['last_epoch'] == BASE_CAP
                 and receipt['control']['last_epoch'] >= BASE_CAP,
                 'Invalid extension lineage: ' + mode)
            if receipt['control']['last_epoch'] == BASE_CAP:
                need(receipt['checkpoint'] == base_receipt['checkpoint'], 'Extension must start from the epoch-ten last state')
        elif receipt is not None:
            need(receipt['control']['last_epoch'] <= BASE_CAP, 'Missing base-stage receipt for an already extended condition')
        if receipt and (receipt['control']['stop_reason'] == 'EARLY_STOPPED'
                        or receipt['control']['last_epoch'] == cap):
            return receipt
        random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
        cfg = SimpleNamespace(D_MODEL=128, STRUCT_DROPOUT=0.1, TRANSFORMER_LAYERS=2,
                              PLM_PATH=str(plm), GATE_BIAS=-3.0)
        model = model_module.RailwayDualExpertModel(len(profiler.NUM),
                    {k: len(processor['maps'][k]) for k in profiler.CAT}, cfg)
        need(Path(sys.modules['model_zoo'].__file__).resolve() == (original / 'model_zoo.py').resolve(),
             'Unexpected model_zoo module')
        need(profiler.initial_state_sha256(model, torch) == initial_hash, 'Fresh shared initialization differs from profile')
        profiler.freeze_for_mode(model, mode)
        model = model.to(device)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4, weight_decay=.01)
        generator = torch.Generator().manual_seed(SEED)
        train_loader = DataLoader(train_data, batch_size=8, shuffle=True, num_workers=0,
                                  collate_fn=collate, generator=generator)
        val_loader = DataLoader(val_data, batch_size=8, shuffle=False, num_workers=0, collate_fn=collate)
        need(len(train_loader) == 12473 and len(val_loader) == 774, 'Unexpected epoch/pass size')
        if receipt:
            path = checked_ref(out, receipt['checkpoint'])
            snapshot = support.load_checkpoint(path, receipt['checkpoint']['sha256'], torch)
            need(snapshot['mode'] == mode and snapshot['seed'] == SEED
                 and snapshot['run_protocol_sha256'] == protocol_sha
                 and snapshot['control'] == receipt['control'], 'Checkpoint/receipt mismatch')
            check_checkpoint_model(model, snapshot['model'], torch)
            optimizer.load_state_dict(snapshot['optimizer'])
            history, control = snapshot['history'], snapshot['control']
            need(len(history) == control['last_epoch'], 'Checkpoint history length differs')
            for entry in history:
                checked_ref(out, entry['validation_predictions'])
            if control['last_epoch'] > BASE_CAP:
                need(snapshot.get('base_stage_anchor') == ref(out, folder / 'base_stage.json'),
                     'Extended checkpoint base-stage lineage differs')
            support.restore_rng(snapshot['rng'], torch, np, generator)
            del snapshot
            print('RESUMED {} after epoch {}; next epoch {}, cap {}'.format(
                mode, control['last_epoch'], control['last_epoch'] + 1, cap), flush=True)
        else:
            history = []
            control = {'last_epoch': 0, 'best_epoch': None, 'best_f1': None, 'stale': 0,
                       'stop_reason': None, 'improved': False}

        def commit(control, history, current_cap, previous, prediction_ref=None):
            need(shutil.disk_usage(out).free >= 2 * 1024**3, 'Less than 2 GiB disk reserve; stop before checkpoint writing')
            epoch = control['last_epoch']
            tag = 'epoch_{:03d}_{}'.format(epoch, uuid.uuid4().hex[:12])
            path = folder / 'checkpoints' / (tag + '.pt')
            snapshot = {'format_version': 1, 'mode': mode, 'seed': SEED,
                        'run_protocol_sha256': protocol_sha, 'control': dict(control),
                        'history': history, 'cap_when_saved': current_cap,
                        'base_stage_anchor': (ref(out, folder / 'base_stage.json')
                                              if current_cap > BASE_CAP else None),
                        'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                        'rng': support.capture_rng(torch, np, generator)}
            checkpoint_sha = support.save_checkpoint(path, snapshot, torch)
            current = {'path': str(path.relative_to(out)), 'sha256': checkpoint_sha}
            best = current if control['improved'] else (previous['best_checkpoint'] if previous else None)
            state = {'mode': mode, 'seed': SEED, 'run_protocol_sha256': protocol_sha,
                     'control': dict(control), 'cap_when_saved': current_cap,
                     'checkpoint': current, 'best_checkpoint': best,
                     'latest_validation_predictions': prediction_ref,
                     'committed_at_utc': datetime.now(timezone.utc).isoformat()}
            support.atomic_json(folder / 'state.json', state)
            support.atomic_json(folder / 'history.json', {'source_checkpoint_sha256': checkpoint_sha, 'epochs': history})
            return state

        if receipt is None:
            receipt = commit(control, history, cap, None)
            initial_snapshot = support.load_checkpoint(checked_ref(out, receipt['checkpoint']),
                                                       receipt['checkpoint']['sha256'], torch)
            need(initial_snapshot['control'] == control and not initial_snapshot['history'],
                 'Epoch-zero checkpoint round-trip failed')
            check_checkpoint_model(model, initial_snapshot['model'], torch)
            optimizer.load_state_dict(initial_snapshot['optimizer'])
            support.restore_rng(initial_snapshot['rng'], torch, np, generator)
            del initial_snapshot
            print('INITIAL CHECKPOINT ROUND-TRIP PASSED: ' + mode, flush=True)
        start = control['last_epoch'] + 1
        need(start <= cap and control['last_epoch'] <= cap, 'Invalid continuation boundary')
        for epoch in range(start, cap + 1):
            model.train()
            need(model.plm.training, 'Frozen pretrained dropout unexpectedly disabled')
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
            started = time.perf_counter()
            loss_sum, seen, padded_tokens, nonpadding_tokens = 0.0, 0, 0, 0
            min_length, max_length = 257, 0
            order_hash = hashlib.sha256()
            print('TRAIN {} epoch {}/{}: {} minibatches'.format(mode, epoch, cap, len(train_loader)), flush=True)
            for batch_no, batch in enumerate(train_loader, 1):
                nums, cats, input_ids, mask, labels = [x.to(device) for x in batch[:5]]
                for gid in batch[5]:
                    order_hash.update(gid.encode('utf-8') + b'\n')
                length = int(input_ids.shape[1]); min_length = min(min_length, length); max_length = max(max_length, length)
                padded_tokens += int(input_ids.numel()); nonpadding_tokens += int(mask.sum().item())
                optimizer.zero_grad(set_to_none=True)
                logits = profiler.forward_for_mode(model, mode, nums, cats, input_ids, mask, torch)
                loss = torch.nn.functional.cross_entropy(logits, labels)
                need(bool(torch.isfinite(loss)), 'Nonfinite training loss')
                loss.backward()
                need(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None),
                     'Nonfinite training gradient')
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                loss_sum += float(loss.item()) * len(labels); seen += len(labels)
                if batch_no % 1000 == 0 or batch_no == len(train_loader):
                    print('  {} E{} train {}/{} loss={:.6f}'.format(
                        mode, epoch, batch_no, len(train_loader), loss_sum / seen), flush=True)
            torch.cuda.synchronize(device)
            train_seconds = time.perf_counter() - started
            need(seen == TRAIN_CASES, 'Incomplete training epoch')
            peak_train = int(torch.cuda.max_memory_allocated(device))
            model.eval(); probabilities = []; validation_ids = []; observed_truth = []
            torch.cuda.synchronize(device); vstarted = time.perf_counter()
            with torch.no_grad():
                for batch in val_loader:
                    nums, cats, input_ids, mask, labels = [x.to(device) for x in batch[:5]]
                    logits = profiler.forward_for_mode(model, mode, nums, cats, input_ids, mask, torch)
                    probabilities.append(logits.softmax(-1).cpu().numpy())
                    validation_ids.extend(batch[5]); observed_truth.extend(labels.cpu().tolist())
            torch.cuda.synchronize(device)
            validation_seconds = time.perf_counter() - vstarted
            need(validation_ids == val_ids and np.array_equal(np.asarray(observed_truth), truth),
                 'Validation identifiers/order/labels changed')
            prob = np.concatenate(probabilities).astype(np.float64)
            scores = metrics(truth, prob)
            control = support.advance_selection(control, epoch, scores['macro_f1'], cap,
                                                min_epochs=MIN_EPOCHS, patience=PATIENCE)
            artifact_tag = 'epoch_{:03d}_{}'.format(epoch, uuid.uuid4().hex[:12])
            prediction_path = folder / 'epochs' / (artifact_tag + '_predictions.csv')
            save_predictions(prediction_path, validation, prob)
            prediction_ref = ref(out, prediction_path)
            entry = {'epoch': epoch, 'training_loss': loss_sum / seen, **scores,
                     'train_seconds': train_seconds, 'validation_seconds': validation_seconds,
                     'training_minibatches': len(train_loader), 'training_records': seen,
                     'training_order_sha256': order_hash.hexdigest(),
                     'padded_length_min': min_length, 'padded_length_max': max_length,
                     'padded_length_mean': padded_tokens / seen,
                     'nonpadding_tokens': nonpadding_tokens, 'padded_tokens': padded_tokens,
                     'peak_training_gpu_allocated_bytes': peak_train,
                     'validation_predictions': prediction_ref,
                     'control': dict(control)}
            history = history + [entry]
            support.atomic_json(folder / 'epochs' / (artifact_tag + '_metrics.json'), entry)
            save_started = time.perf_counter()
            receipt = commit(control, history, cap, receipt, prediction_ref)
            checkpoint_seconds = time.perf_counter() - save_started
            print('EPOCH {} {} val_f1={:.9f} best={:.9f}@{} stale={} train={:.1f}s val={:.1f}s save={:.1f}s stop={}'.format(
                mode, epoch, scores['macro_f1'], control['best_f1'], control['best_epoch'], control['stale'],
                train_seconds, validation_seconds, checkpoint_seconds, control['stop_reason']), flush=True)
            del logits, loss, nums, cats, input_ids, mask, labels, batch, probabilities, prob
            if control['stop_reason'] is not None:
                break
        del optimizer, model, train_loader, val_loader
        torch.cuda.empty_cache()
        return receipt

    base_states = {}
    for mode in MODES:
        phase_path = out / mode / 'base_stage.json'
        if phase_path.exists():
            phase = read(phase_path)
            need(phase['run_protocol_sha256'] == protocol_sha and phase['mode'] == mode, 'Base-stage receipt differs')
            checked_ref(out, phase['checkpoint']); checked_ref(out, phase['best_checkpoint'])
            need(load_mode_state(mode) is not None, 'Missing current state for completed base stage: ' + mode)
        else:
            phase = train_to_cap(mode, BASE_CAP)
            need(phase['control']['stop_reason'] in ('EARLY_STOPPED', 'CAP_REACHED'), 'Incomplete base stage')
            support.atomic_json(phase_path, phase)
        base_states[mode] = phase
    controls = {mode: state['control'] for mode, state in base_states.items()}
    decision = support.choose_extension(controls)
    decision_record = {'run_protocol_sha256': protocol_sha, 'decision': decision,
                       'base_stage_receipts': {mode: ref(out, out / mode / 'base_stage.json') for mode in MODES}}
    decision_path = out / 'cap_decision.json'
    if decision_path.exists():
        need(read(decision_path) == decision_record, 'Persisted common-cap decision differs')
    else:
        support.atomic_json(decision_path, decision_record)
    print('COMMON CAP DECISION: {}'.format(json.dumps(decision)), flush=True)
    final_states = {}
    for mode in MODES:
        final_states[mode] = (train_to_cap(mode, EXTENDED_CAP)
                              if mode in decision['eligible_modes'] else base_states[mode])
    summary = {}
    orders_by_epoch = {}
    for mode, state in final_states.items():
        cp = checked_ref(out, state['checkpoint'])
        snapshot = support.load_checkpoint(cp, state['checkpoint']['sha256'], torch)
        need(snapshot['control'] == state['control'] and len(snapshot['history']) == state['control']['last_epoch'],
             'Final checkpoint metadata/history differs')
        support.atomic_json(out / mode / 'history.json', {
            'source_checkpoint_sha256': state['checkpoint']['sha256'], 'epochs': snapshot['history']})
        for entry in snapshot['history']:
            checked_ref(out, entry['validation_predictions'])
            epoch = entry['epoch']; order = entry['training_order_sha256']
            need(epoch not in orders_by_epoch or orders_by_epoch[epoch] == order,
                 'Training sample orders differ across modes at epoch ' + str(epoch))
            orders_by_epoch[epoch] = order
        control = state['control']
        need(control['stop_reason'] in ('EARLY_STOPPED', 'CAP_REACHED'), 'A required condition has not finished')
        best_entry = snapshot['history'][control['best_epoch'] - 1]
        summary[mode] = {'best_epoch': control['best_epoch'], 'last_epoch': control['last_epoch'],
                         'best_validation_macro_f1': control['best_f1'],
                         'best_validation_accuracy': best_entry['accuracy'],
                         'stop_reason': control['stop_reason'], 'stale': control['stale'],
                         'best_checkpoint': state['best_checkpoint'], 'last_checkpoint': state['checkpoint'],
                         'best_validation_predictions': best_entry['validation_predictions'],
                         'training_seconds': sum(e['train_seconds'] for e in snapshot['history']),
                         'validation_seconds': sum(e['validation_seconds'] for e in snapshot['history'])}
        del snapshot
    final = {'status': 'CONVERGENCE_PILOT_COMPLETE', 'seed': SEED, 'models': 3,
             'common_cap': decision['common_cap'], 'extension_decision': decision,
             'results': summary, 'test_evaluated': False, 'prior_historical_test_access': True,
             'fresh_training_performed': True, 'architecture_superiority_established': False,
             'run_protocol_sha256': protocol_sha, 'cap_decision_sha256': digest(decision_path),
             'code_sha256': code_hashes, 'completed_at_utc': datetime.now(timezone.utc).isoformat()}
    support.atomic_json(out / 'completion.json', final)
    print('CONVERGENCE_PILOT_COMPLETE {}'.format(json.dumps(summary)), flush=True)
    print('RESULTS={}'.format(out), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--repo', type=Path, default=Path('/home/lab2439/railway-upload-VOJogJ'))
    parser.add_argument('--work', type=Path, default=Path('/home/lab2439/Work/bilal/railway_revision'))
    args = parser.parse_args()
    out, work = args.out.resolve(), args.work.resolve()
    need(out.name.startswith('convergence_pilot_ai_') and (work / 'results').resolve() in out.parents,
         'Output must be a convergence_pilot_ai_* directory under work/results')
    need(args.repo.resolve() not in out.parents and args.profile.resolve() not in out.parents,
         'Output must be outside the checkout and preserved profile')
    if args.resume:
        need(out.is_dir(), 'Resume output directory does not exist')
    else:
        out.mkdir(parents=True, exist_ok=False)
    print('OUTPUT={}'.format(out), flush=True)
    print('Fresh one-seed convergence pilot; no test scoring. Resume={}'.format(args.resume), flush=True)
    with job_lock(out):
        try:
            need(digest(HERE / 'PILOT_PROTOCOL.json') == DESIGN_SHA256, 'Frozen design file changed')
            design = read(HERE / 'PILOT_PROTOCOL.json')
            support = checked_import('_railway_pilot_support', HERE / 'pilot_support.py', SUPPORT_SHA256)
            profiler = checked_import('_railway_profile_v2', HERE / 'railway_training_profile_20261203_v2.py', PROFILE_HELPER_SHA256)
            code_hashes = {Path(__file__).name: digest(Path(__file__)),
                           'pilot_support.py': SUPPORT_SHA256, 'PILOT_PROTOCOL.json': DESIGN_SHA256,
                           'railway_training_profile_20261203_v2.py': PROFILE_HELPER_SHA256}
            run(args, out, support, profiler, design, code_hashes)
            return 0
        except BaseException as exc:
            report = {'status': 'CONVERGENCE_PILOT_FAILED', 'error_type': type(exc).__name__,
                      'message': str(exc), 'completed_epochs_remain_preserved': True,
                      'test_evaluated': False, 'time_utc': datetime.now(timezone.utc).isoformat()}
            path = out / ('failure_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '_' + uuid.uuid4().hex[:8] + '.json')
            with path.open('x', encoding='utf-8') as stream:
                json.dump(report, stream, indent=2)
            traceback.print_exc()
            print('STOPPED; preserve this pilot and send the log. {}'.format(out), flush=True)
            return 2


if __name__ == '__main__':
    sys.exit(main())
