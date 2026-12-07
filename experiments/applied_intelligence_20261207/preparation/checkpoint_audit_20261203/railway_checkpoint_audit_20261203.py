#!/usr/bin/env python3
"""Read-only historical input audit. Python 3.8+, standard library only.

Does not load checkpoints, import model libraries, extract data, access the
network, write reports, fit models, or run inference. Output goes to stdout.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import zipfile


MODES = ('text', 'concat', 'gated')
PRUNE = {'.git', '.venv', 'venv', 'envs', 'node_modules', '__pycache__'}
CORE_PLM = ('config.json', 'merges.txt', 'vocab.json', 'model.safetensors',
            'tokenizer_config.json', 'tokenizer.json')


def digest_stream(stream):
    h = hashlib.sha256()
    for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
        h.update(chunk)
    return h.hexdigest()


def digest(path):
    before = path.stat()
    with path.open('rb') as stream:
        result = digest_stream(stream)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError('File changed during hashing: {}'.format(path))
    return result


def read_json(path):
    with path.open(encoding='utf-8') as stream:
        return json.load(stream)


def compare(path, expected, label):
    if not path.is_file():
        print('MISSING {}: {}'.format(label, path), flush=True)
        return False
    actual = digest(path)
    ok = actual == expected
    print('{} {}: {}'.format('MATCH' if ok else 'MISMATCH', label, path), flush=True)
    if not ok:
        print('  expected={}\n  actual={}'.format(expected, actual), flush=True)
    return ok


def index_inputs(roots, max_depth=7):
    """Inspect task directories and the explicitly named backbone cache only."""
    found = {n: set() for n in ('config.json', 'train.jsonl', 'validation.jsonl', 'datanew.csv')}
    errors = []
    visited = 0
    for root in roots:
        if not root.is_dir():
            continue
        for current, dirs, files in os.walk(str(root), followlinks=False,
                                            onerror=lambda e: errors.append(str(e))):
            visited += 1
            if visited > 20000:
                errors.append('Directory limit reached; search incomplete.')
                return found, errors
            path = Path(current)
            depth = len(path.relative_to(root).parts)
            dirs[:] = sorted(d for d in dirs if d not in PRUNE and not d.startswith('.'))
            if depth >= max_depth:
                if dirs:
                    errors.append('Depth limit below: {}'.format(path))
                dirs[:] = []
            for name in found:
                if name in files:
                    found[name].add(path / name)
    return found, errors


def run(repo, work):
    print('READ-ONLY CHECKPOINT AND INPUT AUDIT', flush=True)
    print('No checkpoint loading, model imports, GPU use, inference or training.\n', flush=True)
    frozen = read_json(repo / 'results/final/frozen_protocol.json')
    baseline = read_json(repo / 'results/development_baselines/protocol.json')
    runs = {
        62: work / 'results/neural_development_v10_seed62_20261115_143518',
        63: work / 'results/neural_repeat_v10_20261115_170240/seed_63',
        64: work / 'results/neural_repeat_v10_20261115_170240/seed_64',
    }
    archived = {
        62: repo / 'results/neural_seed62',
        63: repo / 'results/neural_repeats/neural_repeat_v10_20261115_170240/seed_63',
        64: repo / 'results/neural_repeats/neural_repeat_v10_20261115_170240/seed_64',
    }
    checkpoints_ok = True
    for seed, folder in runs.items():
        for mode in MODES:
            key = '{}/{}'.format(seed, mode)
            ok = compare(folder / (mode + '_best.pt'), frozen['checkpoint_hashes'][key], key)
            checkpoints_ok = ok and checkpoints_ok
    print('\nCHECKPOINT_HASHES: {}'.format('ALL_9_MATCH' if checkpoints_ok else 'INCOMPLETE_OR_MISMATCH'), flush=True)

    print('\nSaved run protocols and processors', flush=True)
    protocols = {}
    processors = []
    metadata_ok = True
    for seed, folder in runs.items():
        try:
            protocol = read_json(folder / 'protocol.json')
            reference = read_json(archived[seed] / 'protocol.json')
            processor = read_json(folder / 'processor.json')
            same = protocol == reference and processor == read_json(archived[seed] / 'processor.json')
            completion = read_json(folder / 'completion.json')
            complete = (completion == read_json(archived[seed] / 'completion.json')
                        and completion.get('status') == 'NEURAL_DEVELOPMENT_COMPLETE'
                        and completion.get('test_evaluated') is False)
            same = same and protocol.get('seed') == seed and complete
            print('{} seed {}: protocol, processor and completion versus archived records'.format(
                'MATCH' if same else 'MISMATCH', seed), flush=True)
            print('  processor_sha256={}'.format(digest(folder / 'processor.json')), flush=True)
            protocols[seed] = protocol
            processors.append(processor)
            metadata_ok = metadata_ok and same
        except (OSError, ValueError, KeyError) as exc:
            print('UNAVAILABLE seed {} metadata: {}'.format(seed, exc), flush=True)
            metadata_ok = False
    if len(protocols) != 3:
        print('STOP: three readable protocols are required to identify historical inputs.', flush=True)
        return 2
    common = protocols[62]
    for key in ('source_hashes', 'original_hashes', 'pretrained_hashes'):
        same = all(p[key] == common[key] for p in protocols.values())
        print('{} common {}'.format('MATCH' if same else 'MISMATCH', key), flush=True)
        metadata_ok = metadata_ok and same
    processor_same = len(processors) == 3 and all(p == processors[0] for p in processors)
    print('{} processors across seeds'.format('MATCH' if processor_same else 'MISMATCH'), flush=True)
    metadata_ok = metadata_ok and processor_same

    print('\nHistorical model source identity', flush=True)
    for name in ('model.py', 'model_zoo.py'):
        metadata_ok = compare(repo / 'src/original_model' / name,
                              common['original_hashes'][name], name) and metadata_ok

    print('\nLocating inputs (bounded task directories and named RoBERTa caches)', flush=True)
    hub = Path.home() / '.cache/huggingface/hub'
    roots = [work, repo, hub / 'models--FacebookAI--roberta-base/snapshots',
             hub / 'models--roberta-base/snapshots']
    found, search_errors = index_inputs(roots)
    for error in search_errors[:8]:
        print('SEARCH_LIMIT: {}'.format(error), flush=True)
    if len(search_errors) > 8:
        print('SEARCH_LIMIT: {} further limitations'.format(len(search_errors) - 8), flush=True)

    data_ok = True
    matching_sources = {}
    for name in ('train.jsonl', 'validation.jsonl'):
        matches = []
        for path in sorted(found[name]):
            if digest(path) == common['source_hashes'][name]:
                print('MATCH {}: {}'.format(name, path), flush=True)
                matches.append(path)
            else:
                print('OTHER_DATA_VERSION (not selected): {}'.format(path), flush=True)
        matching_sources[name] = matches
        if not matches:
            print('NOT_LOCATED historical {}'.format(name), flush=True)
            data_ok = False
    source_dirs = {p.parent for p in matching_sources['train.jsonl']} & {
        p.parent for p in matching_sources['validation.jsonl']}
    source_ok = False
    for folder in sorted(source_dirs):
        good = compare(folder / 'protocol.json', common['source_hashes']['protocol.json'], 'source protocol')
        good = compare(folder / 'split_manifest.csv', frozen['split_manifest_sha256'], 'split manifest') and good
        source_ok = good or source_ok
        if good:
            print('MATCHING_SOURCE_DIR={}'.format(folder), flush=True)

    print('\nLocating exact archived backbone configuration', flush=True)
    backbone_ok = False
    for config in sorted(found['config.json']):
        if digest(config) != common['pretrained_hashes']['config.json']:
            continue
        folder = config.parent
        print('BACKBONE_CANDIDATE={}'.format(folder), flush=True)
        core_ok = True
        for name in CORE_PLM:
            core_ok = compare(folder / name, common['pretrained_hashes'][name], 'backbone ' + name) and core_ok
        aux_ok = True
        for name in ('download_provenance.json', 'SHA256SUMS.txt'):
            if name in common['pretrained_hashes']:
                aux_ok = compare(folder / name, common['pretrained_hashes'][name], 'backbone metadata ' + name) and aux_ok
        print('BACKBONE_CORE_MATCH={} ARCHIVED_METADATA_MATCH={}'.format(core_ok, aux_ok), flush=True)
        if core_ok:
            print('MATCHING_BACKBONE_DIR={}'.format(folder), flush=True)
        backbone_ok = core_ok or backbone_ok
    if not backbone_ok:
        print('NOT_LOCATED a complete matching backbone in the searched locations.', flush=True)

    print('\nRaw snapshot verification without extraction', flush=True)
    raw_ok = False
    expected_raw = baseline['hashes']['raw']
    for raw in sorted(found['datanew.csv']):
        raw_ok = compare(raw, expected_raw, 'raw CSV') or raw_ok
    archive = repo / 'datanew_snapshot.zip'
    if archive.is_file():
        with zipfile.ZipFile(str(archive)) as z:
            members = [i for i in z.infolist() if not i.is_dir() and Path(i.filename).name == 'datanew.csv']
            if len(members) != 1:
                print('AMBIGUOUS raw archive: {} datanew.csv members'.format(len(members)), flush=True)
            else:
                member = members[0]
                with z.open(member) as stream:
                    actual = digest_stream(stream)
                match = actual == expected_raw
                print('{} archived CSV: {} ({} bytes)'.format(
                    'MATCH' if match else 'MISMATCH', member.filename, member.file_size), flush=True)
                if not match:
                    print('  expected={}\n  actual={}'.format(expected_raw, actual), flush=True)
                raw_ok = match or raw_ok

    print('\nSUMMARY (input identity only; no predictions were replayed)', flush=True)
    for key, value in [('nine_checkpoint_hashes', checkpoints_ok), ('run_and_model_metadata', metadata_ok),
                       ('train_validation_files', data_ok), ('source_protocol_and_split_manifest', source_ok),
                       ('backbone_core_files', backbone_ok), ('raw_snapshot', raw_ok)]:
        print('{}={}'.format(key, value), flush=True)
    print('REPLAY_PERFORMED=False; send the complete output for the next validation-replay step.', flush=True)
    return 0 if all((checkpoints_ok, metadata_ok, data_ok, source_ok, backbone_ok, raw_ok)) else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path('/home/lab2439/railway-upload-VOJogJ'))
    parser.add_argument('--work', type=Path, default=Path('/home/lab2439/Work/bilal/railway_revision'))
    args = parser.parse_args()
    try:
        return run(args.repo, args.work)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        print('AUDIT_STOPPED: {}'.format(exc), flush=True)
        return 2


if __name__ == '__main__':
    sys.exit(main())
