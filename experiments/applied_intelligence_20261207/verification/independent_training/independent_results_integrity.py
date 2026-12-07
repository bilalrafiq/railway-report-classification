#!/usr/bin/env python3
"""Independent source, metadata and checkpoint-receipt audit; no model loading."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path, PurePosixPath
import zipfile

ROOT = Path(__file__).resolve().parent
STUDY = ROOT / 'study'
SOURCE = ROOT / 'source'
ORIGINAL = ROOT.parent / 'Railway_Independent_Training_20261207.zip'
EXPECTED_PACKAGE_SHA = '7714bcc0744ae138419c00828f28575198ded2708e017fcaa10549eb1f1c4962'
MODES = ('text', 'concat', 'gated', 'ungated', 'scalar', 'published_attention')
SEEDS = (65, 66, 67, 68, 69)


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def is_sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def safe(root, relative):
    need(isinstance(relative, str) and relative and '\\' not in relative, 'Invalid path')
    q = PurePosixPath(relative)
    need(not q.is_absolute() and '..' not in q.parts, 'Path escapes root')
    result = root
    for part in q.parts:
        result = result / part
        need(not result.is_symlink(), 'Artifact symlink')
    return result


def ref(root, pointer):
    need(set(pointer) == {'path', 'sha256'} and is_sha(pointer['sha256']), 'Invalid reference')
    p = safe(root, pointer['path'])
    need(p.is_file() and sha(p) == pointer['sha256'], 'Reference digest differs: ' + pointer['path'])
    return p


def audit():
    report = read(ROOT/'EXPORT_REPORT.json')
    protocol = read(STUDY/'run_protocol.json')
    protocol_sha = sha(STUDY/'run_protocol.json')
    done = read(STUDY/'completion.json')
    summary = read(ref(STUDY, done['validation_summary']))
    need(sha(ORIGINAL) == EXPECTED_PACKAGE_SHA, 'Original delivered ZIP identity differs')
    with zipfile.ZipFile(ORIGINAL) as z:
        need(z.testzip() is None, 'Original package CRC')
        original = {name.split('/', 1)[1]: z.read(name) for name in z.namelist() if not name.endswith('/')}
    source_paths = {p.relative_to(SOURCE).as_posix(): p for p in SOURCE.rglob('*') if p.is_file()}
    need(set(source_paths) == set(original), 'Exported source inventory differs from delivered package')
    for name, path in source_paths.items():
        need(path.read_bytes() == original[name], 'Source differs from original delivery: ' + name)
    manifest = read(SOURCE/'SOURCE_MANIFEST.json')
    need(manifest['format_version'] == 1 and manifest['self_excluded'] == 'SOURCE_MANIFEST.json', 'Manifest format')
    need(set(manifest['files']) == set(protocol['code_sha256']) == set(report['source_code_sha256']), 'Code inventories')
    need(set(source_paths) == set(manifest['files']) | {'SOURCE_MANIFEST.json'}, 'Manifest membership')
    for name, item in manifest['files'].items():
        path = safe(SOURCE, name)
        need(path.is_file() and path.stat().st_size == item['size_bytes']
             and sha(path) == item['sha256'] == protocol['code_sha256'][name] == report['source_code_sha256'][name],
             'Code commitment differs: ' + name)
    need(sha(SOURCE/'SOURCE_MANIFEST.json') == protocol['source_manifest_sha256'], 'Manifest commitment')
    need(sha(SOURCE/'railway_export_independent_20261207.py') == report['exporter_sha256'], 'Exporter commitment')
    files = report['source_files']
    actual_study = {p.relative_to(STUDY).as_posix(): p for p in STUDY.rglob('*') if p.is_file()}
    need(set(actual_study) == set(files), 'Study inventory differs')
    for name, item in files.items():
        path = safe(STUDY, name)
        need(path.stat().st_size == item['size_bytes'] and sha(path) == item['sha256'], 'Study bytes differ: ' + name)
    need(report['status'] == 'INDEPENDENT_TASK_REVIEW_EXPORT_COMPLETE' and report['fits'] == 30
         and report['run_protocol_sha256'] == protocol_sha, 'Export status/protocol')
    for name in ('test_data_scored', 'new_training', 'checkpoint_deserialization', 'checkpoint_bytes_included',
                 'baseline_model_bytes_included', 'raw_narratives_included'):
        need(report[name] is False, 'Export scope differs: ' + name)
    need(report['uncommitted_records_excluded'] == {}, 'This run has unexpected uncommitted artifacts')
    design = read(SOURCE/'INDEPENDENT_TRAINING_PROTOCOL.json')
    need(protocol['design'] == design and protocol['design_sha256'] == sha(SOURCE/'INDEPENDENT_TRAINING_PROTOCOL.json'),
         'Design commitment differs')
    need(protocol['seeds'] == list(SEEDS) and protocol['modes'] == list(MODES) and protocol['fits'] == 30
         and done['seeds'] == list(SEEDS) and done['modes'] == list(MODES)
         and done['fits_completed'] == 30 and done['status'] == 'INDEPENDENT_TASK_TRAINING_COMPLETE'
         and done['run_protocol_sha256'] == summary['run_protocol_sha256'] == protocol_sha,
         'Completed design/fit metadata')
    need(protocol['fresh_training'] is True and protocol['historical_trained_weights_loaded'] is False
         and protocol['prior_historical_railway_test_access'] is True
         and protocol['clothing_test_evaluated'] is False and protocol['test_read_by_model_loader'] is False
         and protocol['test_artifact_integrity_reconstruction'] is True
         and done['test_evaluated'] is False and done['clothing_test_evaluated'] is False
         and summary['test_evaluated'] is False and summary['clothing_test_evaluated'] is False,
         'Training/data exposure policy differs')
    need(design['selection'] == {'maximum_epochs':20,'minimum_epochs':5,'patience_epochs':3,
         'strict_improvement':True,'ties':'earliest selected checkpoint','budget_extension':False}, 'Selection design')
    env = read(STUDY/'environment.json')
    for field in ('backend', 'packages', 'python', 'torch_threads'):
        need(env[field] == protocol[field], 'Environment field differs: ' + field)
    need(env['unicode_database_version'] == '12.1.0' and env['cuda_runtime'] == '11.8'
         and env['torch_threads'] == 2 and protocol['train_records'] == 15850 and protocol['validation_records'] == 3396,
         'Recorded execution environment/counts')
    need(env['packages'] == {'numpy':'1.24.4','scikit-learn':'1.3.2','tokenizers':'0.20.3',
         'torch':'2.0.0+cu118','transformers':'4.46.3'}, 'Recorded package versions')
    need(env['backend'] == {'cuda_device_count':1,'cuda_matmul_allow_tf32':False,'cudnn_allow_tf32':True,
         'cudnn_benchmark':False,'cudnn_deterministic':False,'device_name':'NVIDIA GeForce RTX 4090'}, 'Backend settings')
    verified = read(STUDY/'input_verification.json')
    need(verified['status'] == 'CLOTHING_SPLIT_AND_PROCESSOR_RECONSTRUCTION_PASSED'
         and verified['private_artifacts_rebuilt_and_hash_matched'] == 5
         and verified['metadata_audit_replayed'] is True and verified['raw_source_and_split_unchanged'] is True
         and verified['zero_product_and_normalized_body_overlap'] is True
         and verified['train_only_processor_reconstructed'] is True
         and verified['test_artifact_bytes_hashed_for_integrity'] is True
         and verified['test_partition_reconstructed_for_structural_identity'] is True
         and verified['test_jsonl_loaded_as_model_records'] is False and verified['test_model_scoring_performed'] is False
         and verified['train_records'] == 15850 and verified['validation_records'] == 3396
         and verified['train_groups'] == 823 and verified['validation_groups'] == 175, 'Input verification receipts')
    split_path = Path(protocol['split_folder'])
    need(all(Path(k).is_absolute() and is_sha(v) for k,v in protocol['input_sha256'].items()), 'Input digest map')
    for name, item in verified['authenticated_split_inventory'].items():
        need(protocol['input_sha256'][str(split_path/name)] == item['sha256'], 'Accepted input digest differs')
    for field, name in [('accepted_audit_report','independent_data_audit.json'),
                        ('pinned_csv','private_inputs/womens_clothing_reviews.csv')]:
        need(protocol['input_sha256'][str(Path(protocol['audit_folder'])/name)]
             == verified['original_audit_inventory'][field]['sha256'], 'Audit source digest differs')
    for name, value in read(SOURCE/'BACKBONE_IDENTITIES.json').items():
        matches=[digest for path,digest in protocol['input_sha256'].items()
                 if '/pretrained_models/roberta-base-v10/' in path and Path(path).name == name]
        need(matches == [value], 'Backbone metadata commitment differs')
    runtime_counts = {}
    for name in ('model_runtime_self_test.json','resume_self_test/result.json','resource_check.json'):
        item=read(STUDY/name)
        need(item['run_protocol_sha256'] == protocol_sha and item['passed'] is True
             and isinstance(item['checks'],dict) and item['checks'] and all(v is True for v in item['checks'].values()),
             'Mandatory check record differs: ' + name)
        runtime_counts[name] = len(item['checks'])
    rt=read(STUDY/'model_runtime_self_test.json')
    need(rt['status'] == 'CLOTHING_BINARY_MODEL_RUNTIME_SELF_TEST_PASSED' and rt['output_classes'] == 2
         and rt['full_training_reproducibility_established'] is False, 'Model runtime receipt scope')
    restart=read(STUDY/'resume_self_test/result.json')
    need(restart['status'] == 'INDEPENDENT_RESUME_SELF_TEST_PASSED'
         and restart['private_loader_generators'] == 2 and restart['global_rng_preserved'] is True
         and restart['actual_dataset_used'] is False and restart['model_performance_scoring'] is False,
         'Resume-check scope')
    resource=read(STUDY/'resource_check.json')
    need(resource['status'] == 'INDEPENDENT_RESOURCE_CHECK_COMPLETE' and resource['seed'] == 65
         and resource['batch_size'] == 8 and resource['maximum_tokens'] == 256
         and resource['warmup_updates_per_condition'] == 5 and resource['measured_updates_per_condition'] == 10
         and resource['temporary_weights_discarded'] is True and resource['validation_scored'] is False
         and resource['test_scored'] is False and resource['global_rng_preserved'] is True
         and set(resource['conditions']) == set(MODES), 'Resource scope')
    registered, pruned, protected = {}, {}, set()
    order_groups=defaultdict(list)
    fits=[]; active_counts={}; generations=0
    for seed in SEEDS:
        shared=read(STUDY/('seed_'+str(seed))/'shared_initialization.json')
        for mode in MODES:
            folder=STUDY/('seed_'+str(seed))/mode
            state=read(folder/'state.json'); previous=read(folder/'previous_state.json'); result=read(folder/'completion.json')
            need(read(ref(STUDY,done['fit_receipts'][str(seed)][mode])) == result
                 == summary['results'][str(seed)][mode], 'Fit completion references differ')
            need(result['mode'] == mode and result['seed'] == seed and result['run_protocol_sha256'] == protocol_sha
                 and result['status'] == 'CLOTHING_FIT_COMPLETE' and result['test_evaluated'] is False
                 and result['clothing_test_evaluated'] is False and result['prior_historical_railway_test_access'] is True,
                 'Fit identity/exposure')
            need(read(folder/'owner.json') == {'run_protocol_sha256':protocol_sha,
                 'relative_folder':folder.relative_to(STUDY).as_posix()}, 'Owner identity')
            index=read(folder/'checkpoint_index.json')
            need(index['format_version'] == 1 and len(index['created']) == result['last_epoch']+1, 'Generation index length')
            regs={item['path']:item for item in index['created']}
            need(len(regs) == len(index['created']), 'Repeated registered generation')
            for name, item in regs.items():
                need(set(item)=={'path','sha256','size_bytes'} and is_sha(item['sha256'])
                     and type(item['size_bytes']) is int and item['size_bytes']>0
                     and safe(STUDY,name).parent == folder/'checkpoints' and name not in registered,
                     'Generation ownership/identity')
                registered[name]=item
            keep=set()
            need(previous['control']['last_epoch'] == state['control']['last_epoch']-1
                 and result['last_epoch'] == state['control']['last_epoch'], 'Recovery epoch boundary')
            for snapshot in (state,previous):
                need(snapshot['seed'] == seed and snapshot['mode'] == mode
                     and snapshot['cap_when_saved'] == 20 and snapshot['run_protocol_sha256'] == protocol_sha,
                     'State identity')
                for name in ('checkpoint','best_checkpoint'):
                    pointer=snapshot[name]
                    need(pointer['path'] in regs and pointer['sha256'] == regs[pointer['path']]['sha256'],
                         'Protected checkpoint not registered')
                    keep.add(pointer['path'])
            protected.update(keep)
            need(result['best_checkpoint'] == state['best_checkpoint']
                 and result['last_checkpoint'] == state['checkpoint'], 'Selected checkpoint pointer')
            journal_count=0
            for path in (folder/'pruning').glob('*.json'):
                journal_count+=1; journal=read(path)
                need(journal['status'] == 'COMPLETE' and journal['run_protocol_sha256'] == protocol_sha
                     and set(journal['keep']) == keep, 'Prune journal identity')
                for item in journal['targets']:
                    need(item == regs[item['path']] and item['path'] not in keep and item['path'] not in pruned,
                         'Prune generation identity')
                    pruned[item['path']]=item
            need(journal_count > 0 and set(regs) == keep | (set(pruned)&set(regs)), 'Incomplete generation accounting')
            init=read(ref(STUDY,result['initialization'])); activity=read(ref(STUDY,result['parameter_audit']))
            need(shared == {'seed':seed,'run_protocol_sha256':protocol_sha,
                 'legacy_sha256':init['full_fresh_legacy_model_state_sha256'],
                 'binary_base_sha256':init['full_fresh_binary_base_state_sha256'],
                 'shared_parameters_sha256':init['shared_parameters_sha256'],
                 'rng_after_gate_customization_sha256':init['rng_after_gate_customization_sha256']}, 'Per-seed initializer mismatch')
            for a,b in [('rng_before_gate_customization_sha256','rng_after_gate_customization_sha256'),
                        ('rng_before_binary_head_replacement_sha256','rng_after_binary_head_replacement_sha256')]:
                need(init[a] == init[b] and is_sha(init[a]), 'Initialization changed global RNG streams')
            need(init['binary_head_initialization']['isolated_torch_seed'] == 3000000+seed
                 and init['binary_head_initialization']['same_head_for_all_six_modes'] is True
                 and init['binary_head_initialization']['old_trained_railway_weights_loaded'] is False
                 and init['old_trained_railway_weights_loaded'] is False and init['output_classes'] == 2
                 and init['structured_feature_tokens'] == 4 and init['categorical_embedding_sizes'] == [5,8,21]
                 and init['correction_zero_initialized'] is True, 'Binary model initialization scope')
            if mode=='scalar': need(init['scalar_initialization']['isolated_torch_seed']==1000000+seed, 'Scalar seed')
            if mode=='published_attention':
                need(init['published_attention_initialization']['isolated_torch_seed']==2000000+seed
                     and init['published_attention_initialization']['negative_slope']==.02, 'Attention initializer')
            count=init['optimizer_parameters']
            need(activity['optimizer_parameters'] == activity['parameters_with_gradient'] == count
                 and activity['optimizer_names_without_gradient'] == []
                 and activity['gradient_presence_includes_zero_gradients'] is True
                 and len(init['active_parameter_names']) == len(set(init['active_parameter_names'])), 'Active parameter wiring receipt')
            need(active_counts.setdefault(mode,count)==count, 'Parameter count varies across seeds')
            if seed==65:
                resource_row=resource['conditions'][mode]
                need(resource_row['optimizer_parameters'] == resource_row['parameters_with_gradient'] == count
                     and resource_row['updates_completed']==15 and resource_row['all_updates_finite'] is True
                     and resource_row['weights_discarded'] is True and resource_row['optimizer_names_without_gradient']==[],
                     'Full model resource update receipts')
                need(resource_row['full_fresh_binary_base_state_sha256']==shared['binary_base_sha256']
                     and resource_row['shared_parameters_sha256']==shared['shared_parameters_sha256'], 'Resource initializer')
            history=read(ref(STUDY,result['history']))
            need(history['source_checkpoint_sha256']==state['checkpoint']['sha256'], 'History checkpoint anchor')
            for row in history['epochs']:
                need(row['training_records']==15850 and row['training_minibatches']==1982
                     and is_sha(row['training_order_sha256']), 'Epoch data-order identity')
                order_groups[(seed,row['epoch'])].append(row['training_order_sha256'])
            selected=read(ref(STUDY,result['best_checkpoint_replay']))
            need(selected['checkpoint']==state['best_checkpoint']
                 and selected['saved_selected_predictions']==result['best_validation_predictions']
                 and selected['test_evaluated'] is False, 'Replay selected checkpoint anchor')
            fits.append({'seed':seed,'mode':mode,'last_epoch':result['last_epoch'],
                'best_epoch':result['best_epoch'],'stop_reason':result['stop_reason'],
                'registered_generations':len(regs),'retained_generations':len(keep),'pruned_generations':len(regs)-len(keep),
                'selected_checkpoint_sha256':state['best_checkpoint']['sha256'],'active_parameters':count})
    need(set(registered)==set(pruned)|protected and not set(pruned)&protected, 'Global retention partition')
    need(set(report['checkpoint_bytes_verified'])==protected, 'Retained byte receipt inventory')
    for name, item in report['checkpoint_bytes_verified'].items():
        need(item==dict(sha256=registered[name]['sha256'],size_bytes=registered[name]['size_bytes'],registered=True),
             'Retained server byte receipt differs')
    need(all(len(set(rows))==1 for rows in order_groups.values()), 'Sample order differs across modes')
    baseline=read(ref(STUDY,done['classical_baselines']))
    need(baseline==summary['classical_baselines'] and baseline['status']=='CLASSICAL_BASELINES_COMPLETE'
         and baseline['run_protocol_sha256']==protocol_sha and baseline['test_evaluated'] is False
         and baseline['test_model_records_loaded'] is False and baseline['train_records']==15850
         and baseline['validation_records']==3396 and baseline['logistic_converged'] is True
         and baseline['hyperparameter_search_or_retry'] is False
         and baseline['logistic_settings']=={'C':1.,'class_weight':None,'fit_intercept':True,'max_iter':2000,
              'n_jobs':1,'penalty':'l2','random_state':173,'solver':'lbfgs','tol':.0001}, 'CPU baseline commitment')
    need(baseline['record_signatures']['train']==verified['authenticated_split_inventory']['private_data/train.jsonl']['sha256']
         and baseline['record_signatures']['validation']==verified['authenticated_split_inventory']['private_data/validation.jsonl']['sha256'],
         'Baseline data identities')
    need(not list(STUDY.rglob('*.pt')) and not list(STUDY.rglob('*.joblib'))
         and not list(STUDY.rglob('*.jsonl')), 'Excluded weights/private datasets unexpectedly present')
    result={'status':'INDEPENDENT_TASK_SOURCE_METADATA_AND_RECEIPTS_VERIFIED',
        'original_delivered_package_sha256':EXPECTED_PACKAGE_SHA,
        'exported_source_files_match_original_delivery':len(source_paths),
        'committed_code_files_sha256_and_sizes_verified':len(manifest['files']),
        'study_artifacts_sha256_and_sizes_verified':len(files),'run_protocol_sha256':protocol_sha,
        'fits_completed':len(fits),'total_recorded_epochs':sum(row['last_epoch'] for row in fits),
        'registered_checkpoint_generations':len(registered),'retained_server_checkpoint_byte_receipts':len(protected),
        'journaled_pruned_generations':len(pruned),'selected_checkpoint_receipts_consistent':len(fits),
        'per_seed_shared_initializer_records':len(SEEDS),'within_seed_initializer_and_rng_receipts_verified':len(fits),
        'sample_order_fingerprint_records':sum(len(v) for v in order_groups.values()),
        'unique_seed_epoch_order_keys':len(order_groups),
        'matching_cross_mode_order_comparisons':sum(len(v)*(len(v)-1)//2 for v in order_groups.values()),
        'runtime_checks_recorded_passed':runtime_counts,'temporary_fullmodel_updates':6*15,
        'active_optimizer_parameters_by_mode':active_counts,'input_reconstruction_record_verified':True,
        'private_files_reconstructed_and_hash_matched_on_server':5,'test_model_loader_or_scoring_recorded':False,
        'environment':env,'fits':fits,
        'limitations':['No model weights, optimizer tensors, raw CSV or private prepared datasets are included. This audit does not rehash retained weights, inspect loader/RNG tensor snapshots, reconstruct private rows or execute neural inference.',
        'Checkpoint-byte, reconstruction and tensor-runtime behavior are supported by exact execution-code identity and consistent server receipts. Full-training bitwise repeatability is not established.',
        'Matching order fingerprints compare exported records across modes; the private training-row order is not independently reconstructed here.',
        'Gradient-presence receipts include zero gradients and establish recorded optimizer wiring, not gradient magnitude.',
        'No prediction metrics were recomputed by this metadata audit; a separate independent prediction audit is required before final acceptance.'],
        'recommendation':'No metadata or source blocker found. Preserve all selected checkpoints and the frozen plan; after the independent prediction audit passes, proceed to the prespecified all-model held-out test stage without further tuning.'}
    (ROOT/'independent_results_integrity.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['fits','environment','limitations']},indent=2))


if __name__=='__main__':
    audit()
