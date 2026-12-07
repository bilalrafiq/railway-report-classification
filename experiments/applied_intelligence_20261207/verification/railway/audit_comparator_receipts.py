#!/usr/bin/env python3
"""Independent metadata/retention receipt audit; never loads checkpoint weights."""
import hashlib, json
from pathlib import Path, PurePosixPath
ROOT=Path(__file__).resolve().parent
B=ROOT/'comparator'; S=B/'study'; C=B/'source'
def j(p): return json.loads(p.read_text())
def h(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def need(ok,msg):
    if not ok: raise ValueError(msg)
def safe(base,name):
    q=PurePosixPath(name)
    need(not q.is_absolute() and '..' not in q.parts and '\\' not in name,'unsafe path')
    p=base.joinpath(*q.parts); need(not p.is_symlink() and p.is_file(),name); return p
r=j(B/'EXPORT_REPORT.json'); p=j(S/'run_protocol.json'); ps=h(S/'run_protocol.json')
need(ps==r['run_protocol_sha256'],'protocol hash')
need(len(r['source_files'])==200,'artifact count')
for name,item in r['source_files'].items():
    f=safe(S,name); need(h(f)==item['sha256'] and f.stat().st_size==item['size_bytes'],name)
need(set(r['source_files'])=={f.relative_to(S).as_posix() for f in S.rglob('*') if f.is_file()},'unexpected study files')
m=j(B/'SOURCE_MANIFEST.original.json')
need(h(B/'SOURCE_MANIFEST.original.json')==p['source_manifest_sha256'],'manifest hash')
need(set(m['files'])==set(p['code_sha256'])==set(r['source_code_sha256']),'source inventories')
for name,digest in p['code_sha256'].items():
    f=safe(C,name); need(digest==r['source_code_sha256'][name]==m['files'][name]['sha256']==h(f),name)
    need(f.stat().st_size==m['files'][name]['size_bytes'],name+' bytes')
need(h(B/'railway_export_comparator_20261206.py')==r['exporter_sha256']==h(C/'railway_export_comparator_20261206.py'),'exporter copies')
for field,filename in [('accepted_core_proof_sha256','ACCEPTED_CORE.json'),('accepted_sensitivity_proof_sha256','ACCEPTED_SENSITIVITY.json'),('accepted_ablations_proof_sha256','ACCEPTED_ABLATIONS.json')]:
    need(p[field]==h(C/filename),field)
need(p['design_sha256']==h(C/'COMPARATOR_PROTOCOL.json') and p['design']==j(C/'COMPARATOR_PROTOCOL.json'),'design commitment')
need(p['seeds']==[65,66,67,68,69] and p['modes']==['published_attention'] and p['fits']==5,'design fits')
need(p['fresh_training'] is True and p['historical_trained_weights_loaded'] is False,'fresh policy')
need(p['prior_historical_test_access'] is True and p['test_read_by_this_run'] is False,'exposure')
need(p['design']['selection']=={'budget_extension':False,'maximum_epochs':20,'minimum_epochs':5,'patience_epochs':3,'strict_improvement':True,'ties':'earliest selected checkpoint'},'selection')
env=j(S/'environment.json')
for key in ['backend','packages','python']: need(p[key]==env[key],key)
need(p['torch_threads']==2 and p['train_records']==99784 and p['validation_records']==6188,'runtime sizes')
need(env['backend']=={'cuda_device_count':1,'cuda_matmul_allow_tf32':False,'cudnn_allow_tf32':True,'cudnn_benchmark':False,'cudnn_deterministic':False,'device_name':'NVIDIA GeForce RTX 4090'},'backend')
rt=j(S/'model_runtime_self_test.json'); need(rt['passed'] is True and all(rt['checks'].values()) and len(rt['checks'])==12,'runtime checks')
resume=list(S.glob('resume_self_test_*/result.json')); need(len(resume)==1,'resume count')
re=j(resume[0]); need(re['passed'] is True and all(re['checks'].values()) and len(re['checks'])==5,'resume checks')
registered={}; pruned={}; protected=set(); orders={}; fits=[]
for seed in p['seeds']:
    folder=S/('seed_'+str(seed))/'published_attention'
    state=j(folder/'state.json'); prev=j(folder/'previous_state.json'); done=j(folder/'completion.json')
    own=j(folder/'owner.json')
    need(own=={'run_protocol_sha256':ps,'relative_folder':folder.relative_to(S).as_posix()},'owner')
    idx=j(folder/'checkpoint_index.json'); need(idx['format_version']==1,'index version')
    regs={x['path']:x for x in idx['created']}; need(len(regs)==len(idx['created'])==done['last_epoch']+1,'generation count')
    for name,x in regs.items():
        need(set(x)=={'path','sha256','size_bytes'} and PurePosixPath(name).parent==(PurePosixPath(folder.relative_to(S).as_posix())/'checkpoints'),'checkpoint path')
        need(x['size_bytes']>0 and len(x['sha256'])==64 and name not in registered,'checkpoint identity')
        registered[name]=x
    keep=set()
    need(prev['control']['last_epoch']==state['control']['last_epoch']-1,'previous epoch')
    for st in [state,prev]:
        need(st['seed']==seed and st['mode']=='published_attention' and st['run_protocol_sha256']==ps and st['cap_when_saved']==20,'state identity')
        for field in ['checkpoint','best_checkpoint']:
            ref=st[field]; need(ref['path'] in regs and ref['sha256']==regs[ref['path']]['sha256'],'protected registered');keep.add(ref['path'])
    protected.update(keep)
    journals=list((folder/'pruning').glob('*.json')); need(len(journals)==1,'one complete pruning journal')
    for jp in journals:
        jo=j(jp); need(jo['status']=='COMPLETE' and jo['run_protocol_sha256']==ps and set(jo['keep'])==keep,'prune keep')
        for x in jo['targets']:
            need(x==regs[x['path']] and x['path'] not in keep and x['path'] not in pruned,'prune target'); pruned[x['path']]=x
    ini=j(folder/'initialization.json'); pa=j(folder/'parameter_audit.json'); shared=j(folder.parent/'shared_initialization.json')
    need(ini['seed']==seed and ini['mode']=='published_attention' and ini['run_protocol_sha256']==ps,'initialization identity')
    need(ini['full_fresh_legacy_model_state_sha256']==p['parent_initialization'][str(seed)]['full_fresh_model_state_sha256']==shared['legacy_sha256'],'parent initializer')
    need(ini['shared_parameters_sha256']==shared['shared_parameters_sha256'] and shared['seed']==seed,'shared initializer')
    need(ini['gate_customization_preserves_all_global_rngs'] is True and ini['rng_before_gate_customization_sha256']==ini['rng_after_gate_customization_sha256'],'RNG restoration')
    need(ini['head_initialization']=={'attention_vector_shape':[1,512],'distribution':'Glorot uniform, matching reference matrix framing','isolated_torch_seed':2000000+seed,'negative_slope':0.02,'structured_projection_shape':[128,256],'text_projection_shape':[128,256]},'head initialization')
    need(ini['optimizer_parameters']==pa['optimizer_parameters']==pa['parameters_with_gradient']==14735620,'active count')
    need(pa['optimizer_names_without_gradient']==[] and pa['gradient_presence_includes_zero_gradients'] is True,'gradient receipt')
    need(ini['legacy_cross_attention_and_projected_delta_retained_but_frozen_and_unused'] is True and ini['legacy_vector_gate_retained_but_frozen_and_unused'] is True,'inactive branches')
    need(len(ini['active_parameter_names'])==len(set(ini['active_parameter_names'])),'unique active names')
    hist=j(folder/'history.json')
    for row in hist['epochs']:
        key=(seed,row['epoch']); need(key not in orders,'order key');orders[key]=row['training_order_sha256'];need(len(orders[key])==64,'order fingerprint')
    fits.append({'seed':seed,'registered_generations':len(regs),'retained_receipts':len(keep),'pruned':len(regs)-len(keep),'active_parameter_count':pa['optimizer_parameters'],'sample_order_fingerprints':len(hist['epochs'])})
need(len(registered)==72 and len(pruned)==57 and len(protected)==15,'retention totals')
need(set(registered)==set(pruned)|protected and not set(pruned)&protected,'retention partition')
need(set(r['checkpoint_bytes_verified'])==protected,'server retained inventory')
for name,item in r['checkpoint_bytes_verified'].items():
    need(item==dict(sha256=registered[name]['sha256'],size_bytes=registered[name]['size_bytes'],registered=True),'server byte receipt')
need(not list(S.rglob('*.pt')),'weights absent scope')
report={'status':'COMPARATOR_METADATA_AND_RECEIPTS_VERIFIED','study_artifacts_sha256_and_size_verified':200,'included_source_files_verified':37,'server_retained_checkpoint_receipts_consistent':15,'registered_generations':72,'journaled_pruned_generations':57,'protected_recovery_generations':15,'runtime_synthetic_checks_recorded_passed':12,'resume_synthetic_checks_recorded_passed':5,'fresh_initialization_parent_matches':5,'head_rng_restoration_matches':5,'order_hashes_valid_and_unique':67,'parent_order_arrays_present_locally':False,'independent_comparison_with_parent_order_arrays_performed':False,'environment':env,'fits':fits,'limitations':['No checkpoint tensors are included, so retained byte hashes are verified as server receipts, not independently rehashed weights.','Earlier source data/backbone tensors and parent history arrays are absent; this audit checks their committed identities and source guards, not their bytes or order arrays.','Gradient presence receipt includes zero gradients; it establishes optimizer wiring as recorded, not gradient magnitude.','Runtime and resume tests are small synthetic server checks, not proof of bitwise repeated full training.']}
(ROOT/'comparator_receipt_audit.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k not in ['environment','fits']},indent=2))
