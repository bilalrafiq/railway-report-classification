from pathlib import Path
import csv,json,hashlib,itertools,math,statistics
from datetime import date
import numpy as np
R=Path(__file__).resolve().parent/'comparator'/'study'
J=lambda p:json.loads(p.read_text())
summary=J(R/'validation_summary.json')
base=None
checks={'epoch_csvs':0,'replay_csvs':0,'parsed_rows_including_selected_csv_rescans':0}; fits=[]; classes=[]; unique_csv_rows={}
def metrics(p):
 global base
 raw=p.read_bytes(); reader=csv.DictReader(raw.decode().splitlines())
 assert reader.fieldnames==['incident_id','date','true','predicted','p0','p1','p2']
 rows=list(reader)
 assert all(None not in r and all(v is not None for v in r.values()) for r in rows)
 ids=[(r['incident_id'],r['date'],int(r['true'])) for r in rows]
 assert len(rows)==6188 and len(set(ids))==6188 and len({r[0] for r in ids})==6188
 assert all(r[0] and date.fromisoformat(r[1]).year in (2018,2019,2020) for r in ids)
 if base is None:base=ids
 assert ids==base
 y=np.array([r[2] for r in ids]); z=np.array([int(r['predicted']) for r in rows]); prob=np.array([[float(r['p'+str(i)]) for i in range(3)] for r in rows])
 assert np.isin(y,[0,1,2]).all() and np.isin(z,[0,1,2]).all()
 assert np.bincount(y,minlength=3).tolist()==[2556,2511,1121]
 assert np.isfinite(prob).all() and (prob>=0).all() and (prob<=1).all() and np.max(np.abs(prob.sum(1)-1))<1e-5 and np.array_equal(z,prob.argmax(1))
 cm=np.zeros((3,3),dtype=int);np.add.at(cm,(y,z),1)
 tp=np.diag(cm); rec=tp/cm.sum(1);prec=tp/cm.sum(0); f1=2*tp/(cm.sum(0)+cm.sum(1));checks['parsed_rows_including_selected_csv_rescans']+=len(rows)
 unique_csv_rows[str(p.resolve())]=len(rows)
 return {'sha256':hashlib.sha256(raw).hexdigest(),'cm':cm.tolist(),'f1':float(f1.mean()),'accuracy':float(tp.sum()/len(rows)),'class_precision':prec.tolist(),'class_recall':rec.tolist(),'class_f1':f1.tolist()}
for seed in range(65,70):
 fit=R/f'seed_{seed}'/'published_attention'; comp=J(fit/'completion.json'); hist=J(fit/'history.json')['epochs']; best=-1;be=0;stale=0;totaltrain=0;totalval=0
 for i,e in enumerate(hist,1):
  assert e['epoch']==i
  got=metrics(R/e['validation_predictions']['path']);checks['epoch_csvs']+=1
  assert got['sha256']==e['validation_predictions']['sha256'] and abs(got['f1']-e['macro_f1'])<1e-12 and abs(got['accuracy']-e['accuracy'])<1e-12 and got['cm']==e['confusion_matrix']
  improved=got['f1']>best
  if improved:best=got['f1'];be=i;stale=0
  else:stale+=1
  stop='EARLY_STOPPED' if i>=5 and stale>=3 else ('CAP_REACHED' if i>=20 else None)
  assert abs(e['control']['best_f1']-best)<1e-12
  assert {k:v for k,v in e['control'].items() if k!='best_f1'}==dict(best_epoch=be,improved=improved,last_epoch=i,stale=stale,stop_reason=stop)
  if i<len(hist):assert stop is None
  totaltrain+=e['train_seconds'];totalval+=e['validation_seconds']
 assert len(hist)==comp['last_epoch'] and be==comp['best_epoch'] and stop==comp['stop_reason'] and abs(best-comp['best_validation_macro_f1'])<1e-12
 selected=metrics(R/comp['best_validation_predictions']['path']); rep=J(R/comp['best_checkpoint_replay']['path']); replay=metrics(R/rep['replayed_predictions']['path']);checks['replay_csvs']+=1
 assert selected==replay and selected['sha256']==rep['saved_selected_predictions']['sha256'] and rep['maximum_probability_absolute_error']==0 and rep['changed_classes']==0
 assert abs(totaltrain-comp['training_seconds'])<1e-6 and abs(totalval-comp['validation_seconds'])<1e-6
 fits.append(dict(seed=seed,best_epoch=be,last_epoch=len(hist),stop_reason=stop,**selected,train_seconds=totaltrain,val_seconds=totalval))
 classes.append([selected['class_precision'],selected['class_recall'],selected['class_f1']])
vals=[f['f1'] for f in fits]
assert all(abs(x-y)<1e-12 for x,y in zip(vals,summary['conditions']['published_attention']['values']))
def describe(a):return {'mean':statistics.mean(a),'sample_sd':statistics.stdev(a),'values':a}
def contrast(a,b):
 d=[x-y for x,y in zip(a,b)];m=statistics.mean(d);sd=statistics.stdev(d);half=2.7764451051977987*sd/math.sqrt(5)
 obs=abs(sum(d)); exact=sum(abs(sum(s*x for s,x in zip(sign,d)))>=obs-1e-14 for sign in itertools.product([-1,1],repeat=5))/32
 return dict(mean_difference_pp=100*m,sd_difference_pp=100*sd,exploratory_t95_pp=[100*(m-half),100*(m+half)],exact_two_sided_signflip=exact,wins=sum(x>0 for x in d),losses=sum(x<0 for x in d),differences_pp=[100*x for x in d])
checks['unique_prediction_csvs']=len(unique_csv_rows)
checks['unique_prediction_rows']=sum(unique_csv_rows.values())
refs={**{k:v['values'] for k,v in summary['reference_sensitivity_cap20'].items()},**{k:v['values'] for k,v in summary['reference_ablations'].items()}}
out=dict(checks=checks,comparator=describe(vals),fits=fits,mean_classwise_precision_recall_f1=np.array(classes).mean(0).tolist(),comparator_minus_reference={k:contrast(vals,a) for k,a in refs.items()},training_hours=sum(f['train_seconds'] for f in fits)/3600,validation_hours=sum(f['val_seconds'] for f in fits)/3600,limitations=['Prior reference values copied from exported summary rather than independently reopened prior ZIPs in this environment.','No checkpoint weight files present locally; replay CSV identity is verified, server checkpoint loading itself is not independently rerun.','All results are post-test development selected on reused validation; five seeds do not justify equivalence or superiority.'])
P=Path(__file__).resolve().parent/'comparator_stats_independent.json';P.write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items() if k not in ['fits']},indent=2));print('best,last',[(f['seed'],f['best_epoch'],f['last_epoch'],f['stop_reason']) for f in fits])
