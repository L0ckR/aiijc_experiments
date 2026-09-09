"""Read-only consistency audit and descriptive report; no fitting or new GPU work."""
from pathlib import Path
import json,hashlib,datetime,sys
sys.path.insert(0,str(Path.cwd()))
import numpy as np,torch
from sklearn.metrics import average_precision_score,f1_score
from src.block_calibration_v2 import apply_block_calibration_v2
from src.metrics import competition_score
from scripts.nested_seven_gpu_producer_v2 import read_fit_labels
r=Path(__file__).parent;c=json.loads((r/'config.json').read_text());result=json.loads((r/'results.json').read_text());records=result['records'];assert result['status']=='completed' and len(records)==4
parts=json.loads(Path(c['manifest']).read_text())['parts'];tr=parts['train']['ids'];ids=parts['calibration']['ids']+parts['screen']['ids'];y=read_fit_labels(c['labels'],ids)
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
for p,h in c['input_sha256'].items():assert sha(p)==h,p
checks=[];scaler_ref=None
for rec in records:
 a=rec['arm'];p=r/(a+'_predictions.npz')
 with np.load(p,allow_pickle=False) as z:d={k:z[k] for k in z.files}
 assert d['item_id'].tolist()==ids and d['probability'].shape==(1521,11) and np.isfinite(d['probability']).all()
 cal=json.loads((r/(a+'_calibration.json')).read_text());b=apply_block_calibration_v2(d['probability'],d['probability'][:,:10],cal)
 assert np.array_equal(b,d['prediction']) and np.array_equal(d['probability'],d['replay_probability'])
 actual=competition_score(y[500:],b[500:]);assert all(abs(actual[k]-rec['screen']['score'][k])<1e-12 for k in actual)
 np.testing.assert_allclose(average_precision_score(y[500:],d['probability'][500:],average=None),rec['screen']['raw_ap'],atol=1e-12,rtol=0)
 np.testing.assert_allclose(f1_score(y[500:],b[500:],average=None,zero_division=0),rec['screen']['label_f1'],atol=1e-12,rtol=0)
 assert sha(rec['checkpoint'])==rec['checkpoint_sha256'];ck=torch.load(rec['checkpoint'],map_location='cpu',weights_only=False);assert ck['training_ids']==tr and ck['epochs']==3 and ck['updates']=={'successful':585,'skipped':0}
 assert set(ck['first_update']['block_gradient_norms'])=={str(i) for i in range(12-rec['depth'],12)} and all(np.isfinite(v) and v>0 for v in ck['first_update']['block_gradient_norms'].values()) and ck['first_update']['parameter_max_update']>0
 sc=ck['preprocessing'];assert len(sc['columns'])==766
 if scaler_ref is None:scaler_ref=sc
 else:
  for k in ('columns','dropped','fit_ids_sha256'):assert sc[k]==scaler_ref[k]
  for k in ('median','mean','std'):assert np.array_equal(sc[k],scaler_ref[k])
 checks.append({'arm':a,'probabilities_sha256':sha(p),'checkpoint_sha256':sha(rec['checkpoint']),'trainable_parameters':sum(v.numel() for v in ck['state'].values()),'saved_raw_replay_exact':True,'saved_binary_replay_exact':True,'screen_metric_recomputation_exact':True,'training_rows':1553,'scaler_width':766});del ck
pairs=[]
for seed in (42,43):
 a,b=[x for x in records if x['seed']==seed];assert a['warm_sha256']==b['warm_sha256'];assert json.loads((r/(a['arm']+'_orders.json')).read_text())==json.loads((r/(b['arm']+'_orders.json')).read_text())
 pairs.append({'seed':seed,'score_delta':b['screen']['score']['score']-a['screen']['score']['score'],'quality_F1_delta':b['screen']['score']['quality_f1']-a['screen']['score']['quality_f1'],'defect_F1_delta':b['screen']['score']['artefacts_f1']-a['screen']['score']['artefacts_f1'],'raw_AP_delta':(np.asarray(b['screen']['raw_ap'])-a['screen']['raw_ap']).tolist(),'label_F1_delta':(np.asarray(b['screen']['label_f1'])-a['screen']['label_f1']).tolist(),'warm_sha_equal':True,'all3_training_orders_equal':True})
audit={'status':'passed','scope':'Saved checkpoints/IDs/scalers/predictions/calibration/metric consistency; no independent GPU rerun, original runner already reran all1521 per arm. No fitting.','checks':checks,'paired_differences':pairs,'source_pins_verified':True,'results_sha256':sha(r/'results.json')};(r/'completion_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
lines=['# Dense DINO block-depth screen','', 'All four fixed fits completed. Dense all12 improves defect-F1 in both seeds, but loses overall score because quality-F1 decreases. Preserve partial/scale evidence and all checkpoints; do not promote whole-model replacement from this screen.','', '| Arm | Score | Quality F1 | Weighted defect F1 | Raw quality AP | Reload maxabs |','|---|---:|---:|---:|---:|---:|']
for x in records:
 s=x['screen'];lines.append(f"| {x['arm']} | {s['score']['score']:.6f} | {s['score']['quality_f1']:.6f} | {s['score']['artefacts_f1']:.6f} | {s['raw_ap'][-1]:.6f} | {x['reload_max_abs']:.1f} |")
lines+=['','| Label | ΔAP seed42 | ΔAP seed43 | ΔF1 seed42 | ΔF1 seed43 |','|---|---:|---:|---:|---:|']
for i,label in enumerate(result['target_columns']):lines.append(f"| {label} | {pairs[0]['raw_AP_delta'][i]:+.6f} | {pairs[1]['raw_AP_delta'][i]:+.6f} | {pairs[0]['label_F1_delta'][i]:+.6f} | {pairs[1]['label_F1_delta'][i]:+.6f} |")
lines+=['','## Protocol and evidence','',f"Processing time {result['seconds']:.3f}s ({result['seconds']/60:.2f}min), with variable external GPU contention. All four fits:585 successful updates,0 skipped. Peak allocated GiB: {', '.join(x['arm']+'='+format(x['peak_allocated_bytes']/2**30,'.3f') for x in records)}. Every trainable block had a finite positive gradient at first update; earliest block8/0 parameter changed. Both pairs used byte-identical warm checkpoints and identical training ID orders in all3 epochs.",'','Train1553-only geometry cleaner/median/mean/std yields766; common40epoch fresh warm head perseed,3 fixed image epochs, no epoch selection. Organizer RGB6views336, pinned externalDINO-B; last4vsall12 blocks+norm/head trainable, patch/position/CLS frozen both. Backbone eval mode and nonreentrant checkpointing both. B2acc4 weighted by actual samples including final1. GradScaler1024 fixed from resource test differs historical65536. Calibration_v2 fitted only500cal;1021screen is reused development, and seeds are not independent datasets. No production-stack comparison or leaderboard action.','', 'Raw quality AP changes -0.003051 / +0.014619 despite lower quality F1 in both. This is not proof that quality contains no useful signal. Strongest consistent AP+F1 defect improvements are partial and scale. A separately preregistered production comparison on rows outside current head training would be needed before promotion; do not select new expert thresholds on this screen.','',f"Primary results SHA256 `{sha(r/'results.json')}`. Source `{c['input_sha256']['scripts/train_dino_dense_depth_screen.py']}`; config `{sha(r/'config.json')}`. See completion_audit.json for exact prediction/checkpoint hashes and independent saved-array consistency checks. Model files remain in `{c['models']}`; no frozen histories were altered."]
(r/'REPORT.md').write_text('\n'.join(lines)+'\n');now=datetime.datetime.now(datetime.timezone.utc).isoformat();card=json.loads((r/'experiment.json').read_text());card.update(state='historical',execution_status='completed',updated_at=now,decision='No whole-model promotion; preserve consistent defect signal for separate confirmation');card['artifacts'].update(results=str(r/'results.json'),report=str(r/'REPORT.md'),audit=str(r/'completion_audit.json'));card['observations']=[f"All4fits completed {result['seconds']:.3f}s, all585updates0skip, all1521reloadexact",'All12 score deltas -.103861/-.195151; defectF1+.015869/+.014142; qualityF1-.026255/-.033657','Partial and scale AP/F1 improve bothseeds on same reused screen; no production gain claim'];(r/'experiment.json').write_text(json.dumps(card,indent=2)+'\n');print(json.dumps({'status':'passed','pairs':pairs},indent=2))
