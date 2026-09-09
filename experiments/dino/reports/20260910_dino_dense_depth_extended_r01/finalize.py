"""Audit completed frozen predictions and write descriptive report; no fitting/GPU."""
from pathlib import Path
import sys,json,hashlib,datetime
sys.path.insert(0,str(Path.cwd()))
import numpy as np,torch
from sklearn.metrics import average_precision_score,f1_score
from scripts.nested_seven_gpu_producer_v2 import read_fit_labels
from scripts.evaluate_dino_dense_depth_extended import splice
from src.block_calibration_v2 import apply_block_calibration_v2
from src.metrics import competition_score
r=Path(__file__).parent;c=json.loads((r/'config.json').read_text());res=json.loads((r/'results.json').read_text());complete=json.loads((r/'predictions_complete.json').read_text());assert res['status']==complete['status']=='completed' and complete['labels_read'] is False and complete['timestamp']<res['evaluation_timestamp'];assert complete['config_sha256']==res['config_sha256']
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert sha(r/'config.json')==res['config_sha256']
for p,h in c['input_sha256'].items():assert sha(p)==h,p
old=json.loads(Path(c['model_config']).read_text());parts=json.loads(Path(old['manifest']).read_text())['parts'];known=[i for k in ('train','calibration','screen') for i in parts[k]['ids']];ids=c['predict_ids'];assert not set(ids)&set(known) and len(ids)==len(set(ids))==5890
assert [(x['seed'],x['depth']) for x in c['models']]==[(42,4),(42,12),(43,4),(43,12)]
checks=[];arrays={}
for entry in c['models']:
 a=entry['arm'];rec=next(v for v in complete['records'] if v['arm']==a);path=r/(a+'_predictions.npz');assert sha(path)==rec['predictions_sha256']
 with np.load(path,allow_pickle=False) as z:d={k:z[k] for k in z.files}
 assert d['item_id'].tolist()==ids and d['probability'].shape==(5890,11) and np.isfinite(d['probability']).all();cal=json.loads(Path(entry['calibration']).read_text());b=apply_block_calibration_v2(d['probability'],d['probability'][:,:10],cal);assert np.array_equal(b,d['prediction']);arrays[(entry['seed'],entry['depth'])]=(d['probability'],b)
 ck=torch.load(entry['checkpoint'],map_location='cpu',weights_only=False);assert ck['seed']==entry['seed'] and ck['depth']==entry['depth'] and ck['training_ids']==parts['train']['ids'] and not set(ck['training_ids'])&set(ids);assert ck['epochs']==3 and ck['updates']=={'successful':585,'skipped':0} and len(ck['preprocessing']['columns'])==766
 with np.load(entry['known_predictions'],allow_pickle=False) as z:
  old_ids=z['item_id'].tolist();loc=[old_ids.index(i) for i in c['replay_ids']];assert np.array_equal(d['replay_probability'],z['probability'][loc]) and np.array_equal(d['replay_prediction'],z['prediction'][loc])
 checks.append({'arm':a,'metadata_seed_depth_exact':True,'training_ids_exact1553_and_disjoint5890':True,'known16_saved_replay_bitexact':True,'frozen_calibration_binary_exact':True,'prediction_sha256':sha(path),'checkpoint_sha256':sha(entry['checkpoint'])});del ck,d
# This secondary read happens only after the primary evaluation and its frozen marker.
y=read_fit_labels(c['labels'],ids);transitions=[]
with np.load(r/'evaluated_binaries.npz',allow_pickle=False) as z:
 assert z['item_id'].tolist()==ids
 for seed in (42,43):
  p4,b4=arrays[(seed,4)];p12,b12=arrays[(seed,12)];choices={'last4':(p4,b4),'all12':(p12,b12),'all10_defects_only':(splice(p4,p12,list(range(10))),splice(b4,b12,list(range(10)))),'partial_scale_only':(splice(p4,p12,[6,7]),splice(b4,b12,[6,7]))}
  for arm,(p,b) in choices.items():
   assert np.array_equal(z[f'{arm}_{seed}_prediction'],b);rec=next(x for x in res['records'] if x['seed']==seed and x['arm']==arm);sc=competition_score(y,b);assert all(abs(sc[k]-rec['score'][k])<1e-12 for k in sc)
   np.testing.assert_allclose(average_precision_score(y,p,average=None),rec['raw_ap'],atol=1e-12,rtol=0);np.testing.assert_allclose(f1_score(y,b,average=None,zero_division=0),rec['label_f1'],atol=1e-12,rtol=0)
   if arm.endswith('_only'):assert np.array_equal(b[:,-1],b4[:,-1]) and rec['delta_vs_last4']['quality_f1']==0
  yy=y[:,-1];a=b4[:,-1];b=b12[:,-1];transitions.append({'seed':seed,'quality_TP_to_FN':int(((yy==1)&(a==1)&(b==0)).sum()),'quality_FN_to_TP':int(((yy==1)&(a==0)&(b==1)).sum()),'quality_FP_to_TN':int(((yy==0)&(a==1)&(b==0)).sum()),'quality_TN_to_FP':int(((yy==0)&(a==0)&(b==1)).sum())})
audit={'status':'passed','scope':'Saved prediction/calibration/metadata/metric replay on CPU, no new model fit or GPU forward','checks':checks,'frozen_prediction_timestamp':complete['timestamp'],'evaluation_timestamp':res['evaluation_timestamp'],'quality_transitions_full12_vs4':transitions,'results_sha256':sha(r/'results.json'),'source_pins_unchanged':True};(r/'completion_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
lines=['# Dense DINO extended frozen evaluation — completed','','Fixed all10-defect replacement preserves a small positive effect in both seeds. The preselected partial+scale replacement does not confirm. Fullall12 continues to lose overall score through quality. No new subset, thresholds or weights were selected.','','| Seed | Arm | Score | Δscore vs last4 | Quality F1 | Weighted defect F1 |','|---:|---|---:|---:|---:|---:|']
for x in res['records']:lines.append(f"| {x['seed']} | {x['arm']} | {x['score']['score']:.6f} | {x['delta_vs_last4']['score']:+.6f} | {x['score']['quality_f1']:.6f} | {x['score']['artefacts_f1']:.6f} |")
pairs=[]
for seed in (42,43):
 a=next(x for x in res['records'] if x['seed']==seed and x['arm']=='last4');b=next(x for x in res['records'] if x['seed']==seed and x['arm']=='all12');pairs.append((np.asarray(b['raw_ap'])-a['raw_ap'],np.asarray(b['label_f1'])-a['label_f1']))
lines+=['','Descriptive full12-minus4 per-label differences (not permission for new posthoc expert selection):','','| Label | ΔAP42 | ΔAP43 | ΔF1 42 | ΔF1 43 |','|---|---:|---:|---:|---:|']
for i,l in enumerate(res['target_columns']):lines.append(f'| {l} | {pairs[0][0][i]:+.6f} | {pairs[1][0][i]:+.6f} | {pairs[0][1][i]:+.6f} | {pairs[1][1][i]:+.6f} |')
lines+=['','## Validity and limits','',f"5890IDs exclude all3074 original1553train/500cal/1021screen. These labels have project history: extended held-for-these-models, NOT pristine independent validation. All4 frozen checkpoints retain exactly1553 training IDs, correctseed/depth and savedscalers. No refit or recalibration. Every model replays16knownscreen rows with rawmaxabs0 and exactbinaries at originalB2. All four fullprediction hashes were frozen before extendedlabels opened. Encoding/prediction stage {complete['seconds']:.3f}s ({complete['seconds']/60:.2f}min); no GPU work occurred in metric evaluation.",'','The all10 and partial+scale arms copy FINAL binary outputs and preserve baseline4 quality exactly; remaining labels are exact for partial+scale. They never recompute quality reconciliation from mixed probabilities. The comparison is against the matched DINO last4 control, NOT actual productionstack7. A +0.06 internal-control score difference is not an achieved leaderboard or production-blend gain. Two seeds share one dataset and are not independent validation cohorts. No confidence interval was predeclared/computed here.','', 'Preserve all10-defect-only candidate and all saved probabilities/checkpoints for a separately fixed production comparison. Reject promotion of the full12 model and the preselected partial+scale candidate from this evaluation. Do not replace them with a newly cherry-picked label subset.','',f"Primary results SHA `{sha(r/'results.json')}`. Predictions-complete SHA `{sha(r/'predictions_complete.json')}`. Source `{sha('scripts/evaluate_dino_dense_depth_extended.py')}`; config `{sha(r/'config.json')}`. See completion_audit.json for checkpoint metadata, exactcalibration/binary replay and quality transition counts."]
(r/'REPORT.md').write_text('\n'.join(lines)+'\n');(r/'README.md').write_text('# Frozen denseDINO extended evaluation — completed\n\n5890 held-for-these-models IDs; all4known16replays exact; frozenpredictions beforelabelread. All10-defect-only score +.061982/+.059774 withqualityunchanged; preselectedpartial+scale -.006798/-.001922; fullall12 -.104826/-.228020. See [REPORT.md](REPORT.md) and [completion_audit.json](completion_audit.json). No production/LB gain claim.\n')
card=json.loads((r/'experiment.json').read_text());card.update(state='historical',execution_status='completed',updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),decision='Preserve fixedall10-defect-only positive branch; no promotion of wholeall12 or preselectedpartial+scale; no newselection');card['artifacts'].update(results=str(r/'results.json'),predictions_complete=str(r/'predictions_complete.json'),report=str(r/'REPORT.md'),audit=str(r/'completion_audit.json'));card['observations']=['All4known16replays raw0/binaryexact;5890probabilitiesfrozen beforeextendedlabelread','All10defect-onlyscore+.061982/+.059774 withfinalqualityexact','Whole12score-.104826/-.228020;partialscale-.006798/-.001922; no reselection','MatchedDINOcontrol only, not productionstack7 or pristinevalidation'];(r/'experiment.json').write_text(json.dumps(card,indent=2)+'\n');print(json.dumps({'status':'passed','results_sha256':sha(r/'results.json'),'quality_transitions':transitions},indent=2))
