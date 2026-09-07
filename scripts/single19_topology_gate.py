"""Fixed three-arm CPU gate: added mesh signal and conditional message passing."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='2'
import argparse,hashlib,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd,torch
from torch.utils.data import Dataset,DataLoader
from sklearn.metrics import average_precision_score
from src.config import TARGET_COLUMNS
from src.single19_topology_head import SingleTopologyHead
from src.single19_dense import align_fixed_ids
from src.frozen_view_head import metric_label_weights
from src.tabular_pipeline import assemble,cleaned_geometry,FeatureCleaner
from src.metrics import optimize_quality_blend,enforce_quality_consistency,competition_score
from scripts.screen_feature_ideas import masked_geometry


def fit_node_scaler(features,mask,train_indices):
    total=np.zeros(features.shape[-1],np.float64);squares=total.copy();count=0
    for i in train_indices:
        values=np.asarray(features[i],np.float64)[mask[i]]
        if len(values):total+=values.sum(0);squares+=(values*values).sum(0);count+=len(values)
    if not count:raise ValueError('No training mesh nodes')
    mean=total/count;std=np.sqrt(np.maximum(squares/count-mean*mean,0)).clip(1e-6)
    return mean.astype(np.float32),std.astype(np.float32)


def file_sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def validate_cache(cache,parts):
    meta=json.loads((cache/'complete.json').read_text())
    if meta.get('complete') is not True:raise ValueError('Complete cache required')
    ids=json.loads((cache/'ids.json').read_text())
    tr,cal,screen=[np.array(p) for p in align_fixed_ids(ids,parts)]
    if (len(tr),len(cal),len(screen))!=(1553,500,1021) or meta.get('rows')!=3074:raise ValueError('Original compact split required')
    if not meta.get('no_missing_or_excluded_rows') or file_sha(cache/'ids.json')!=meta.get('ids_sha256'):raise ValueError('Cache ID integrity failure')
    if file_sha(meta['manifest'])!=meta.get('manifest_sha256'):raise ValueError('Source manifest changed')
    for name in ['features','mask','adjacency','face_ids']:
        if file_sha(cache/(name+'.npy'))!=meta.get('array_sha256',{}).get(name):raise ValueError('Cache array hash mismatch: '+name)
    arrays={name:np.load(cache/(name+'.npy'),mmap_mode='r') for name in ['features','mask','adjacency','face_ids']}
    shapes={'features':(3074,32,64,10),'mask':(3074,32,64),'adjacency':(3074,32,64,64),'face_ids':(3074,32,64)}
    for name,array in arrays.items():
        if array.shape!=shapes[name]:raise ValueError('Wrong '+name+' shape')
    if arrays['mask'].dtype!=np.bool_ or arrays['adjacency'].dtype!=np.bool_:raise ValueError('Boolean mask/adjacency required')
    for start in range(0,len(ids),32):
        f=arrays['features'][start:start+32];m=arrays['mask'][start:start+32];a=arrays['adjacency'][start:start+32];ix=arrays['face_ids'][start:start+32]
        if not np.isfinite(f).all() or not np.all(ix[~m]==-1) or not np.all(ix[m]>=0):raise ValueError('Invalid node data')
        if not np.array_equal(a,a.swapaxes(-1,-2)) or np.diagonal(a,axis1=-1,axis2=-2).any() or (a&~m[...,None]).any() or (a&~m[...,None,:]).any():raise ValueError('Invalid graph/padding')
    return meta,ids,(tr,cal,screen),arrays

class Rows(Dataset):
    def __init__(self,indices,x,g,features,mask,adjacency,y,mean,std):
        self.indices=indices;self.x=x;self.g=g;self.features=features;self.mask=mask;self.adjacency=adjacency;self.y=y;self.mean=mean;self.std=std
    def __len__(self):return len(self.indices)
    def __getitem__(self,i):
        i=self.indices[i];mask=np.array(self.mask[i]);features=np.clip((np.asarray(self.features[i])-self.mean)/self.std,-10,10);features=np.where(mask[...,None],features,0).astype(np.float32)
        return (torch.from_numpy(self.x[i]),torch.from_numpy(self.g[i]),torch.from_numpy(features),torch.from_numpy(mask),torch.from_numpy(np.array(self.adjacency[i])),torch.from_numpy(self.y[i]))

@torch.inference_mode()
def predict(model,loader,arm):
    model.eval();values=[]
    for v,g,f,m,a,_ in loader:values.append(model(v,g,f,m,a,arm).sigmoid().numpy())
    return np.concatenate(values)

def wait_for_review(cache,review,pid,status_path):
    """Dependency-only wait, never repair/restart a terminated extractor."""
    import os
    proc=Path('/proc')/str(pid)
    def identity():
        try:
            stat=(proc/'stat').read_text().rsplit(')',1)[1].split()
            command=(proc/'cmdline').read_bytes()
            if stat[0]=='Z' or b'single19_topology_resume.py' not in command:return None
            return stat[19],hashlib.sha256(command).hexdigest()
        except FileNotFoundError:return None
    expected=identity()
    if expected is None and not (cache/'complete.json').exists():raise RuntimeError('Extractor not live and cache incomplete; pending/failure, no restart')
    old_failure=file_sha(cache/'failed.json') if (cache/'failed.json').exists() else None
    begin=time.monotonic();last=None
    def status(stage,**kw):
        nonlocal last
        record={'stage':stage,'time':time.time(),'waiter_pid':os.getpid(),'extraction_pid':pid,**kw}
        status_path.write_text(json.dumps(record,indent=2))
        if stage!=last:print(json.dumps(record),flush=True);last=stage
    try:
        while True:
            complete=cache/'complete.json'
            if complete.exists():
                try:meta=json.loads(complete.read_text())
                except json.JSONDecodeError:meta={}
                if meta.get('complete') is True and meta.get('rows')==3074:
                    if review.exists():
                        audited=json.loads(review.read_text())
                        if audited.get('status')=='pass':
                            if audited.get('cache_complete_sha256')!=file_sha(complete):raise RuntimeError('Reviewer PASS is for a different cache manifest')
                            status('independent_review_pass');return
                        if audited.get('status') in ('failed','fail','reject'):raise RuntimeError('Independent review rejected cache')
                    status('waiting_independent_review')
                elif identity()!=expected or identity() is None:raise RuntimeError('Extractor terminal without valid complete cache')
            else:
                failure=cache/'resume_failed.json'
                if failure.exists():raise RuntimeError('Resume extraction failed; inspect '+str(failure))
                if (cache/'failed.json').exists() and file_sha(cache/'failed.json')!=old_failure:raise RuntimeError('New extraction failure; no restart')
                if identity()!=expected or identity() is None:raise RuntimeError('Extractor terminal without complete cache; pending/failure')
                status('waiting_live_extraction')
            if time.monotonic()-begin>3600:raise TimeoutError('Readiness pending after one hour; no restart or training')
            time.sleep(30)
    except Exception as error:
        status('pending_or_failed',error=str(error));raise


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--cache',default='data/single19_topology_compact');ap.add_argument('--output',required=True);ap.add_argument('--wait-review');ap.add_argument('--extraction-pid',type=int);args=ap.parse_args()
    torch.set_num_threads(2);out=Path(args.output)
    if out.exists():raise FileExistsError('Fresh output required')
    if args.wait_review:
        if args.extraction_pid is None:raise ValueError('Explicit extractor PID required for waiter')
        wait_for_review(Path(args.cache),Path(args.wait_review),args.extraction_pid,Path('reports/single19_topology_gate_waiter.json'))
    snapshot={'time':time.time(),'pid':os.getpid(),'arguments':vars(args),'source_sha256':{p:file_sha(p) for p in ['scripts/single19_topology_gate.py','src/single19_topology_head.py','reports/single19_topology_gate_protocol.json']}}
    if args.wait_review:snapshot['independent_review_sha256']=file_sha(args.wait_review)
    with Path('reports/single19_topology_gate_launch.json').open('x') as handle:json.dump(snapshot,handle,indent=2)
    manifest=json.loads(Path('reports/single19_metric_rank_control/manifest.json').read_text());parts=[manifest['parts'][p]['ids'] for p in ['train','calibration','screen']]
    meta,ids,(tr,cal,screen),local=validate_cache(Path(args.cache),parts)
    root=Path('data/AIC_data');labels=pd.read_csv(root/'train.csv',dtype={'item_id':str}).set_index('item_id');y=labels.loc[ids,TARGET_COLUMNS].to_numpy(np.float32)
    folds=pd.read_csv('models/folds.csv',dtype={'item_id':str}).set_index('item_id').loc[ids,'fold'].to_numpy()
    if not (np.all(folds[tr]==2) and np.all(folds[cal]==1) and np.all(folds[screen]==1)):raise ValueError('Wrong fold isolation')
    imagecache=Path('data/siglip2_so400m384');allids=pd.read_csv(imagecache/'train_ids.csv',dtype={'item_id':str}).item_id
    if not allids.is_unique:raise ValueError('Duplicate image IDs')
    positions=pd.Index(allids).get_indexer(ids)
    if (positions<0).any():raise ValueError('Missing image IDs')
    x=np.array(np.load(imagecache/'train.npy',mmap_mode='r')[positions],np.float32)
    if x.shape!=(3074,6,2304) or not np.isfinite(x).all():raise ValueError('Invalid global features')
    frame,_,_=assemble(root,'train');frame=cleaned_geometry(frame).loc[ids];cleaner=FeatureCleaner().fit(frame.iloc[tr]);frame=cleaner.transform(frame);median=frame.iloc[tr].median().fillna(0)
    g=frame.fillna(median).to_numpy(np.float32);gmean=g[tr].mean(0);gstd=g[tr].std(0).clip(1e-6);g=np.clip((g-gmean)/gstd,-10,10);selected=json.loads(Path('models_stat_v1/selection.json').read_text())['columns'];g=masked_geometry(g,cleaner.columns,selected)
    nmean,nstd=fit_node_scaler(local['features'],local['mask'],tr)
    train_targets=torch.from_numpy(y[tr]);label_weights=metric_label_weights(train_targets);positive=train_targets.sum(0);pw=((len(tr)-positive)/positive.clamp_min(1)).sqrt().clamp(.75,6)
    out.mkdir(parents=True)
    protocol={'parts':manifest['parts'],'epochs':8,'batch_size':64,'seeds':[42,43],'arms':['zero','noedges','adjacency'],'loss':'metric BCE, train-only sqrt positive weights','cache':args.cache,'cache_complete_snapshot':meta,'source_sha256':{p:file_sha(p) for p in ['scripts/single19_topology_gate.py','src/single19_topology_head.py','src/frozen_view_head.py','reports/single19_metric_rank_control/manifest.json','reports/single19_topology_gate_protocol.json']},'ids_sha256':hashlib.sha256('\n'.join(ids).encode()).hexdigest(),'threads':2,'advancement':'adjacency vs zero mean score >= +0.15, both seeds positive and no quality AP decline in either seed; adjacency vs noedges is separately reported','note':'Zero local logits exactly zero; allocated architecture/init/order matched, but local parameters inactive in zero. Thus added signal plus active capacity is tested vs zero; noedges is the active-capacity comparison. Noedges retains BFS-selected features/membership; only explicit edges removed. Reused development screen, historical fold1 feature selection, not pristine holdout.'}
    (out/'manifest.json').write_text(json.dumps(protocol,indent=2));runs=[];started=time.monotonic()
    for seed in [42,43]:
        for arm in ['zero','noedges','adjacency']:
            torch.manual_seed(seed);np.random.seed(seed);model=SingleTopologyHead(2304,g.shape[1]);optimizer=torch.optim.AdamW(model.parameters(),lr=5e-4,weight_decay=.01);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,8)
            def loader(indices,shuffle=False):return DataLoader(Rows(indices,x,g,local['features'],local['mask'],local['adjacency'],y,nmean,nstd),batch_size=64,shuffle=shuffle,num_workers=0,generator=torch.Generator().manual_seed(seed))
            train=loader(tr,True);valid=loader(np.r_[cal,screen]);begin=time.monotonic();history=[]
            for epoch in range(8):
                model.train();losses=[]
                for v,geom,f,m,a,t in train:
                    optimizer.zero_grad(set_to_none=True);elementwise=torch.nn.functional.binary_cross_entropy_with_logits(model(v,geom,f,m,a,arm),t,pos_weight=pw,reduction='none');loss=(elementwise*label_weights).sum(1).mean()
                    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
                    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step();losses.append(float(loss.detach()))
                scheduler.step();record={'seed':seed,'arm':arm,'epoch':epoch+1,'loss':float(np.mean(losses))};history.append(record);print(json.dumps(record),flush=True)
            p=predict(model,valid,arm);alpha,rule,thresholds,_=optimize_quality_blend(y[cal],p[:len(cal)]);metrics=competition_score(y[screen],enforce_quality_consistency(p[len(cal):],alpha,rule)>=thresholds)
            row={'arm':arm,'seed':seed,'metrics':metrics,'quality_ap':float(average_precision_score(y[screen,-1],p[len(cal):,-1])),'seconds':time.monotonic()-begin,'history':history};runs.append(row);print(json.dumps({k:v for k,v in row.items() if k!='history'}),flush=True)
            np.savez_compressed(out/f'{arm}_{seed}.npz',probabilities=p,labels=y[np.r_[cal,screen]],ids=np.array(ids)[np.r_[cal,screen]],thresholds=thresholds,quality_alpha=alpha,quality_rule=rule)
            torch.save({'model':model.state_dict(),'arm':arm,'seed':seed,'node_mean':nmean,'node_std':nstd,'geometry_mean':gmean,'geometry_std':gstd,'geometry_median':median.to_numpy(),'geometry_columns':cleaner.columns,'selected':selected,'quality_alpha':alpha,'quality_rule':rule,'thresholds':thresholds,'protocol':protocol},out/f'{arm}_{seed}.pt')
            (out/'results.json').write_text(json.dumps({'runs':runs,'seconds':time.monotonic()-started},indent=2))
    pairs=[]
    for seed in [42,43]:
        rows={r['arm']:r for r in runs if r['seed']==seed};pairs.append({'seed':seed,'adjacency_minus_zero':rows['adjacency']['metrics']['score']-rows['zero']['metrics']['score'],'noedges_minus_zero':rows['noedges']['metrics']['score']-rows['zero']['metrics']['score'],'adjacency_minus_noedges':rows['adjacency']['metrics']['score']-rows['noedges']['metrics']['score'],'quality_ap_adjacency_minus_zero':rows['adjacency']['quality_ap']-rows['zero']['quality_ap']})
    advance=np.mean([p['adjacency_minus_zero'] for p in pairs])>=.15 and all(p['adjacency_minus_zero']>0 and p['quality_ap_adjacency_minus_zero']>=0 for p in pairs)
    (out/'paired_audit.json').write_text(json.dumps({'pairs':pairs,'advance':bool(advance),'criterion':protocol['advancement']},indent=2))
if __name__=='__main__':main()
