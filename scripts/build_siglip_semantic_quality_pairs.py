"""Build deterministic train-only good-vs-sole-lowpoly/simple SigLIP pairs."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);a=ap.parse_args();c=json.load(open(a.config));out=Path(c['output']);out.mkdir(parents=True,exist_ok=True)
 manifest=json.load(open(c['split_manifest'])); train_ids=np.asarray(manifest['parts']['train']['ids'],str)
 package=np.load(c['package']); ids=package['ids'].astype(str); y=package['y'].astype(np.int8); pos={x:i for i,x in enumerate(ids)}
 if len(train_ids)!=1553 or len(set(train_ids))!=len(train_ids) or not set(train_ids)<=set(ids):raise ValueError('fixed train manifest contract')
 cache_ids=np.loadtxt(c['cache_ids'],dtype=str,delimiter=',',skiprows=1); cp={x:i for i,x in enumerate(cache_ids)}
 if len(set(cache_ids))!=len(cache_ids) or not set(train_ids)<=set(cache_ids):raise ValueError('cache ID contract')
 ti=np.asarray([pos[x] for x in train_ids]); cy=y[ti]; defects=cy[:,:10].sum(1); good=np.flatnonzero(cy[:,10]==1); neg=np.flatnonzero((defects==1)&((cy[:,3]==1)|(cy[:,9]==1)))
 if not np.array_equal(cy[:,10],defects==0):raise ValueError('quality semantics')
 mm=np.load(c['cache_features'],mmap_mode='r'); x=np.asarray(mm[[cp[x] for x in train_ids],:,c['embedding_start']:c['embedding_stop']],np.float32).mean(1); n=np.linalg.norm(x,axis=1)
 if not np.isfinite(x).all() or (n<=0).any():
  raise ValueError('embedding finite/norm')
 x/=n[:,None]
 if not np.allclose(np.linalg.norm(x,axis=1),1.0,rtol=2e-6,atol=2e-6):
  raise ValueError('embedding normalization contract')
 sim=x[neg]@x[good].T
 if (sim < -1.00001).any() or (sim > 1.00001).any():
  raise ValueError('cosine range contract')
 best=np.argmax(sim,axis=1); semantic=good[best]
 rng=np.random.default_rng(c['random_seed']); random=good[rng.integers(0,len(good),len(neg))]
 if np.any(semantic==neg) or np.any(random==neg):raise ValueError('different-ID contract')
 np.savez_compressed(out/'pairs.npz',negative_index=neg,semantic_good_index=semantic,random_good_index=random,negative_id=train_ids[neg],semantic_good_id=train_ids[semantic],random_good_id=train_ids[random],semantic_cosine=sim[np.arange(len(neg)),best],random_cosine=np.sum(x[neg]*x[random],axis=1),negative_label=np.where(cy[neg,3]==1,'OUTPUT:lowpoly','OUTPUT:simple'),negative_original_fold=package['folds'][ti][neg],semantic_good_original_fold=package['folds'][ti][semantic],random_good_original_fold=package['folds'][ti][random],train_ids=train_ids)
 res={'status':'completed','train_rows':len(train_ids),'good_rows':len(good),'sole_lowpoly_simple_rows':len(neg),'protocol':'For each sole-lowpoly/simple negative in fixed1553 train, nearest good by cosine of L2-normalized six-view mean of cached SigLIP first1152 dimensions. Random control uses fixed-seed independently sampled good. Labels used only inside training resource; no calibration/screen IDs considered.','similarity':{'semantic_quantiles':np.quantile(sim[np.arange(len(neg)),best],[0,.1,.5,.9,1]).tolist(),'random_quantiles':np.quantile(np.sum(x[neg]*x[random],axis=1),[0,.1,.5,.9,1]).tolist()},'counts':{'negative_label':{k:int((np.where(cy[neg,3]==1,'OUTPUT:lowpoly','OUTPUT:simple')==k).sum()) for k in ['OUTPUT:lowpoly','OUTPUT:simple']}},'limitations':['Embedding proximity is visual/semantic proxy, not category ground truth.','Repeated good anchors are allowed and reported in pairs; the training runner must account for unequal anchor frequency.','Resource is tied to fixed1553 manifest and same SigLIP cache; no inference-time pairing is defined.'],'source_sha256':{p:sha(p) for p in [a.config,__file__,c['split_manifest'],c['package'],c['cache_ids'],c['cache_features']]}}
 (out/'results.json').write_text(json.dumps(res,indent=2)+'\n')
if __name__=='__main__':main()
