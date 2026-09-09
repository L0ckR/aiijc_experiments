"""Label-free posthoc diagnostics of frozen localized edge summaries."""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);c=json.loads(Path(ap.parse_args().config).read_text())
 for p,h in c['input_sha256'].items():assert sha(p)==h,p
 m=json.loads(Path(c['manifest']).read_text());ids=sum((m['parts'][k]['ids'] for k in ('train','calibration','screen')),[])
 with open(c['ids']) as f:actual=[x['item_id'] for x in csv.DictReader(f)]
 assert actual==ids and len(ids)==3074 and len(set(ids))==3074
 complete=json.loads(Path(c['complete']).read_text());assert complete['status']=='completed' and complete['rows']==3074 and complete['labels_read'] is False
 for name in ('edge_scalar.npy','ids.csv'):assert complete['files_sha256'][name]==sha(Path(c['complete']).parent/name)
 x=np.load(c['scalars'],allow_pickle=False);assert x.shape==(3074,72) and x.dtype==np.float32 and np.isfinite(x).all();v=x.reshape(3074,6,3,4);assert v.min()>=0 and v.max()<=1
 occ=v[:,:,:,3];channels=['dihedral_over_pi','boundary','nonmanifold'];summary={}
 for j,name in enumerate(channels):
  a=occ[:,:,j];summary[name]={'objects_any_visible_signal':int((a>0).any(1).sum()),'objects_all6_zero':int((a==0).all(1).sum()),'views_nonzero':int((a>0).sum()),'total_views':a.size,'pixel_occupancy_quantiles':{str(q):float(val) for q,val in zip(c['quantiles'],np.quantile(a,c['quantiles']))},'per_camera_objects_nonzero':(a>0).sum(0).tolist(),'per_camera_mean_occupancy':a.mean(0,dtype=np.float64).tolist(),'per_camera_median_occupancy':np.median(a,axis=0).tolist(),'per_camera_mean_signal':v[:,:,j,0].mean(0,dtype=np.float64).tolist()}
 r={'status':'completed','labels_read':False,'rows':3074,'shape':list(x.shape),'all_finite':True,'layout':'reshape[N,6views,3channels,4statistics(mean,std,p95,positive_fraction)]','channels':summary,'objects_all_channels_all_views_zero':int((occ==0).all((1,2)).sum()),'view_channel_triplets_zero':int((occ==0).sum()),'constant_scalar_columns':np.flatnonzero(np.ptp(x,axis=0)==0).tolist(),'scalar_columns':{'min':x.min(0).tolist(),'max':x.max(0).tolist(),'mean':x.mean(0,dtype=np.float64).tolist(),'std':x.std(0,dtype=np.float64).tolist(),'zero_fraction':(x==0).mean(0).tolist()},'source_sha256':sha(__file__),'input_sha256':c['input_sha256'],'interpretation':'Posthoc label-free feature distribution only; visible edge-map support is not full mesh edge prevalence. P95 zero can reflect sparse maps, not missing signals. No scores/fits/test data.'};out=Path(c['output']);out.mkdir(exist_ok=True);(out/'results.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({k:v for k,v in r.items() if k not in ['scalar_columns','input_sha256']}))
