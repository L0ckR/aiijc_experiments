"""Label-free spectral response feasibility on raw rendered normals, not mesh repair."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
import json,hashlib,time,resource
from pathlib import Path
import numpy as np,pandas as pd
from PIL import Image
from scipy.ndimage import binary_erosion
P=Path('experiments/geometry/reports/20260907_normal_diffusion_probe_r01')
TIMES=[0,1,2,4,8,16]
def diffusion_curve(values,mask):
 x=np.asarray(values,float).copy();mask=np.asarray(mask,bool);assert x.shape==mask.shape+(3,) and np.isfinite(x).all()
 h=mask[:,:-1]&mask[:,1:];v=mask[:-1]&mask[1:];edges=int(h.sum()+v.sum());energies=[]
 for t in range(17):
  dh=x[:,1:]-x[:,:-1];dv=x[1:]-x[:-1]
  if t in TIMES:energies.append(float(((dh[h]**2).sum()+(dv[v]**2).sum())/max(edges,1)))
  lap=np.zeros_like(x);dh=dh*h[:,:,None];dv=dv*v[:,:,None];lap[:,:-1]+=dh;lap[:,1:]-=dh;lap[:-1]+=dv;lap[1:]-=dv;x+=lap/8
 return np.array(energies)
def main():
 P.mkdir(exist_ok=True,parents=True);start=time.monotonic();rng=np.random.default_rng(42);mask=np.ones((64,64),bool);noise=rng.normal(size=(64,64,3));step=np.zeros_like(noise);step[:,32:]=1;smooth=np.broadcast_to(np.linspace(0,1,64)[None,:,None],(64,64,3)).copy()
 synthetic={name:diffusion_curve(x,mask).tolist() for name,x in [('constant',np.ones_like(noise)),('random_noise',noise),('step_facets',step),('smooth_ramp',smooth)]}
 assert synthetic['random_noise'][4]/synthetic['random_noise'][0]<synthetic['step_facets'][4]/synthetic['step_facets'][0]
 folds_path=Path('experiments/baseline_and_other/models/models/folds.csv');folds=pd.read_csv(folds_path).set_index('item_id');eligible=folds.index[folds.fold.isin([1,2])].tolist();ids=sorted(eligible,key=lambda x:hashlib.sha256(('normal-diffusion-20260907:'+x).encode()).hexdigest())[:16];rows=[];hashes={}
 for item in ids:
  path=Path('data/AIC_data/train')/(item+'.png');hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
  with Image.open(path) as image:
   w,h=image.size;assert w%3==0 and h%2==0
   for view in range(6):
    ix= view%3;iy=view//3;rgb=np.asarray(image.crop((ix*w//3,iy*h//2,(ix+1)*w//3,(iy+1)*h//2)).convert('RGB').resize((64,64),Image.Resampling.BILINEAR),float)/255
    mask=binary_erosion(1-rgb.min(2)>.04,iterations=2);norm=rgb*2-1;norm/=np.maximum(np.linalg.norm(norm,axis=2,keepdims=True),1e-12);energy=diffusion_curve(norm,mask);repeat=diffusion_curve(norm,mask);assert np.array_equal(energy,repeat);assert np.all(np.diff(energy)<=1e-12);ratio=energy/max(energy[0],1e-12)
    rows.append({'item_id':item,'fold':int(folds.loc[item,'fold']),'view':view,'foreground_fraction':float(mask.mean()),'energy_nonzero':bool(energy[0]>1e-12),**{f'energy_t{t}':float(v) for t,v in zip(TIMES,energy)},**{f'ratio_t{t}':float(v) for t,v in zip(TIMES,ratio)}})
 frame=pd.DataFrame(rows);frame.to_csv(P/'view_measurements.csv',index=False);config={'selection':'first16 SHA256(normal-diffusion-20260907:+ID) fromoriginalfold1/2, labelsneverread','ids':ids,'times':TIMES,'resolution':64,'foreground':'1-minRGB>.04, erosion2','operator':'x←x−Lx/8 on undirected4neighbor foreground graph; no renormalization, no backgroundcrossing','energy':'mean squared normal-vector difference over valid undirectededges','seed':42,'threads':2};(P/'config.json').write_text(json.dumps(config,indent=2)+'\n')
 valid=frame[frame.energy_nonzero];result={'synthetic_energy':synthetic,'synthetic_ratio_t8':{k:v[4]/max(v[0],1e-12) for k,v in synthetic.items()},'objects':16,'views':len(rows),'fold0_objects':0,'nonzero_energy_views':len(valid),'ratio_t8_quantiles':valid.ratio_t8.quantile([0,.25,.5,.75,1]).to_dict(),'foreground_vs_ratio_t8_spearman':float(valid[['foreground_fraction','ratio_t8']].corr(method='spearman').iloc[0,1]),'energy0_vs_ratio_t8_spearman':float(valid[['energy_t0','ratio_t8']].corr(method='spearman').iloc[0,1]),'deterministic_exact':True,'monotone_energy_all_views':True,'seconds':time.monotonic()-start,'rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'labels_read':False,'gpu':False,'classification_score':None,'source_hashes':{**hashes,str(folds_path):hashlib.sha256(folds_path.read_bytes()).hexdigest(),__file__:hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}};(P/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ['source_hashes','synthetic_energy']},indent=2))
if __name__=='__main__':main()
