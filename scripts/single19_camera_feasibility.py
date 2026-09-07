"""Exactly three predeclared fold2 meshes; reference-render diagnostics, no training."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='2'
import sys,json,time,resource,hashlib,csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion
from src.paths import build_file_index,resolve_split_dir
from src.single19_camera_raster import render,axis_bases
IDS=['b0f1f254-7f80-4e10-ade6-276acce46f5b','2b55588a-55b2-408c-8478-fba2a9656b76','8f38a8b9-757d-48d1-b057-93f811121088']

def main():
 out=Path('reports/single19_camera_feasibility');out.mkdir(exist_ok=True)
 folds={r['item_id']:int(r['fold']) for r in csv.DictReader(open('models/folds.csv'))}
 assert all(folds[i]==2 for i in IDS)
 root=resolve_split_dir(Path('data/AIC_data'),'train');npzs=build_file_index(root,'.npz');pngs=build_file_index(root,'.png');bases=axis_bases();records=[];start=time.monotonic()
 for item in IDS:
  begin=time.monotonic()
  with np.load(npzs[item],allow_pickle=False) as z:v=z['vertices'];f=z['faces'];schema={k:{'shape':list(z[k].shape),'dtype':str(z[k].dtype)} for k in z.files}
  im=np.array(Image.open(pngs[item]).convert('RGB'));assert im.shape==(1024,1536,3)
  org=[np.array(Image.fromarray(im[(k//3)*512:(k//3+1)*512,(k%3)*512:(k%3+1)*512]).resize((128,128),Image.Resampling.BOX)) for k in range(6)]
  rendered=[render(v,f,b,128,.5) for b in bases];views=[];chosen=[]
  for image in org:
   mask=image.min(2)<245
   ious=[float((mask&m).sum()/(mask|m).sum()) if (mask|m).any() else 1.0 for _,m in rendered];best=int(np.argmax(ious));rgb,m=rendered[best];chosen.append(rgb)
   inner=binary_erosion(mask&m,iterations=1);norm=image.astype(float)/127.5-1;pred=rgb.astype(float)/127.5-1
   cos=np.sum(norm[inner]*pred[inner],1)/(np.linalg.norm(norm[inner],axis=1)*np.linalg.norm(pred[inner],axis=1)+1e-9)
   fg=norm[mask]
   views.append({'best_axis_basis_index':best,'basis':bases[best].tolist(),'silhouette_iou':ious[best],'organizer_occupancy':float(mask.mean()),'reference_occupancy':float(m.mean()),'inner_pixels':int(inner.sum()),'normal_cosine_mean':float(cos.mean()) if len(cos) else None,'foreground_unitnorm_median':float(np.median(np.linalg.norm(fg,axis=1))) if len(fg) else None,'foreground_z_positive':float((fg[:,2]>0).mean()) if len(fg) else None,'pixel_mae_overlap':float(np.abs(image.astype(float)-rgb)[mask&m].mean()) if (mask&m).any() else None})
  # One genuinely new camera:20 degrees around world Z, no mesh normalization or scale fitting.
  angle=np.deg2rad(20);rotation=np.array([[np.cos(angle),-np.sin(angle),0],[np.sin(angle),np.cos(angle),0],[0,0,1]])
  new,mask=render(v,f,bases[views[0]['best_axis_basis_index']]@rotation,128,.5)
  Image.fromarray(np.concatenate([np.concatenate(org,1),np.concatenate(chosen,1)],0)).save(out/f'{item}_organizer_reference.png');Image.fromarray(new).save(out/f'{item}_newcamera.png')
  records.append({'item_id':item,'fold':2,'schema':schema,'extent':np.ptp(v,axis=0).tolist(),'mean':v.mean(0).tolist(),'raw_npz_sha256':hashlib.sha256(npzs[item].read_bytes()).hexdigest(),'png_sha256':hashlib.sha256(pngs[item].read_bytes()).hexdigest(),'seconds24reference_plus1new':time.monotonic()-begin,'new_camera_occupancy':float(mask.mean()),'views':views})
  print(item,records[-1]['seconds24reference_plus1new'],flush=True)
 result={'status':'complete_diagnostic_only','raw_meshes':3,'images_opened':3,'fold':2,'labels_used':False,'GPU':False,'full_cache':False,'renderer':'own NumPy orthographic flat face-forward normal zbuffer, fixed halfspan0.5, no object recenter/rescale','camera_search':'24 proper axis bases for diagnostic alignment only; no trained model/label selection','seconds':time.monotonic()-start,'peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'records':records}
 (out/'audit.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
