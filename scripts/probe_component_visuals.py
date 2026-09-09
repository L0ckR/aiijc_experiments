"""CPU resource: actual top8 and overflow geometry, common global camera scale."""
import argparse,concurrent.futures,hashlib,json,resource,sys,time,runpy,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image,ImageDraw
from src.component_relations_geometry import decompose,labels_for
from src.native_normal_raster import prepare_mesh,render_prepared,PreparedMesh
from scripts.render_twelve_view_probe import directions,shade

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def one(item,c):
 tick=time.monotonic();mp=Path(c['mesh_root'])/(item+'.npz');sp=Path(c['decomposition'])/(item+'.npz')
 with np.load(mp,allow_pickle=False) as z:v=z['vertices'];f=z['faces']
 meta,arr=decompose(v,f)
 with np.load(sp,allow_pickle=False) as z:
  for k in arr:assert np.array_equal(arr[k],z[k]),f'{item}:{k} decomposition replay'
 u,inv=np.unique(v.astype(np.float64),axis=0,return_inverse=True);f=inv[f];norm=(u-(u.min(0)+u.max(0))/2)/np.linalg.norm(u.max(0)-u.min(0));tri=norm[f];valid=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)>0;f=np.sort(f[valid],axis=1);f=f[np.lexsort(f.T[::-1])]
 # Restore face orientation from original faces for rendering; canonical sort only for component replay.
 with np.load(mp,allow_pickle=False) as z:oriented=inv[z['faces']][valid]
 lab=labels_for(len(u),f);classes,owner=np.unique(lab[f[:,0]],return_inverse=True);oriented_owner=np.searchsorted(classes,lab[oriented[:,0]])
 order=arr['ranked_component_indices'];groups=[np.array([j]) for j in order[:8]]
 if len(order)>8:groups.append(order[8:])
 # A common prepared whole mesh defines exact global normalization for ALL groups.
 whole=prepare_mesh(u,oriented,'sphere',1.05);images=[];masks=[];groupfaces=[]
 for group in [None]+groups:
  select=np.ones(len(oriented),bool) if group is None else np.isin(oriented_owner,group);ff=oriented[select];groupfaces.append(int(select.sum()));part=PreparedMesh(whole.vertices,np.ascontiguousarray(ff),np.ascontiguousarray(whole.area_normals[select]),whole.vertex_normals)
  ims=[];ms=[]
  for basis in directions()[:6]:flat,_,mask=render_prepared(part,basis,c['size']);ims.append(shade(flat,mask));ms.append(mask)
  images.append(np.stack(ims));masks.append(np.stack(ms))
 assert sum(groupfaces[1:])==len(oriented)
 images=np.stack(images);masks=np.stack(masks);occupancy=masks.mean((2,3));p=Path(c['output'])/(item+'.npz');np.savez_compressed(p,item_id=np.asarray(item),images=images,masks=masks,slot_centroid=arr['slot_centroid'],slot_area_fraction=arr['slot_area_fraction'],slot_size=arr['slot_size'],slot_valid=arr['slot_valid'],camera_matrices=np.asarray(directions()[:6]))
 if item in c['montage_ids']:
  canvas=Image.new('RGB',(6*c['size']+240,len(images)*c['size']),'white');draw=ImageDraw.Draw(canvas)
  for k,ims in enumerate(images):
   for j,im in enumerate(ims):canvas.paste(Image.fromarray(im),(j*c['size'],k*c['size']))
   title='whole' if k==0 else ('overflow' if k==9 else f'component rank{k}')
   draw.multiline_text((6*c['size']+5,k*c['size']+10),title+'\nfaces='+str(groupfaces[k])+'\narea='+str(round(1. if k==0 else float(arr['slot_area_fraction'][k-1]),5)),fill='black')
  canvas.save(Path(c['output'])/(item+'.png'))
 return {'item_id':item,'seconds':time.monotonic()-tick,'groups':len(groups),'group_faces':groupfaces,'all_valid_faces_accounted':True,'zero_area_faces_excluded':meta['zero_area_faces'],'area_fraction_accounted':float(arr['slot_area_fraction'].sum()),'overflow_area_fraction':meta['overflow_area_fraction'],'occupancy_whole_then_groups':occupancy.tolist(),'group_empty_views':int((occupancy[1:]==0).sum()),'groups_empty_all6':int((occupancy[1:]==0).all(1).sum()),'groups_maxoccupancy_below01pct':int((occupancy[1:].max(1)<.001).sum()),'peak_worker_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'artifact_sha256':sha(p),'artifact_bytes':p.stat().st_size}
def main(c):
 for p,h in c['input_sha256'].items():assert sha(p)==h,p
 out=Path(c['output']);out.mkdir(exist_ok=True);assert not (out/'results.json').exists();start=time.monotonic()
 with concurrent.futures.ProcessPoolExecutor(max_workers=2) as pool:
  fs=[pool.submit(one,i,c) for i in c['sample_ids']];records=[]
  for f in concurrent.futures.as_completed(fs,timeout=180):records.append(f.result());print(json.dumps(records[-1]),flush=True)
 lookup={x['item_id']:x for x in records};r={'status':'completed','rows':16,'seconds':time.monotonic()-start,'labels_read':False,'gpu_used':False,'records':[lookup[i] for i in c['sample_ids']],'input_sha256':c['input_sha256'],'source_sha256':sha(__file__)};(out/'results.json').write_text(json.dumps(r,indent=2)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);c=json.loads(Path(p.parse_args().config).read_text())
 try:main(c)
 except BaseException as e:
  Path(c['output']).mkdir(exist_ok=True);(Path(c['output'])/'failure.json').write_text(json.dumps({'error':repr(e),'traceback':traceback.format_exc()},indent=2));raise
