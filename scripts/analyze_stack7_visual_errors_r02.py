"""Descriptive visual audit of saved nested OOF errors; no fitting or test labels."""
import argparse,hashlib,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image,ImageDraw
from src.data import split_six_views
from src.paths_v2 import build_file_index_strict
from src.config import TARGET_COLUMNS

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main(c):
 out=Path(c['output']);out.mkdir(parents=True,exist_ok=True)
 for p,h in c['input_sha256'].items():assert sha(p)==h,p
 z=np.load(c['predictions']);ids=z['item_id'];y=z['labels'];b=z['stack7_binary'];p=z['stack7_probability'];n=len(ids)
 assert len(set(ids))==n and y.shape==b.shape==p.shape==(n,11)
 support=y[:,:10].sum(0);tp=(y[:,:10]*b[:,:10]).sum(0);den=y[:,:10].sum(0)+b[:,:10].sum(0);f=2*tp/np.maximum(den,1);cost=support*(1-f)/support.sum()*10;top=sorted(range(10),key=lambda j:(-cost[j],j))[:4]
 chosen=[];seen=set()
 groups=[('quality_FP',10,(y[:,10]==0)&(b[:,10]==1)),('quality_FN',10,(y[:,10]==1)&(b[:,10]==0))]+[(TARGET_COLUMNS[j],j,y[:,j]!=b[:,j]) for j in top]
 for name,j,mask in groups:
  ix=sorted(np.flatnonzero(mask),key=lambda i:(-abs(float(p[i,j])-float(y[i,j])),str(ids[i])))
  take=0
  for i in ix:
   if int(i) in seen:continue
   seen.add(int(i));chosen.append({'index':int(i),'item_id':str(ids[i]),'selection':name,'target':TARGET_COLUMNS[j],'label':int(y[i,j]),'binary':int(b[i,j]),'probability':float(p[i,j]),'positive_labels':[TARGET_COLUMNS[k] for k in range(11) if y[i,k]]});take+=1
   if take==4:break
 index=build_file_index_strict(c['mesh_root'],'.png')
 sampled=sorted(range(n),key=lambda i:hashlib.sha256(str(ids[i]).encode()).hexdigest())[:c['occupancy_sample']]
 measured=[]
 for i in sorted(set(sampled)|seen):
  path=index[str(ids[i])]
  with Image.open(path) as im:
   arr=np.asarray(im.convert('RGB'));views=split_six_views(im.convert('RGB'));stats=[]
   for v in views:
    a=np.asarray(v);mask=np.max(255-a.astype(np.int16),axis=2)>8;yy,xx=np.where(mask)
    stats.append({'occupancy':float(mask.mean()),'bbox_fraction':float((xx.max()-xx.min()+1)*(yy.max()-yy.min()+1)/mask.size) if len(xx) else 0.,'edge_touch_fraction':float(np.concatenate([mask[0],mask[-1],mask[:,0],mask[:,-1]]).mean())})
   measured.append({'item_id':str(ids[i]),'sampled':i in sampled,'image_size':list(im.size),'image_sha256':sha(path),'view_stats':stats,'corner_rgb':arr[0,0].tolist()})
 for page,start in enumerate(range(0,len(chosen),6)):
  canvas=Image.new('RGB',(1000,6*310),'white');draw=ImageDraw.Draw(canvas)
  for row,r in enumerate(chosen[start:start+6]):
   with Image.open(index[r['item_id']]) as im:
    im=im.convert('RGB');im.thumbnail((600,295));canvas.paste(im,(0,row*310))
   lines=[r['item_id'],r['selection'],f"y={r['label']} pred={r['binary']} p={r['probability']:.4f}",'positive labels:']+[x.removeprefix('OUTPUT:') for x in r['positive_labels']]
   draw.multiline_text((610,row*310+5),'\n'.join(lines),fill='black',spacing=4)
  canvas.save(out/f'cases_{page+1}.png')
 a=np.array([[v['occupancy'] for v in r['view_stats']] for r in measured if r['sampled']]);result={'status':'completed','rows':n,'selected_cases':chosen,'defect_remaining_weighted_f1_gap':{TARGET_COLUMNS[j]:float(cost[j]) for j in range(10)},'occupancy_sample_rows':len(a),'occupancy_quantiles':np.quantile(a,[0,.05,.25,.5,.75,.95,1]).tolist(),'per_view_mean_occupancy':a.mean(0).tolist(),'sample_views_below_1pct':int((a<.01).sum()),'sample_objects_any_view_below_1pct':int((a<.01).any(1).sum()),'source_sha256':sha(__file__),'input_sha256':c['input_sha256'],'caveat':'Posthoc descriptive nested OOF case selection; foreground is max(abs(RGB-white))>8 proxy, not mesh visibility/coverage. No test labels, fitting or new score.'}
 (out/'results.json').write_text(json.dumps(result,indent=2)+'\n');(out/'occupancy.json').write_text(json.dumps(measured,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ['selected_cases','input_sha256']}))
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);args=ap.parse_args();main(json.loads(Path(args.config).read_text()))
