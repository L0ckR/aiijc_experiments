"""Label-preserving visual/pixel review of precomputed embedding neighbors."""
import argparse,csv,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image,ImageDraw
from src.paths_v2 import build_file_index_strict

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main(c):
 for p,h in c['input_sha256'].items():assert sha(p)==h,p
 rows=list(csv.DictReader(open(c['pairs'])));rows.sort(key=lambda x:(-float(x['similarity']),x['item_id'],x['neighbor_item_id']))
 unique=[];seen=set()
 # Quality conflicts at >=.98 first, then >=.995 defect conflicts, then highest remaining similarity.
 pools=[[r for r in rows if float(r['similarity'])>=.98 and r['quality']!=r['neighbor_quality']],[r for r in rows if float(r['similarity'])>=.995 and int(r['labels_different'])>0],rows]
 for pool in pools:
  for r in pool:
   key=tuple(sorted((r['item_id'],r['neighbor_item_id'])))
   if key in seen:continue
   seen.add(key);unique.append(r)
   if len(unique)==6:break
  if len(unique)==6:break
 out=Path(c['output']);out.mkdir(parents=True,exist_ok=True);idx=build_file_index_strict(c['image_root'],'.png');results=[]
 for n,r in enumerate(unique):
  aa,bb=r['item_id'],r['neighbor_item_id'];ims=[Image.open(idx[x]).convert('RGB') for x in (aa,bb)];a,b=[np.asarray(im) for im in ims];assert a.shape==b.shape
  delta=np.abs(a.astype(np.float32)-b.astype(np.float32));fg=(np.max(255-a.astype(np.int16),axis=2)>8)|(np.max(255-b.astype(np.int16),axis=2)>8)
  rec={**r,'png_sha256_a':sha(idx[aa]),'png_sha256_b':sha(idx[bb]),'decoded_equal':bool(np.array_equal(a,b)),'pixel_mae_0_255':float(delta.mean()),'foreground_union_mae_0_255':float(delta[fg].mean()) if fg.any() else None,'foreground_union_fraction':float(fg.mean()),'image_size':list(ims[0].size),'alignment':'Original organizer row-major pixels, no rotation/view matching/registration; white background excluded only in foreground-union MAE.'}
  canvas=Image.new('RGB',(1536,640),'white');draw=ImageDraw.Draw(canvas)
  for col,im in enumerate(ims):im=im.resize((768,512));canvas.paste(im,(col*768,90))
  draw.multiline_text((5,5),f"A {aa}\nquality={r['quality']} defects={r['true_defects']}",fill='black');draw.multiline_text((773,5),f"B {bb}\nquality={r['neighbor_quality']} defects={r['neighbor_defects']}",fill='black');draw.text((5,615),f"cos={float(r['similarity']):.6f} | MAE={rec['pixel_mae_0_255']:.3f} | foreground MAE={rec['foreground_union_mae_0_255']:.3f}",fill='black');canvas.save(out/f'pair_{n+1}.png');results.append(rec)
 (out/'results.json').write_text(json.dumps({'status':'completed','pairs':results,'source_sha256':sha(__file__),'input_sha256':c['input_sha256'],'interpretation':'Cosine and pixel differences cannot certify mesh near-duplicates or label errors. No labels modified.'},indent=2)+'\n')
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);args=ap.parse_args();main(json.loads(Path(args.config).read_text()))
