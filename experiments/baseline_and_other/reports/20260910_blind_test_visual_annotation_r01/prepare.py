import csv,hashlib,json,random,shutil
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[4]
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 cfg=json.loads((Path(__file__).parent/'config.json').read_text())
 for p,h in cfg['input_sha256'].items():
  if sha(ROOT/p)!=h:raise ValueError('input drift '+p)
 out=ROOT/cfg['output'];assets=ROOT/cfg['asset_output']
 if assets.exists() or (out/'blind_assignments').exists():raise FileExistsError('fresh blind paths')
 with np.load(ROOT/cfg['prediction_source'],allow_pickle=False) as z:
  ids=z['item_id'].astype(str);a=np.stack([z[k] for k in z.files if k!='item_id'])
 if ids.shape!=(669,) or len(set(ids.tolist()))!=669 or a.shape[1:]!=(669,11) or not np.isfinite(a).all():raise ValueError('prediction schema')
 selected=set(ids[((a.min(0)<.2)&(a.max(0)>.8)).any(1)].tolist())
 with open(ROOT/cfg['selection']['add_previous_changed_ids']) as f:selected|={r['item_id'] for r in csv.DictReader(f)}
 with open(ROOT/cfg['test_ids']) as f:canonical=[r['item_id'] for r in csv.DictReader(f)]
 if list(ids)!=canonical or not selected<=set(canonical):raise ValueError('ID alignment')
 labels=[]
 with open(ROOT/cfg['train_labels']) as f:labels=list(csv.DictReader(f))
 rng=random.Random(cfg['seed']);good=[r for r in labels if r['quality']=='1'];low=[r for r in labels if r['quality']=='0'];rng.shuffle(good);rng.shuffle(low)
 low_selected=[];seen=set()
 for target in ['intersection','scale','partial','artifacts','open','set','abstract','lowpoly','simple','noisy']:
  found=next(r for r in low if r[target]=='1' and r['item_id'] not in seen);low_selected.append(found);seen.add(found['item_id'])
 low_selected += [r for r in low if r['item_id'] not in seen][:2]
 controls=good[:12]+low_selected
 if len(controls)!=24:raise ValueError('controls')
 rows=[('test',x,'strong_disagreement_or_previous') for x in sorted(selected)]+[('train',r['item_id'],'good_control' if r['quality']=='1' else 'low_control_target_stratified') for r in controls];rng.shuffle(rows)
 mapping=[];assets.mkdir(parents=True);full=assets/'full_images';full.mkdir();
 for n,(split,item,reason) in enumerate(rows,1):
  rid=f'V{n:04d}';src=ROOT/(cfg['test_root'] if split=='test' else cfg['train_root'])/(item+'.png');im=Image.open(src)
  if im.size!=(1536,1024):raise ValueError('sixview source shape '+item)
  dst=full/(rid+'.png');shutil.copy2(src,dst);mapping.append({'review_id':rid,'item_id':item,'split':split,'selection_reason':reason,'labels':next((r for r in labels if r['item_id']==item),None) if split=='train' else None,'source_sha256':sha(src)})
 if len(mapping)!=len(selected)+24:raise ValueError('rows')
 assignments={x:[] for x in 'ABC'}
 for i,r in enumerate(mapping):assignments['ABC'[i%3]].append(r['review_id'])
 tests=[r['review_id'] for r in mapping if r['split']=='test'];rng.shuffle(tests)
 owners={rid:name for name,values in assignments.items() for rid in values}
 for rid in tests[:12]:assignments['ABC'[('ABC'.index(owners[rid])+1)%3]].append(rid)
 assign=out/'blind_assignments';assign.mkdir()
 for name,ids0 in assignments.items():
  if len(ids0)!=len(set(ids0)):raise ValueError('duplicate within reviewer')
  pages=[];page_root=assets/name;page_root.mkdir()
  for j in range(0,len(ids0),4):
   group=ids0[j:j+4];sheet=Image.new('RGB',(1536,1090),'white');d=ImageDraw.Draw(sheet)
   for k,rid in enumerate(group):
    m=next(x for x in mapping if x['review_id']==rid);im=Image.open(full/(rid+'.png')).resize((768,512));x=(k%2)*768;y=(k//2)*545;sheet.paste(im,(x,y+28));d.text((x+8,y+6),f'Review {rid}',fill='black')
   path=page_root/f'{name}_page_{j//4+1:03d}.png';sheet.save(path);pages.append({'path':str(path.relative_to(ROOT)),'review_ids':group})
  (assign/f'{name}.json').write_text(json.dumps({'pages':pages,'full_images':{rid:f'data/manual_visual_review_20260910_r01/full_images/{rid}.png' for rid in ids0}},indent=2))
 (out/'selection_mapping.json').write_text(json.dumps(mapping,indent=2));
 with open(out/'selection_mapping.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['review_id','item_id','split','selection_reason','source_sha256']);w.writeheader();w.writerows([{k:x[k] for k in w.fieldnames} for x in mapping])
 manifest={str(p.relative_to(ROOT)):sha(p) for p in list(assets.rglob('*.png'))+list(assign.glob('*.json'))};(out/'image_manifest.json').write_text(json.dumps(manifest,indent=2));result={'status':'completed','rows':len(mapping),'test_rows':len(selected),'train_controls':24,'duplicates':12,'assignments':{k:len(v) for k,v in assignments.items()},'pages':sum((len(v)+3)//4 for v in assignments.values()),'manifest_sha256':sha(out/'image_manifest.json'),'source_sha256':sha(__file__),'config_sha256':sha(Path(__file__).parent/'config.json'),'blindness':'Reviewer assignments contain only arbitrary IDs and image paths; split, original IDs, selection reason, model outputs and known labels hidden. Root preparer can see metadata and is not fully blinded.'};(out/'preparation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main()
