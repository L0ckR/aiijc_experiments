import json,hashlib
from pathlib import Path
from PIL import Image
from transformers import AutoProcessor
from scripts.extract_vlm_multiview_semantic_features import PROMPT
from scripts.extract_vlm_semantic_features import PROMPT as ORIGINAL
from scripts.vlm_multiview_inputs import multiview_batch
assert PROMPT==ORIGINAL
cfg=json.loads(Path('experiments/image_backbones/reports/20260907_vlm_multiview_semantic_features_smoke_r01/config.json').read_text());m=json.loads(Path(cfg['manifest']).read_text());ids=m['parts']['train']['ids'][:16]
p=AutoProcessor.from_pretrained(cfg['weights'],local_files_only=True,min_pixels=50176,max_pixels=50176);p.tokenizer.padding_side='right'
images=[]
for i in ids:
 with Image.open(Path('data/AIC_data/train')/(i+'.png')) as x:images.append(x.convert('RGB'))
a,prompt,tiles=multiview_batch(p,images,PROMPT,add_generation_prompt=True);tid=p.tokenizer.convert_tokens_to_ids(p.image_token);counts=(a.input_ids==tid).sum(1).tolist();assert counts==[384]*16;assert a.image_grid_thw.tolist()==[[1,16,16]]*96;assert bool(a.attention_mask.all())
r={'CPU_only':True,'model_loaded':False,'rows':16,'image_token_counts':counts,'prefix_lengths':a.attention_mask.sum(1).tolist(),'same_prompt_bytes':True,'prompt_sha256':hashlib.sha256(PROMPT.encode()).hexdigest(),'actual_chat_sha256':hashlib.sha256(prompt.encode()).hexdigest(),'pixel_values_shape':list(a.pixel_values.shape),'sample_ids':ids}
Path(cfg['output'],'cpu_contract.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='sample_ids'}))
