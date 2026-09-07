"""CPU input-contract probe and reusable six-image Qwen processor helper."""
from __future__ import annotations
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.data import split_six_views

def multiview_batch(processor,sheets,definitions,add_generation_prompt=False):
    """Preserve each original view's framing; flatten images in sample-major order."""
    messages=[{'role':'user','content':[{'type':'image'} for _ in range(6)]+[{'type':'text','text':definitions}]}]
    prompt=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=add_generation_prompt)
    tiles=[tile.convert('RGB') for sheet in sheets for tile in split_six_views(sheet)]
    inputs=processor(text=[prompt]*len(sheets),images=tiles,padding=True,return_tensors='pt')
    return inputs,prompt,tiles

def digest(data):return hashlib.sha256(data).hexdigest()

def main():
    from transformers import AutoProcessor
    from src.paths import build_file_index,resolve_split_dir
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);args=ap.parse_args();cfg=json.loads(Path(args.config).read_text());out=Path(cfg['output']);out.mkdir(parents=True,exist_ok=True)
    if (out/'results.json').exists():raise FileExistsError('Fresh probe ID required')
    start=time.monotonic();manifest=json.loads(Path(cfg['manifest']).read_text());ids=manifest['parts']['train']['ids'][:8]
    if len(ids)!=8 or len(set(ids))!=8:raise ValueError('Expected first8 unique train IDs')
    index=build_file_index(resolve_split_dir(Path(cfg['images']),'train'),'.png');missing=[i for i in ids if i not in index]
    if missing:raise ValueError(f'Missing images: {missing}')
    sheets=[];records=[]
    for item in ids:
        with Image.open(index[item]) as image:sheet=image.convert('RGB')
        width,height=sheet.size
        if width*2!=height*3 or width%3 or height%2:raise ValueError('Probe requires exact organizer3x2 layout')
        tiles=split_six_views(sheet);expected=[sheet.crop((c*width//3,r*height//2,(c+1)*width//3,(r+1)*height//2)) for r in range(2) for c in range(3)]
        if any(a.size!=b.size or a.tobytes()!=b.tobytes() for a,b in zip(tiles,expected)):raise ValueError('Row-major split does not match exact organizer tiles')
        records.append({'item_id':item,'sheet_size':list(sheet.size),'sheet_rgb_sha256':digest(sheet.tobytes()),'tile_sizes':[list(t.size) for t in tiles],'tile_rgb_sha256':[digest(t.tobytes()) for t in tiles],'exact_row_major':True});sheets.append(sheet)
    definitions=Path(cfg['prompt']).read_text().strip();whole=AutoProcessor.from_pretrained(cfg['weights'],local_files_only=True,min_pixels=200704,max_pixels=301056);multi=AutoProcessor.from_pretrained(cfg['weights'],local_files_only=True,min_pixels=50176,max_pixels=50176)
    for proc in [whole,multi]:proc.tokenizer.padding_side='right'
    whole_prompt=whole.apply_chat_template([{'role':'user','content':[{'type':'image'},{'type':'text','text':definitions}]}],tokenize=False,add_generation_prompt=False)
    a=whole(text=[whole_prompt]*8,images=sheets,padding=True,return_tensors='pt');b,multi_prompt,tiles=multiview_batch(multi,sheets,definitions)
    image_token_id=whole.tokenizer.convert_tokens_to_ids(whole.image_token)
    if multi.tokenizer.convert_tokens_to_ids(multi.image_token)!=image_token_id:raise ValueError('Tokenizer mismatch')
    ca=(a.input_ids==image_token_id).sum(1).tolist();cb=(b.input_ids==image_token_id).sum(1).tolist()
    if ca!=[384]*8 or cb!=ca:raise ValueError(f'Token budget changed: whole{ca}, multi{cb}')
    if a.image_grid_thw.tolist()!=[[1,32,48]]*8 or b.image_grid_thw.tolist()!=[[1,16,16]]*48:raise ValueError('Unexpected grid / processor resize')
    if not bool(a.attention_mask.all()) or not bool(b.attention_mask.all()):raise ValueError('Unexpected padding')
    if any(x.device.type!='cpu' for inputs in [a,b] for x in inputs.values()):raise ValueError('Probe must remainCPU')
    # Actual flattened image order remains sample-major then row-major.
    if [digest(t.tobytes()) for t in tiles]!=sum([r['tile_rgb_sha256'] for r in records],[]):raise ValueError('Processor input image ordering drift')
    result={'rows':8,'ids':ids,'missing_ids':missing,'labels_read':False,'model_loaded':False,'GPU_used':False,'embeddings_extracted':False,'score':None,'same_visual_token_budget':True,'image_token_id':image_token_id,'whole':{'min_pixels':200704,'max_pixels':301056,'resized_wh':[672,448],'visual_tokens_per_row':ca,'input_ids_shape':list(a.input_ids.shape),'prefix_lengths':a.attention_mask.sum(1).tolist(),'image_grid_thw':a.image_grid_thw.tolist(),'pixel_values_shape':list(a.pixel_values.shape),'prompt_sha256':digest(whole_prompt.encode())},'six_images':{'min_pixels':50176,'max_pixels':50176,'resized_each_wh':[224,224],'visual_tokens_per_row':cb,'input_ids_shape':list(b.input_ids.shape),'prefix_lengths':b.attention_mask.sum(1).tolist(),'image_grid_thw':b.image_grid_thw.tolist(),'pixel_values_shape':list(b.pixel_values.shape),'prompt_sha256':digest(multi_prompt.encode())},'records':records,'definitions_sha256':digest(definitions.encode()),'script_sha256':digest(Path(__file__).read_bytes()),'seconds':time.monotonic()-start,'limitation':'Equal visual-token count does not imply identical pixels/embeddings or equivalent model output; six separate image coordinate systems and extra boundary tokens are intentionally different.'}
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ['records','whole','six_images']}));print(json.dumps({'whole_prefix':result['whole']['prefix_lengths'],'six_prefix':result['six_images']['prefix_lengths']}))
if __name__=='__main__':main()
