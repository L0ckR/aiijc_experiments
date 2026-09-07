"""Fixed one-epoch LoRA SFT screen with uncached, label-free autoregressive decoding."""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='2'
os.environ['TOKENIZERS_PARALLELISM']='false'
import argparse,json,math,sys,time
from pathlib import Path
import numpy as np,pandas as pd,torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.vlm_sft_feasibility import LoRALinear,sparse_response_ce,prepare_inputs,sha,dump
from src.config import TARGET_COLUMNS
from src.paths import build_file_index,resolve_split_dir
from src.pretrained_policy import require_open_weights
from src.metrics import competition_score,optimize_thresholds
from sklearn.metrics import average_precision_score,f1_score

@torch.no_grad()
def decode_full_prefix(model,inputs,digit_ids,separator_id,check_deadline=lambda:None):
    """Batch-vectorized uncached decoder. Prefix contains no target labels."""
    if not bool(inputs.attention_mask.all()):raise ValueError('Decoder requires unpadded inputs; use batch1 for variable image sizes')
    embeddings,positions=prepare_inputs(model,inputs)
    batch=embeddings.shape[0];next_position=positions.amax(dim=(0,2))+1
    suffix=torch.empty((batch,0),dtype=torch.long,device=embeddings.device)
    probabilities=[];bits=[]
    digit_tensor=torch.tensor(digit_ids,device=embeddings.device)
    for j in range(len(TARGET_COLUMNS)):
        check_deadline()
        if suffix.shape[1]:
            full_embeddings=torch.cat([embeddings,model.model.embed_tokens(suffix)],dim=1)
            extra=next_position[:,None]+torch.arange(suffix.shape[1],device=embeddings.device)[None,:]
            full_positions=torch.cat([positions,extra[None].expand(3,-1,-1)],dim=-1)
        else:full_embeddings,full_positions=embeddings,positions
        output=model.model(inputs_embeds=full_embeddings,attention_mask=torch.ones(full_embeddings.shape[:2],dtype=torch.long,device=embeddings.device),position_ids=full_positions,use_cache=False,return_dict=True)
        logits=F.linear(output.last_hidden_state[:,-1],model.lm_head.weight[digit_ids]).float()
        prob=logits.softmax(-1)[:,1];bit=logits.argmax(-1)
        probabilities.append(prob.cpu());bits.append(bit.cpu())
        if j+1<len(TARGET_COLUMNS):
            addition=torch.stack([digit_tensor[bit],torch.full_like(bit,separator_id)],dim=1)
            suffix=torch.cat([suffix,addition],dim=1)
        del output,full_embeddings
    return np.stack(probabilities,axis=1),np.stack(bits,axis=1)

def main():
    from transformers import AutoProcessor,Qwen2VLForConditionalGeneration
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);args=ap.parse_args();cfg=json.loads(Path(args.config).read_text())
    out=Path(cfg['output']);out.mkdir(parents=True,exist_ok=True)
    if (out/'results.json').exists():raise FileExistsError('Use fresh run ID; partial results cannot be overwritten')
    if cfg['decode_cache'] or cfg['epochs']!=1 or cfg['seeds']!=[42,43]:raise ValueError('Fixed uncached one-epoch protocol changed')
    require_open_weights(cfg['model']);manifest=json.loads(Path(cfg['manifest']).read_text());parts=[manifest['parts'][p]['ids'] for p in ('train','calibration','screen')]
    if list(map(len,parts))!=[1553,500,1021] or len(set(sum(parts,[])))!=3074:raise ValueError('Split overlap or size mismatch')
    train_ids,cal_ids,screen_ids=parts;held_ids=cal_ids+screen_ids
    labels=pd.read_csv(cfg['labels'],dtype={'item_id':str}).set_index('item_id')
    if not labels.index.is_unique:raise ValueError('Duplicate target IDs')
    train_y=labels.loc[train_ids,TARGET_COLUMNS].to_numpy(np.int64);held_y=labels.loc[held_ids,TARGET_COLUMNS].to_numpy(np.int64)
    if not np.isin(np.concatenate([train_y,held_y]),[0,1]).all():raise ValueError('Nonbinary targets')
    index=build_file_index(resolve_split_dir(Path(cfg['images']),'train'),'.png')
    if not set(train_ids+held_ids)<=set(index):raise ValueError('Missing images')
    prompt_text=Path(cfg['prompt']).read_text().strip();started=time.monotonic()
    def check_deadline():
        if time.monotonic()-started>cfg['deadline_seconds']:raise TimeoutError('SFT screen deadline exceeded; completed arms preserved')
    torch.set_num_threads(2);torch.manual_seed(42);torch.cuda.set_per_process_memory_fraction(cfg['cuda_memory_fraction'])
    processor=AutoProcessor.from_pretrained(cfg['weights'],local_files_only=True,min_pixels=cfg['min_pixels'],max_pixels=cfg['max_pixels']);processor.tokenizer.padding_side='right'
    prompt=processor.apply_chat_template([{'role':'user','content':[{'type':'image'},{'type':'text','text':prompt_text}]}],tokenize=False,add_generation_prompt=True)
    digits=[processor.tokenizer.encode(s,add_special_tokens=False) for s in ['0','1']];separator=processor.tokenizer.encode(' ',add_special_tokens=False)
    if any(len(x)!=1 for x in digits) or len(separator)!=1:raise ValueError('Unexpected response tokenization')
    digits=[x[0] for x in digits];separator=separator[0]
    responses=[' '.join(map(str,row))+processor.tokenizer.eos_token for row in train_y];response_ids=[processor.tokenizer.encode(s,add_special_tokens=False) for s in responses]
    for row,tokens in zip(train_y,response_ids):
        if len(tokens)!=22 or tokens[::2]!=[digits[int(x)] for x in row] or tokens[1:-1:2]!=[separator]*10 or tokens[-1]!=processor.tokenizer.eos_token_id:raise ValueError('22-token response contract failed')
    dump(out/'input_contract.json',{'columns':TARGET_COLUMNS,'train_ids':train_ids,'held_ids':held_ids,'response_tokens':22,'digit_ids':digits,'separator_id':separator,'prompt_sha256':sha(cfg['prompt']),'manifest_sha256':sha(cfg['manifest']),'held_gold_prefix':False,'decode':'uncached full-prefix recomputation, model-predicted earlier bits only'})
    model=Qwen2VLForConditionalGeneration.from_pretrained(cfg['weights'],local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda();model.requires_grad_(False)
    adapters=[]
    for layer in model.model.layers:
        for name in cfg['target_modules']:
            adapter=LoRALinear(getattr(layer.self_attn,name),cfg['rank'],cfg['alpha']);setattr(layer.self_attn,name,adapter);adapters.append(adapter)
    parameters=[p for p in model.parameters() if p.requires_grad]
    if any(not n.startswith('model.layers.') or not n.endswith(('lora_a','lora_b')) for n,p in model.named_parameters() if p.requires_grad):raise ValueError('Unexpected trainable parameter')
    model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    def inputs_for(ids,texts):
        images=[]
        for item in ids:
            with Image.open(index[item]) as image:images.append(image.convert('RGB'))
        return processor(text=texts,images=images,padding=True,return_tensors='pt').to('cuda')
    runs=[]
    def evaluate(arm):
        model.eval();probs=[];generated=[]
        for start in range(0,len(held_ids),cfg['inference_batch_size']):
            check_deadline();batch_ids=held_ids[start:start+cfg['inference_batch_size']];inputs=inputs_for(batch_ids,[prompt]*len(batch_ids))
            if not bool(inputs.attention_mask.all()):
                # Same label-free path, no padding assumption silently relaxed.
                del inputs;batch=[]
                for item in batch_ids:
                    single=inputs_for([item],[prompt]);batch.append(decode_full_prefix(model,single,digits,separator,check_deadline));del single
                p=np.concatenate([x[0] for x in batch]);b=np.concatenate([x[1] for x in batch])
            else:p,b=decode_full_prefix(model,inputs,digits,separator,check_deadline);del inputs
            if not np.isfinite(p).all():raise FloatingPointError('Nonfinite conditional probabilities')
            probs.append(p);generated.append(b)
            if start%64==0:
                progress={'stage':'evaluate','arm':arm,'rows':start+len(batch_ids),'total':len(held_ids),'seconds':time.monotonic()-started,'peak_allocated_bytes':torch.cuda.max_memory_allocated()};dump(out/'progress.json',progress);print(json.dumps(progress),flush=True)
        p=np.concatenate(probs);b=np.concatenate(generated);thresholds=optimize_thresholds(held_y[:500],p[:500]);pred=p[500:]>=thresholds
        consistency=b[:,-1]==(~b[:,:-1].astype(bool).any(1)).astype(int)
        np.savez_compressed(out/f'{arm}.npz',ids=np.array(held_ids),columns=np.array(TARGET_COLUMNS),labels=held_y,conditional_p_one=p,probabilities=p,raw_generated_bits=b,raw_quality_consistent=consistency,thresholds=thresholds)
        row={'arm':arm,'metrics':competition_score(held_y[500:],pred),'raw_metrics':competition_score(held_y[500:],b[500:]),'per_label_f1':dict(zip(TARGET_COLUMNS,f1_score(held_y[500:],pred,average=None,zero_division=0).tolist())),'per_label_ap':{name:float(average_precision_score(held_y[500:,j],p[500:,j])) for j,name in enumerate(TARGET_COLUMNS)},'raw_quality_consistency_fraction':float(consistency[500:].mean()),'calibration':'separable thresholds only; no quality blend','seconds_from_start':time.monotonic()-started};runs.append(row)
        dump(out/'results.json',{'complete':False,'runs':runs,'protocol':'reused development screen; base adapter-off is matched baseline; frozen feature heads are not matched'});print(json.dumps(row),flush=True)
    for adapter in adapters:adapter.enabled=False
    evaluate('base')
    models=Path(cfg['models']);models.mkdir(parents=True,exist_ok=True)
    for seed in cfg['seeds']:
        torch.manual_seed(seed);np.random.seed(seed)
        for adapter in adapters:
            nn.init.kaiming_uniform_(adapter.lora_a,a=math.sqrt(5));nn.init.zeros_(adapter.lora_b);adapter.enabled=True
        optimizer=torch.optim.AdamW(parameters,lr=cfg['learning_rate'],weight_decay=cfg['weight_decay']);order=np.random.default_rng(seed).permutation(len(train_ids));model.train();model.visual.eval();steps=[]
        for offset in range(0,len(order),cfg['batch_size']):
            check_deadline();indices=order[offset:offset+cfg['batch_size']];ids=[train_ids[i] for i in indices];inputs=inputs_for(ids,[prompt+responses[i] for i in indices]);targets=torch.full_like(inputs.input_ids,-100)
            for b,i in enumerate(indices):
                end=int(inputs.attention_mask[b].sum());begin=end-22
                if inputs.input_ids[b,begin:end].tolist()!=response_ids[i]:raise ValueError('Response boundary drift')
                targets[b,begin:end]=inputs.input_ids[b,begin:end]
            optimizer.zero_grad(set_to_none=True);embeddings,positions=prepare_inputs(model,inputs);outputs=model.model(inputs_embeds=embeddings,attention_mask=inputs.attention_mask,position_ids=positions,use_cache=False,return_dict=True);loss=sparse_response_ce(outputs.last_hidden_state,targets,model.lm_head.weight)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite full-response CE')
            diagnostic=None
            if offset==0 or offset+len(indices)==len(order):
                with torch.no_grad():
                    mask=targets[:,1:]!=-100;token_labels=targets[:,1:][mask]
                    token_losses=F.cross_entropy(F.linear(outputs.last_hidden_state[:,:-1][mask],model.lm_head.weight).float(),token_labels,reduction='none')
                    bit_mask=(token_labels==digits[0])|(token_labels==digits[1])
                    diagnostic={'bit_nll':float(token_losses[bit_mask].mean()),'formatting_nll':float(token_losses[~bit_mask].mean()),'bit_tokens':int(bit_mask.sum()),'format_tokens':int((~bit_mask).sum())}
            loss.backward();norm=float(torch.nn.utils.clip_grad_norm_(parameters,cfg['gradient_clip'],error_if_nonfinite=True))
            if not math.isfinite(norm) or norm==0:raise FloatingPointError('Invalid gradient')
            if any(p.grad is not None for p in model.parameters() if not p.requires_grad):raise ValueError('Backbone gradient')
            optimizer.step();steps.append({'step':len(steps)+1,'rows':len(indices),'loss':float(loss.detach()),'gradient_norm':norm,'nll_diagnostic':diagnostic})
            if offset%64==0:
                progress={'stage':'train','seed':seed,'rows':offset+len(indices),'total':len(train_ids),'loss':steps[-1]['loss'],'seconds':time.monotonic()-started};dump(out/'progress.json',progress);print(json.dumps(progress),flush=True)
            del inputs,targets,outputs,loss,embeddings,positions
        if sum(x['rows'] for x in steps)!=1553 or len(steps)!=777:raise ValueError('Not one complete train epoch')
        torch.save({'adapters':{n:p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad},'seed':seed,'config':cfg,'columns':TARGET_COLUMNS},models/f'adapter_{seed}.pt');dump(out/f'train_{seed}.json',{'steps':steps,'rows':1553,'epoch':1});del optimizer
        evaluate(f'seed{seed}')
    dump(out/'results.json',{'complete':True,'runs':runs,'seconds':time.monotonic()-started,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'script_sha256':sha(__file__),'config_sha256':sha(args.config),'protocol':'one full epoch per seed; no HPO; thresholdscal500; reused screen1021; no qualityblend; constrained autoregressive conditional probabilities, not independent marginals'})
    dump(out/'progress.json',{'stage':'completed','seconds':time.monotonic()-started})
if __name__=='__main__':main()
