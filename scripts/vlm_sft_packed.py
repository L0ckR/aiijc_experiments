"""Independent binary QA branches sharing an image prefix through block-causal attention."""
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
from scripts.vlm_sft_feasibility import LoRALinear,prepare_inputs,sha,dump
from src.config import TARGET_COLUMNS
from src.paths import build_file_index,resolve_split_dir
from src.pretrained_policy import require_open_weights
from src.metrics import competition_score,optimize_thresholds
from sklearn.metrics import average_precision_score,f1_score

def packed_layout(prefix_length,branch_lengths,device=None,dtype=torch.float32):
    """Mask rows are queries: prefix causal, each branch sees prefix+self only."""
    if prefix_length<1 or not branch_lengths or min(branch_lengths)<1:raise ValueError('Empty prefix/branch')
    total=prefix_length+sum(branch_lengths);allowed=torch.zeros((total,total),dtype=torch.bool,device=device)
    allowed[:prefix_length,:prefix_length]=torch.ones((prefix_length,prefix_length),dtype=torch.bool,device=device).tril()
    ends=[];start=prefix_length
    for length in branch_lengths:
        stop=start+length;allowed[start:stop,:prefix_length]=True;allowed[start:stop,start:stop]=torch.ones((length,length),dtype=torch.bool,device=device).tril();ends.append(stop-1);start=stop
    mask=torch.zeros((1,1,total,total),device=device,dtype=dtype).masked_fill(~allowed[None,None],torch.finfo(dtype).min)
    return mask,ends

def branch_positions(prefix_positions,branch_lengths):
    first=prefix_positions.amax(dim=(0,2))+1
    suffix=torch.cat([first[:,None]+torch.arange(n,device=first.device)[None,:] for n in branch_lengths],dim=1)
    return torch.cat([prefix_positions,suffix[None].expand(3,-1,-1)],dim=-1)

def packed_hidden(model,inputs,branches):
    if not bool(inputs.attention_mask.all()):raise ValueError('Packed runner requires same unpadded prefix lengths; reject mixed layouts')
    embeddings,positions=prepare_inputs(model,inputs);batch=embeddings.shape[0];lengths=[len(x) for x in branches]
    with torch.no_grad():
        ids=torch.tensor(sum(branches,[]),device=embeddings.device).unsqueeze(0).expand(batch,-1)
        embeddings=torch.cat([embeddings,model.model.embed_tokens(ids)],dim=1)
        positions=branch_positions(positions,lengths)
        mask,ends=packed_layout(inputs.input_ids.shape[1],lengths,embeddings.device,embeddings.dtype)
    output=model.model(inputs_embeds=embeddings,attention_mask=mask.expand(batch,-1,-1,-1),position_ids=positions,use_cache=False,return_dict=True)
    return output.last_hidden_state[:,ends]

def single_token_ce(hidden,labels,weight):
    logits=F.linear(hidden.reshape(-1,hidden.shape[-1]),weight).float()
    return F.cross_entropy(logits,labels.reshape(-1))

def main():
    from transformers import AutoProcessor,Qwen2VLForConditionalGeneration
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--smoke-only',action='store_true');args=ap.parse_args();cfg=json.loads(Path(args.config).read_text());out=Path(cfg['output']);out.mkdir(parents=True,exist_ok=True)
    if (out/'results.json').exists():raise FileExistsError('Fresh run required')
    if cfg['epochs']!=1 or cfg['seeds']!=[42,43]:raise ValueError('Fixed protocol')
    require_open_weights(cfg['model']);parts=json.loads(Path(cfg['manifest']).read_text())['parts'];tr,cal,screen=[parts[p]['ids'] for p in ['train','calibration','screen']]
    if [len(tr),len(cal),len(screen)]!=[1553,500,1021] or len(set(tr+cal+screen))!=3074:raise ValueError('Invalid split')
    labels=pd.read_csv(cfg['labels'],dtype={'item_id':str}).set_index('item_id');y=labels.loc[tr,TARGET_COLUMNS].to_numpy(np.int64);held=cal+screen;yh=labels.loc[held,TARGET_COLUMNS].to_numpy(np.int64)
    if not labels.index.is_unique or not np.isin(np.concatenate([y,yh]),[0,1]).all():raise ValueError('Invalid targets')
    index=build_file_index(resolve_split_dir(Path(cfg['images']),'train'),'.png');started=time.monotonic()
    def check():
        if time.monotonic()-started>cfg['deadline_seconds']:raise TimeoutError('Packed screen deadline exceeded')
    torch.set_num_threads(2);torch.manual_seed(42);torch.cuda.set_per_process_memory_fraction(cfg['cuda_memory_fraction'])
    processor=AutoProcessor.from_pretrained(cfg['weights'],local_files_only=True,min_pixels=cfg['min_pixels'],max_pixels=cfg['max_pixels']);processor.tokenizer.padding_side='right'
    common_messages=[{'role':'user','content':[{'type':'image'},{'type':'text','text':Path(cfg['prompt']).read_text().strip()}]}]
    prefix=processor.apply_chat_template(common_messages,tokenize=False,add_generation_prompt=False)
    questions=cfg['questions']
    if len(questions)!=len(TARGET_COLUMNS):raise ValueError('Question count')
    full_texts=[processor.apply_chat_template(common_messages+[{'role':'user','content':[{'type':'text','text':q}]}],tokenize=False,add_generation_prompt=True) for q in questions]
    if any(not text.startswith(prefix) for text in full_texts):raise ValueError('Chat template changed shared prefix')
    branch_texts=[text[len(prefix):] for text in full_texts]
    branches=[processor.tokenizer.encode(x,add_special_tokens=False) for x in branch_texts];digit=[processor.tokenizer.encode(s,add_special_tokens=False) for s in ['0','1']]
    if any(len(x)!=1 for x in digit):raise ValueError('Binary digits must each be one token')
    digit=[x[0] for x in digit]
    # The shared-prefix concatenation must be the same text stream as unpacked QA.
    prefix_text_ids=processor.tokenizer.encode(prefix,add_special_tokens=False)
    if any(processor.tokenizer.encode(prefix+text,add_special_tokens=False)!=prefix_text_ids+tokens for text,tokens in zip(branch_texts,branches)):raise ValueError('Chat boundary tokenization mismatch')
    dump(out/'input_contract.json',{'columns':TARGET_COLUMNS,'questions':questions,'branch_lengths':[len(x) for x in branches],'digit_ids':digit,'prompt_sha256':sha(cfg['prompt']),'manifest_sha256':sha(cfg['manifest']),'gold_tokens_in_inputs':False,'supervision':'11 independent next-token binary responses; full-vocabulary CE; no spaces/EOS loss','attention':'prefix causal; each branch only prefix and self; branch positions reset after prefix'})
    model=Qwen2VLForConditionalGeneration.from_pretrained(cfg['weights'],local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda();model.requires_grad_(False);adapters=[]
    for layer in model.model.layers:
        for name in cfg['target_modules']:
            a=LoRALinear(getattr(layer.self_attn,name),cfg['rank'],cfg['alpha']);setattr(layer.self_attn,name,a);adapters.append(a)
    params=[p for p in model.parameters() if p.requires_grad]
    if any(not n.startswith('model.layers.') or not n.endswith(('lora_a','lora_b')) for n,p in model.named_parameters() if p.requires_grad):raise ValueError('Unexpected trainable weight')
    model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    def inputs_for(ids):
        images=[]
        for item in ids:
            with Image.open(index[item]) as image:images.append(image.convert('RGB'))
        inp=processor(text=[prefix]*len(ids),images=images,padding=True,return_tensors='pt').to('cuda')
        if not bool(inp.attention_mask.all()):raise ValueError('Mixed prefix lengths rejected')
        return inp
    if args.smoke_only:
        if 'smoke' not in out.name:raise ValueError('Smoke requires separate output run ID containing smoke')
        model.eval()
        def compare_packing():
            with torch.no_grad():
                inp=inputs_for(tr[:1]);packed=packed_hidden(model,inp,branches)
                emb,pos=prepare_inputs(model,inp);independent=[]
                for branch in branches:
                    ids=torch.tensor([branch],device=emb.device)
                    all_emb=torch.cat([emb,model.model.embed_tokens(ids)],dim=1)
                    all_pos=branch_positions(pos,[len(branch)])
                    result=model.model(inputs_embeds=all_emb,attention_mask=torch.ones(all_emb.shape[:2],device=emb.device,dtype=torch.long),position_ids=all_pos,use_cache=False,return_dict=True)
                    independent.append(result.last_hidden_state[:,-1]);del result,all_emb
                independent=torch.stack(independent,1)
                hidden_delta=float((packed.float()-independent.float()).abs().max())
                # Full vocabulary projection in FP32 for a numerical comparison only.
                weight=model.lm_head.weight.float()
                logits_a=F.linear(packed.float(),weight);logits_b=F.linear(independent.float(),weight)
                logits_delta=float((logits_a-logits_b).abs().max())
                return {'hidden_max_abs':hidden_delta,'full_vocab_logits_max_abs':logits_delta}
        bf16_diagnostic=compare_packing()
        model.model.float()
        fp32_preflight=compare_packing()
        if max(fp32_preflight.values())>1e-3:
            dump(out/'packing_preflight.json',{'bf16_diagnostic':bf16_diagnostic,'fp32_preflight':fp32_preflight,'passed':False,'absolute_tolerance':1e-3})
            raise ValueError(f'FP32 packed versus independent forward failed: {fp32_preflight}')
        model.model.bfloat16()
        for adapter in adapters:
            adapter.lora_a.data=adapter.lora_a.data.float();adapter.lora_b.data=adapter.lora_b.data.float()
        dump(out/'packing_preflight.json',{'bf16_diagnostic':bf16_diagnostic,'fp32_preflight':fp32_preflight,'passed':True,'absolute_tolerance':1e-3,'bf16_note':'diagnostic only; no equality claim across kernel/batch layouts'})
        model.train();model.visual.eval();optimizer=torch.optim.AdamW(params,lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
        smoke_batch=cfg['batch_size'];measured_steps=cfg.get('smoke_measured_steps',4);step_records=[]
        if smoke_batch<1 or measured_steps<1:raise ValueError('Positive smoke batch/steps required')
        for step in range(measured_steps+1):
            check();begin_row=step*smoke_batch;step_ids=tr[begin_row:begin_row+smoke_batch]
            if len(step_ids)!=smoke_batch:raise ValueError('Smoke exceeds training rows')
            optimizer.zero_grad(set_to_none=True);step_started=time.monotonic();inputs=inputs_for(step_ids);targets=torch.tensor(np.array(digit)[y[begin_row:begin_row+smoke_batch]],device='cuda',dtype=torch.long)
            hidden=packed_hidden(model,inputs,branches);loss=single_token_ce(hidden,targets,model.lm_head.weight)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite smoke loss')
            loss.backward();norm=float(torch.nn.utils.clip_grad_norm_(params,cfg['gradient_clip'],error_if_nonfinite=True));optimizer.step();torch.cuda.synchronize();step_seconds=time.monotonic()-step_started
            if not math.isfinite(norm) or norm==0:raise FloatingPointError('Invalid smoke gradient')
            if any(p.grad is not None for p in model.parameters() if not p.requires_grad):raise ValueError('Frozen gradient')
            step_records.append({'step':step+1,'warmup':step==0,'rows':smoke_batch,'seconds':step_seconds,'gradient_norm':norm,'loss':float(loss.detach())})
            del inputs,targets,hidden,loss
        model.eval()
        with torch.no_grad():
            inp=inputs_for(tr[:cfg['inference_batch_size']]);begin=time.monotonic();h=packed_hidden(model,inp,branches);p=F.linear(h,model.lm_head.weight[digit]).float().softmax(-1)[...,1];torch.cuda.synchronize();eval_seconds=time.monotonic()-begin
            if not torch.isfinite(p).all():raise FloatingPointError('Nonfinite smoke probabilities')
        median_seconds=float(np.median([x['seconds'] for x in step_records[1:]]))
        result={'feasibility_only':True,'train_rows':smoke_batch*(measured_steps+1),'optimizer_steps':measured_steps+1,'warmup_steps':1,'measured_steps':measured_steps,'inference_rows':cfg['inference_batch_size'],'step_seconds':median_seconds,'measured_step_seconds_median':median_seconds,'step_records':step_records,'inference_batch_seconds':eval_seconds,'gradient_norm':norm,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'seconds':time.monotonic()-started,'heldout_rows_used':0,'branch_lengths':[len(x) for x in branches],'projected_full_screen_seconds':2*math.ceil(len(tr)/smoke_batch)*median_seconds+3*math.ceil(len(held)/cfg['inference_batch_size'])*eval_seconds,'projection_note':'Training includes preprocessing; inference timing excludes preprocessing. Projection is approximate, not a completion guarantee.'}
        dump(out/'smoke_results.json',result);print(json.dumps(result),flush=True);return
    runs=[]
    def evaluate(arm):
        model.eval();pp=[]
        with torch.no_grad():
            for start in range(0,len(held),cfg['inference_batch_size']):
                check();ids=held[start:start+cfg['inference_batch_size']];inputs=inputs_for(ids);hidden=packed_hidden(model,inputs,branches);prob=F.linear(hidden,model.lm_head.weight[digit]).float().softmax(-1)[...,1];pp.append(prob.cpu().numpy());del inputs,hidden,prob
                if start%64==0:
                    progress={'stage':'evaluate','arm':arm,'rows':start+len(ids),'total':len(held),'seconds':time.monotonic()-started,'peak_allocated_bytes':torch.cuda.max_memory_allocated()};dump(out/'progress.json',progress);print(json.dumps(progress),flush=True)
        p=np.concatenate(pp)
        if not np.isfinite(p).all():raise FloatingPointError('Invalid probabilities')
        thresholds=optimize_thresholds(yh[:500],p[:500]);pred=p[500:]>=thresholds;bits=p>=.5;consistency=bits[:,-1]==~bits[:,:-1].any(1)
        np.savez_compressed(out/f'{arm}.npz',ids=np.array(held),columns=np.array(TARGET_COLUMNS),labels=yh,probabilities=p,independent_p_one=p,raw_bits=bits,raw_quality_consistent=consistency,thresholds=thresholds)
        row={'arm':arm,'metrics':competition_score(yh[500:],pred),'raw_metrics':competition_score(yh[500:],bits[500:]),'per_label_f1':dict(zip(TARGET_COLUMNS,f1_score(yh[500:],pred,average=None,zero_division=0).tolist())),'per_label_ap':{name:float(average_precision_score(yh[500:,j],p[500:,j])) for j,name in enumerate(TARGET_COLUMNS)},'raw_quality_consistency_fraction':float(consistency[500:].mean()),'seconds':time.monotonic()-started};runs.append(row);dump(out/'results.json',{'complete':False,'runs':runs});print(json.dumps(row),flush=True)
    for a in adapters:a.enabled=False
    evaluate('base')
    models=Path(cfg['models']);models.mkdir(parents=True,exist_ok=True)
    for seed in cfg['seeds']:
        torch.manual_seed(seed);np.random.seed(seed)
        for a in adapters:nn.init.kaiming_uniform_(a.lora_a,a=math.sqrt(5));nn.init.zeros_(a.lora_b);a.enabled=True
        optimizer=torch.optim.AdamW(params,lr=cfg['learning_rate'],weight_decay=cfg['weight_decay']);order=np.random.default_rng(seed).permutation(len(tr));model.train();model.visual.eval();steps=[]
        for start in range(0,len(order),cfg['batch_size']):
            check();idx=order[start:start+cfg['batch_size']];inputs=inputs_for([tr[i] for i in idx]);targets=torch.tensor(np.array(digit)[y[idx]],device='cuda',dtype=torch.long);optimizer.zero_grad(set_to_none=True);hidden=packed_hidden(model,inputs,branches);loss=single_token_ce(hidden,targets,model.lm_head.weight)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite CE')
            loss.backward();norm=float(torch.nn.utils.clip_grad_norm_(params,cfg['gradient_clip'],error_if_nonfinite=True))
            if not math.isfinite(norm) or norm==0:raise FloatingPointError('Invalid gradient')
            if any(p.grad is not None for p in model.parameters() if not p.requires_grad):raise ValueError('Backbone gradients')
            optimizer.step();steps.append({'step':len(steps)+1,'rows':len(idx),'loss':float(loss.detach()),'gradient_norm':norm})
            if start%64==0:
                progress={'stage':'train','seed':seed,'rows':start+len(idx),'total':len(tr),'loss':steps[-1]['loss'],'seconds':time.monotonic()-started};dump(out/'progress.json',progress);print(json.dumps(progress),flush=True)
            del inputs,targets,hidden,loss
        if sum(s['rows'] for s in steps)!=1553 or len(steps)!=math.ceil(len(tr)/cfg['batch_size']):raise ValueError('Incomplete epoch')
        torch.save({'adapters':{n:p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad},'seed':seed,'config':cfg,'columns':TARGET_COLUMNS},models/f'adapter_{seed}.pt');dump(out/f'train_{seed}.json',{'steps':steps,'epoch':1,'rows':1553});del optimizer;evaluate(f'seed{seed}')
    dump(out/'results.json',{'complete':True,'runs':runs,'seconds':time.monotonic()-started,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'script_sha256':sha(__file__),'config_sha256':sha(args.config),'protocol':'independent packed QA; full-vocab binary response CE; fixed oneepoch; cal-only thresholds; noqualityblend; reuseddevelopment screen; frozenfeaturehead notmatched'})
    dump(out/'progress.json',{'stage':'completed','seconds':time.monotonic()-started})
if __name__=='__main__':main()
