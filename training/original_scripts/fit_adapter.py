"""Fit only LoRA A/B matrices of the course-pinned Qwen3 base on training SQL."""
import argparse,hashlib,json,os,sys,time,random
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'submission'),str(root/'deps'),str(root)]
from repair_prompt import messages
REV='c1899de289a04d12100db370d81485cdf75e47ca'
def examples():
    from mp3_sql.common import load_bank,read_jsonl
    rows,manifest,folder=load_bank('train')
    memory={r['id']:r['gold_sql'] for r in read_jsonl(folder/'train_memory.jsonl')}
    preds=json.loads((root/'outputs/train-sem2.json').read_text(encoding='utf8'))['predictions']
    for row,p in zip(rows,preds):
        assert row['id']==p['id']
        start=[];schema=None
        for e in p['trace']:
            if e['tool']=='schema':schema=e['observation'];break
            start.append(e)
        if schema is None:continue
        obs={**row,'task':{'question':row['question']},'history':start}
        yield messages(obs,schema),memory[row['id']]
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--base',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--specialized-only',action='store_true',help='Use the supplied train-derived prompt corpus on its own')
    parser.add_argument('--choice-data',type=Path);parser.add_argument('--choice-max',type=int,default=200);parser.add_argument('--augmentation',type=Path);parser.add_argument('--augmentation-max',type=int,default=240);parser.add_argument('--resume-adapter',type=Path)
    parser.add_argument('--epochs',type=int,default=4);parser.add_argument('--batch',type=int,default=2);parser.add_argument('--accum',type=int,default=8)
    parser.add_argument('--rank',type=int,default=16);parser.add_argument('--lr',type=float,default=.0002);args=parser.parse_args()
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from peft import LoraConfig,get_peft_model
    if not torch.cuda.is_available():raise RuntimeError('This training entry point requires CUDA')
    random.seed(31);torch.manual_seed(31)
    tok=AutoTokenizer.from_pretrained(str(args.base),local_files_only=True,trust_remote_code=False)
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    original=AutoModelForCausalLM.from_pretrained(str(args.base),local_files_only=True,trust_remote_code=False,use_safetensors=True,torch_dtype=dtype)
    params=sum(p.numel() for p in original.parameters()); assert params<1000000000
    conf=LoraConfig(r=args.rank,lora_alpha=2*args.rank,lora_dropout=.05,bias='none',task_type='CAUSAL_LM',
        target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'])
    if args.resume_adapter:
        from peft import PeftModel
        model=PeftModel.from_pretrained(original,str(args.resume_adapter),is_trainable=True,local_files_only=True,use_safetensors=True).cuda()
    else:
        model=get_peft_model(original,conf).cuda()
    active={n:p for n,p in model.named_parameters() if p.requires_grad}
    assert active and all('.lora_A.' in n or '.lora_B.' in n for n in active)
    actual=params+sum(p.numel() for p in active.values());assert actual<=1000000000
    model.config.use_cache=False;model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    dataset=[]
    pairs=[] if args.specialized_only else list(examples())
    if args.augmentation:
        extra=[json.loads(l) for l in args.augmentation.read_text(encoding='utf8').splitlines()]
        assert all(r['source_split']=='train' for r in extra)
        random.Random(31).shuffle(extra)
        pairs.extend((r['chat'],r['gold_sql']) for r in extra[:args.augmentation_max])
    if args.choice_data:
        extra=[json.loads(l) for l in args.choice_data.read_text(encoding='utf8').splitlines()]
        assert all(r['source_split']=='train' for r in extra)
        random.Random(41).shuffle(extra)
        pairs.extend((r['chat'],r['target']) for r in extra[:args.choice_max])
    for chat,sql in pairs:
        pref=tok.apply_chat_template(chat,tokenize=True,add_generation_prompt=True,enable_thinking=False)
        target=tok.encode(' '.join(sql.split()),add_special_tokens=False)+[tok.eos_token_id]
        if len(pref)+len(target)>2700 or len(target)>900:continue
        dataset.append((pref+target,[-100]*len(pref)+target))
    path=args.out;path.mkdir(parents=True,exist_ok=True)
    opt=torch.optim.AdamW(active.values(),lr=args.lr)
    started=time.perf_counter();rng=random.Random(31)
    for epoch in range(1,args.epochs+1):
        rng.shuffle(dataset); groups=[]
        for off in range(0,len(dataset),48):
            chunk=sorted(dataset[off:off+48],key=lambda r:len(r[0]))
            groups.extend(chunk[i:i+args.batch] for i in range(0,len(chunk),args.batch))
        rng.shuffle(groups); losses=[]
        opt.zero_grad()
        for idx,g in enumerate(groups):
            length=max(len(x[0]) for x in g)
            ids=torch.tensor([r+[tok.pad_token_id]*(length-len(r)) for r,_ in g],device='cuda')
            labs=torch.tensor([l+[-100]*(length-len(l)) for _,l in g],device='cuda')
            mask=torch.tensor([[1]*len(r)+[0]*(length-len(r)) for r,_ in g],device='cuda')
            loss=model(input_ids=ids,attention_mask=mask,labels=labs).loss
            (loss/args.accum).backward();losses.append(float(loss.detach()))
            if (idx+1)%args.accum==0 or idx+1==len(groups):
                torch.nn.utils.clip_grad_norm_(active.values(),1.0);opt.step();opt.zero_grad()
            if (idx+1)%20==0:print('epoch',epoch,'batch',idx+1,'/',len(groups),'loss',round(sum(losses[-20:])/20,4),flush=True)
        dest=path/f'epoch-{epoch}';model.save_pretrained(dest,safe_serialization=True,save_embedding_layers=False)
        info={'epoch':epoch,'rows':len(dataset),'loss':sum(losses)/len(losses),'seconds':time.perf_counter()-started,'base_revision':REV,
              'parameters_with_adapter':actual,'trainable_parameters':sum(p.numel() for p in active.values()),'peak_cuda_bytes':torch.cuda.max_memory_allocated(),
              'choice_sha256':hashlib.sha256(args.choice_data.read_bytes()).hexdigest() if args.choice_data else None,'augmentation_sha256':hashlib.sha256(args.augmentation.read_bytes()).hexdigest() if args.augmentation else None,'training_sha256':hashlib.sha256((root/'mp3_sql/data/train_memory.jsonl').read_bytes()).hexdigest()}
        (path/f'epoch-{epoch}.json').write_text(json.dumps(info,indent=2),encoding='utf8');print(info,flush=True)
if __name__=='__main__':main()

