"""Optional offline Qwen3 adapter and bounded, execution-guided reranking."""
import hashlib
import json
import os
from pathlib import Path
from functools import lru_cache
from sqlglot import exp
from controller import Controller,analyze,canonical
from repair_prompt import messages

REV='c1899de289a04d12100db370d81485cdf75e47ca'
@lru_cache(maxsize=1)
def load():
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from peft import PeftModel
    torch.set_num_threads(4)
    base=os.environ['MP3_BASE_MODEL']; adapter=os.environ.get('MP3_ADAPTER_DIR')
    device=os.environ.get('MP3_MODEL_DEVICE','cpu')
    dtype=torch.float32 if device=='cpu' else (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    tok=AutoTokenizer.from_pretrained(base,local_files_only=True,trust_remote_code=False)
    net=AutoModelForCausalLM.from_pretrained(base,local_files_only=True,trust_remote_code=False,use_safetensors=True,torch_dtype=dtype)
    if adapter:net=PeftModel.from_pretrained(net,adapter,is_trainable=False,local_files_only=True,use_safetensors=True)
    net.to(device);net.eval()
    count=sum(p.numel() for p in net.parameters());assert count<=1000000000
    aid=None
    if adapter:aid=hashlib.sha256((Path(adapter)/'adapter_model.safetensors').read_bytes()).hexdigest()
    return tok,net,device,aid,count
def generate_text(obs,context,attempt,purpose,max_tokens):
    import torch
    tok,net,device,aid,count=load()
    pref=tok.apply_chat_template(context,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    inputs=tok(pref,return_tensors='pt',add_special_tokens=False).to(device)
    if inputs.input_ids.shape[-1]>4096:return None
    with torch.inference_mode():
        gen=net.generate(**inputs,max_new_tokens=max_tokens,do_sample=False,use_cache=True,pad_token_id=tok.eos_token_id)
    result=gen[0,inputs.input_ids.shape[1]:];raw=tok.decode(result,skip_special_tokens=True)
    rec={'task':obs['task']['id'],'attempt':attempt+1,'purpose':purpose,'prompt':pref,'text':raw,'input_tokens':inputs.input_ids.shape[1],
         'output_tokens':len(result),'repo':'Qwen/Qwen3-0.6B','revision':REV,'adapter_sha256':aid,'parameters':count}
    logfile=Path(os.environ.get('MP3_MODEL_LOG','outputs/model-calls.jsonl'))
    logfile.parent.mkdir(parents=True,exist_ok=True)
    with logfile.open('a',encoding='utf8') as out:out.write(json.dumps(rec,ensure_ascii=False)+'\n')
    return raw
def completion(obs,schema,attempt):
    import torch
    tok,net,device,aid,count=load()
    context=messages(obs,schema)
    if attempt:
        recent=next((rec for rec in reversed(obs['history']) if rec['tool']=='check'),None)
        if recent:
            result=recent['observation']
            context[-1]['content']+='\nAnother proposed SQL: '+recent['sql'][:1400]+'\nFeedback: '+str({k:result.get(k) for k in ['error','columns','rows','matches_example']})[:350]+'\nCorrect the remaining error. Output only the corrected SQLite SELECT.'
    raw=generate_text(obs,context,attempt,'repair',240)
    if raw is None:return None
    sql=raw.split('</think>')[-1].strip().removeprefix('\x60\x60\x60sql').removeprefix('\x60\x60\x60').removesuffix('\x60\x60\x60').strip()
    if len(sql.encode())>16000:return None
    return sql if isinstance(analyze(sql)[0],(exp.Select,exp.SetOperation)) else None

class LiveAgent(Controller):
    def __init__(self,config):
        super().__init__(config);self.generated=[];self.attempts=0
    def rank(self,sql,obs,schema,hints):
        rank=super().rank(sql,obs,schema,hints)
        if canonical(sql) in self.generated:rank+=self.config.get('live_bonus',4)
        return rank
    def act(self,obs):
        action=super().act(obs)
        schema=next((r['observation'] for r in obs['history'] if r['tool']=='schema'),None)
        if schema is None:return action
        if obs['remaining']==0:return self.choose(action,obs,schema)

        checked=[r for r in obs['history'] if r['tool']=='check']
        passed=any(r['observation'].get('matches_example') for r in checked)
        if self.attempts==0 or (self.attempts==1 and not passed and obs['remaining']<=2):
            candidate=completion(obs,schema,self.attempts);self.attempts+=1
            if candidate:
                self.generated.append(canonical(candidate))
                if not any(canonical(candidate)==canonical(r['sql']) for r in checked):
                    return {'tool':'check','sql':candidate}
                if action['tool']=='submit':return super().act(obs)
        return self.choose(action,obs,schema)
    def choose(self,action,obs,schema):
        if action['tool']!='submit' or not self.config.get('live_choice'):return action
        from choice_prompt import messages as choice_messages,normalize_sql
        passed=[r['sql'] for r in obs['history'] if r['tool']=='check' and r['observation'].get('matches_example')]
        first=action['sql']
        if first not in passed:return action
        normalized=normalize_sql(first,schema)
        alternatives=[s for s in passed if normalize_sql(s,schema)!=normalized]
        if not alternatives:return action
        hints=next((e['observation'] for e in obs['history'] if e['tool']=='repair_hint'),[])
        second=max(alternatives,key=lambda s:self.rank(s,obs,schema,hints))
        if self.rank(first,obs,schema,hints)-self.rank(second,obs,schema,hints)>self.config.get('choice_margin',12):return action
        def pick(a,b):
            result=generate_text(obs,choice_messages(obs,schema,a,b),self.attempts,'choice',4)
            self.attempts+=1
            letter=(result or '').strip().upper().strip('.')
            return a if letter=='A' else b if letter=='B' else None
        selected=pick(first,second)
        if selected!=second:return action
        if self.config.get('choice_consistency',True) and pick(second,first)!=second:return action
        return {'tool':'submit','sql':second}
def create_agent(checkpoint=None):
    path=Path(checkpoint) if checkpoint else Path(__file__).with_name('live_config.json')
    return LiveAgent(json.loads(path.read_text(encoding='utf8')))

