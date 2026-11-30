"""Learn only on train. Each proposal goes through a real, budgeted official
episode. Official score_document supplies the three-instance training label.
"""
import sys,json,random,collections,concurrent.futures,importlib
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'deps'),str(root/'submission'),str(root)]
from mp3_sql.common import load_bank,PROTOCOL,BUDGET,digest
from mp3_sql.environment import Episode,Tools
from mp3_sql.score import load_cases,score_document
from controller import Controller,canonical
from mutations import generate_candidates
from ranking import structural_candidates
from semantic_repairs import generate as sem
from synthesis import generate as syn
from schema_repairs import generate as sch

rows,manifest,folder=load_bank('train',root/'mp3_sql/data')
cases,where=load_cases('train',folder)
cache={}; tools=Tools(folder,manifest,cache=cache)
rng=random.Random(77)
def run(row):
    base=Episode(row,tools)
    draft=row['issue_sql']; base.step({'tool':'check','sql':draft}); base.step({'tool':'repair_hint'});base.step({'tool':'schema'})
    hints=base.trace[1]['observation']; schema=base.trace[2]['observation']
    base_used={draft}
    for h in hints:
        if h not in base_used and base.remaining>=2:
            base.step({'tool':'check','sql':h}); base_used.add(h)
    obs=base.observation()
    opts=[]
    for c in generate_candidates(obs,schema):opts.append((c['priority'],c['sql']))
    opts+=sem(obs,schema)+syn(obs,schema)+sch(obs,schema)
    seen={}; ordered=list(dict.fromkeys([draft]+hints))
    cover=collections.Counter()
    for p,s in sorted(opts,reverse=True):
        if len(ordered)>=18:break
        cs=canonical(s)
        if cs in seen:continue
        seen[cs]=True
        if s not in ordered:ordered.append(s)
    preds=[]
    for sql in ordered:
        ep=Episode(row,tools)
        for ev in base.trace:
            if ev['tool']=='check' and ev['sql'] not in (draft,sql):continue
            ep.step({k:v for k,v in ev.items() if k!='observation'})
        tested={e.get('sql') for e in ep.trace if e['tool']=='check'}
        if sql not in tested:ep.step({'tool':'check','sql':sql})
        ep.step({'tool':'submit','sql':sql})
        preds.append({'id':row['id'],'sql':sql,'trace':ep.trace,'tool_calls':8-ep.remaining})
    return preds
def main():
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        bank=list(pool.map(run,rows))
    print('training proposals',sum(map(len,bank)),flush=True)
    out=open(root/'experiments/train_labels.jsonl','w',encoding='utf8')
    doc={'protocol':PROTOCOL,'budget':BUDGET,'bank_sha256':cases['bank_sha256'],'manifest_sha256':digest(folder/'manifest.json')}
    for i in range(max(map(len,bank))):
        preds=[v[i] if i<len(v) else v[0] for v in bank]
        score=score_document({**doc,'predictions':preds},rows,manifest,folder,cases,where,cache=cache)
        for v,p,s in zip(bank,preds,score['per_question']):
            if i>=len(v):continue
            public=next(e['observation']['matches_example'] for e in p['trace'] if e['tool']=='check' and e['sql']==p['sql'])
            out.write(json.dumps([p['id'],p['sql'],public,s['passed']])+'\n')
        out.flush();print('completed train scorer pass',i+1,flush=True)
    out.close()
if __name__=='__main__':main()
