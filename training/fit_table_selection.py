# Portable path adaptation; original algorithm retained.
"""Fit relation inclusion on TRAIN gold SQL and original draft/hint observations."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--course-root',type=Path,required=True)
parser.add_argument('--out',type=Path,required=True)
args=parser.parse_args()
root=args.out.resolve();data_dir=args.course_root.resolve()/'mp3_sql/data'
(root/'submission').mkdir(parents=True,exist_ok=True)
(root/'experiments').mkdir(parents=True,exist_ok=True)
sys.path[:0]=[str(Path(__file__).resolve().parent/'source'),str(args.course_root.resolve())]

sys.path[:0]=[str(root/"submission"),str(root/"deps"),str(root)]
from table_selection import features,source
from mp3_sql.common import load_bank,read_jsonl
from mp3_sql.environment import Tools
rows,manifest,folder=load_bank("train",data_dir)
api=Tools(folder,manifest)
memory={r["id"]:r["gold_sql"] for r in read_jsonl(folder/"train_memory.jsonl")}
vectors=[];labels=[];groups=[];folds=[];drafts=[];table_names=[]
for i,r in enumerate(rows):
    schema=api.schema(r);hs=api.repair_hint(r)
    obs={"task":{"question":r["question"]},"issue_sql":r["issue_sql"],"example":r["example"],"ordered":r["ordered"],"history":[{"tool":"repair_hint","observation":hs}]}
    y=source(memory[r["id"]])[0]
    fold=int(hashlib.sha256(r["db_id"].encode()).hexdigest()[:8],16)%5
    for name,vals in features(obs,schema).items():
        groups.append(i);folds.append(fold);vectors.append(vals);labels.append(name in y)
        drafts.append(name in source(r["issue_sql"])[0]);table_names.append(name)
X=np.array(vectors);Y=np.array(labels,dtype=float);folds=np.array(folds);groups=np.array(groups)
def fit(train):
    x=X[train];y=Y[train]
    base=np.log((y.sum()+1)/(len(y)-y.sum()+1));pred=np.full(len(y),base);trees=[]
    cuts=[]
    for j in range(x.shape[1]):
        u=np.unique(x[:,j])
        if len(u)>14:u=np.unique(np.quantile(x[:,j],np.linspace(0,1,14)))
        cuts.extend((j,float((a+b)/2)) for a,b in zip(u,u[1:]))
    masks=np.array([x[:,j]<=c for j,c in cuts],dtype=np.int8)
    def build(ii,depth):
        g,h=grad[ii],hess[ii]
        gs,hs=g.sum(),h.sum()
        v=float(.12*max(-2.,min(2.,gs/(hs+2))))
        if not depth or len(ii)<24:return [v],np.full(len(ii),v)
        m=masks[:,ii]
        a=m@g;b=m@h;c=gs-a;d=hs-b
        gain=a*a/(b+2)+c*c/(d+2)-gs*gs/(hs+2)
        gain[(b<1.5)|(d<1.5)]=-1
        k=int(gain.argmax())
        if gain[k]<.1:return [v],np.full(len(ii),v)
        left=m[k].astype(bool)
        l,lv=build(ii[left],depth-1);r,rv=build(ii[~left],depth-1)
        change=np.empty_like(g);change[left]=lv;change[~left]=rv
        return [*cuts[k],l,r],change
    for _ in range(55):
        prob=1/(1+np.exp(-pred));grad=y-prob;hess=prob*(1-prob)
        t,u=build(np.arange(len(y)),3);pred+=u;trees.append(t)
    return {"bias":base,"trees":trees}
def pred(model,x):
    out=np.full(len(x),model["bias"])
    for t in model["trees"]:
        for i,f in enumerate(x):
            n=t
            while len(n)>1:n=n[2] if f[n[0]]<=n[1] else n[3]
            out[i]+=n[0]
    return out
oof=np.zeros(len(Y))
for k in range(5):oof[folds==k]=pred(fit(folds!=k),X[folds==k])
records={r['id']:{} for r in rows}
for g,t,score in zip(groups,table_names,oof):records[rows[g]['id']][t]=round(float(score),4)
(root/'experiments/table_training_oof.json').write_text(json.dumps(records),encoding='utf8')
for p,name in [(np.array(drafts),"draft"),(oof>0,"model")]:
    print(name,"exact table sets",sum(np.all(p[groups==j]==Y[groups==j]) for j in range(len(rows))),"/",len(rows),"F1",2*(p*Y).sum()/(p.sum()+Y.sum()),flush=True)
m=fit(np.ones(len(Y),dtype=bool))
(root/"submission/table_model.json").write_text(json.dumps(m,separators=(",",":")),encoding="utf8")

