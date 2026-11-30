# Portable path adaptation; original algorithm retained.
"""Fit multi-label regularized logistic regression on the 480 training SQL programs."""
import collections
import json
import sys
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
from clause_prior import features, structure, NAMES

def read(name):
    return [json.loads(line) for line in (data_dir/name).read_text(encoding="utf8").splitlines()]
memory={m["id"]:m["gold_sql"] for m in read("train_memory.jsonl")}
rows=read("train.jsonl")
sets=[features(r["question"],r["ordered"],r["example"]["columns"],r["example"]["row_count"]) for r in rows]
target=[structure(memory[r["id"]]) for r in rows]
rows,sets,target=zip(*[(r,f,y) for r,f,y in zip(rows,sets,target) if y is not None])
counts=collections.Counter(t for f in sets for t in f)
keys=sorted(k for k,n in counts.items() if n>=3 and k!="bias")
X=np.array([[float(k in f) for k in keys] for f in sets])
Y=np.array(target)
def fit(mask):
    x,y=X[mask],Y[mask]
    base=np.log((y.sum(0)+1)/(1+len(y)-y.sum(0)))
    w=np.zeros((len(keys),Y.shape[1]))
    m=v=0.
    for step in range(1,251):
        delta=1/(1+np.exp(-np.clip(x@w+base,-25,25)))-y
        g=(x.T@delta+3*w)/len(y)
        base-=.3*delta.mean(0)
        m=.9*m+.1*g
        v=.99*v+.01*g**2
        w-=.045*(m/(1-.9**step))/(np.sqrt(v/(1-.99**step))+1e-7)
    return w,base
import hashlib
fold=np.array([int(hashlib.sha256(r["db_id"].encode()).hexdigest()[:8],16)%5 for r in rows])
pred=np.zeros_like(Y)
raw=np.zeros(Y.shape,dtype=float)
for i in range(5):
    w,b=fit(fold!=i)
    raw[fold==i]=X[fold==i]@w+b
    pred[fold==i]=(raw[fold==i]>0)
(root/'experiments/clauses_training_oof.json').write_text(json.dumps({r['id']:np.round(v,4).tolist() for r,v in zip(rows,raw)}),encoding='utf8')
for j,k in enumerate(NAMES):
    if j in (1,3,4,5,6,7,8):print(k,"correct",int((Y[:,j]==pred[:,j]).sum()),"/",len(Y),"positive",int(Y[:,j].sum()),"recall",round((Y[:,j]*pred[:,j]).sum()/max(1,Y[:,j].sum()),2))
w,b=fit(np.ones(len(Y),dtype=bool))
r=lambda a:np.round(a,5).tolist()
(root/"submission/clause_model.json").write_text(json.dumps({"offset":r(b),"weights":{k:r(v) for k,v in zip(keys,w)}},separators=(",",":")),encoding="utf8")

