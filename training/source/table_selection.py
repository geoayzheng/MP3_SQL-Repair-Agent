"""Learn whether a relation is needed from question words, output columns and draft evidence."""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import json
import re
from sqlglot import exp
from mutations import _desired_labels
from synthesis import parse,words

@lru_cache(4096)
def source(sql):
    t=parse(sql)
    if t is None:return set(),set(),set(),set()
    ordered=list(t.find_all(exp.Table))
    tables={n.name.lower() for n in ordered}
    aliases={n.alias_or_name.lower():n.name.lower() for n in ordered}
    head={ordered[0].name.lower()} if ordered else set()
    projection=set()
    where=set()
    for s in t.find_all(exp.Select):
        for p in s.expressions:
            for c in p.find_all(exp.Column):
                if c.table and c.table.lower() in aliases:projection.add(aliases[c.table.lower()])
        w=s.args.get("where")
        if w:
            for c in w.find_all(exp.Column):
                if c.table and c.table.lower() in aliases:where.add(aliases[c.table.lower()])
    return tables,head,projection,where

def features(obs,schema):
    q=obs["task"]["question"].lower()
    qw=words(q)
    labels=_desired_labels(obs["example"]["columns"]) or []
    names={c.name.lower() for l in labels for c in l.find_all(exp.Column) if not c.is_star}
    hints=next((e["observation"] for e in obs["history"] if e["tool"]=="repair_hint"),[])
    sources=[source(s) for s in [obs["issue_sql"],*dict.fromkeys(hints)]]
    freq=defaultdict(int)
    byname={t["name"].lower():t for t in schema}
    for t in schema:
        for c in t["columns"]:freq[c["name"].lower()]+=1
    edges={t:set() for t in byname}
    for name,t in byname.items():
        for f in t["foreign_keys"]:
            other=f["table"].lower()
            if other in edges:edges[name].add(other);edges[other].add(name)
    fits={n:len(words(n)&qw)/max(1,len(words(n))) for n in byname}
    output={}
    anyname=bool(names);hascount=any(l.find(exp.Count) for l in labels)
    for name,table in byname.items():
        cols=[c["name"].lower() for c in table["columns"]]
        tw=words(name);hits=names.intersection(cols)
        matched_fields=[len(words(c)&qw)/max(len(words(c)),1) for c in cols]
        top_fields=[v for v in matched_fields if v>=.95]
        share=[sum(name in s[k] for s in sources)/len(sources) for k in range(4)]
        draft=[name in sources[0][k] for k in range(4)]
        other=set(byname)-{name}
        neighbors=edges[name]
        missing=set().union(*(s[0] for s in sources))-neighbors-{name}
        fk=table["foreign_keys"]
        fpart=[c["name"].lower() for c in table["columns"] if c.get("pk")]
        lexical=bool(tw&qw)
        hfit=max((fits[n] for n in other),default=0.)
        explicit=bool(tw) and tw.issubset(qw)
        norm=lambda s:re.sub(r"[^a-z0-9]","",s)
        output[name]=[float(x) for x in (
            explicit,lexical,len(tw&qw),fits[name],fits[name]-hfit,norm(name) in norm(q),
            bool(hits),len(hits),len(hits)/max(1,len(names)),sum(1/freq[c] for c in hits),any(freq[c]==1 for c in hits),
            len(top_fields),max(matched_fields,default=0),sum(matched_fields)/max(1,len(cols)),
            len(fk),len(neighbors),len(cols)/10,len(schema)/10,len(tw),float(len(fk)>=2 and len(cols)<=len(fk)+2),
            len(names),hascount,anyname,obs["ordered"],bool(re.search(r"\b(each|per|every)\b",q)), len(sources),
            *draft,*share,
            max((fits[n] for n in neighbors),default=0.),sum(n in sources[0][0] for n in neighbors),
            len(missing),sum(n in sources[0][0] for n in other),sum(name in s[0] and len(s[0])==1 for s in sources)/len(sources),
            sum(c in hits for c in fpart),max((1/freq[c] for c in hits),default=0),len(qw)/10,
            lexical and hascount,explicit and not hits,share[0]*fits[name],share[0]*bool(hits),len(hits) and not share[0])]
    return output

@lru_cache(1)
def model():
    return json.loads(Path(__file__).with_name("table_model.json").read_text(encoding="utf8"))

def logits(obs,schema):
    m=model()
    def pred(f):
        val=m["bias"]
        for tree in m["trees"]:
            n=tree
            while len(n)>1:
                k,cut,left,right=n
                n=left if f[k]<=cut else right
            val+=n[0]
        return min(5,max(-5,val))
    return {name:pred(f) for name,f in features(obs,schema).items()}

def score(sql,probs):
    selected=source(sql)[0]
    return sum(probs.get(t,-5.) for t in selected)

