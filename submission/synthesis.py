"""Compose small relational queries using visible output fields and question literals."""
from collections import defaultdict, deque
from functools import lru_cache
import re
import sqlglot
from sqlglot import exp
from mutations import _desired_labels
STOP=set('the and are from with which what show find all many for number list that their who whose those how get return did has have does some also each than give please there a an in of to is as or by how'.split())
@lru_cache(4096)
def words(s):
    s=re.sub(r'([a-z])([A-Z])',r'\1 \2',s)
    return frozenset(t[:-3]+'y' if t.endswith('ies') else t[:-1] if len(t)>3 and t.endswith('s') and not t.endswith('ss') else t for t in re.findall('[a-z0-9]+',s.lower()) if t not in STOP)
def ident(s): return '"'+s.replace('"','""')+'"'
def field(t,c): return ident(t)+'.'+ident(c)
def literal(s): return "'"+s.replace("'","''")+"'"
def parse(s):
    try: return sqlglot.parse_one(s,read='sqlite')
    except (ValueError,sqlglot.errors.SqlglotError,RecursionError): return None

def model(schema):
    bycol=defaultdict(list); graph=defaultdict(list)
    for t in schema:
        for c in t['columns']: bycol[c['name'].lower()].append((t['name'],c['name']))
        for f in t['foreign_keys']:
            if not f['to']:continue
            graph[t['name'].lower()].append((f['table'].lower(),f['from'],f['to']))
            graph[f['table'].lower()].append((t['name'].lower(),f['to'],f['from']))
    return bycol,graph

def joinpath(tables,graph):
    installed={tables[0].lower()}; sql=ident(tables[0])
    for t in tables[1:]:
        if t.lower() in installed:continue
        queue=deque((s,[]) for s in sorted(installed)); seen=set(installed); found=None
        while queue and found is None:
            at,path=queue.popleft()
            if len(path)>=4:continue
            for nex,frm,to in graph[at]:
                if nex in seen:continue
                seen.add(nex); nxt=path+[(at,nex,frm,to)]
                if nex==t.lower():found=nxt;break
                queue.append((nex,nxt))
        if found is None:return None
        for a,b,c,d in found:
            sql+=' JOIN '+ident(b)+' ON '+field(a,c)+' = '+field(b,d); installed.add(b)
    return sql

OPS={exp.EQ:'=',exp.NEQ:'!=',exp.GT:'>',exp.LT:'<',exp.GTE:'>=',exp.LTE:'<=',exp.Like:'LIKE'}
def generate(obs,schema):
    if not schema:return []
    desired=_desired_labels(obs['example']['columns'])
    if not desired:return []
    question=obs['task']['question']; q=question.lower(); qw=words(question)
    hints=next((e['observation'] for e in obs['history'] if e['tool']=='repair_hint'),[])
    sources=list(dict.fromkeys(hints+[obs['issue_sql']]))[:5]
    cols,graph=model(schema)
    byname={t['name'].lower():t for t in schema}
    unique=bool(re.search(r'\b(distinct|different|unique)\b',q))
    complexq=re.search(r'\b(each|every|both|either|least|most|than|maximum|minimum|highest|lowest|top|ordered|descending|ascending|between|never|without)\b',q)
    out={}
    for idx,source in enumerate(sources):
        tree=parse(source)
        if tree is None:continue
        tables=[t.name.lower() for t in tree.find_all(exp.Table)]
        aliases={t.alias_or_name.lower():t.name.lower() for t in tree.find_all(exp.Table)}
        refs=defaultdict(set)
        for c in tree.find_all(exp.Column):
            if c.table:refs[c.name.lower()].add(aliases.get(c.table.lower(),''))
        def ts(t):return 1.5*len(words(t)&qw)+1.5*(t.lower() in tables)+.7*(bool(tables) and t.lower()==tables[0])
        variants=[([],[],0.)]
        for e in desired:
            cc=list(e.find_all(exp.Column))
            if not cc or all(c.is_star for c in cc):
                for p,_,_s in variants:p.append(e.sql(dialect='sqlite'))
                continue
            nxt=[]
            for p,base,score in variants:
                name=cc[0].name.lower()
                if any(c.name.lower()!=name for c in cc):continue
                for t,c in sorted(cols.get(name,[]),key=lambda x:-ts(x[0]))[:4]:
                    node=e.copy()
                    for old in list(node.find_all(exp.Column)):
                        repl=exp.column(c,table=t,quoted=True)
                        if old is node:node=repl
                        else:old.replace(repl)
                    nxt.append((p+[node.sql(dialect='sqlite')],list(dict.fromkeys(base+[t])),score+ts(t)+.8*(t.lower() in refs[name])+1.8*(t in base)))
            variants=sorted(nxt,key=lambda x:-x[2])[:4]
        conditions=[]
        for v in tree.find_all(exp.Predicate):
            if type(v) in OPS and isinstance(v.this,exp.Column) and isinstance(v.expression,exp.Literal):
                conditions.append((v.this.name.lower(),OPS[type(v)],v.expression.this,v.expression.is_string))
        quoted=re.findall(r'"([^"\n]{1,70})"',question)+re.findall(r"(?<!\w)'([^'\n]{1,70})'",question)
        capital=re.findall(r"\b[A-Z][\w'-]*(?: [A-Z][\w'-]*)*",question)
        mentioned=list(dict.fromkeys(quoted+[s for s in capital if s!=question.split(' ')[0] and words(s)]+[v.strip('%') for _,_,v,st in conditions if st and v.strip('%').lower() in q]))
        for projs,projtabs,projscore in variants:
            bases=[projtabs] if projtabs else [[t['name']] for t in sorted(schema,key=lambda t:-ts(t['name']))[:3]]
            for base in bases:
                bonus=min(2.,projscore*.18)+.45*(idx==0)
                def add(score,preds=(),distinct=unique):
                    tab=list(dict.fromkeys(base+[p[1] for p in preds]))
                    path=joinpath(tab,graph)
                    if not path:return
                    s='SELECT '+('DISTINCT ' if distinct else '')+', '.join(projs)+' FROM '+path
                    if preds:s+=' WHERE '+(' OR ' if ' or ' in q else ' AND ').join(p[2] for p in preds)
                    out[s]=max(out.get(s,0),score+bonus)
                if not conditions and not mentioned:
                    add(95 if not complexq and len(tables)>len(base) else 71)
                    if not unique:add(73,distinct=True)
                pool=[]
                for c,op,v,st in conditions:
                    for t,cn in cols[c]:
                        phr=v.strip('%').lower()
                        if not phr:continue
                        grounded=phr in q
                        sc=83+4*grounded+1.8*(t in base)+2*(t.lower() in refs[c])+min(2,ts(t)/2)
                        pred=field(t,cn)+' '+op+' '+(literal(v) if st else v)
                        pool.append((sc,t,pred,phr))
                        if st and op=='=' and grounded and any(ch.isalpha() for ch in v):
                            pool.append((sc+.8,t,pred+' COLLATE NOCASE',phr))
                            if len(phr)>2:pool.append((sc-2,t,field(t,cn)+' LIKE '+literal('%'+v+'%'),phr))
                for v in mentioned[:7]:
                    pos=q.find(v.lower()); prefix=question[max(0,pos-36):pos]
                    if pos<0:continue
                    pw=words(prefix); tail=words(' '.join(prefix.split()[-3:]))
                    for t in schema:
                        tn=t['name']
                        for c in t['columns']:
                            if any(x in c['type'].lower() for x in ['int','real','float','numeric','double','blob']):continue
                            cn=c['name']; cw=words(cn); overlap=cw&pw
                            namecue='name' in cw and bool(words(tn)&pw or {'named','called'}&pw)
                            if not overlap and not namecue and not (tn in base and 'name' in cw):continue
                            sc=79+3*len(overlap)+4*namecue+4*bool((cw|words(tn))&tail)+1.8*(tn in base)+.8*(tn.lower() in tables)
                            pool.append((sc,tn,field(tn,cn)+' = '+literal(v)+' COLLATE NOCASE',v.lower()))
                pool.sort(reverse=True)
                for x in pool[:12]:add(x[0]-2*(len(conditions)>1),[x])
                for i,x in enumerate(pool[:9]):
                    for y in pool[:i]:
                        if x[3]!=y[3]:add((x[0]+y[0])/2+2,[x,y])
    return sorted(((z,s) for s,z in out.items()),reverse=True)[:40]

