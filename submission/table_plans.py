"""Rebuild the outer FROM graph using TRAIN-estimated relation membership."""
import itertools
from sqlglot import exp
from mutations import _desired_labels
from synthesis import words,parse
from schema_repairs import Graph
from table_selection import source

def generate_with_logits(obs,schema,probs):
    if not probs:return []
    graph=Graph(schema)
    q=obs["task"]["question"];qw=words(q)
    hints=next((e["observation"] for e in obs["history"] if e["tool"]=="repair_hint"),[])
    good=[e["sql"] for e in obs["history"] if e["tool"]=="check" and e["observation"].get("ok")]
    sources=list(dict.fromkeys([*hints,obs["issue_sql"],*reversed(good)]))[:8]
    desired=_desired_labels(obs["example"]["columns"])
    if not desired:return []
    sortedtab=sorted(probs,key=lambda n:(-probs[n],n))[:6]
    sets={}
    def install(names):
        names=frozenset(names)
        if not names or len(names)>5:return
        raw=sum(probs[t] for t in names)
        sets[names]=raw
    # Enumerate the uncertain boundary of the predicted set, not arbitrary SQL.
    hi={t for t in sortedtab if probs[t]>1.3}
    uncertain=[t for t in sortedtab if -2.2<probs[t]<=1.3][:4]
    for bits in itertools.product((False,True),repeat=len(uncertain)):
        install(hi|{t for t,b in zip(uncertain,bits) if b})
    install(sortedtab[:1])
    if not sets:return []
    top=max(sets.values())
    plan_sets=sorted(sets,key=lambda s:(-sets[s],sorted(s)))[:5]
    proposals={}
    def add(t,p):
        sql=t.sql(dialect="sqlite")
        if len(sql.encode())<=16000:proposals[sql]=max(proposals.get(sql,0),p)
    for selected in plan_sets:
        value=sets[selected]-top
        names=sorted(selected,key=lambda t:(-probs[t],t))
        root=names[0]; installed={root}; joins=[]
        for target in names[1:]:
            path,cost=graph.path(installed,target)
            if path is None or cost>5:break
            for left,lc,right,rc,w in path:
                if right in installed:continue
                joins.append(exp.Join(this=exp.Table(this=exp.to_identifier(graph.name(right),quoted=True)),
                    on=exp.EQ(this=exp.column(graph.column(left,lc),table=graph.name(left),quoted=True),
                              expression=exp.column(graph.column(right,rc),table=graph.name(right),quoted=True))))
                installed.add(right)
        if not selected.issubset(installed):continue
        for idx,s in enumerate(sources):
            tree=parse(s)
            if not isinstance(tree,exp.Select) or len(list(tree.find_all(exp.Select)))!=1:continue
            froms=list(tree.find_all(exp.Table))
            if len({t.name.lower() for t in froms})!=len(froms):continue
            old={t.alias_or_name.lower():t.name.lower() for t in froms}
            if set(old.values())==installed:continue
            explicit={p.alias.lower():p.this for p in tree.expressions if isinstance(p,exp.Alias)}
            source_columns={}
            for c in tree.find_all(exp.Column):
                owner=old.get(c.table.lower())
                if owner in installed:source_columns.setdefault(c.name.lower(),owner)
            def remap(node,projection=False):
                node=node.copy()
                for c in list(node.find_all(exp.Column)):
                    if c.is_star:continue
                    field=c.name.lower();qual=c.table.lower()
                    if not qual and field in explicit and not projection:
                        expanded=remap(explicit[field],True)
                        if expanded is None:return None
                        if c is node:node=expanded
                        else:c.replace(expanded)
                        continue
                    owners=[t for t in installed if field in graph.columns[t]]
                    if not owners:return None
                    src=old.get(qual) or source_columns.get(field)
                    owner=max(sorted(owners),key=lambda t:3*(src==t)+1.1*len(words(t)&qw)+.3*probs[t])
                    col=exp.column(graph.column(owner,field),table=graph.name(owner),quoted=True)
                    if c is node:node=col
                    else:c.replace(col)
                return node
            projected=[remap(e,True) for e in desired]
            if any(e is None for e in projected):continue
            t=exp.select(*projected).from_(exp.Table(this=exp.to_identifier(graph.name(root),quoted=True)))
            t.set("joins",[j.copy() for j in joins])
            if tree.args.get("distinct"):t.set("distinct",exp.Distinct())
            mapped={k:remap(tree.args[k]) for k in ("where","group","order","having","limit") if tree.args.get(k)}
            missing=[k for k,v in mapped.items() if v is None]
            for k,v in mapped.items():
                if v is not None:t.set(k,v)
            if t.args.get("having") and not t.args.get("group") and not any(e.find(exp.AggFunc) for e in projected):continue
            # A join graph sometimes acts only as a filter on membership. Keep
            # high-confidence event/bridge tables even when none project fields.
            bonus=2*(installed==selected)+2.5*(not missing)+.5*(idx<2)
            add(t,98+value+bonus)
    return sorted(((v,s) for s,v in proposals.items()),reverse=True)[:22]

