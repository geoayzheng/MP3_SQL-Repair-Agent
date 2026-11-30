"""Estimate effects of projection edits from completed ordinary checks."""
from collections import Counter
from functools import lru_cache
import json
from sqlglot import exp
from synthesis import parse

@lru_cache(4096)
def shape(sql):
    tree=parse(sql)
    if not isinstance(tree,exp.Select):return None
    aliases={t.alias_or_name.lower():t.name.lower() for t in tree.find_all(exp.Table)}
    if len(set(aliases.values()))!=len(aliases):return None
    single=next(iter(aliases.values())) if len(aliases)==1 else None
    if tree.args.get('group') or tree.find(exp.AggFunc) or tree.find(exp.Window) or tree.find(exp.Subquery):return None
    # Remove superficial aliases/quoting from the structure, preserving literals.
    for c in tree.find_all(exp.Column):
        if c.table and c.table.lower() in aliases:c.set('table',exp.to_identifier(aliases[c.table.lower()]))
        elif not c.table and single:c.set('table',exp.to_identifier(single))
    for t in tree.find_all(exp.Table):t.set('alias',None)
    for i in tree.find_all(exp.Identifier):i.set('quoted',False)
    fields=tuple((p.this if isinstance(p,exp.Alias) else p).sql(dialect='sqlite',normalize=True) for p in tree.expressions)
    distinct=bool(tree.args.get('distinct'))
    if tree.args.get('order') or tree.args.get('limit'):return None
    tree.set('distinct',None);tree.set('expressions',[exp.Star()])
    return tree.sql(dialect='sqlite',normalize=True),fields,distinct
def rowskey(rows,ordered):
    vals=[json.dumps(row,sort_keys=True,ensure_ascii=True) for row in rows]
    return vals if ordered else sorted(vals)
def evidence(sql,checks,obs):
    new=shape(sql)
    if not new:return 0.
    example=obs['example']; target=example['row_count']; evidence=0.
    for record in checks:
        result=record['observation']
        if not result.get('ok'):continue
        old=shape(record['sql'])
        if not old or old[0]!=new[0]:continue
        n=result['row_count']
        if not old[2] and (n<target or (not new[2] and n!=target)):return -200.
        if old[2] and not new[2] and n>target:return -200.
        if not result['truncated'] and not example['truncated'] and not old[2] and all(f in old[1] for f in new[1]):
            index=[old[1].index(f) for f in new[1]]
            rows=[tuple(r[k] for k in index) for r in result['rows'] if len(r)>max(index,default=-1)]
            if new[2]:rows=list(dict.fromkeys(rows))
            if rowskey(rows,obs['ordered'])==rowskey(example['rows'],obs['ordered']):evidence=20.
            elif not obs['ordered']:return -200.
    return evidence

