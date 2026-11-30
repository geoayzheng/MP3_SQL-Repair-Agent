"""A conservative key for avoiding duplicate relational plans in one episode."""
import re
from functools import lru_cache
from sqlglot import exp
from synthesis import parse

def plan_key(sql,schema):
    if not schema:return None
    tree=parse(sql)
    if not isinstance(tree,exp.Select) or tree.args.get('with') or len(list(tree.find_all(exp.Select)))!=1:return None
    sources=list(tree.find_all(exp.Table))
    aliases={t.alias_or_name.lower():t.name.lower() for t in sources}
    if len(set(aliases.values()))!=len(sources) or not sources:return None
    byname={t['name'].lower():{c['name'].lower() for c in t['columns']} for t in schema}
    if any(t.name.lower() not in byname for t in sources):return None
    projaliases={x.alias.lower():x.this for x in tree.expressions if isinstance(x,exp.Alias)}
    for col in list(tree.find_all(exp.Column)):
        if col.table:continue
        if col.name.lower() in projaliases and col.find_ancestor(exp.Order,exp.Having,exp.Group):
            col.replace(projaliases[col.name.lower()].copy())
    for col in tree.find_all(exp.Column):
        if col.is_star:continue
        tag=col.table.lower()
        if tag and tag in aliases:col.set('table',exp.to_identifier(aliases[tag]))
        elif not tag:
            owners=[t for t in aliases.values() if col.name.lower() in byname.get(t,set())]
            if len(owners)==1:col.set('table',exp.to_identifier(owners[0]))
    for table in sources:table.set('alias',None)
    tree.set('expressions',[x.this.copy() if isinstance(x,exp.Alias) else x.copy() for x in tree.expressions])
    for i in tree.find_all(exp.Identifier):
        if re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*',i.name) and not (i.find_ancestor(exp.Column) is not None and not i.find_ancestor(exp.Column).table):
            i.set('quoted',False)
    for eq in tree.find_all(exp.EQ):
        if isinstance(eq.this,exp.Column) and isinstance(eq.expression,exp.Column) and eq.this.sql().lower()>eq.expression.sql().lower():
            a,b=eq.this.copy(),eq.expression.copy();eq.set('this',b);eq.set('expression',a)
    joins=tree.args.get('joins') or []
    if joins and all(isinstance(j.this,exp.Table) and not j.args.get('side') and j.args.get('on') is not None
                    and j.args.get('kind','') in ('','INNER') for j in joins) and not any(x.is_star for x in tree.expressions):
        conditions=[j.args['on'].sql(dialect='sqlite',normalize=True) for j in joins]
        tree.set('joins',None);tree.set('from',None);tree.set('from_',None)
        return (tree.sql(dialect='sqlite',normalize=True),tuple(sorted(aliases.values())),tuple(sorted(conditions)))
    return tree.sql(dialect='sqlite',normalize=True)

