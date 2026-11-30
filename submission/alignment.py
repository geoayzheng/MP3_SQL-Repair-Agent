"""Compare observable question constraints with the outer query structure."""
import re
from sqlglot import exp
from synthesis import parse,words
from ranking import structural_candidates
def _clauses(tree):
    return [(node,node.this) for node in tree.find_all(exp.Where)]
def obligations(obs,sql):
    t=parse(sql)
    if t is None:return -10
    q=obs['task']['question'].lower()
    score=0.
    if obs.get('ordered'):
        if not t.args.get('order') and not t.find(exp.Order):score-=6.
    elif t.args.get('order') and t.args.get('limit'):
        score-=2.8
    if not isinstance(t,exp.Select):return score
    question_nums=set(re.findall(r'\b\d+(?:\.\d+)?\b',q))
    nums={x.this for x in t.find_all(exp.Literal) if not x.is_string}
    text=[x.this.lower().strip('% ') for x in t.find_all(exp.Literal) if x.is_string]
    quoted=re.findall(r'"([^"]+)"',q)+re.findall(r"(?<!\w)'([^']+)'",q)
    score-=2.3*sum(not any(v in x or x in v for x in text if x) for v in quoted)
    exempt={'1','0','2','100'} if 'percent' in q else {'1','0'}
    score-=1.7*len((question_nums-exempt)-(nums|set(text)))
    where=t.args.get('where')
    if where:
        for term in where.this.flatten() if isinstance(where.this,exp.And) else [where.this]:
            if isinstance(term,exp.EQ) and isinstance(term.expression,exp.Literal) and term.expression.is_string:
                v=term.expression.this.lower()
                if len(v)>3 and v not in q and not any(w in q for w in words(v)):
                    score-=1.5
    if re.search(r'\b(each|every|per)\b',q) and t.find(exp.AggFunc) and not t.args.get('group') and not t.find(exp.Subquery):score-=2.
    if re.search(r'\b(most|least|fewest|greatest|largest|highest|smallest|lowest)\s+(?:number of|common|frequent)',q):
        if not t.find(exp.Count):score-=3
    if re.search(r'\b(total|sum)\b',q) and 'count(' not in ' '.join(obs['example']['columns']).lower() and t.find(exp.Count) and not t.find(exp.Sum):score-=.8
    if re.search(r'\b(both|intersect)\b',q) and isinstance(t,exp.Intersect):score+=1.
    # The requested ordered display, including direction, is observable.
    order=t.args.get('order')
    if order and order.expressions:
        desc=bool(order.expressions[0].args.get('desc'))
        if ('descending' in q or 'decreasing' in q) and not desc:score-=2.5
        if ('ascending' in q or 'increasing' in q or 'alphabetical' in q) and desc:score-=2.5
    return score

def generate(obs,schema):
    q=obs['task']['question'].lower()
    hints=next((e['observation'] for e in obs['history'] if e['tool']=='repair_hint'),[])
    src=list(dict.fromkeys(hints+[obs['issue_sql']]))
    out={}
    def add(p,t):
        sql=t.sql(dialect='sqlite')
        out[sql]=max(p,out.get(sql,0))
    for s in src:
        t=parse(s)
        if not isinstance(t,exp.Select):continue
        has_order=t.args.get('order'); has_limit=t.args.get('limit')
        if has_order:
            if not obs['ordered'] and not has_limit:
                v=t.copy();v.set('order',None);add(91,v)
            if has_order.expressions:
                v=t.copy();a=v.args['order'].expressions[0]
                a.set('desc',not a.args.get('desc'));add(83 if obs['ordered'] else 64,v)
        if obs['ordered'] and not has_order:
            chosen=next((c for c in t.expressions if words(c.sql()) & words(q.split('order')[-1])),t.expressions[0])
            down=bool(re.search(r'\b(descending|decreasing|most|greatest|largest|highest|newest|latest)\b',q))
            v=t.copy(); v=v.order_by(exp.Ordered(this=(chosen.this if isinstance(chosen,exp.Alias) else chosen).copy(),desc=down))
            add(91,v)
        where=t.args.get('where')
        if not where:continue
        terms=list(where.this.flatten()) if isinstance(where.this,exp.And) else [where.this]
        for i,term in enumerate(terms):
            if not isinstance(term,(exp.EQ,exp.NEQ,exp.Is,exp.GT,exp.LT,exp.Like,exp.Not)):continue
            # Remove a selective predicate that has no textual grounding.
            vals=[v.this.lower().strip('%') for v in term.find_all(exp.Literal)]
            grounded=any(v and v in q for v in vals)
            other=[n.copy() for j,n in enumerate(terms) if j!=i]
            v=t.copy()
            if other:
                cond=other[0]
                for o in other[1:]:cond=exp.and_(cond,o)
                v.set('where',exp.Where(this=cond))
            else:v.set('where',None)
            add(82 if grounded else 93 if len(terms)>1 else 81,v)
            # Scalar comparison to a single-row maximum/minimum can be expressed
            # with an ordered LIMIT, and preserves the question's order metadata.
            if isinstance(term,exp.EQ) and isinstance(term.expression,exp.Subquery):
                sel=term.expression.this
                if isinstance(sel,exp.Select) and len(sel.expressions)==1 and isinstance(sel.expressions[0],(exp.Max,exp.Min)) and obs['ordered']:
                    v.set('order',exp.Order(expressions=[exp.Ordered(this=term.this.copy(),desc=isinstance(sel.expressions[0],exp.Max))]))
                    v.set('limit',exp.Limit(expression=exp.Literal.number(1)));add(104,v)
        if len(terms)==1 and len(t.expressions)>0 and isinstance(where.this,(exp.EQ,exp.NEQ)):
            term=where.this
            val=term.expression
            if isinstance(val,exp.Literal) and val.is_string:
                valstr=val.this.strip('%')
                if valstr and len(valstr)<90:
                    v=t.copy();v.set('where',exp.Where(this=exp.Like(this=term.this.copy(),expression=exp.Literal.string('%'+valstr+'%'))))
                    if isinstance(term,exp.EQ):add(95 if 'contain' in q or 'like' in q else 84,v)
    return sorted(((v,s) for s,v in out.items()),reverse=True)[:35]

