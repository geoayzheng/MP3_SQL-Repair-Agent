"""Budgeted, feedback-driven search over candidate queries."""
import json
import re
import importlib
from functools import lru_cache
from pathlib import Path
import sqlglot
from sqlglot import exp
from ranking import semantic_rank, structural_candidates
from mutations import generate_candidates, _desired_labels, _key
import synthesis

@lru_cache(maxsize=2048)
def analyze(sql):
    try:
        tree=sqlglot.parse_one(sql,read='sqlite')
        canonical=tree.sql(dialect='sqlite',normalize=True)
        sel=tree if isinstance(tree,exp.Select) else tree.find(exp.Select)
        labels=tuple(_key(x) for x in sel.expressions) if sel else ()
        return tree,canonical,labels
    except (ValueError,ArithmeticError,RecursionError,sqlglot.errors.SqlglotError):
        return None,sql.strip(),()

def canonical(sql):return analyze(sql)[1]

class Controller:
    def __init__(self,config):
        self.config=config
        self.prepared={}; self.rank_cache={}
    def rank(self,sql,obs,schema,hints):
        key=(sql,bool(schema))
        if key in self.rank_cache:return self.rank_cache[key]
        tree,canon,labels=analyze(sql)
        if tree is None:return -100.
        q=obs['task']['question']; expected=obs['example']
        score=semantic_rank(q,sql,expected)
        hints=[canonical(h) for h in hints]
        score+=2.5*(canon in hints)+.15*hints.count(canon)+.12*(canon==canonical(obs['issue_sql']))
        if self.wanted:
            score+=4*sum(x==y for x,y in zip(labels,self.wanted))-3*abs(len(labels)-len(self.wanted))
        qw=synthesis.words(q)
        distinct=bool(tree.args.get('distinct'))
        if distinct and not qw&{'different','unique','distinct'}:score-=1.
        if schema:
            byname={t['name'].lower():t for t in schema}
            aliases={t.alias_or_name.lower():t.name.lower() for t in tree.find_all(exp.Table)}
            fk=set()
            for tn in set(aliases.values()):
                if tn not in byname:score-=2;continue
                for f in byname[tn]['foreign_keys']:
                    if f['to']:fk.add(frozenset(((tn,f['from'].lower()),(f['table'].lower(),f['to'].lower()))))
            for j in tree.find_all(exp.Join):
                cond=j.args.get('on')
                if cond is None:score-=2;continue
                for eq in cond.find_all(exp.EQ):
                    a,b=eq.this,eq.expression
                    if not isinstance(a,exp.Column) or not isinstance(b,exp.Column):continue
                    x=aliases.get(a.table.lower()),a.name.lower(); y=aliases.get(b.table.lower()),b.name.lower()
                    if frozenset((x,y)) in fk:score+=.35
                    elif x[1]!=y[1]:score-=3.4
        if schema and self.config.get('multiplicity_weight'):
            from multiplicity import preference
            score+=self.config['multiplicity_weight']*preference(obs,sql,schema)
        if self.config.get('alignment'):
            from alignment import obligations
            score+=obligations(obs,sql)
        if schema and self.config.get('pair_weight'):
            from pairwise import predict
            score+=self.config['pair_weight']*predict(obs,sql,schema,self.raw_hints)
        if schema and self.config.get('preference_weight',0):
            from preferences import predict
            score+=self.config['preference_weight']*predict(obs,sql,schema,self.raw_hints)
        if schema and self.config.get('table_weight'):
            from table_selection import logits as table_logits, score as table_score
            if not hasattr(self,'table_logits'):
                self.table_logits=table_logits(obs,schema)
            score+=self.config['table_weight']*table_score(sql,self.table_logits)
        if self.config.get('clause_weight'):
            from clause_prior import score as clause_score
            score+=self.config['clause_weight']*clause_score(obs,sql)
        self.rank_cache[key]=score
        return score
    def act(self,obs):
        draft=obs['issue_sql']; hist=obs['history']; remaining=obs['remaining']
        if not hist:
            want=_desired_labels(obs['example']['columns'])
            self.wanted=tuple(_key(e) for e in want or [])
            return {'tool':'check','sql':draft}
        if len(hist)==1:return {'tool':'repair_hint'}
        hints=hist[1]['observation']; self.raw_hints=hints; checked=[e for e in hist if e['tool']=='check']
        used={canonical(e['sql']) for e in checked}
        passes=[e['sql'] for e in checked if e['observation'].get('matches_example')]
        schema=next((e['observation'] for e in hist if e['tool']=='schema'),None)
        if schema is None and self.config.get('schema_first') and remaining:return {'tool':'schema'}
        candidates={}
        def form(sql):
            if not (schema and self.config.get('equiv')):return canonical(sql)
            from equivalence import plan_key
            if sql not in self.prepared:self.prepared[sql]=plan_key(sql,schema) or canonical(sql)
            return self.prepared[sql]
        used_forms={form(e['sql']) for e in checked}
        def push(priority,sql,origin):
            if not isinstance(sql,str) or not sql.strip() or len(sql.encode())>16000:return
            if canonical(sql) in used or form(sql) in used_forms:return
            if sql not in candidates or priority>candidates[sql][0]:candidates[sql]=(priority,origin)
        for h in hints:push(124,h,'hint')
        if candidates and remaining and not passes:return {'tool':'check','sql':max(candidates,key=lambda s:(candidates[s][0],self.rank(s,obs,schema,hints)))}
        if candidates and remaining and not any(canonical(p) in {canonical(x) for x in hints} for p in passes):
            return {'tool':'check','sql':max(candidates,key=lambda s:self.rank(s,obs,schema,hints))}
        if schema is None and remaining:return {'tool':'schema'}
        def selected(sql):
            value=self.rank(sql,obs,schema,hints)
            if self.config.get('observed_weight'):
                from clause_prior import observed_bonus
                value+=self.config['observed_weight']*observed_bonus(obs,sql)
            return value
        best=max(passes,key=selected) if passes else None
        # Keep the search tied to feedback. If the outputs disagree, try edits to
        # structure, aliases and predicates. A small public match may warrant a
        # second query when its projected fields or joins look inconsistent.
        if remaining:
            for c in generate_candidates(obs,schema):push(c['priority'],c['sql'],'projection')
            for sql in structural_candidates(obs):push(97,sql,'semantics')
            for module in self.config.get('generators',['synthesis']):
                generator=importlib.import_module(module)
                for score,sql in generator.generate(obs,schema):push(score,sql,module)
            if schema and self.config.get('table_plans'):
                from table_selection import logits as table_logits
                from table_plans import generate_with_logits
                if not hasattr(self,'table_logits'):
                    self.table_logits=table_logits(obs,schema)
                for priority,sql in generate_with_logits(obs,schema,self.table_logits):
                    push(priority,sql,'table_plans')
            base=self.rank(best,obs,schema,hints) if best else -100
            qualified=[]
            for s,(p,origin) in candidates.items():
                fit=self.rank(s,obs,schema,hints)
                if best and (fit < base+.7 or (p<88 and origin!='hint')):continue
                if self.config.get('feedback'):
                    from feedback import evidence
                    extra=evidence(s,checked,obs)
                    if extra < -100:continue
                    p+=extra
                qualified.append((p+min(max(fit,-20),20)*.8,fit,s))
            if self.config.get('ground') and remaining>=2 and (not qualified or max(qualified)[0]<109):
                from grounding import probe
                if not best or obs['example']['row_count']==0:
                    sql=probe(obs,schema)
                    if sql:return {'tool':'execute','sql':sql}
            if qualified:
                return {'tool':'check','sql':max(qualified)[2]}
        if best:return {'tool':'submit','sql':best}
        ok=[e for e in checked if e['observation'].get('ok')]
        fallback=max(ok,key=lambda e:(self.rank(e['sql'],obs,schema,hints),e['observation']['row_count']==obs['example']['row_count']))['sql'] if ok else draft
        return {'tool':'submit','sql':fallback}
def create_agent(checkpoint=None):
    config=json.loads(Path(checkpoint).read_text(encoding='utf-8')) if checkpoint else {}
    return Controller(config)

