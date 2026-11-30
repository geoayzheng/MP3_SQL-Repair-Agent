"""Deterministic TRAIN-ONLY, execution-verified SQL-repair augmentation.

Creates *synthetic training cases*, never official benchmark predictions: their
question/schema/result contract is copied from TRAIN, while their draft is a
compound corruption of TRAIN gold SQL. The unchanged official Episode and Tools
check that synthetic draft and expose the schema. Their returned observations
are used verbatim; no execution results are invented or altered.

Output JSONL has ``chat`` and ``gold_sql`` fields accepted by a small optional
addition to fit_adapter.examples(), plus provenance/evidence fields. No model
or training framework is imported here. Only load_bank('train') is permitted.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'submission'),str(ROOT/'deps'),str(ROOT)]

import sqlglot
from sqlglot import exp
from mp3_sql.common import load_bank,read_jsonl
from mp3_sql.environment import Episode,Tools
from repair_prompt import messages


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(sql):
    return sqlglot.parse_one(sql,read='sqlite').sql(dialect='sqlite',normalize=True)


def _bare(node):
    return node.this if isinstance(node,exp.Alias) else node


def mutations(sql):
    """Data-independent AST edits; all constants originate in this TRAIN SQL."""
    try:
        original=sqlglot.parse_one(sql,read='sqlite')
    except (sqlglot.errors.SqlglotError,ValueError,RecursionError):
        return []
    edits=[]
    def add(kind,tree):
        candidate=tree.sql(dialect='sqlite')
        if len(candidate.encode('utf-8'))<=16000 and candidate!=original.sql(dialect='sqlite'):
            edits.append((kind,candidate))
    selects=list(original.find_all(exp.Select))
    for index,select in enumerate(selects[:3]):
        if len(select.expressions)>1:
            changed=original.copy();target=list(changed.find_all(exp.Select))[index]
            target.set('expressions',list(reversed(target.expressions)))
            add('projection_order',changed)
            changed=original.copy();target=list(changed.find_all(exp.Select))[index]
            target.set('expressions',target.expressions[:-1])
            add('projection_missing',changed)
        if select.args.get('where'):
            changed=original.copy();list(changed.find_all(exp.Select))[index].set('where',None)
            add('filter_missing',changed)
        if select.args.get('group'):
            changed=original.copy();list(changed.find_all(exp.Select))[index].set('group',None)
            add('group_missing',changed)
        if select.args.get('having'):
            changed=original.copy();list(changed.find_all(exp.Select))[index].set('having',None)
            add('having_missing',changed)
        if select.args.get('order'):
            changed=original.copy();target=list(changed.find_all(exp.Select))[index]
            for order in target.args['order'].expressions:
                order.set('desc',not bool(order.args.get('desc')))
            add('sort_direction',changed)
        if select.args.get('limit'):
            changed=original.copy();list(changed.find_all(exp.Select))[index].set('limit',None)
            add('limit_missing',changed)
        if select.args.get('distinct'):
            changed=original.copy();list(changed.find_all(exp.Select))[index].set('distinct',None)
            add('distinct_missing',changed)
        elif not any(expr.find(exp.AggFunc) for expr in select.expressions):
            changed=original.copy();list(changed.find_all(exp.Select))[index].set('distinct',exp.Distinct())
            add('distinct_extra',changed)
        joins=list(select.args.get('joins') or [])
        if joins:
            changed=original.copy();target=list(changed.find_all(exp.Select))[index]
            target.set('joins',list(target.args['joins'])[:-1])
            add('join_missing',changed)
    for index,node in enumerate(list(original.find_all(exp.Predicate))[:8]):
        replacements={exp.GT:exp.LT,exp.GTE:exp.LTE,exp.LT:exp.GT,exp.LTE:exp.GTE,exp.EQ:exp.NEQ,exp.NEQ:exp.EQ}
        if type(node) not in replacements:
            continue
        if isinstance(node.this,exp.Column) and isinstance(node.expression,exp.Column):
            # Equality joins become incorrect cross-key joins without adding
            # unknown tables/fields or synthetic answer constants.
            if isinstance(node,exp.EQ) and node.this.table!=node.expression.table:
                changed=original.copy();target=list(changed.find_all(exp.Predicate))[index]
                target.set('expression',target.this.copy())
                add('join_condition',changed)
            continue
        changed=original.copy();target=list(changed.find_all(exp.Predicate))[index]
        target.replace(replacements[type(node)](this=target.this.copy(),expression=target.expression.copy()))
        add('predicate_operator',changed)
    for index,node in enumerate(list(original.find_all(exp.Connector))[:5]):
        if type(node) not in (exp.And,exp.Or):
            continue
        changed=original.copy();target=list(changed.find_all(exp.Connector))[index]
        replacement=exp.Or if isinstance(node,exp.And) else exp.And
        target.replace(replacement(this=target.this.copy(),expression=target.expression.copy()))
        add('boolean_connector',changed)
    for index,node in enumerate(list(original.find_all(exp.AggFunc))[:5]):
        replacement={exp.Min:exp.Max,exp.Max:exp.Min,exp.Sum:exp.Avg,exp.Avg:exp.Sum}.get(type(node))
        if replacement:
            changed=original.copy();target=list(changed.find_all(exp.AggFunc))[index]
            target.replace(replacement(this=target.this.copy()))
            add('aggregate_function',changed)
        elif isinstance(node,exp.Count) and isinstance(node.this,exp.Distinct):
            changed=original.copy();target=list(changed.find_all(exp.AggFunc))[index]
            target.set('this',exp.Star())
            add('count_distinct_missing',changed)
    for index,node in enumerate(list(original.find_all(exp.SetOperation))[:3]):
        replacement=exp.Union if isinstance(node,exp.Intersect) else exp.Intersect
        changed=original.copy();target=list(changed.find_all(exp.SetOperation))[index]
        target.replace(replacement(this=target.this.copy(),expression=target.expression.copy(),distinct=True))
        add('set_operation',changed)
    unique={}
    for kind,candidate in edits:
        key=canonical(candidate)
        unique.setdefault(key,(kind,candidate))
    return list(unique.values())


def candidates(gold, rng, count):
    first=mutations(gold)
    rng.shuffle(first)
    original=canonical(gold)
    proposals=[]
    seen={original}
    used_kinds=set()
    for kind,one in first:
        second=[item for item in mutations(one) if item[0]!=kind]
        rng.shuffle(second)
        # Compound edits counter near-duplicate identity-copy examples. A single
        # missing clause/projection is allowed only when no second edit exists.
        choices=[((kind,other),sql) for other,sql in second[:3]]
        if not choices and kind in {'projection_missing','filter_missing','set_operation','join_missing'}:
            choices=[((kind,),one)]
        for kinds,sql in choices:
            key=canonical(sql)
            signature=tuple(sorted(kinds))
            if key in seen or signature in used_kinds:
                continue
            seen.add(key);used_kinds.add(signature)
            proposals.append((kinds,sql))
            if len(proposals)>=count:
                return proposals
    return proposals


def generate_records(max_per_task=2,candidate_cap=6,seed=31,limit=None,workers=4):
    rows,manifest,folder=load_bank('train')
    memory={item['id']:item for item in read_jsonl(folder/'train_memory.jsonl')}
    if any(row['id'] not in memory or not row['id'].startswith('train-') for row in rows):
        raise ValueError('All source rows must belong to the documented TRAIN split')
    selected=rows[:limit] if limit else rows
    tools=Tools(folder,manifest)
    def run(row):
        gold=memory[row['id']]['gold_sql']
        task_seed=seed+int(hashlib.sha256(row['id'].encode()).hexdigest()[:16],16)
        proposed=candidates(gold,random.Random(task_seed),candidate_cap)
        accepted=[];rejected=Counter();errors=0;calls=0
        for mutation_kinds,draft in proposed:
            # These are explicitly NEW synthetic TRAIN cases; the original bank
            # is never changed. Same ID selects its original public-result target.
            synthetic={**row,'issue_sql':draft}
            episode=Episode(synthetic,tools)
            episode.step({'tool':'check','sql':draft});calls+=1
            check=episode.trace[-1]['observation']
            if check['matches_example']:
                rejected['public_equivalent']+=1
                continue
            if not check['ok'] and errors>=1:
                rejected['error_cap']+=1
                continue
            episode.step({'tool':'schema'});calls+=1
            observation=episode.observation()
            schema=episode.trace[-1]['observation']
            chat=messages(observation,schema)
            accepted.append({
                'chat':chat,'gold_sql':gold,'source_split':'train','source_task_id':row['id'],
                'kind':'synthetic_compound_repair','mutations':list(mutation_kinds),
                'synthetic_issue_sql':draft,'synthetic_issue_sha256':hashlib.sha256(draft.encode()).hexdigest(),
                'execution_evidence':episode.trace,'tool_calls':len(episode.trace),
                'question_sha256':hashlib.sha256(row['question'].encode()).hexdigest(),
                'schema_sha256':hashlib.sha256(json.dumps(schema,sort_keys=True).encode()).hexdigest(),
                'seed':seed,
            })
            errors+=not check['ok']
            if len(accepted)>=max_per_task:
                break
        return accepted,dict(rejected),calls
    records=[];rejections=Counter();calls=0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for accepted,rejected,used in pool.map(run,selected):
            records.extend(accepted);rejections.update(rejected);calls+=used
    # Global prompt deduplication preserves original task order and determinism.
    unique={}
    for record in records:
        key=hashlib.sha256(json.dumps(record['chat'],sort_keys=True).encode()).hexdigest()
        unique.setdefault(key,record)
    records=list(unique.values())
    provenance={
        'source_split':'train','source_task_count':len(selected),'records':len(records),
        'source_tasks_with_augmentation':len({r['source_task_id'] for r in records}),
        'seed':seed,'max_per_task':max_per_task,'candidate_cap':candidate_cap,'workers':workers,
        'mutation_counts':dict(Counter(kind for r in records for kind in r['mutations'])),
        'executable_mismatch':sum(r['execution_evidence'][0]['observation']['ok'] for r in records),
        'execution_error':sum(not r['execution_evidence'][0]['observation']['ok'] for r in records),
        'rejections':dict(rejections),'actual_tool_calls_in_generation':calls,
        'sources':{str(path.relative_to(ROOT)):digest(path) for path in [folder/'train.jsonl',folder/'train_memory.jsonl',ROOT/'submission/repair_prompt.py',Path(__file__)]},
        'method':'Deterministic compound corruption of TRAIN gold; real official check/schema actions on explicitly synthetic TRAIN cases; retain public mismatches only; at most one execution-error case per source task.',
        'validation_test_access':'None. load_bank is hard-coded to train; no evaluation reference bundles or database files are opened by this script.',
        'external_model_generation':False,
    }
    return records,provenance


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'experiments/adapter_augmentation.jsonl')
    parser.add_argument('--max-per-task',type=int,choices=(1,2,3),default=2)
    parser.add_argument('--candidate-cap',type=int,choices=range(2,9),default=6)
    parser.add_argument('--seed',type=int,default=31)
    parser.add_argument('--limit',type=int)
    parser.add_argument('--workers',type=int,choices=(1,2,4),default=4)
    args=parser.parse_args()
    if args.limit is not None and args.limit<1:
        parser.error('--limit must be positive')
    started=time.perf_counter()
    records,provenance=generate_records(args.max_per_task,args.candidate_cap,args.seed,args.limit,args.workers)
    provenance['generation_seconds']=time.perf_counter()-started
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records),encoding='utf-8')
    provenance['output_sha256']=digest(args.output)
    args.output.with_suffix('.provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    print(json.dumps(provenance,ensure_ascii=True,indent=2))


if __name__=='__main__':
    main()
