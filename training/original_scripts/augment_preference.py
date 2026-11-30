"""Build TRAIN-ONLY choice examples from previously collected official labels.

No database worker, scorer or model is invoked. Both candidates must have passed
the public check; exactly one must pass all three official TRAIN instances. Task
and label provenance is retained outside the chat. Candidate order is swapped
for each sampled pair, balancing targets exactly without style/source markers.
"""
from pathlib import Path
import argparse
from collections import Counter,defaultdict
from difflib import SequenceMatcher
import hashlib
import json
import math
import random
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'submission'),str(ROOT/'deps'),str(ROOT)]
import sqlglot
from sqlglot import exp
from mp3_sql.common import load_bank,read_jsonl
from choice_prompt import messages,normalize_sql


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def signature(sql):
    tree=sqlglot.parse_one(sql,read='sqlite')
    select=tree if isinstance(tree,exp.Select) else tree.find(exp.Select)
    def clause(name):
        value=select.args.get(name)
        return value.sql(dialect='sqlite',normalize=True) if value else ''
    return {
        'set':type(tree).__name__,
        'projection':tuple(e.sql(dialect='sqlite',normalize=True) for e in select.expressions),
        'tables':tuple(sorted(t.name.lower() for t in tree.find_all(exp.Table))),
        'joins':tuple(j.sql(dialect='sqlite',normalize=True) for j in tree.find_all(exp.Join)),
        **{name:clause(name) for name in ('distinct','where','group','having','order','limit')},
    }


def build_records(labels_path=None,max_pairs_per_task=2,seed=97,min_similarity=.35,max_length_ratio=2.25):
    labels_path=Path(labels_path or ROOT/'experiments/train_labels.jsonl')
    rows,manifest,folder=load_bank('train')
    byid={row['id']:row for row in rows}
    memory={row['id']:row['gold_sql'] for row in read_jsonl(folder/'train_memory.jsonl')}
    candidates=defaultdict(dict);rejections=Counter();line_count=0
    for line_number,line in enumerate(labels_path.read_text(encoding='utf-8').splitlines(),1):
        if not line.strip():
            continue
        line_count+=1
        task_id,sql,public,correct=json.loads(line)
        if task_id not in byid or not task_id.startswith('train-'):
            raise ValueError('Preference labels must contain TRAIN task IDs only')
        if type(public) is not bool or type(correct) is not bool:
            raise ValueError('Expected boolean public/three-instance correctness labels')
        if not public:
            rejections['not_public_pass']+=1;continue
        schema=manifest['databases'][byid[task_id]['db_id']]['schema']
        normalized=normalize_sql(sql,schema)
        try:
            sig=signature(normalized)
        except (sqlglot.errors.SqlglotError,ValueError,RecursionError,AttributeError):
            rejections['unparseable_display']+=1;continue
        old=candidates[task_id].get(normalized)
        if old is not None:
            if old['correct']!=correct:
                raise ValueError('Conflicting labels after semantic display normalization')
            rejections['duplicate_candidate']+=1;continue
        candidates[task_id][normalized]={'sql':sql,'display_sql':normalized,'correct':correct,'line':line_number,'signature':sig}
    records=[];selected_pairs=0;ambiguous_tasks=0
    for row in rows:
        task_id=row['id']
        group=list(candidates[task_id].values())
        good=[candidate for candidate in group if candidate['correct']]
        bad=[candidate for candidate in group if not candidate['correct']]
        if not good or not bad:
            continue
        ambiguous_tasks+=1
        options=[]
        for winner in good:
            for loser in bad:
                a,b=winner['display_sql'],loser['display_sql']
                ratio=max(len(a),len(b))/max(1,min(len(a),len(b)))
                similarity=SequenceMatcher(None,a,b,autojunk=False).ratio()
                if ratio>max_length_ratio or similarity<min_similarity:
                    rejections['weakly_matched_pair']+=1;continue
                if len(winner['signature']['projection'])!=len(loser['signature']['projection']):
                    rejections['projection_arity_giveaway']+=1;continue
                differences=tuple(key for key in winner['signature'] if winner['signature'][key]!=loser['signature'][key])
                if not differences:
                    rejections['same_structure']+=1;continue
                # Close semantic alternatives are preferred to wholesale rewrites.
                score=similarity-.10*abs(math.log(ratio))-.025*max(0,len(differences)-3)
                options.append((score,differences,winner,loser))
        options.sort(key=lambda item:(-item[0],item[1],item[2]['display_sql'],item[3]['display_sql']))
        seen_families=set();chosen=[]
        for score,differences,winner,loser in options:
            family=tuple(key for key in differences if key not in ('projection','tables')) or differences
            if family in seen_families:
                continue
            seen_families.add(family);chosen.append((score,differences,winner,loser))
            if len(chosen)>=max_pairs_per_task:
                break
        schema=manifest['databases'][row['db_id']]['schema']
        obs={**row,'task':{'question':row['question']},'history':[]}
        for score,differences,winner,loser in chosen:
            pair_id=hashlib.sha256((task_id+'\n'+winner['display_sql']+'\n'+loser['display_sql']).encode()).hexdigest()
            selected_pairs+=1
            for swapped in (False,True):
                a,b=(loser,winner) if swapped else (winner,loser)
                records.append({
                    'chat':messages(obs,schema,a['sql'],b['sql']),
                    'target':'B' if swapped else 'A',
                    'source_split':'train','source_task_id':task_id,'pair_id':pair_id,'swapped':swapped,
                    'candidate_a':a['sql'],'candidate_b':b['sql'],
                    'source_gold_sql':memory[task_id],
                    'structural_differences':list(differences),'selection_similarity_score':score,
                    'label_evidence':{
                        'source_file':str(labels_path.relative_to(ROOT)) if labels_path.is_relative_to(ROOT) else str(labels_path),
                        'a':{'line':a['line'],'public_pass':True,'three_instance_train_correct':a['correct']},
                        'b':{'line':b['line'],'public_pass':True,'three_instance_train_correct':b['correct']},
                    },
                })
    random.Random(seed).shuffle(records)
    paths=[folder/'train.jsonl',folder/'train_memory.jsonl',labels_path,ROOT/'experiments/collect_train.py',ROOT/'submission/choice_prompt.py',Path(__file__)]
    provenance={
        'source_split':'train','input_label_rows':line_count,'tasks_with_both_public_pass_correctness_classes':ambiguous_tasks,
        'records':len(records),'pairs':selected_pairs,'selected_tasks':len({r['source_task_id'] for r in records}),
        'target_counts':dict(Counter(r['target'] for r in records)),
        'max_pairs_per_task':max_pairs_per_task,'seed':seed,'min_similarity':min_similarity,'max_length_ratio':max_length_ratio,
        'rejections':dict(rejections),
        'sources':{str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path):sha(path) for path in paths},
        'label_origin':'Existing collect_train.py results: each candidate checked in a real official episode; official score_document checks all three TRAIN database instances.',
        'new_database_reads':False,'new_scoring':False,'validation_test_access':False,
        'prompt_safeguards':'No task IDs, origins, correctness labels or separately identified gold reference in chat; uniform SQL formatting, scoped table aliases, expanded cosmetic output aliases; every pair appears in both orders.',
    }
    return records,provenance


def examples(path=None):
    """Yield (chat, 'A'/'B') without importing a model or reading any database."""
    source=Path(path or ROOT/'experiments/preference_augmentation.jsonl')
    for line in source.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        record=json.loads(line)
        if record['source_split']!='train' or record['target'] not in ('A','B'):
            raise ValueError('Expected TRAIN-only A/B records')
        yield record['chat'],record['target']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--labels',type=Path,default=ROOT/'experiments/train_labels.jsonl')
    parser.add_argument('--output',type=Path,default=ROOT/'experiments/preference_augmentation.jsonl')
    parser.add_argument('--max-pairs-per-task',type=int,choices=(1,2,3),default=2)
    parser.add_argument('--seed',type=int,default=97)
    args=parser.parse_args()
    records,provenance=build_records(args.labels,args.max_pairs_per_task,args.seed)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(''.join(json.dumps(record,ensure_ascii=False)+'\n' for record in records),encoding='utf-8')
    provenance['output_sha256']=sha(args.output)
    args.output.with_suffix('.provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    print(json.dumps(provenance,indent=2))


if __name__=='__main__':
    main()
