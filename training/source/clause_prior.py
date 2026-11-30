"""Predict the normalized SQL clauses from the question and the visible result contract."""
from functools import lru_cache
import json
import re
from pathlib import Path
from sqlglot import exp
from synthesis import parse

NAMES = ("where", "join", "multi_join", "group", "having", "order", "limit",
         "distinct", "nest", "union", "intersect", "except", "count_order",
         "aggregate_order", "filter_numeric", "filter_text", "like", "disjunction",
         "count_distinct", "not_in", "eq_sub", "group_selected")
WEIGHTS = (0.8, 1.0, .55, 1.0, 1.0, .7, 1.0, .7, .6, .9, .9, .9,
           .65, .45, .4, .35, .4, .35, .45, .35, .35, .4)

@lru_cache(4096)
def structure(sql):
    tree = parse(sql)
    if tree is None:
        return None
    sel = tree if isinstance(tree, exp.Select) else tree.find(exp.Select)
    if sel is None:
        return None
    group = sel.args.get("group")
    order = sel.args.get("order") or tree.args.get("order")
    preds = list(tree.find_all(exp.Where))
    literals = [v for p in preds for v in p.find_all(exp.Literal)]
    joins = list(tree.find_all(exp.Join))
    out_names = {p.alias_or_name.lower() for p in sel.expressions if p.alias_or_name}
    group_out = group and all(c.name.lower() in out_names for c in group.find_all(exp.Column))
    return tuple(int(bool(x)) for x in (
        preds, joins, len(joins)>1, group, tree.find(exp.Having), tree.find(exp.Order),
        tree.find(exp.Limit), sel.args.get("distinct"), len(list(tree.find_all(exp.Select)))>1,
        tree.find(exp.Union), tree.find(exp.Intersect), tree.find(exp.Except),
        order and order.find(exp.Count), order and order.find(exp.AggFunc),
        any(not x.is_string for x in literals), any(x.is_string for x in literals),
        tree.find(exp.Like), tree.find(exp.Or),
        any(isinstance(x.this,exp.Distinct) for x in tree.find_all(exp.Count)),
        any(isinstance(x.this,exp.In) for x in tree.find_all(exp.Not)),
        any(isinstance(x.expression,exp.Subquery) for x in tree.find_all(exp.EQ)), group_out))

def features(question, ordered, columns, row_count):
    text = re.sub(r'"[^"]*"|(?<!\w)\x27[^\x27]+\x27', ' quotedval ', question.lower())
    tokens = re.findall(r'[a-z]+|\d+', text)
    tokens = [("numberval" if t.isdigit() else t[:-1] if len(t)>4 and t.endswith("s") and not t.endswith("ss") else t) for t in tokens]
    out = {"bias", "order="+str(ordered), "width="+str(min(len(columns),4)),
           "rows="+("zero" if not row_count else "one" if row_count==1 else "many")}
    out.update("w="+x for x in tokens)
    out.update("b="+a+" "+b for a,b in zip(tokens,tokens[1:]))
    out.update("t="+" ".join(tokens[i:i+3]) for i in range(len(tokens)-2))
    columns = [x.lower().strip() for x in columns]
    funcs = [x.split("(")[0].strip() for x in columns if "(" in x]
    out.update("agg="+x for x in funcs)
    if funcs and len(funcs)<len(columns):out.add("mixed-projection")
    if not funcs:out.add("scalar-projection")
    if "count" in funcs and any("distinct" in x for x in columns):out.add("output-unique-count")
    for key, pattern in (
        ("threshold",r"\b(at least|at most|more than|less than|greater than|fewer than)\b"),
        ("quantity",r"\b(number of|how many|count|times)\b"),
        ("super",r"\b(most|least|highest|lowest|largest|biggest|smallest|fewest|top|youngest|oldest|greatest|latest|earliest)\b"),
        ("negative",r"\b(no|not|without|never|except)\b|n't\b"),
        ("union",r"\b(either|or)\b"),("both",r"\bboth\b"),
        ("per",r"\b(for each|each|every|per|for all)\b"),
        ("explicit-sort",r"\b(sort|order|alphabetical|ascending|descending)\w*\b"),
        ("unique",r"\b(different|unique|distinct)\b")):
        if re.search(pattern,text):out.add("concept="+key)
    if "order=True" in out:
        for k in tuple(out):
            if k.startswith("concept") or k.startswith("agg="):out.add("ordered-"+k)
    return out

@lru_cache(1)
def model():
    return json.loads(Path(__file__).with_name("clause_model.json").read_text(encoding="utf8"))

@lru_cache(256)
def predict(question,ordered,columns,row_count):
    weights=model()
    result = list(weights["offset"])
    for key in features(question,ordered,columns,row_count):
        vector=weights["weights"].get(key)
        if vector:
            result=[a+b for a,b in zip(result,vector)]
    return tuple(max(-4.,min(4.,v)) for v in result)

def logits(obs):
    ex=obs["example"]
    return predict(obs["task"]["question"],obs["ordered"],tuple(ex["columns"]),ex["row_count"])

def score(obs,sql):
    shape=structure(sql)
    if shape is None:return -10.
    return sum(w*x*y for w,x,y in zip(WEIGHTS,logits(obs),shape))

def observed_bonus(obs,sql):
    event=next((e for e in obs["history"] if e["tool"]=="check" and e.get("sql")==sql),None)
    if not event or not event["observation"].get("matches_example"):return 0.
    observed=event["observation"]
    example=obs["example"]
    clean=lambda c: re.sub(r'[\s"\x60\[\]]','',c.lower())
    cols=tuple(map(clean,observed["columns"]))
    expected=tuple(map(clean,example["columns"]))
    names=sum(a==b for a,b in zip(cols,expected))/max(len(expected),1)
    same_order=bool(not obs["ordered"] and example["row_count"]>=2 and observed["rows"]==example["rows"])
    return names+1.4*same_order

