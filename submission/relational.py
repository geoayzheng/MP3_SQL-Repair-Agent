"""Constrained relational skeleton synthesis from public schema and question.

Projection names are grounded in example column metadata; relation paths use
schema keys. No example cell values, task IDs, database files, or references are
read. SQL candidates remain subject to the ordinary tool budget and checker.
"""
from collections import defaultdict
import itertools
import re
from sqlglot import exp
from mutations import _desired_labels, _key
from schema_repairs import Graph
from synthesis import words, ident, field, literal, parse


def _root_columns(node):
    return [col for col in node.find_all(exp.Column) if not col.is_star]


def generate(obs, schema):
    if not schema:
        return []
    desired = _desired_labels(obs['example'].get('columns', []))
    if not desired:
        return []
    q = obs['task']['question'].lower()
    qw = words(q)
    superlative = next((match for match in re.finditer(r'\b(most|fewest|least|largest|greatest|highest|smallest|lowest|maximum|minimum)\b', q)
                        if not re.search(r'\bat\s*$', q[:match.start()])), None)
    threshold = re.search(r'\b(more than|greater than|at least|less than|fewer than|at most|exactly)\s+(\d+|one|two|three|four|five)\b', q)
    negative = bool(re.search(r"\b(?:without|never|not have|no |don't have|does not have|do not have|not compatible|not associated)\b", q))
    both = bool(re.search(r'\bboth\b', q))
    grouped = any(expr.find(exp.AggFunc) for expr in desired) and any(not expr.find(exp.AggFunc) for expr in desired)
    if not (superlative or threshold or negative or grouped or both):
        return []
    graph = Graph(schema)
    hints = next((e['observation'] for e in obs['history'] if e['tool'] == 'repair_hint'), [])
    sources = list(dict.fromkeys(hints + [obs['issue_sql']]))[:5]
    source_tables = set()
    source_refs = defaultdict(set)
    grounded_conditions = []
    for source in sources:
        tree = parse(source)
        if tree is None:
            continue
        aliases = {t.alias_or_name.lower():t.name.lower() for t in tree.find_all(exp.Table)}
        source_tables.update(aliases.values())
        for column in tree.find_all(exp.Column):
            owner = aliases.get(column.table.lower())
            if owner:
                source_refs[column.name.lower()].add(owner)
        for predicate in tree.find_all(exp.Predicate):
            if not isinstance(predicate.this, exp.Column):
                continue
            if type(predicate) in (exp.EQ,exp.NEQ,exp.GT,exp.GTE,exp.LT,exp.LTE):
                alternatives=[predicate]
            elif isinstance(predicate,exp.In) and len(predicate.expressions)==2:
                alternatives=[exp.EQ(this=predicate.this.copy(),expression=value.copy()) for value in predicate.expressions]
            else:
                continue
            for candidate in alternatives:
                if not isinstance(candidate.expression,exp.Literal) or candidate.expression.this.lower() not in q:
                    continue
                name=candidate.this.name.lower()
                owner=aliases.get(candidate.this.table.lower())
                owners=[owner] if owner in graph.tables and name in graph.columns[owner] else graph.owners.get(name,[])
                for table in owners[:3]:
                    converted=candidate.copy()
                    converted.set('this',exp.column(graph.column(table,name),table=graph.name(table),quoted=True))
                    value=candidate.expression.this
                    if re.fullmatch(r'\d+(?:\.\d+)?',value):
                        match=re.search(r'\b'+re.escape(value)+r'\b',q)
                        prefix=q[max(0,match.start()-30):match.start()] if match else ''
                        if re.search(r'(?:above|over|more than|older than|greater than)\s*$',prefix):converted=exp.GT(this=converted.this.copy(),expression=candidate.expression.copy())
                        elif re.search(r'(?:below|under|less than|younger than|fewer than)\s*$',prefix):converted=exp.LT(this=converted.this.copy(),expression=candidate.expression.copy())
                    grounded_conditions.append((table,name,value,converted))
    before = words(q[:superlative.start()] if superlative else q[:threshold.start()] if threshold else q)
    after = words(q[superlative.end():] if superlative else q[threshold.end():] if threshold else q)
    related_phrase = re.search(r'\b(?:number of|count of|how many)\s+((?:\w+\s*){1,3})', q)
    related_words = words(related_phrase.group(1)) if related_phrase else after
    generic = {'name','id','code','number','count','value','total','type','time'}
    def table_fit(table):
        tokens = words(table)
        return 2.5*len(tokens & qw) + .4*(table in source_tables)
    def owner_fit(table, column):
        tokens = words(table)
        return table_fit(table) + 1.3*len(tokens & before) + 1.0*(table in source_refs[column])

    # Resolve only output columns, keeping at most four plausible projections.
    variants = [([], [], 0.0)]
    for expression in desired:
        columns = _root_columns(expression)
        if not columns:
            for projections, _, _ in variants:
                projections.append(expression.copy())
            continue
        names = list(dict.fromkeys(col.name.lower() for col in columns))
        options = []
        for name in names:
            owners = sorted(graph.owners.get(name, []), key=lambda t:-owner_fit(t,name))[:3]
            options.append(owners)
        if any(not option for option in options):
            return []
        updated = []
        for projections, tables, score in variants:
            for owners in itertools.product(*options):
                chosen = dict(zip(names, owners))
                changed = expression.copy()
                for column in list(changed.find_all(exp.Column)):
                    if column.is_star:
                        continue
                    table = chosen[column.name.lower()]
                    replacement = exp.column(graph.column(table,column.name.lower()),table=graph.name(table),quoted=True)
                    if column is changed:
                        changed = replacement
                    else:
                        column.replace(replacement)
                extra = sum(owner_fit(table,name) + 3*(table in tables and bool(words(name)&{'name','title','description','detail'}))
                            for name,table in chosen.items())
                updated.append((projections+[changed],list(dict.fromkeys(tables+list(owners))),score+extra))
        variants = sorted(updated,key=lambda x:-x[2])[:4]
    out = {}
    def add(sql,score):
        parsed = parse(sql)
        if parsed is None:
            return
        canonical = parsed.sql(dialect='sqlite',normalize=True)
        if len(sql.encode('utf-8')) <= 16000:
            if canonical not in out or score > out[canonical][0]:
                out[canonical] = (score,sql)
    def path_sql(base, terminals):
        connected = {base}
        joins = []
        while set(terminals) - connected:
            options = []
            for target in set(terminals) - connected:
                path,cost=graph.path(connected,target)
                if path is not None:
                    options.append((cost,target,path))
            if not options:
                return None,None
            _,_,path=min(options)
            for left,lc,right,rc,weight in path:
                if right not in connected:
                    joins.append((left,lc,right,rc,weight))
                    connected.add(right)
        result=ident(graph.name(base))
        for left,lc,right,rc,weight in joins:
            result+=' JOIN '+ident(graph.name(right))+' ON '+field(graph.name(left),graph.column(left,lc))+' = '+field(graph.name(right),graph.column(right,rc))
        return result,joins
    def projection_sql(projections):
        return ', '.join(expr.sql(dialect='sqlite') for expr in projections)
    explicit_distinct=bool(qw & {'distinct','different','unique'})
    frequency=bool(re.search(r'\b(?:most|least) (?:common|frequent|popular)\b',q))
    count_phrase=bool(re.search(r'\b(?:number of|times|how many|most|fewest|least|more than|at least)\b',q))

    for projections,projection_tables,projection_score in variants:
        if not projection_tables:
            projection_tables = [max(graph.tables,key=table_fit)]
        base_options=sorted(projection_tables,key=lambda t:-(table_fit(t)+2*len(words(t)&before)))[:2]
        for base in base_options:
            base_columns=graph.columns[base]
            scalar=[expr for expr in projections if not expr.find(exp.AggFunc)]
            if not scalar:
                continue
            group_fields=[expr.sql(dialect='sqlite') for expr in scalar]
            pk=[field(graph.name(base),column['name']) for column in base_columns.values() if column.get('pk')]
            named=any(words(col.name)&{'name','title','description','detail'} for expr in scalar for col in expr.find_all(exp.Column))
            groups=[(pk,1.0),(group_fields,0.0)] if pk and named else [(group_fields,1.0)]+([(pk,-1.0)] if pk and pk!=group_fields else [])
            select='SELECT '+('DISTINCT ' if explicit_distinct else '')+projection_sql(projections)
            # Construct set membership from the projected entity and grounded
            # predicates, independently of the draft's relationship skeleton.
            if both:
                for i,(owner,name,value,predicate) in enumerate(grounded_conditions):
                    for owner2,name2,value2,predicate2 in grounded_conditions[:i]:
                        if owner!=owner2 or name!=name2 or value==value2:
                            continue
                        set_from,_=path_sql(base,list(dict.fromkeys(projection_tables+[owner])))
                        if set_from:
                            add(select+' FROM '+set_from+' WHERE '+predicate.sql(dialect='sqlite')+' INTERSECT '+select+' FROM '+set_from+' WHERE '+predicate2.sql(dialect='sqlite'),105+min(2,projection_score*.1))
            # Related relations are scored by lexical mention and key distance;
            # bridge tables can supply the count without joining their entity.
            targets=[]
            for table in graph.tables:
                path,cost=graph.path({base},table)
                if path is None or cost>6:
                    continue
                tw=words(table)
                lexical=len((tw-generic)&after)
                anywhere=len((tw-generic)&qw)
                score=3.2*lexical+2.0*len((tw-generic)&related_words)+1.2*anywhere+.6*(table in source_tables)-.35*cost
                if table==base:
                    score+=1.5 if frequency else 0
                elif not lexical and not anywhere:
                    continue
                targets.append((score,table,cost,path))
            targets.sort(reverse=True)
            targets=targets[:5]
            for target_score,target,cost,path in targets:
                from_sql,edges=path_sql(base,list(dict.fromkeys(projection_tables+[target])))
                if not from_sql:
                    continue
                bonus=min(2.,projection_score*.12)+min(3.,target_score*.25)
                # A no-association query is an anti semi join. Preserve entity
                # duplicates unless the question explicitly requires DISTINCT.
                if negative and target!=base and path:
                    first=path[0]
                    inner=ident(graph.name(first[2]))
                    for left,lc,right,rc,weight in path[1:]:
                        inner+=' JOIN '+ident(graph.name(right))+' ON '+field(graph.name(left),graph.column(left,lc))+' = '+field(graph.name(right),graph.column(right,rc))
                    correlation=field(graph.name(first[0]),graph.column(first[0],first[1]))+' = '+field(graph.name(first[2]),graph.column(first[2],first[3]))
                    if set(projection_tables)=={base}:
                        sql=select+' FROM '+ident(graph.name(base))+' WHERE NOT EXISTS (SELECT 1 FROM '+inner+' WHERE '+correlation+')'
                        add(sql,96+bonus)
                        add(select+' FROM '+ident(graph.name(base))+' EXCEPT '+select+' FROM '+from_sql,94+bonus)
                        inner_tables={edge[2] for edge in path}
                        for owner,name,value,predicate in grounded_conditions:
                            if owner not in inner_tables:
                                continue
                            condition=predicate.copy()
                            if isinstance(condition,exp.NEQ):condition=exp.EQ(this=condition.this.copy(),expression=condition.expression.copy())
                            sql=select+' FROM '+ident(graph.name(base))+' WHERE NOT EXISTS (SELECT 1 FROM '+inner+' WHERE '+correlation+' AND '+condition.sql(dialect='sqlite')+')'
                            add(sql,101+bonus)
                    continue
                if negative:
                    continue
                if not (superlative or threshold or grouped):
                    continue
                for group,gbonus in groups:
                    sql=select+' FROM '+from_sql+' GROUP BY '+', '.join(group)
                    priority=91+bonus+gbonus
                    if threshold:
                        opname,value=threshold.groups()
                        number={'one':'1','two':'2','three':'3','four':'4','five':'5'}.get(value,value)
                        op={'more than':'>','greater than':'>','at least':'>=','less than':'<','fewer than':'<','at most':'<=','exactly':'='}[opname]
                        if count_phrase and target!=base or grouped or target==base and not named:
                            sql+=' HAVING COUNT(*) '+op+' '+number
                            priority+=4
                        else:
                            continue
                    if superlative:
                        desc=superlative.group(1) not in ('least','fewest','smallest','lowest','minimum')
                        limit_match=re.search(r'\b(?:top|first|names? of|list)\s+(\d+)\b',q)
                        limit=limit_match.group(1) if limit_match else '1'
                        sql+=' ORDER BY COUNT(*) '+('DESC' if desc else 'ASC')+' LIMIT '+limit
                        priority+=5 if frequency or count_phrase else 0
                    add(sql,priority)
                # A numerical attribute explicitly named after the superlative
                # yields direct extrema; a total may instead aggregate by group.
                if superlative:
                    desc=superlative.group(1) not in ('least','fewest','smallest','lowest','minimum')
                    numeric=[]
                    for table in set(projection_tables+[target]):
                        for name,column in graph.columns[table].items():
                            cw=words(name)-generic
                            if not cw or not cw&after or column.get('pk'):
                                continue
                            if not re.search(r'int|real|float|double|numeric|decimal',column.get('type',''),re.I):
                                continue
                            overlap=len(cw&after)
                            numeric.append((overlap,table,name))
                    for overlap,table,name in sorted(numeric,reverse=True)[:2]:
                        value=field(graph.name(table),graph.column(table,name))
                        directional='DESC' if desc else 'ASC'
                        add(select+' FROM '+from_sql+' ORDER BY '+value+' '+directional+' LIMIT 1',97+bonus+overlap)
                        add(select+' FROM '+from_sql+' GROUP BY '+', '.join(group_fields)+' ORDER BY SUM('+value+') '+directional+' LIMIT 1',94+bonus+overlap)
    return sorted(out.values(),key=lambda item:(-item[0],item[1]))[:48]
