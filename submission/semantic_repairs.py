"""Train-derived, schema-independent SQL semantics repair proposals.

This module consumes only the public observation and schema tool result. Every
proposal is a read-only SQL expression that must still be checked by the agent.
"""
import re
import sqlglot
from sqlglot import exp
from mutations import _desired_labels, _map_expression, _outer_nodes, _bare, _key
from ranking import frequency_question


def _parse(sql):
    try:
        return sqlglot.parse_one(sql, read='sqlite')
    except (sqlglot.errors.SqlglotError, ValueError, RecursionError):
        return None


def generate(observation, schema=None):
    question = observation.get('task', {}).get('question', '').lower()
    history = observation.get('history', [])
    checks = {e['sql']: e['observation'] for e in history if e['tool'] in ('check', 'execute')}
    sources = []
    for event in history:
        if event['tool'] == 'repair_hint':
            sources.extend(s for s in event['observation'] if isinstance(s, str))
    sources.extend(reversed(list(checks)))
    sources.append(observation['issue_sql'])
    sources = list(dict.fromkeys(sources))[:12]
    desired = _desired_labels(observation.get('example', {}).get('columns', []))
    generated = {}
    used = set()
    for sql in checks:
        parsed = _parse(sql)
        used.add(parsed.sql(dialect='sqlite', normalize=True) if parsed else sql.strip())

    def add(tree, priority):
        try:
            sql = tree.sql(dialect='sqlite')
            key = tree.sql(dialect='sqlite', normalize=True)
        except (sqlglot.errors.SqlglotError, ValueError, RecursionError):
            return
        if key in used or len(sql.encode('utf-8')) > 16000:
            return
        if key not in generated or priority > generated[key][0]:
            generated[key] = (priority, sql)

    for source in sources:
        tree = _parse(source)
        if not isinstance(tree, exp.Select):
            continue
        feedback = checks.get(source, {})
        variants = [tree]
        if desired:
            projected = [_map_expression(expr, tree, schema) for expr in desired]
            if all(expr is not None for expr in projected):
                changed = tree.copy()
                changed.set('expressions', projected)
                if changed != tree:
                    variants.append(changed)
        for base in variants:
            selected = [_bare(expr) for expr in base.expressions]
            scalar = [expr.copy() for expr in selected if not expr.find(exp.AggFunc)]
            aggregates = [expr for expr in selected if expr.find(exp.AggFunc)]
            # Natural-language comparison direction is independent of the data.
            # Apply all clearly grounded corrections together (including ages
            # that the draft has represented as quoted numbers).
            grounded = base.copy()
            grounded_change = False
            for comparison in list(grounded.find_all(exp.Predicate)):
                if type(comparison) not in (exp.GT, exp.GTE, exp.LT, exp.LTE):
                    continue
                number = comparison.expression
                if not isinstance(number, exp.Literal) or not re.fullmatch(r'\d+(?:\.\d+)?', number.this):
                    continue
                match = re.search(r'\b' + re.escape(number.this) + r'\b', question)
                if not match:
                    continue
                prefix = question[max(0, match.start() - 35):match.start()]
                target = None
                if re.search(r'(?:at least|no less than|not less than)\s*$', prefix): target = exp.GTE
                elif re.search(r'(?:at most|no more than|not more than)\s*$', prefix): target = exp.LTE
                elif re.search(r'(?:above|over|greater than|more than|older than|higher than)\s*$', prefix): target = exp.GT
                elif re.search(r'(?:below|under|less than|fewer than|younger than|lower than)\s*$', prefix): target = exp.LT
                if target and target is not type(comparison):
                    comparison.replace(target(this=comparison.this.copy(), expression=number.copy()))
                    grounded_change = True
            if grounded_change:
                add(grounded, 104)
            # Correct output aggregate labels expose missing grouping, and a
            # GROUP BY on the summed measure prevents aggregation across rows.
            if aggregates and scalar:
                group = base.args.get('group')
                old_keys = {_key(expr) for expr in group.expressions} if group else set()
                new_keys = {_key(expr) for expr in scalar}
                aggregate_args = {_key(col) for agg in aggregates for col in agg.find_all(exp.Column)}
                if not group or old_keys & aggregate_args:
                    changed = base.copy()
                    changed.set('group', exp.Group(expressions=[expr.copy() for expr in scalar]))
                    add(changed, 105 if not group else 102)
            if frequency_question(question) and scalar:
                changed = base.copy()
                if not changed.args.get('group'):
                    changed.set('group', exp.Group(expressions=[expr.copy() for expr in scalar]))
                changed.set('order', exp.Order(expressions=[exp.Ordered(this=exp.Count(this=exp.Star()), desc='least' not in question)]))
                changed.set('limit', exp.Limit(expression=exp.Literal.number(1)))
                add(changed, 106)
            # A projected measure may need SUM both in output and ranking/filter.
            sums = [agg for agg in aggregates if isinstance(agg, exp.Sum)]
            if sums and base.args.get('group'):
                changed = base.copy()
                did_change = False
                for clause_name in ('order', 'having'):
                    clause = changed.args.get(clause_name)
                    if clause:
                        for col in list(clause.find_all(exp.Column)):
                            if col.find_ancestor(exp.AggFunc):
                                continue
                            if any(_key(col) == _key(agg.this) for agg in sums):
                                col.replace(exp.Sum(this=col.copy()))
                                did_change = True
                if did_change:
                    add(changed, 101)
            # Numeric extrema of a total grouped by the projected entity.
            order = base.args.get('order')
            if order and scalar and not base.args.get('group') and len(order.expressions) == 1:
                value = order.expressions[0].this
                if isinstance(value, exp.Column) and not any(_key(value) == _key(expr) for expr in scalar):
                    if re.search(r'\b(?:most|highest|greatest|largest|lowest|smallest|least)\b', question):
                        changed = base.copy()
                        changed.set('group', exp.Group(expressions=[expr.copy() for expr in scalar]))
                        changed.args['order'].expressions[0].set('this', exp.Sum(this=value.copy()))
                        add(changed, 91)
            # COUNT(*) counts related records even if a non-key field is NULL.
            if base.args.get('group'):
                changed = base.copy()
                replaced = False
                for clause_name in ('order', 'having'):
                    clause = changed.args.get(clause_name)
                    if clause:
                        for count in clause.find_all(exp.Count):
                            if not isinstance(count.this, exp.Star):
                                count.set('this', exp.Star())
                                replaced = True
                if replaced:
                    add(changed, 87 if not re.search(r'\b(?:different|distinct|unique)\b', question) else 61)
            condition = base.args.get('where')
            # A threshold on a total is HAVING SUM, not a row-level WHERE.
            if condition and scalar and not aggregates and re.search(r'\b(?:total|sum)\b', question):
                predicate = condition.this
                if type(predicate) in (exp.GT, exp.GTE, exp.LT, exp.LTE) and isinstance(predicate.this, exp.Column) and isinstance(predicate.expression, exp.Literal):
                    changed = base.copy()
                    changed.set('where', None)
                    changed.set('group', exp.Group(expressions=[expr.copy() for expr in scalar]))
                    aggregate_predicate = predicate.copy()
                    aggregate_predicate.set('this', exp.Sum(this=predicate.this.copy()))
                    changed.set('having', exp.Having(this=aggregate_predicate))
                    if changed.args.get('order'):
                        for col in list(changed.args['order'].find_all(exp.Column)):
                            if _key(col) == _key(predicate.this): col.replace(exp.Sum(this=col.copy()))
                    add(changed, 102)
            # SQLite scalar subqueries choose one row. "Every/all" requires an
            # extremum of the comparison population, rather than its first row.
            if re.search(r'\b(?:every|all)\b', question):
                for comparison in base.find_all(exp.Predicate):
                    if type(comparison) not in (exp.GT, exp.GTE, exp.LT, exp.LTE):
                        continue
                    rhs = comparison.expression
                    sub = rhs.this if isinstance(rhs, (exp.Subquery, exp.All)) else None
                    if not isinstance(sub, exp.Select) or len(sub.expressions) != 1 or _bare(sub.expressions[0]).find(exp.AggFunc):
                        continue
                    changed = base.copy()
                    target = list(changed.find_all(exp.Predicate))[list(base.find_all(exp.Predicate)).index(comparison)]
                    child = target.expression.this
                    agg = exp.Max if type(comparison) in (exp.GT, exp.GTE) else exp.Min
                    child.set('expressions', [agg(this=_bare(child.expressions[0]).copy())])
                    tables = list(_outer_nodes(child, exp.Table))
                    if len(tables) == 1:
                        aliases = {table.alias_or_name.lower():table.name.lower() for table in _outer_nodes(base, exp.Table)}
                        for col in _outer_nodes(child, exp.Column):
                            if col.table.lower() in aliases and aliases[col.table.lower()] == tables[0].name.lower():
                                col.set('table', exp.to_identifier(tables[0].alias_or_name))
                    target.set('expression', exp.Subquery(this=child))
                    add(changed, 103)
            if condition and 'both' in question:
                predicate = condition.this
                parts = None
                if isinstance(predicate, exp.And):
                    a, b = predicate.this, predicate.expression
                    if isinstance(a, exp.Binary) and isinstance(b, exp.Binary) and isinstance(a.this, exp.Column) and a.this == b.this:
                        parts = (a, b)
                elif isinstance(predicate, exp.In) and len(predicate.expressions) == 2:
                    parts = tuple(exp.EQ(this=predicate.this.copy(), expression=value.copy()) for value in predicate.expressions)
                if parts:
                    left, right = base.copy(), base.copy()
                    for query, part in zip((left, right), parts):
                        query.set('where', exp.Where(this=part.copy()))
                        query.set('order', None)
                        query.set('limit', None)
                    add(exp.Intersect(this=left, expression=right, distinct=True), 106)
            negative = bool(re.search(r"\b(?:no|without|not|don't|doesn't)\b", question))
            if negative:
                for not_node in base.find_all(exp.Not):
                    if not isinstance(not_node.this, exp.In):
                        continue
                    sub = not_node.this.args.get('query')
                    sub = sub.this if isinstance(sub, exp.Subquery) else sub
                    where = sub.args.get('where') if isinstance(sub, exp.Select) else None
                    if where and isinstance(where.this, exp.Is) and isinstance(where.this.expression, exp.Null):
                        changed = base.copy()
                        target = list(changed.find_all(exp.Not))[list(base.find_all(exp.Not)).index(not_node)]
                        sub2 = target.this.args['query']
                        sub2 = sub2.this if isinstance(sub2, exp.Subquery) else sub2
                        sub2.set('where', None)
                        add(changed, 104)
                # "not associated with X" requires subtracting all matching
                # entities, rather than keeping rows associated with other Xs.
                if condition and isinstance(condition.this, exp.NEQ) and base.args.get('joins'):
                    tables = list(_outer_nodes(base, exp.Table))
                    projected_tables = {col.table.lower() for expr in selected for col in expr.find_all(exp.Column) if col.table}
                    if len(projected_tables) == 1:
                        entity = next((table for table in tables if table.alias_or_name.lower() in projected_tables), None)
                        if entity is not None:
                            left = exp.select(*[expr.copy() for expr in base.expressions]).from_(entity.copy())
                            right = base.copy()
                            right.set('where', exp.Where(this=exp.EQ(this=condition.this.this.copy(), expression=condition.this.expression.copy())))
                            right.set('order', None)
                            right.set('limit', None)
                            add(exp.Except(this=left, expression=right, distinct=True), 99)
            # Extra joins can wrongly remove rows from a simple listing.
            if base.args.get('joins') and not any(base.args.get(key) for key in ('where', 'group', 'having', 'order', 'limit')) and not aggregates:
                tables = list(_outer_nodes(base, exp.Table))
                owners = {col.table.lower() for expr in selected for col in expr.find_all(exp.Column) if col.table}
                if len(owners) == 1:
                    entity = next((table for table in tables if table.alias_or_name.lower() in owners), None)
                    if entity is not None:
                        changed = base.copy()
                        changed.set('from', exp.From(this=entity.copy()))
                        changed.set('joins', None)
                        add(changed, 88)
            # Strictness is checked, rather than inferred from the example rows.
            comparisons = list(base.find_all(exp.GT)) + list(base.find_all(exp.GTE)) + list(base.find_all(exp.LT)) + list(base.find_all(exp.LTE))
            for comparison in comparisons[:4]:
                if not isinstance(comparison.expression, exp.Literal) or comparison.expression.is_string:
                    continue
                replacement_class = {exp.GT:exp.GTE, exp.GTE:exp.GT, exp.LT:exp.LTE, exp.LTE:exp.LT}[type(comparison)]
                changed = base.copy()
                clone_comparisons = list(changed.find_all(exp.GT)) + list(changed.find_all(exp.GTE)) + list(changed.find_all(exp.LT)) + list(changed.find_all(exp.LTE))
                target = clone_comparisons[comparisons.index(comparison)]
                target.replace(replacement_class(this=target.this.copy(), expression=target.expression.copy()))
                priority = 104 if ((type(comparison) is exp.GT and 'at least' in question) or (type(comparison) is exp.LT and 'at most' in question)) else 66
                add(changed, priority)
    return sorted(generated.values(), key=lambda item:(-item[0],item[1]))[:48]
