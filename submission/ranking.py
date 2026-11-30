"""Generic question/SQL agreement and structural aggregate repairs.

Rules were designed from the training split. No database access, task identifiers,
reference SQL, or row-value lookup is used at inference time.
"""
import re
import sqlglot
from sqlglot import exp


def parse(sql):
    try:
        return sqlglot.parse_one(sql, read='sqlite')
    except (sqlglot.errors.SqlglotError, RecursionError, ValueError):
        return None


def unalias(node):
    return node.this if isinstance(node, exp.Alias) else node


def label_key(text):
    text = str(text).lower()
    text = re.sub(r'\b(?:t\d+|[a-z_][a-z_0-9]*)\.', '', text)
    return re.sub(r'[^a-z0-9*]', '', text)


def frequency_question(question):
    return bool(re.search(r'\b(?:most|least) (?:common|frequent|popular)|\boccurs? most frequently\b', question.lower()))


def semantic_rank(question, sql, example):
    """Higher means closer to the question/output contract, independent of rows."""
    tree = parse(sql)
    if tree is None:
        return -100.0
    q = question.lower()
    select = tree if isinstance(tree, exp.Select) else tree.find(exp.Select)
    if select is None:
        return -100.0
    score = 0.0
    expressions = [unalias(node) for node in select.expressions]
    labels = example.get('columns', [])
    if len(expressions) != len(labels):
        score -= 8 * abs(len(expressions) - len(labels))
    for expression, label in zip(expressions, labels):
        expected = label_key(label)
        actual = label_key(expression.sql(dialect='sqlite'))
        if actual == expected:
            score += 1
        elif isinstance(expression, exp.Column) and label_key(expression.name) == expected:
            score += 1
        elif re.match(r'^(count|sum|avg|max|min)\(', str(label), re.I):
            parsed_label = parse('SELECT ' + str(label))
            if parsed_label:
                expected_expression = parsed_label.expressions[0]
                if type(expression) is type(expected_expression):
                    score += 0.5
                else:
                    score -= 2
    if re.search(r'\b(?:distinct|unique|different)\b', q):
        score += 1 if select.args.get('distinct') or any(isinstance(n, exp.Distinct) for n in tree.walk()) else -1
    if frequency_question(q):
        score += 2 if tree.find(exp.Count) else -3
        score += 1 if select.args.get('group') else -1
    if 'both' in q:
        if tree.find(exp.Intersect):
            score += 2
        for node in tree.find_all(exp.And):
            left, right = node.this, node.expression
            if isinstance(left, exp.EQ) and isinstance(right, exp.EQ) and left.this == right.this and left.expression != right.expression:
                score -= 5
    if re.search(r"\b(?:no|without|not|don't|doesn't)\b", q):
        for node in tree.find_all(exp.Not):
            if isinstance(node.this, exp.In):
                sub = node.this.args.get('query')
                sub = sub.this if isinstance(sub, exp.Subquery) else sub
                where = sub.args.get('where') if isinstance(sub, exp.Select) else None
                if where and isinstance(where.this, exp.Is) and isinstance(where.this.expression, exp.Null):
                    score -= 3
    if re.search(r'\b(?:average|avg)\b', q) and not tree.find(exp.Avg):
        score -= 2
    if re.search(r'\b(?:total|sum)\b', q) and any(label.lower().startswith('sum(') for label in labels):
        score += 1 if tree.find(exp.Sum) else -2
    if re.search(r'\b(?:total|sum)\b', q) and re.search(r'\b(?:than|above|below|over|under)\b', q):
        score += 2 if tree.find(exp.Sum) and select.args.get('having') else -1
    if re.search(r'\b(?:all|every)\b', q):
        for comparison in tree.find_all(exp.Predicate):
            if type(comparison) in (exp.GT, exp.GTE, exp.LT, exp.LTE) and isinstance(comparison.expression, exp.Subquery):
                sub = comparison.expression.this
                if isinstance(sub, exp.Select) and len(sub.expressions) == 1:
                    expected = exp.Max if type(comparison) in (exp.GT, exp.GTE) else exp.Min
                    score += 2 if isinstance(unalias(sub.expressions[0]), expected) else -1
    return score


def structural_candidates(observation):
    """Yield unexecuted proposals; caller must verify them with official check."""
    question = observation['task']['question'].lower()
    checks = [e for e in observation['history'] if e['tool'] == 'check']
    # Later executable repairs are a better substrate than the original draft.
    sources = [e['sql'] for e in reversed(checks) if e['observation'].get('ok')]
    sources += [observation['issue_sql']]
    seen = set()
    output = []
    def add(tree):
        sql = tree.sql(dialect='sqlite')
        if sql not in seen and len(sql.encode('utf-8')) <= 16000:
            seen.add(sql)
            output.append(sql)
    for source in sources:
        tree = parse(source)
        if not isinstance(tree, exp.Select):
            continue
        selected = [unalias(node) for node in tree.expressions]
        scalar = [node.copy() for node in selected if not node.find(exp.AggFunc)]
        if frequency_question(question) and scalar:
            variant = tree.copy()
            if not variant.args.get('group'):
                variant.set('group', exp.Group(expressions=scalar))
            variant.set('order', exp.Order(expressions=[exp.Ordered(this=exp.Count(this=exp.Star()), desc='least' not in question)]))
            variant.set('limit', exp.Limit(expression=exp.Literal.number(1)))
            add(variant)
        # Numerically largest grouped total, e.g. year with most degrees.
        if re.search(r'\b(?:most|highest|greatest|largest|lowest|smallest|least)\b', question):
            order = tree.args.get('order')
            if order and scalar and not tree.args.get('group') and len(order.expressions) == 1:
                order_value = order.expressions[0].this
                if isinstance(order_value, exp.Column) and not any(order_value == node for node in scalar):
                    variant = tree.copy()
                    variant.set('group', exp.Group(expressions=scalar))
                    variant.args['order'].expressions[0].set('this', exp.Sum(this=order_value.copy()))
                    add(variant)
        # Contradictory per-row conditions may express intersection of entities.
        condition = tree.args.get('where')
        if condition and 'both' in question and isinstance(condition.this, exp.And):
            a, b = condition.this.this, condition.this.expression
            if isinstance(a, exp.Binary) and isinstance(b, exp.Binary) and isinstance(a.this, exp.Column) and a.this == b.this:
                left, right = tree.copy(), tree.copy()
                left.set('where', exp.Where(this=a.copy()))
                right.set('where', exp.Where(this=b.copy()))
                left.set('order', None)
                right.set('order', None)
                add(exp.Intersect(this=left, expression=right, distinct=True))
        # NULL filtering inside NOT IN negates the intended absence test.
        if re.search(r"\b(?:no|without|not|don't|doesn't)\b", question):
            for node in tree.find_all(exp.Not):
                if isinstance(node.this, exp.In):
                    sub = node.this.args.get('query')
                    sub = sub.this if isinstance(sub, exp.Subquery) else sub
                    where = sub.args.get('where') if isinstance(sub, exp.Select) else None
                    if where and isinstance(where.this, exp.Is) and isinstance(where.this.expression, exp.Null):
                        variant = tree.copy()
                        target = list(variant.find_all(exp.Not))[list(tree.find_all(exp.Not)).index(node)]
                        sub2 = target.this.args['query']
                        sub2 = sub2.this if isinstance(sub2, exp.Subquery) else sub2
                        sub2.set('where', None)
                        add(variant)
    return output
