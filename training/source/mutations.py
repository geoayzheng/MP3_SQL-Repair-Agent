"""Small, bounded SQL edits derived from public metadata and tool feedback.

The candidate generator never opens benchmark files. Column labels are parsed as
expressions, validated, then mapped into the candidate's existing table scope.
No example result values are copied into SQL.
"""
from collections import Counter
import re

import sqlglot
from sqlglot import exp


def _parse(sql):
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
        return tree if isinstance(tree, exp.Select) else None
    except (sqlglot.errors.SqlglotError, ValueError, RecursionError):
        return None


def _bare(expression):
    return expression.this if isinstance(expression, exp.Alias) else expression


def _key(expression):
    node = _bare(expression).copy()
    for column in node.find_all(exp.Column):
        column.set("table", None)
        column.set("db", None)
        column.set("catalog", None)
    return re.sub(r'[\s"`\[\]]', "", node.sql(dialect="sqlite")).lower()


def _outer_nodes(tree, kind):
    for node in tree.find_all(kind):
        if node.find_ancestor(exp.Select) is tree:
            yield node


def _desired_labels(labels):
    desired = []
    for label in labels:
        if not isinstance(label, str) or not label or len(label) > 180:
            return None
        # Labels describe SELECT expressions, never clauses or statement bodies.
        if re.search(r';|--|/\*|\b(?:SELECT|FROM|WHERE|UNION|JOIN|AS)\b', label, re.I):
            return None
        parsed = _parse("SELECT " + label)
        if parsed is None or len(parsed.expressions) != 1:
            return None
        expr = parsed.expressions[0]
        if isinstance(expr, (exp.Literal, exp.Alias, exp.Subquery)):
            return None
        if expr.find(exp.Select) or expr.find(exp.Subquery):
            return None
        # The known benchmark labels use columns and ordinary SQLite aggregates.
        if any(not isinstance(fn, (exp.Count, exp.Sum, exp.Avg, exp.Min, exp.Max))
               for fn in expr.find_all(exp.Func)):
            return None
        desired.append(expr)
    return desired


def _scope(tree, schema):
    available = {}
    for column in _outer_nodes(tree, exp.Column):
        if not column.is_star:
            available.setdefault(column.name.lower(), []).append(column.copy())
    if schema:
        by_table = {item["name"].lower(): item for item in schema}
        for table in _outer_nodes(tree, exp.Table):
            if table.name.lower() not in by_table:
                continue
            for item in by_table[table.name.lower()]["columns"]:
                available.setdefault(item["name"].lower(), []).append(
                    exp.column(item["name"], table=table.alias_or_name))
    return available


def _map_expression(desired, tree, schema):
    # Reuse the exact expression already present when possible, retaining aliases
    # referenced by ORDER BY and avoiding changes to join-qualified columns.
    for original in tree.expressions:
        if _key(original) == _key(desired):
            return original.copy()
    available = _scope(tree, schema)
    new = desired.copy()
    for column in list(new.find_all(exp.Column)):
        if column.is_star:
            continue
        choices = available.get(column.name.lower(), [])
        if not choices:
            # Without a schema, a bare new field may still be unambiguous when the
            # entire query has one table; its existence will be checked by tools.
            tables = list(_outer_nodes(tree, exp.Table))
            if schema or len(tables) != 1:
                return None
            replacement = exp.column(column.name, table=tables[0].alias_or_name)
        else:
            # Prefer a qualification actually used in the existing query.
            replacement = next((item for item in choices if item.table), choices[0]).copy()
        if column is new:
            new = replacement
        else:
            column.replace(replacement)
    return new


def _normal(sql):
    tree = _parse(sql)
    return tree.sql(dialect="sqlite", normalize=True) if tree is not None else sql.strip()


def generate_candidates(observation, schema=None):
    """Return {sql, priority, reason} edits sorted by evidence, highest first."""
    history = observation.get("history", [])
    labels = observation.get("example", {}).get("columns", [])
    expected_rows = observation.get("example", {}).get("row_count", 0)
    desired = _desired_labels(labels)
    checks = {event["sql"]: event["observation"] for event in history
              if event.get("tool") in ("check", "execute")}
    if schema is None:
        schema = next((event["observation"] for event in history
                       if event.get("tool") == "schema"), None)
    suggestions = []
    for event in history:
        if event.get("tool") == "repair_hint":
            suggestions.extend(sql for sql in event["observation"] if isinstance(sql, str))
    counts = Counter(suggestions)
    sources = list(dict.fromkeys(suggestions + list(checks) + [observation["issue_sql"]]))
    used = {_normal(sql) for sql in checks}
    generated = {}
    question = observation.get("task", {}).get("question", "").lower()
    distinct_word = bool(re.search(r"\b(?:distinct|different|unique)\b", question))

    def add(tree, priority, reason, source):
        try:
            sql = tree.sql(dialect="sqlite")
            key = _normal(sql)
        except (sqlglot.errors.SqlglotError, ValueError, RecursionError):
            return
        if key in used or len(sql.encode("utf-8")) > 16000:
            return
        # Shared-hint consensus is only a small tie-breaker, never an oracle.
        priority += min(counts[source], 3) * .25
        if checks.get(source, {}).get("matches_example"):
            priority -= 5
        record = {"sql": sql, "priority": priority, "reason": reason}
        if key not in generated or priority > generated[key]["priority"]:
            generated[key] = record

    for source in sources[:12]:
        if not isinstance(source, str) or len(source) > 16000:
            continue
        tree = _parse(source)
        if tree is None:
            continue
        feedback = checks.get(source, {})
        actual_rows = feedback.get("row_count") if feedback.get("ok") else None
        projected = None
        if desired:
            expressions = [_map_expression(expr, tree, schema) for expr in desired]
            if all(expr is not None for expr in expressions):
                projected = tree.copy()
                projected.set("expressions", expressions)
                old_keys = [_key(expr) for expr in tree.expressions]
                new_keys = [_key(expr) for expr in expressions]
                if old_keys != new_keys:
                    same_set = sorted(old_keys) == sorted(new_keys)
                    has_aggregate = any(expr.find(exp.AggFunc) for expr in desired)
                    priority = (103 if same_set else 99 if len(old_keys) != len(new_keys)
                                else 96 if has_aggregate else 88)
                    add(projected, priority, "align_projection_with_public_columns", source)

        # DISTINCT fixes are strongest when real feedback demonstrates the wrong
        # number of rows, and otherwise remain low-priority semantic alternatives.
        for base in [tree] + ([projected] if projected is not None else []):
            aggregate = any(expr.find(exp.AggFunc) for expr in base.expressions)
            if not aggregate:
                changed = base.copy()
                has_distinct = bool(base.args.get("distinct"))
                changed.set("distinct", None if has_distinct else exp.Distinct())
                if has_distinct:
                    priority = 91 if actual_rows is not None and actual_rows < expected_rows else 55
                elif actual_rows is not None and actual_rows > expected_rows:
                    priority = 94
                else:
                    priority = 78 if distinct_word else 54
                add(changed, priority, "remove_distinct" if has_distinct else "add_distinct", source)

            for index, expression in enumerate(base.expressions):
                count = _bare(expression)
                if not isinstance(count, exp.Count):
                    continue
                operand = count.this
                if isinstance(operand, exp.Distinct):
                    changed = base.copy()
                    new_count = _bare(changed.expressions[index])
                    new_count.set("this", exp.Star())
                    add(changed, 93 if not distinct_word else 65,
                        "count_all_rows_instead_of_distinct", source)
                    if len(operand.expressions) == 1:
                        changed = base.copy()
                        new_count = _bare(changed.expressions[index])
                        new_count.set("this", operand.expressions[0].copy())
                        add(changed, 84, "count_nonnull_instead_of_distinct", source)
                elif isinstance(operand, exp.Column) and not operand.is_star:
                    changed = base.copy()
                    new_count = _bare(changed.expressions[index])
                    new_count.set("this", exp.Distinct(expressions=[operand.copy()]))
                    add(changed, 85 if distinct_word else 58, "count_distinct_values", source)
                    changed = base.copy()
                    _bare(changed.expressions[index]).set("this", exp.Star())
                    add(changed, 79, "count_rows_including_nulls", source)
    return sorted(generated.values(), key=lambda item: (-item["priority"], item["sql"]))[:40]


def candidate_sqls(observation, schema=None):
    return [candidate["sql"] for candidate in generate_candidates(observation, schema)]
