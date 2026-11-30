"""Training-derived relational multiplicity checks, without data-file access.

Proposals must be checked through the official tool. `preference` is an additive
semantic score, independent of example row values and task identities.
"""
import re
import sqlglot
from sqlglot import exp
from schema_repairs import Graph, _repair_scope


def _parse(sql):
    try:
        node = sqlglot.parse_one(sql, read="sqlite")
        return node if isinstance(node, exp.Select) else None
    except (sqlglot.errors.SqlglotError, ValueError, RecursionError):
        return None


def _bare(expr):
    return expr.this if isinstance(expr, exp.Alias) else expr


def _nodes(tree, kind):
    return [node for node in tree.find_all(kind) if node.find_ancestor(exp.Select) is tree]


def _inside(node, ancestor):
    parent = node.parent
    while parent is not None:
        if parent is ancestor:
            return True
        parent = parent.parent
    return False


def _words(text):
    return set(re.findall(r"[a-z]+", text.lower()))


def _stem(word):
    return word[:-3] + "y" if word.endswith("ies") else word.rstrip("s")


def _table_mentioned(table, question):
    pieces = {_stem(word) for word in _words(table)} - {"ref", "in", "of", "and", "the"}
    words = {_stem(word) for word in _words(question)}
    return bool(pieces & words)


def _scope(tree, schema):
    tables = {table["name"].lower(): table for table in (schema or [])}
    return {table.alias_or_name.lower(): tables[table.name.lower()] for table in _nodes(tree, exp.Table)
            if table.name.lower() in tables}


def _owner(column, scope):
    if column.table:
        return column.table.lower() if column.table.lower() in scope else None
    choices = [alias for alias, table in scope.items()
               if column.name.lower() in {item["name"].lower() for item in table["columns"]}]
    return choices[0] if len(choices) == 1 else None


def _fanout_average(tree, schema):
    if tree.args.get("group") or len(tree.expressions) != 1 or not tree.args.get("joins"):
        return None
    average = _bare(tree.expressions[0])
    if not isinstance(average, exp.Avg) or not isinstance(average.this, exp.Column):
        return None
    scope = _scope(tree, schema)
    alias = _owner(average.this, scope)
    if alias is None:
        return None
    table = scope[alias]
    keys = [field["name"] for field in table["columns"] if field.get("pk")]
    if not keys:
        return None
    # A child FK pointing to the averaged entity can repeat its contribution.
    fanout = any(other_alias != alias and any(fk["table"].lower() == table["name"].lower()
                   for fk in other.get("foreign_keys", [])) for other_alias, other in scope.items())
    return (alias, keys, average.this) if fanout else None


def _nullable_filter(node):
    return isinstance(node, exp.Not) and isinstance(node.this, exp.Is) and isinstance(node.this.expression, exp.Null)


def _unrequested_distinct(question):
    return not re.search(r"\b(?:distinct|different|unique)\b", question, re.I)


def _count_unique(observation):
    return any(re.search(r"count\s*\(\s*distinct\b", str(label), re.I)
               for label in observation.get("example", {}).get("columns", []))


def _role_listing(question):
    return bool(re.search(r"^\s*who are (?:all|the)\b", question, re.I))


def _unused_joins(tree, question, schema):
    scope = _scope(tree, schema)
    used = set()
    for column in _nodes(tree, exp.Column):
        parent = column.parent
        in_join = False
        while parent is not None and parent is not tree:
            if isinstance(parent, exp.Join):
                in_join = True
                break
            parent = parent.parent
        if not in_join:
            owner = _owner(column, scope)
            if owner:
                used.add(owner)
    unused = []
    for join in tree.args.get("joins", []):
        if not isinstance(join.this, exp.Table):
            continue
        alias = join.this.alias_or_name.lower()
        if alias not in used and alias in scope and not _table_mentioned(scope[alias]["name"], question):
            unused.append(alias)
    return unused


def _dimension_joins(tree, schema):
    """Leaf parent tables whose columns are used only in their own FK join."""
    if not tree.find(exp.Count):
        return []
    scope = _scope(tree, schema)
    output = []
    for index, join in enumerate(tree.args.get("joins", [])):
        if not isinstance(join.this, exp.Table):
            continue
        alias = join.this.alias_or_name.lower()
        if alias not in scope:
            continue
        outside = [column for column in _nodes(tree, exp.Column)
                   if _owner(column, scope) == alias and not _inside(column, join)]
        if outside:
            continue
        target = scope[alias]["name"].lower()
        if any(other != alias and any(fk["table"].lower() == target for fk in item.get("foreign_keys", []))
               for other, item in scope.items()):
            output.append(index)
    return output


def _entity_group(tree, question, schema):
    group, order = tree.args.get("group"), tree.args.get("order")
    if (not group or len(group.expressions) != 1 or not order or not order.find(exp.Count)
            or not re.search(r"\b(?:most|least|greatest|fewest|largest|smallest|highest|lowest)\b", question, re.I)):
        return None
    column = group.expressions[0]
    if not isinstance(column, exp.Column) or not column.name.lower().endswith("name"):
        return None
    scope = _scope(tree, schema)
    owner = _owner(column, scope)
    if owner is None:
        return None
    table = scope[owner]
    keys = [field["name"].lower() for field in table["columns"] if field.get("pk")]
    if len(keys) != 1:
        return None
    for alias, other in scope.items():
        if alias == owner:
            continue
        for fk in other.get("foreign_keys", []):
            if fk["table"].lower() == table["name"].lower() and (fk.get("to") or "").lower() == keys[0]:
                return exp.column(fk["from"], table=alias)
    return None


def preference(observation, sql, schema=None):
    """Additive score: lower values identify possible public-pass accidents."""
    tree = _parse(sql)
    if tree is None:
        return 0.0
    question = observation.get("task", {}).get("question", "").lower()
    unique = not _unrequested_distinct(question)
    score = 0.0
    if tree.args.get("distinct") and not unique and not _role_listing(question):
        score -= 1.5
    for count in _nodes(tree, exp.Count):
        if isinstance(count.this, exp.Distinct) and not unique and not _count_unique(observation):
            score -= 2.0
    if _count_unique(observation):
        selected_count = next((_bare(item) for item in tree.expressions if isinstance(_bare(item), exp.Count)), None)
        if selected_count is None or not isinstance(selected_count.this, exp.Distinct):
            score -= 5.0
    where = tree.args.get("where")
    if where and not re.search(r"\b(?:null|missing|known|available|provided|specified)\b", question):
        if _nullable_filter(where.this):
            score -= 2.0
    if schema:
        if _fanout_average(tree, schema):
            score -= 4.0
        score -= .8 * len(_dimension_joins(tree, schema))
        if _entity_group(tree, question, schema) is not None:
            score -= 1.7
        # Join-only tables may encode existence. Protect tables explicitly named
        # by the question, and avoid removing implicit counting relations here.
        if not any(expr.find(exp.Count) for expr in tree.expressions) and not tree.args.get("group"):
            score -= 2.5 * len(_unused_joins(tree, question, schema))
    for join in tree.args.get("joins", []):
        if not join.args.get("on") and not join.args.get("using"):
            score -= 5.0
        if join.args.get("side") == "LEFT":
            # A NULL test is the standard, intentional anti-join pattern.
            if not (where and where.find(exp.Null)) and not re.search(r"\b(?:all|every|including|zero|none)\b", question):
                score -= 1.0
    return score


def generate(observation, schema):
    question = observation.get("task", {}).get("question", "")
    unique = not _unrequested_distinct(question)
    history = observation.get("history", [])
    checks = [event for event in history if event["tool"] == "check"]
    passing = [event["sql"] for event in reversed(checks) if event["observation"].get("matches_example")]
    sources = passing or [event["sql"] for event in reversed(checks) if event["observation"].get("ok")]
    if not sources:
        sources = [observation["issue_sql"]]
    used = set()
    for event in checks:
        tree = _parse(event["sql"])
        if tree is not None:
            used.add(tree.sql(dialect="sqlite", normalize=True))
    generated = {}
    def add(tree, priority):
        try:
            sql = tree.sql(dialect="sqlite")
            key = tree.sql(dialect="sqlite", normalize=True)
        except (sqlglot.errors.SqlglotError, ValueError, RecursionError):
            return
        if key in used or len(sql.encode("utf8")) > 16000:
            return
        if key not in generated or priority > generated[key][0]:
            generated[key] = (priority, sql)
    for source in list(dict.fromkeys(sources))[:5]:
        tree = _parse(source)
        if tree is None:
            continue
        variants = [tree]
        stripped = tree.copy()
        changed = False
        if not unique and not _role_listing(question) and stripped.args.get("distinct"):
            stripped.set("distinct", None)
            changed = True
        if not unique and not _count_unique(observation):
            for count in _nodes(stripped, exp.Count):
                if isinstance(count.this, exp.Distinct):
                    count.set("this", exp.Star())
                    changed = True
        where = stripped.args.get("where")
        if where and _nullable_filter(where.this) and not re.search(r"\b(?:null|missing|known|available|provided|specified)\b", question, re.I):
            stripped.set("where", None)
            changed = True
        if changed:
            add(stripped, 106)
            variants.append(stripped)
        for base in variants:
            group_key = _entity_group(base, question, schema)
            if group_key is not None:
                grouped = base.copy()
                grouped.set("group", exp.Group(expressions=[group_key]))
                add(grouped, 105)
            dimensions = _dimension_joins(base, schema)
            if dimensions:
                reduced = base.copy()
                reduced.set("joins", [join for index, join in enumerate(reduced.args.get("joins", [])) if index not in dimensions])
                add(reduced, 105)
                if group_key is not None:
                    reduced.set("group", exp.Group(expressions=[group_key]))
                    add(reduced, 107)
            fanout = _fanout_average(base, schema)
            if fanout:
                alias, keys, column = fanout
                inner = base.copy()
                inner.set("expressions", [exp.column(key, table=alias) for key in keys]
                          + [exp.alias_(column.copy(), column.name)])
                inner.set("distinct", exp.Distinct())
                inner.set("order", None)
                inner.set("limit", None)
                outer = exp.select(exp.Avg(this=exp.column(column.name))).from_(inner.subquery("__entities"))
                add(outer, 108)
            if schema and any(not join.args.get("on") and not join.args.get("using") for join in base.args.get("joins", [])):
                connected = base.copy()
                scope = _scope(connected, schema)
                tables = _nodes(connected, exp.Table)
                reached = {tables[0].name.lower(): tables[0].alias_or_name} if tables else {}
                graph = Graph(schema)
                fixed = False
                for join in connected.args.get("joins", []):
                    if not isinstance(join.this, exp.Table):
                        continue
                    right = join.this.name.lower()
                    if not join.args.get("on") and not join.args.get("using"):
                        path, cost = graph.path(set(reached), right)
                        if path and len(path) == 1:
                            left, lc, target, rc, weight = path[0]
                            join.set("on", exp.EQ(this=exp.column(graph.column(left, lc), table=reached[left]),
                                                 expression=exp.column(graph.column(target, rc), table=join.this.alias_or_name)))
                            join.set("kind", None)
                            fixed = True
                    reached[right] = join.this.alias_or_name
                if fixed:
                    add(connected, 108)
            if schema and _unused_joins(base, question, schema):
                pruned = base.copy()
                graph = Graph(schema)
                changed, valid = _repair_scope(pruned, graph, question, prune=True)
                if changed and valid:
                    add(pruned, 104)
            if any(join.args.get("side") == "LEFT" for join in base.args.get("joins", [])):
                where = base.args.get("where")
                if not (where and where.find(exp.Null)):
                    inner = base.copy()
                    for join in inner.args.get("joins", []):
                        if join.args.get("side") == "LEFT":
                            join.set("side", None)
                    add(inner, 99)
    return sorted(generated.values(), key=lambda item: (-item[0], item[1]))[:16]
