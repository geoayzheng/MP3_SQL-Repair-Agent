"""Schema-only SQL repair through identifier resolution and short join paths.

All inputs arrive through the official observation/schema tools. There is no
filesystem, network, database or task-identity access in this module.
"""
from collections import defaultdict
from difflib import SequenceMatcher
import heapq
import re

import sqlglot
from sqlglot import exp


def _parse(sql):
    try:
        node = sqlglot.parse_one(sql, read="sqlite")
        return node if isinstance(node, exp.Query) else None
    except (sqlglot.errors.SqlglotError, RecursionError, ValueError):
        return None


def _norm(word):
    return re.sub(r"[^a-z0-9]", "", word.lower()).rstrip("s")


def _nodes(select, kind):
    return [node for node in select.find_all(kind)
            if node.find_ancestor(exp.Select) is select]


def _bare(expr):
    return expr.this if isinstance(expr, exp.Alias) else expr


def _key(expr):
    node = _bare(expr).copy()
    for col in node.find_all(exp.Column):
        col.set("table", None)
    return re.sub(r'[\s"`\[\]]', "", node.sql(dialect="sqlite")).lower()


class Graph:
    def __init__(self, schema):
        self.tables = {table["name"].lower(): table for table in schema}
        self.columns = {key: {column["name"].lower(): column for column in table["columns"]}
                        for key, table in self.tables.items()}
        self.owners = defaultdict(list)
        self.edges = defaultdict(list)
        self.seen = set()
        for table, columns in self.columns.items():
            for column in columns:
                self.owners[column].append(table)
        for source, item in self.tables.items():
            for fk in item.get("foreign_keys", []):
                target = fk["table"].lower()
                left, right = fk["from"].lower(), (fk.get("to") or "").lower()
                if not right and target in self.columns:
                    keys = [key for key, value in self.columns[target].items() if value.get("pk")]
                    right = keys[0] if len(keys) == 1 else ""
                if source in self.columns and target in self.columns and left in self.columns[source] and right in self.columns[target]:
                    self.add(source, left, target, right, 1.0)
        # Several Spider schemas omit declared FKs. Same-name identifier fields
        # still provide a conservative fallback; generic Name/Type/Year do not.
        for column, tables in self.owners.items():
            if not (re.search(r"(?:_id|id|_code|code|classroom|ssn)$", column) and column not in {"id", "code"}):
                continue
            for i, left in enumerate(tables):
                for right in tables[i + 1:]:
                    weight = 1.8 if self.columns[left][column].get("pk") or self.columns[right][column].get("pk") else 2.3
                    self.add(left, column, right, column, weight)

    def add(self, left, lc, right, rc, weight):
        if left == right:
            return
        identity = (left, lc, right, rc)
        if identity in self.seen:
            return
        self.seen.add(identity)
        self.seen.add((right, rc, left, lc))
        self.edges[left].append((right, lc, rc, weight))
        self.edges[right].append((left, rc, lc, weight))

    def path(self, starts, target):
        if target in starts:
            return [], 0.0
        queue = [(0.0, table, ()) for table in sorted(starts)]
        heapq.heapify(queue)
        best = {}
        while queue:
            cost, table, path = heapq.heappop(queue)
            if table in best and best[table] <= cost:
                continue
            best[table] = cost
            if table == target:
                return list(path), cost
            if len(path) >= 4:
                continue
            for neighbor, lc, rc, weight in sorted(self.edges[table]):
                heapq.heappush(queue, (cost + weight, neighbor,
                                      path + ((table, lc, neighbor, rc, weight),)))
        return None, 100.0

    def name(self, table):
        return self.tables[table]["name"]

    def column(self, table, column):
        return self.columns[table][column]["name"]


def _table_map(select, graph):
    result = {}
    for table in _nodes(select, exp.Table):
        if table.name.lower() in graph.tables:
            result[table.alias_or_name.lower()] = (table.name.lower(), table)
    return result


def _join_ancestor(column, select):
    parent = column.parent
    while parent is not None and parent is not select:
        if isinstance(parent, exp.Join):
            return parent
        parent = parent.parent
    return None


def _valid_column(column, aliases, graph, projected_aliases):
    if column.is_star:
        return True
    name, qualifier = column.name.lower(), column.table.lower()
    if qualifier in aliases:
        return name in graph.columns[aliases[qualifier][0]]
    if qualifier:
        return False
    return name in projected_aliases or any(name in graph.columns[table] for table, _ in aliases.values())


def _fix_table_names(select, graph):
    changed = False
    for table in _nodes(select, exp.Table):
        original = table.name.lower()
        if original in graph.tables:
            continue
        scores = sorted(((SequenceMatcher(None, _norm(original), _norm(name)).ratio(), name)
                         for name in graph.tables), reverse=True)
        if scores and scores[0][0] >= .82 and (len(scores) == 1 or scores[0][0] - scores[1][0] > .08):
            replacement = graph.name(scores[0][1])
            if not table.alias:
                for col in _nodes(select, exp.Column):
                    if col.table.lower() == original:
                        col.set("table", exp.to_identifier(replacement))
            table.set("this", exp.to_identifier(replacement))
            changed = True
    return changed


def _repair_scope(select, graph, question, prune=False):
    changed = _fix_table_names(select, graph)
    aliases = _table_map(select, graph)
    if not aliases or len(aliases) != len(_nodes(select, exp.Table)):
        return False, False
    table_aliases = defaultdict(list)
    for alias, (table, node) in aliases.items():
        table_aliases[table].append(node.alias_or_name)
    # Self joins have distinct identities and are left to the original planner.
    if any(len(values) > 1 for values in table_aliases.values()):
        return changed, False
    known = set(table_aliases)
    projected_aliases = {item.alias.lower() for item in select.expressions if item.alias}
    outer_aliases = {}
    outer = select.find_ancestor(exp.Select)
    while outer is not None:
        for alias, value in _table_map(outer, graph).items():
            if alias not in aliases and alias not in outer_aliases:
                outer_aliases[alias] = value
        outer = outer.find_ancestor(exp.Select)
    invalid_join = False
    unresolved = False
    required = set()
    for col in _nodes(select, exp.Column):
        if col.is_star:
            continue
        join = _join_ancestor(col, select)
        name, qualifier = col.name.lower(), col.table.lower()
        # A correlated outer reference is not a missing local table. Rebinding
        # it would silently turn correlation predicates into tautologies.
        if qualifier in outer_aliases and name in graph.columns[outer_aliases[qualifier][0]]:
            continue
        if _valid_column(col, aliases, graph, projected_aliases):
            if qualifier and join is None:
                required.add(aliases[qualifier][0])
            elif not qualifier and join is None:
                owners = [table for table in known if name in graph.columns[table]]
                if owners and name not in projected_aliases:
                    owner = owners[0]
                    if len(owners) > 1:
                        owner = max(owners, key=lambda table: int(_norm(table) in _norm(question)))
                    required.add(owner)
                    col.set("table", exp.to_identifier(table_aliases[owner][0]))
                    changed |= len(owners) > 1
            continue
        if join is not None:
            invalid_join = True
            continue
        owners = list(graph.owners.get(name, []))
        # Fix a spelling variation inside a correctly identified table first.
        if not owners and qualifier in aliases:
            table = aliases[qualifier][0]
            similar = sorted(((SequenceMatcher(None, _norm(name), _norm(other)).ratio(), other)
                              for other in graph.columns[table]), reverse=True)
            if similar and similar[0][0] >= .86 and (len(similar) == 1 or similar[0][0] - similar[1][0] > .1):
                name = similar[0][1]
                col.set("this", exp.to_identifier(graph.column(table, name)))
                owners = [table]
        if not owners:
            unresolved = True
            continue
        ranked = []
        for table in owners:
            path, cost = graph.path(known, table)
            if path is None:
                continue
            qualifier_fit = SequenceMatcher(None, _norm(qualifier), _norm(table)).ratio() if qualifier else 0
            question_fit = int(_norm(table) in _norm(question))
            ranked.append((cost - .6 * qualifier_fit - .2 * question_fit, table, path))
        ranked.sort()
        if not ranked:
            unresolved = True
            continue
        _, table, path = ranked[0]
        required.add(table)
        if table not in table_aliases:
            table_aliases[table] = [graph.name(table)]
        col.set("table", exp.to_identifier(table_aliases[table][0]))
        col.set("this", exp.to_identifier(graph.column(table, name)))
        changed = True
    if unresolved:
        return changed, False
    add_tables = required - known
    if not (invalid_join or add_tables or prune):
        return changed, True
    if prune:
        # Remove only tables that provide no projected/filter/group/order field.
        # Counting rows is deliberately excluded because every join contributes.
        if prune != "count" and any(_bare(item).find(exp.Count) is not None for item in select.expressions):
            terminals = known | required
        else:
            terminals = required or known
    else:
        terminals = known | required
    if terminals == known and not invalid_join and not add_tables:
        return changed, True
    if not terminals:
        return changed, True
    base_tables = _nodes(select, exp.Table)
    base = next((table.name.lower() for table in base_tables if table.name.lower() in terminals), sorted(terminals)[0])
    connected = {base}
    edges = []
    while terminals - connected:
        options = []
        for target in terminals - connected:
            path, cost = graph.path(connected, target)
            if path is not None:
                options.append((cost, target, path))
        if not options:
            return changed, False
        _, _, path = min(options)
        for edge in path:
            if edge[2] not in connected:
                edges.append(edge)
                connected.add(edge[2])
    def table_expr(table):
        alias = table_aliases.get(table, [graph.name(table)])[0]
        node = exp.to_table(graph.name(table))
        if alias.lower() != table:
            node.set("alias", exp.TableAlias(this=exp.to_identifier(alias)))
        return node
    select.from_(table_expr(base), copy=False)
    new_joins = []
    for left, lc, right, rc, weight in edges:
        la = table_aliases.get(left, [graph.name(left)])[0]
        ra = table_aliases.get(right, [graph.name(right)])[0]
        condition = exp.EQ(this=exp.column(graph.column(left, lc), table=la),
                           expression=exp.column(graph.column(right, rc), table=ra))
        new_joins.append(exp.Join(this=table_expr(right), on=condition))
    select.set("joins", new_joins)
    return True, True


def _align_projection(tree, labels, graph):
    if not isinstance(tree, exp.Select) or not labels or len(labels) > 12:
        return None
    if any(not isinstance(label, str) or len(label) > 160 or re.search(r';|--|/\*|\b(?:SELECT|FROM|WHERE|UNION|JOIN|AS)\b', label, re.I) for label in labels):
        return None
    desired = _parse("SELECT " + ",".join(labels))
    if not isinstance(desired, exp.Select) or len(desired.expressions) != len(labels):
        return None
    available = list(tree.expressions)
    result = []
    aliases = _table_map(tree, graph)
    for expected in desired.expressions:
        matches = [i for i, item in enumerate(available) if _key(item) == _key(expected)]
        if matches:
            result.append(available.pop(matches[0]).copy())
            continue
        expression = expected.copy()
        for column in expression.find_all(exp.Column):
            if column.is_star:
                continue
            matches = [(alias, table) for alias, (table, _) in aliases.items()
                       if column.name.lower() in graph.columns[table]]
            old = [item for item in _nodes(tree, exp.Column) if item.name.lower() == column.name.lower() and item.table.lower() in aliases]
            if old:
                column.set("table", old[0].args.get("table").copy())
            elif len(matches) == 1:
                column.set("table", exp.to_identifier(matches[0][0]))
            elif not matches:
                # _repair_scope will find the table and add the necessary path.
                column.set("table", None)
            else:
                return None
        result.append(expression)
    if [_key(item) for item in tree.expressions] == [_key(item) for item in result]:
        return None
    changed = tree.copy()
    changed.set("expressions", result)
    kept_aliases = {item.alias.lower() for item in result if item.alias}
    old_aliases = {item.alias.lower(): _bare(item) for item in tree.expressions if item.alias}
    for clause_name in ("order", "having", "group"):
        clause = changed.args.get(clause_name)
        if clause is not None:
            for column in list(clause.find_all(exp.Column)):
                if not column.table and column.name.lower() in old_aliases and column.name.lower() not in kept_aliases:
                    column.replace(old_aliases[column.name.lower()].copy())
    return changed


def generate(observation, schema):
    """Return bounded (priority, SQL) candidates; no evaluation side effects."""
    if not schema:
        return []
    graph = Graph(schema)
    history = observation.get("history", [])
    sources = []
    checked = set()
    errors = {}
    for event in history:
        if event["tool"] == "repair_hint":
            sources.extend(item for item in event["observation"] if isinstance(item, str))
        elif event["tool"] in ("check", "execute"):
            checked.add(event["sql"])
            sources.append(event["sql"])
            errors[event["sql"]] = not event["observation"].get("ok", False)
    sources.append(observation["issue_sql"])
    question = observation.get("task", {}).get("question", "")
    labels = observation.get("example", {}).get("columns", [])
    generated = {}
    used = set()
    for sql in checked:
        tree = _parse(sql)
        used.add(tree.sql(dialect="sqlite", normalize=True) if tree is not None else sql.strip())
    def add(tree, score):
        try:
            sql = tree.sql(dialect="sqlite")
            canonical = tree.sql(dialect="sqlite", normalize=True)
        except (sqlglot.errors.SqlglotError, RecursionError, ValueError):
            return
        if canonical not in used and len(sql.encode("utf8")) <= 16000:
            old = generated.get(canonical)
            if old is None or score > old[0]:
                generated[canonical] = (score, sql)
    for sql in list(dict.fromkeys(sources))[:12]:
        original = _parse(sql)
        if original is None:
            continue
        variants = [(original.copy(), False)]
        projected = _align_projection(original, labels, graph)
        if projected is not None:
            variants.append((projected, True))
        for variant, is_projected in variants:
            for prune in (False, True, "count"):
                tree = variant.copy()
                changed = False
                valid = True
                for select in reversed(list(tree.find_all(exp.Select))):
                    fixed, ok = _repair_scope(select, graph, question, prune=prune)
                    changed |= fixed
                    valid &= ok
                if valid and (changed or is_projected):
                    score = (104 if errors.get(sql) else 91) + (1 if is_projected else 0) - (15 if prune == "count" else 8 if prune else 0)
                    add(tree, score)
                    # Inner-join semantics are common in training SQL, while
                    # generated hints often introduce unnecessary LEFT joins.
                    if any(join.args.get("side") == "LEFT" for join in tree.find_all(exp.Join)):
                        inner = tree.copy()
                        for join in inner.find_all(exp.Join):
                            if join.args.get("side") == "LEFT":
                                join.set("side", None)
                        add(inner, score - 3)
    return sorted(generated.values(), key=lambda item: (-item[0], item[1]))[:30]
