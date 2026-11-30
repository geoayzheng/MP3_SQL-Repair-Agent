"""One-column active value grounding through the official execute action.

The module never opens data files. Observed database cells may only correct an
existing input predicate, never become answer rows or task-specific SQL outputs.
"""
from difflib import SequenceMatcher
import re
import unicodedata

import sqlglot
from sqlglot import exp

MARKER = "__ground_value"


def _parse(sql):
    try:
        return sqlglot.parse_one(sql, read="sqlite")
    except (sqlglot.errors.SqlglotError, RecursionError, ValueError):
        return None


def _normalize(value):
    text = unicodedata.normalize("NFKD", str(value)).casefold()
    return re.sub(r"[^a-z0-9]", "", text)


def _sources(observation):
    sources = []
    for event in reversed(observation.get("history", [])):
        if event["tool"] == "check":
            sources.append(event["sql"])
        elif event["tool"] == "repair_hint":
            sources.extend(value for value in event["observation"] if isinstance(value, str))
    sources.append(observation["issue_sql"])
    return list(dict.fromkeys(sources))[:12]


def _scope(column, schema):
    select = column.find_ancestor(exp.Select)
    if select is None:
        return None
    tables = {table["name"].lower(): table for table in schema}
    candidates = []
    for source in select.find_all(exp.Table):
        if source.find_ancestor(exp.Select) is not select or source.name.lower() not in tables:
            continue
        if column.table and column.table.lower() not in {source.name.lower(), source.alias_or_name.lower()}:
            continue
        table = tables[source.name.lower()]
        for field in table["columns"]:
            if field["name"].lower() == column.name.lower():
                candidates.append((table, field, source.alias_or_name))
    return candidates[0] if len(candidates) == 1 else None


def _predicates(tree, schema):
    for node in tree.walk():
        if isinstance(node, (exp.EQ, exp.NEQ, exp.Like, exp.GT, exp.LT, exp.GTE, exp.LTE)):
            if isinstance(node.this, exp.Column) and isinstance(node.expression, exp.Literal):
                column, literal = node.this, node.expression
                scope = _scope(column, schema)
                if scope and len(str(literal.this)) <= 150:
                    yield node, column, literal, scope
        elif isinstance(node, exp.In) and isinstance(node.this, exp.Column):
            scope = _scope(node.this, schema)
            if scope:
                for literal in node.expressions:
                    if isinstance(literal, exp.Literal) and len(str(literal.this)) <= 150:
                        yield node, node.this, literal, scope


def _quote(value):
    return "'" + str(value).replace("'", "''") + "'"


def _ident(value):
    return '"' + value.replace('"', '""') + '"'


def probe(observation, schema):
    """Choose at most one ordinary SELECT DISTINCT probe of one relevant field."""
    if not schema:
        return None
    history = observation.get("history", [])
    if any(event["tool"] == "execute" and MARKER in event.get("sql", "") for event in history):
        return None
    # Leave at least one charged check to validate the grounded repair.
    if observation.get("remaining", 8) < 2:
        return None
    checked = {event["sql"]: event["observation"] for event in history if event["tool"] == "check"}
    choices = []
    question = observation.get("task", {}).get("question", "").casefold()
    for rank, sql in enumerate(_sources(observation)):
        tree = _parse(sql)
        if tree is None:
            continue
        feedback = checked.get(sql, {})
        rows = feedback.get("rows", [])
        empty = feedback.get("row_count") == 0 or rows in ([[0]], [[None]])
        if feedback.get("matches_example") and not empty:
            continue
        for node, column, literal, (table, field, alias) in _predicates(tree, schema):
            text = str(literal.this)
            is_date = bool(re.search(r"date|year|time", field["name"], re.I))
            if not literal.is_string and not (is_date and re.fullmatch(r"(?:19|20)\d{2}", text)):
                continue
            if not text.strip() or len(text) > 80:
                continue
            priority = 40 + 15 * empty + 6 * bool(feedback.get("ok")) - rank * .1
            priority += 5 * bool(re.search(r"gender|sex|status|type|code|name|brand|color|country|relation|wifi", field["name"], re.I))
            priority += 4 * (text.strip("%_").casefold() in question)
            priority -= 15 * isinstance(node, (exp.GT, exp.LT, exp.GTE, exp.LTE))
            choices.append((priority, table["name"], field["name"], text))
    if not choices:
        return None
    _, table, column, literal = max(choices)
    field = _ident(column)
    needle = literal.strip("%_")
    # Prioritize lexical neighbors, while retaining other categories when the
    # intended value is encoded as a short code such as M/F or Y/N.
    lowered = "LOWER(CAST(" + field + " AS TEXT))"
    needle_sql = "LOWER(" + _quote(needle) + ")"
    sql = ("SELECT DISTINCT " + field + " AS " + MARKER + " FROM " + _ident(table)
           + " WHERE " + field + " IS NOT NULL ORDER BY CASE WHEN " + lowered + " = " + needle_sql
           + " THEN 0 WHEN INSTR(" + lowered + ", " + needle_sql + ") > 0 THEN 1 ELSE 2 END, "
           + field + " LIMIT 8")
    return sql if len(sql.encode("utf8")) <= 16000 else None


def _observed_values(observation):
    values = {}
    for event in observation.get("history", []):
        if event["tool"] != "execute" or MARKER not in event.get("sql", ""):
            continue
        feedback = event.get("observation", {})
        if not feedback.get("ok"):
            continue
        tree = _parse(event["sql"])
        if not isinstance(tree, exp.Select) or len(tree.expressions) != 1:
            continue
        expression = tree.expressions[0]
        column = expression.this if isinstance(expression, exp.Alias) else expression
        tables = list(tree.find_all(exp.Table))
        if not isinstance(column, exp.Column) or len(tables) != 1:
            continue
        values[(tables[0].name.lower(), column.name.lower())] = [row[0] for row in feedback.get("rows", [])
                                                               if len(row) == 1 and row[0] is not None]
    return values


def _semantic_group(value, column):
    normalized = _normalize(value)
    if re.search(r"gender|sex", column, re.I):
        if normalized in {"m", "male", "man", "men"}:
            return "male"
        if normalized in {"f", "female", "woman", "women"}:
            return "female"
    if normalized in {"yes", "y", "true", "t", "1", "enabled"}:
        return "yes"
    if normalized in {"no", "n", "false", "0", "disabled"}:
        return "no"
    return None


def _matching_values(literal, values, column):
    if not literal.is_string:
        return []
    text = str(literal.this)
    if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", text):
        return []
    original = _normalize(text.strip("%_"))
    matches = []
    for value in values:
        if str(value) == text:
            continue
        normalized = _normalize(value)
        if normalized == original and original:
            matches.append((109, value))
        elif _semantic_group(text, column) and _semantic_group(text, column) == _semantic_group(value, column):
            matches.append((106, value))
        elif len(original) >= 4 and len(normalized) >= 4:
            ratio = SequenceMatcher(None, original, normalized).ratio()
            if ratio >= .86:
                matches.append((98 + ratio, value))
            elif min(len(original), len(normalized)) >= 5 and (original in normalized or normalized in original):
                matches.append((96, value))
    return sorted(matches, key=lambda pair: (-pair[0], str(pair[1])))[:2]


def generate(observation, schema):
    """Return checked-value predicate edits and conservative lexical rewrites."""
    if not schema:
        return []
    values = _observed_values(observation)
    question = observation.get("task", {}).get("question", "").lower()
    from schema_repairs import Graph, _align_projection, _repair_scope
    graph = Graph(schema)
    labels = observation.get("example", {}).get("columns", [])
    feedback = {event["sql"]: event["observation"] for event in observation.get("history", []) if event["tool"] == "check"}
    result = {}
    used = set()
    for event in observation.get("history", []):
        if event["tool"] == "check":
            tree = _parse(event["sql"])
            if tree is not None:
                used.add(tree.sql(dialect="sqlite", normalize=True))
    def register(tree, score):
        sql = tree.sql(dialect="sqlite")
        key = tree.sql(dialect="sqlite", normalize=True)
        if key not in used and len(sql.encode("utf8")) <= 16000 and (key not in result or score > result[key][0]):
            result[key] = (score, sql)
    def add(tree, score):
        if sql in feedback and not feedback[sql].get("ok"):
            score -= 5
        register(tree, score)
        projected = _align_projection(tree, labels, graph)
        if projected is not None:
            register(projected, score + .2)
        for variant in [tree] + ([projected] if projected is not None else []):
            pruned = variant.copy()
            changed, valid = False, True
            for select in reversed(list(pruned.find_all(exp.Select))):
                fixed, ok = _repair_scope(select, graph, question, prune=True)
                changed |= fixed
                valid &= ok
            if changed and valid:
                register(pruned, score - (1 if score >= 106 else 8))
    for sql in _sources(observation):
        source = _parse(sql)
        if source is None:
            continue
        predicates = list(_predicates(source, schema))
        folded = source.copy()
        fold_changed = False
        for node, column, literal, (table, field, alias) in list(_predicates(folded, schema)):
            identity = (table["name"].lower(), field["name"].lower())
            if (identity in values and literal.is_string and isinstance(node, (exp.EQ, exp.NEQ))
                    and str(literal.this) not in values[identity]):
                column.replace(exp.Lower(this=column.copy()))
                literal.replace(exp.Lower(this=literal.copy()))
                fold_changed = True
        if fold_changed:
            # Unseen labels are uncertain: rank below corrections supported by
            # an actual returned value, including close lexical alternatives.
            add(folded, 94)
        for index, (node, column, literal, (table, field, alias)) in enumerate(predicates):
            observed = values.get((table["name"].lower(), field["name"].lower()), [])
            for score, value in _matching_values(literal, observed, column.name):
                if isinstance(node, exp.Like) and score < 106:
                    continue
                changed = source.copy()
                target = list(_predicates(changed, schema))[index][2]
                if isinstance(node, exp.Like):
                    value = ("%" if str(literal.this).startswith("%") else "") + str(value) + ("%" if str(literal.this).endswith("%") else "")
                target.replace(exp.Literal.string(value) if isinstance(value, str) else exp.Literal.number(value))
                add(changed, score)
            # Date-like cells establish that a bare four-digit comparison means
            # a calendar year rather than equality with a complete timestamp.
            if re.fullmatch(r"(?:19|20)\d{2}", str(literal.this)) and any(isinstance(value, str) and re.match(r"\d{4}-\d{2}-\d{2}", value) for value in observed):
                changed = source.copy()
                target_node, target_col, target_literal, _ = list(_predicates(changed, schema))[index]
                target_col.replace(exp.Cast(this=exp.Anonymous(this="strftime", expressions=[exp.Literal.string("%Y"), target_col.copy()]), to=exp.DataType.build("INTEGER")))
                target_literal.replace(exp.Literal.number(str(literal.this)))
                add(changed, 104)
            if isinstance(node, exp.EQ) and literal.is_string:
                raw = str(literal.this)
                pattern = None
                if re.search(r"\b(?:contain|contains|containing|include|includes)\b", question):
                    pattern = "%" + raw.strip("%") + "%"
                elif re.search(r"\b(?:starts?|begins?) with\b", question):
                    pattern = raw.strip("%") + "%"
                elif re.search(r"\bends? with\b", question):
                    pattern = "%" + raw.strip("%")
                if pattern is not None:
                    changed = source.copy()
                    target = list(_predicates(changed, schema))[index][0]
                    target.replace(exp.Like(this=target.this.copy(), expression=exp.Literal.string(pattern)))
                    add(changed, 101)
                # Split a two-part full-name literal when the predicate wrongly
                # stores it entirely in a first-name or last-name field.
                pieces = raw.split()
                fields = {re.sub(r"[^a-z]", "", item["name"].lower()): item["name"] for item in table["columns"]}
                first = next((fields[key] for key in ("firstname", "fname", "givenname") if key in fields), None)
                last = next((fields[key] for key in ("lastname", "lname", "surname", "familyname") if key in fields), None)
                first = first or next((name for key, name in fields.items() if key.endswith(("firstname", "givenname"))), None)
                last = last or next((name for key, name in fields.items() if key.endswith(("lastname", "surname", "familyname"))), None)
                if len(pieces) == 2 and first and last and column.name.lower() in {first.lower(), last.lower()}:
                    changed = source.copy()
                    target = list(_predicates(changed, schema))[index][0]
                    target.replace(exp.and_(exp.EQ(this=exp.column(first, table=alias), expression=exp.Literal.string(pieces[0])),
                                            exp.EQ(this=exp.column(last, table=alias), expression=exp.Literal.string(pieces[1]))))
                    for other_node, other_col, other_literal, other_scope in list(_predicates(changed, schema)):
                        if isinstance(other_node, exp.EQ) and other_scope[0]["name"] == table["name"] and other_col.table.lower() == alias.lower():
                            if other_col.name.lower() == first.lower():
                                other_literal.replace(exp.Literal.string(pieces[0]))
                            elif other_col.name.lower() == last.lower():
                                other_literal.replace(exp.Literal.string(pieces[1]))
                    add(changed, 103)
    return sorted(result.values(), key=lambda item: (-item[0], item[1]))[:24]
