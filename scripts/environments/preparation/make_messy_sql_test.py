#!/usr/bin/env python
"""Build a messy copy of a ``sql`` test split: every table and column gets a short abbreviated name, the FOREIGN KEY
clauses go, each table gains unused columns and a new column order, and the data stays as it was. Each reference
query is rewritten to the new names with sqlglot and a question is kept only when both queries return the same
non-empty rows. Prompts are rendered again by ``render_sql_task``. Needs ``pip install sqlglot``.

    python scripts/environments/preparation/make_messy_sql_test.py --test_jsonl <dir>/synsql_test.jsonl \\
        --database_root <dir>/databases --output_dir <dir>/messy-test
"""

import argparse
import json
import random
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.qualify import qualify
from sqlglot.optimizer.scope import Scope, traverse_scope

from halo.environments.tasks.sql import QueryError, render_sql_task, resolve_database_path, result_set

QUERY_TIMEOUT = 10.0
MAX_ROWS = 1000
DIALECT = "sqlite"

# SQLite's keywords plus the names that stand for a row id: none of them may name a table or a column.
_RESERVED = frozenset(
    [
        "abort",
        "action",
        "add",
        "after",
        "all",
        "alter",
        "always",
        "analyze",
        "and",
        "as",
        "asc",
        "attach",
        "autoincrement",
        "before",
        "begin",
        "between",
        "by",
        "cascade",
        "case",
        "cast",
        "check",
        "collate",
        "column",
        "commit",
        "conflict",
        "constraint",
        "create",
        "cross",
        "current",
        "current_date",
        "current_time",
        "current_timestamp",
        "database",
        "default",
        "deferrable",
        "deferred",
        "delete",
        "desc",
        "detach",
        "distinct",
        "do",
        "drop",
        "each",
        "else",
        "end",
        "escape",
        "except",
        "exclude",
        "exclusive",
        "exists",
        "explain",
        "fail",
        "filter",
        "first",
        "following",
        "for",
        "foreign",
        "from",
        "full",
        "generated",
        "glob",
        "group",
        "groups",
        "having",
        "if",
        "ignore",
        "immediate",
        "in",
        "index",
        "indexed",
        "initially",
        "inner",
        "insert",
        "instead",
        "intersect",
        "into",
        "is",
        "isnull",
        "join",
        "key",
        "last",
        "left",
        "like",
        "limit",
        "match",
        "materialized",
        "natural",
        "no",
        "not",
        "nothing",
        "notnull",
        "null",
        "nulls",
        "of",
        "offset",
        "on",
        "or",
        "order",
        "others",
        "outer",
        "over",
        "partition",
        "plan",
        "pragma",
        "preceding",
        "primary",
        "query",
        "raise",
        "range",
        "recursive",
        "references",
        "regexp",
        "reindex",
        "release",
        "rename",
        "replace",
        "restrict",
        "returning",
        "right",
        "rollback",
        "row",
        "rows",
        "savepoint",
        "select",
        "set",
        "table",
        "temp",
        "temporary",
        "then",
        "ties",
        "to",
        "transaction",
        "trigger",
        "unbounded",
        "union",
        "unique",
        "update",
        "using",
        "vacuum",
        "values",
        "view",
        "virtual",
        "when",
        "where",
        "window",
        "with",
        "without",
        "rowid",
        "oid",
        "_rowid_",
    ]
)

# Words an abbreviation rule would cut badly, and every word whose short form a reader expects.
_ABBREVIATIONS = {
    "access": "acc",
    "action": "act",
    "active": "actv",
    "address": "addr",
    "amount": "amt",
    "average": "avg",
    "category": "cat",
    "categories": "cats",
    "configuration": "cfg",
    "count": "cnt",
    "counties": "cnties",
    "country": "cntry",
    "county": "cnty",
    "created": "crtd",
    "customer": "cust",
    "date": "dt",
    "default": "dflt",
    "department": "dept",
    "description": "descr",
    "device": "dev",
    "employee": "emp",
    "end": "fin",
    "first": "fst",
    "group": "grp",
    "identifier": "id",
    "index": "idx",
    "information": "info",
    "key": "ky",
    "last": "lst",
    "latitude": "lat",
    "location": "loc",
    "longitude": "lon",
    "match": "mtch",
    "message": "msg",
    "modified": "modd",
    "name": "nm",
    "number": "num",
    "order": "ord",
    "organization": "org",
    "parameter": "param",
    "password": "pwd",
    "percentage": "pct",
    "plan": "pln",
    "population": "pop",
    "product": "prod",
    "quantity": "qty",
    "reference": "ref",
    "report": "rpt",
    "reports": "rpts",
    "request": "req",
    "response": "resp",
    "role": "rl",
    "roles": "rls",
    "source": "src",
    "status": "sts",
    "temp": "tmp",
    "temperature": "temp",
    "time": "tm",
    "timestamp": "ts",
    "total": "tot",
    "transaction": "txn",
    "type": "typ",
    "types": "typs",
    "updated": "updtd",
    "user": "usr",
    "users": "usrs",
    "value": "val",
    "version": "ver",
    "week": "wk",
    "year": "yr",
}
_MAX_PLAIN_TOKEN = 5
_TRUNCATED_TOKEN = 4
_TOKEN_BOUNDARY = re.compile(r"[^A-Za-z0-9]+|(?<=[a-z0-9])(?=[A-Z])")
_UNSUPPORTED_DDL = re.compile(r"\b(AUTOINCREMENT|WITHOUT\s+ROWID|CHECK|UNIQUE|COLLATE|GENERATED)\b", re.IGNORECASE)
_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_COLUMN_COMMENT = re.compile(r'^\s+"((?:[^"]|"")+)"[^\n]*?/\*\s*(.*?)\s*\*/\s*,?\s*$', re.MULTILINE)
_WORD = re.compile(r"\w+")

# Columns a legacy table plausibly carries and no query asks for: (name, type, DEFAULT clause or None).
_EXTRA_COLUMNS = (
    ("notes", "TEXT", None),
    ("rmks", "TEXT", None),
    ("crtd_ts", "TEXT", None),
    ("upd_ts", "TEXT", None),
    ("crtd_by", "TEXT", None),
    ("is_del", "INTEGER", "0"),
    ("flg", "INTEGER", "0"),
    ("src_sys", "TEXT", None),
    ("legacy_cd", "TEXT", None),
    ("ext_ref", "TEXT", None),
    ("rec_sts", "TEXT", "'A'"),
    ("ver_no", "INTEGER", "1"),
    ("batch_id", "INTEGER", None),
    ("sort_ord", "INTEGER", None),
    ("tmp_val", "REAL", None),
    ("attr1", "TEXT", None),
    ("rsvd", "TEXT", None),
    ("load_dt", "TEXT", None),
    ("chk_flg", "INTEGER", None),
    ("old_id", "INTEGER", None),
)
_MAX_EXTRA_COLUMNS = 3
_REORDER_ATTEMPTS = 20


class RewriteError(ValueError):
    """A reference query that cannot be moved onto the renamed schema."""


@dataclass(frozen=True)
class Column:
    name: str
    type: str
    comment: str | None
    not_null: bool
    default: str | None
    source: str | None  # the column's name in the original table; ``None`` for an added column


@dataclass(frozen=True)
class Table:
    name: str
    columns: tuple[Column, ...]
    primary_key: tuple[str, ...]


@dataclass(frozen=True)
class MessyTable:
    """A renamed table: ``original`` is the table as it was, ``table`` as it now is, in its new column order."""

    original: Table
    table: Table

    @property
    def renamed_columns(self) -> dict[str, str]:
        return {column.source.lower(): column.name for column in self.table.columns if column.source}


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def load_tables(database_path: Path) -> list[Table]:
    """The tables of a SQLite file with the comment of each column; raises on a view, trigger, index or constraint
    the rebuilt database would not carry."""
    connection = sqlite3.connect(f"file:{database_path}?mode=ro", uri=True)
    try:
        entries = connection.execute(
            "SELECT type, name, sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' ORDER BY rowid"
        ).fetchall()
        tables = []
        for kind, name, ddl in entries:
            if kind != "table":
                raise ValueError(f"{database_path}: {kind} {name!r} is not supported.")
            bare_ddl = _BLOCK_COMMENT.sub("", ddl)
            if _UNSUPPORTED_DDL.search(bare_ddl):
                raise ValueError(f"{database_path}: table {name!r} uses a constraint this script does not rebuild.")
            comments = {m.group(1).lower(): m.group(2) for m in _COLUMN_COMMENT.finditer(ddl)}
            info = connection.execute(f"PRAGMA table_info({_quote(name)})").fetchall()
            columns = tuple(
                Column(
                    name=column_name,
                    type=column_type,
                    comment=comments.get(column_name.lower()),
                    not_null=bool(not_null),
                    default=default,
                    source=column_name,
                )
                for _, column_name, column_type, not_null, default, _ in info
            )
            primary_key = tuple(column[1] for column in sorted((c for c in info if c[5] > 0), key=lambda c: c[5]))
            tables.append(Table(name, columns, primary_key))
        return tables
    finally:
        connection.close()


def _truncate(word: str) -> str:
    """``word`` as it is up to five letters, else its first four, or first three when the fourth is a vowel."""
    if len(word) <= _MAX_PLAIN_TOKEN:
        return word
    return word[: _TRUNCATED_TOKEN - 1] if word[_TRUNCATED_TOKEN - 1] in "aeiou" else word[:_TRUNCATED_TOKEN]


def _abbreviate_word(word: str) -> str:
    if word in _ABBREVIATIONS:
        return _ABBREVIATIONS[word]
    if word.endswith("s") and word[:-1] in _ABBREVIATIONS:
        return f"{_ABBREVIATIONS[word[:-1]]}s"
    return _truncate(word)


def abbreviate(name: str) -> str:
    """A short lower-case name: each ``_``/camelCase word through ``_ABBREVIATIONS``, else cut when longer than five
    letters; ``52_week_low`` becomes ``n52_wk_low``."""
    words = [word.lower() for word in _TOKEN_BOUNDARY.split(name) if word]
    if not words:
        raise ValueError(f"Cannot abbreviate {name!r}: it has no letters or digits.")
    short = [_abbreviate_word(word) for word in words]
    joined = "_".join(short)
    return f"n{joined}" if joined[0].isdigit() else joined


def _unique_name(name: str, taken: set[str]) -> str:
    """``name`` made different from every lower-case name in ``taken`` (and from a reserved word), which then gains
    the result."""
    candidate = f"{name}_x" if name in _RESERVED else name
    suffix = 2
    while candidate.lower() in taken:
        candidate = f"{name}_{suffix}"
        suffix += 1
    taken.add(candidate.lower())
    return candidate


def _build_extra_columns(taken: set[str], rng: random.Random) -> list[Column]:
    candidates = [extra for extra in _EXTRA_COLUMNS if extra[0] not in taken]
    count = rng.randint(1, _MAX_EXTRA_COLUMNS)
    extras = []
    for name, column_type, default in rng.sample(candidates, count):
        extras.append(Column(_unique_name(name, taken), column_type, None, False, default, None))
    return extras


def _shuffled(columns: list[Column], rng: random.Random) -> list[Column]:
    """``columns`` in a new order that also changes the relative order of the original columns."""
    original_order = [column.source for column in columns if column.source]
    shuffled = list(columns)
    for _ in range(_REORDER_ATTEMPTS):
        rng.shuffle(shuffled)
        if len(original_order) < 2 or [c.source for c in shuffled if c.source] != original_order:
            break
    return shuffled


def build_messy_tables(db_id: str, tables: list[Table]) -> list[MessyTable]:
    """The renamed tables of one database: abbreviated names, extra columns, a new column order. The result depends
    only on ``db_id`` and the tables."""
    taken_tables: set[str] = set()
    messy = []
    for table in tables:
        rng = random.Random(f"{db_id}/{table.name}")
        taken: set[str] = set()
        renamed = [
            Column(
                _unique_name(abbreviate(column.name), taken),
                column.type,
                column.comment,
                column.not_null,
                column.default,
                column.name,
            )
            for column in table.columns
        ]
        columns = _shuffled(renamed + _build_extra_columns(taken, rng), rng)
        by_source = {column.source: column.name for column in renamed}
        primary_key = tuple(by_source[name] for name in table.primary_key)
        new_name = _unique_name(abbreviate(table.name), taken_tables)
        messy.append(MessyTable(table, Table(new_name, tuple(columns), primary_key)))
    return messy


def render_create_table(table: Table) -> str:
    """The ``CREATE TABLE`` text in the layout of the SynSQL schemas: one column per line with its comment in
    ``/* */``, a ``PRIMARY KEY`` line and no FOREIGN KEY."""
    lines = []
    for column in table.columns:
        text = f"  {_quote(column.name)} {column.type}"
        if column.not_null:
            text += " NOT NULL"
        if column.default is not None:
            text += f" DEFAULT {column.default}"
        if column.comment:
            text += f" /* {column.comment.replace('*/', '')} */"
        lines.append(text)
    if table.primary_key:
        lines.append(f"  PRIMARY KEY ({', '.join(_quote(name) for name in table.primary_key)})")
    return f"CREATE TABLE {_quote(table.name)} (\n" + ",\n".join(lines) + "\n)"


def write_messy_database(source_path: Path, target_path: Path, tables: list[MessyTable]) -> None:
    """Creates ``target_path`` with the renamed schema and copies every row of ``source_path`` into it; raises when
    a table's row count changes or the file exists."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if target_path.exists():
        raise FileExistsError(f"{target_path} exists: remove it or pick another output_dir.")
    connection = sqlite3.connect(target_path.as_uri(), uri=True)
    try:
        connection.execute("ATTACH DATABASE ? AS source", (f"{source_path.as_uri()}?mode=ro",))
        for messy in tables:
            connection.execute(render_create_table(messy.table))
            copied = [column for column in messy.table.columns if column.source]
            sources = ", ".join(_quote(column.source) for column in copied)
            targets = ", ".join(_quote(column.name) for column in copied)
            connection.execute(
                f"INSERT INTO {_quote(messy.table.name)} ({targets}) "
                f"SELECT {sources} FROM source.{_quote(messy.original.name)}"
            )
            expected = connection.execute(f"SELECT COUNT(*) FROM source.{_quote(messy.original.name)}").fetchone()[0]
            actual = connection.execute(f"SELECT COUNT(*) FROM {_quote(messy.table.name)}").fetchone()[0]
            if expected != actual:
                raise RuntimeError(f"{messy.original.name}: copied {actual} of {expected} rows.")
        connection.commit()
        connection.execute("DETACH DATABASE source")
    finally:
        connection.close()


def _find_source(scope: Scope | None, alias: str) -> exp.Table | Scope | None:
    """What ``alias`` names for a column of ``scope``: a table, a derived table or CTE, or ``None``; a correlated
    subquery sees the sources of the scopes around it."""
    while scope is not None:
        if alias in scope.sources:
            return scope.sources[alias]
        scope = scope.parent
    return None


def _parse_query(sql: str) -> exp.Query:
    """The one query in ``sql``; a trailing ``;`` and its comment are not a second statement."""
    statements = [
        statement
        for statement in sqlglot.parse(sql, dialect=DIALECT)
        if statement and not isinstance(statement, exp.Semicolon)
    ]
    if len(statements) != 1 or not isinstance(statements[0], exp.Query):
        raise RewriteError(f"expected one SELECT statement, got {len(statements)} statements")
    return statements[0]


def rewrite_query(sql: str, tables: list[MessyTable]) -> str:
    """``sql`` on the renamed schema, as SQLite text that returns the same rows. sqlglot qualifies every column,
    expands every ``*`` to the original column order and aliases every output, so names a query reads back from a
    derived table or an ORDER BY stay as they were. Raises :class:`RewriteError` or a sqlglot error on a query it
    cannot place."""
    by_name = {messy.original.name.lower(): messy for messy in tables}
    schema = {name: {c.name.lower(): c.type for c in messy.original.columns} for name, messy in by_name.items()}
    tree = qualify(
        _parse_query(sql),
        schema=schema,
        dialect=DIALECT,
        expand_stars=True,
        validate_qualify_columns=True,
        quote_identifiers=True,
        identify=True,
    )
    scopes = traverse_scope(tree)
    columns = {}
    for scope in scopes:
        for column in scope.columns:
            columns.setdefault(id(column), (column, scope))
    for column, scope in columns.values():
        if not column.table:
            continue  # a reference to an output alias, which keeps its name
        source = _find_source(scope, column.table)
        if not isinstance(source, exp.Table):
            continue
        messy = by_name[source.name.lower()]
        new_name = messy.renamed_columns.get(column.name.lower())
        if new_name is None:
            raise RewriteError(f"column {column.name!r} is not in table {source.name!r}")
        column.set("this", exp.to_identifier(new_name, quoted=True))
        if not source.alias:
            column.set("table", exp.to_identifier(messy.table.name, quoted=True))
    renamed = set()
    for scope in scopes:
        for source in scope.sources.values():
            if isinstance(source, exp.Table) and id(source) not in renamed:
                renamed.add(id(source))
                source.set("this", exp.to_identifier(by_name[source.name.lower()].table.name, quoted=True))
    return tree.sql(dialect=DIALECT)


def rewrite_evidence(evidence: str, tables: list[MessyTable]) -> str:
    """``evidence`` with each snake_case or backticked mention of a table or column name replaced by its new name.
    A name that maps to several new names, such as a column that two tables share, is left as written."""
    mapping: dict[str, set[str]] = {}
    for messy in tables:
        mapping.setdefault(messy.original.name.lower(), set()).add(messy.table.name)
        for old, new in messy.renamed_columns.items():
            mapping.setdefault(old, set()).add(new)

    def replace(match: re.Match) -> str:
        word = match.group()
        quoted = evidence[max(match.start() - 1, 0) : match.start()] == "`"
        new_names = mapping.get(word.lower(), set())
        if len(new_names) == 1 and ("_" in word or quoted):
            return next(iter(new_names))
        return word

    return _WORD.sub(replace, evidence)


def _drop(reason: str, row: dict, detail: str = "") -> dict:
    return {"source_id": row["source_id"], "db_id": row["db_id"], "reason": reason, "detail": detail[:300]}


def validate_row(
    row: dict, original_path: Path, messy_path: Path, tables: list[MessyTable]
) -> tuple[str | None, dict | None]:
    """The rewritten reference of ``row`` and no drop when the original and the rewritten query return the same
    non-empty rows, else ``None`` and the drop record with its reason."""
    try:
        expected = result_set(original_path, row["answer"], timeout=QUERY_TIMEOUT, max_rows=MAX_ROWS)
    except QueryError as e:
        return None, _drop("original_query_failed", row, str(e))
    if not expected:
        return None, _drop("original_result_empty", row)
    try:
        rewritten = rewrite_query(row["answer"], tables)
    except (SqlglotError, RewriteError) as e:
        return None, _drop("rewrite_failed", row, f"{type(e).__name__}: {e}")
    try:
        actual = result_set(messy_path, rewritten, timeout=QUERY_TIMEOUT, max_rows=MAX_ROWS)
    except QueryError as e:
        return None, _drop("rewritten_query_failed", row, f"{e}\n{rewritten}")
    if actual != expected:
        return None, _drop("rows_differ", row, rewritten)
    return rewritten, None


def build_messy_test(test_jsonl: Path, database_root: Path, output_dir: Path) -> dict:
    """Writes the messy databases, ``messy_test.jsonl`` and ``report.json`` under ``output_dir``; returns the report."""
    rows = [json.loads(line) for line in test_jsonl.read_text().splitlines() if line.strip()]
    messy_tables: dict[str, list[MessyTable]] = {}
    for db_id in dict.fromkeys(row["db_id"] for row in rows):
        original_path = resolve_database_path(database_root, db_id)
        messy_tables[db_id] = build_messy_tables(db_id, load_tables(original_path))
        write_messy_database(original_path, output_dir / "databases" / db_id / f"{db_id}.sqlite", messy_tables[db_id])

    kept, drops, evidence_rewrites = [], [], 0
    for row in rows:
        db_id = row["db_id"]
        original_path = resolve_database_path(database_root, db_id)
        messy_path = resolve_database_path(output_dir / "databases", db_id)
        rewritten, drop = validate_row(row, original_path, messy_path, messy_tables[db_id])
        if drop:
            drops.append(drop)
            continue
        evidence = rewrite_evidence(row["evidence"], messy_tables[db_id])
        evidence_rewrites += evidence != row["evidence"]
        prompt = render_sql_task(messy_path, row["question"], evidence)
        kept.append({**row, "prompt": prompt, "evidence": evidence, "answer": rewritten})

    with (output_dir / "messy_test.jsonl").open("w") as handle:
        for row in kept:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {
        "input_rows": len(rows),
        "kept": len(kept),
        "dropped": len(drops),
        "drop_reasons": dict(Counter(drop["reason"] for drop in drops)),
        "evidence_rewritten": evidence_rewrites,
        "drops": drops,
        "databases": {
            db_id: {
                messy.original.name: {
                    "name": messy.table.name,
                    "columns": {column.source: column.name for column in messy.table.columns if column.source},
                    "added_columns": [column.name for column in messy.table.columns if not column.source],
                }
                for messy in tables
            }
            for db_id, tables in messy_tables.items()
        },
    }
    (output_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build a messy copy of a sql test split and its databases.")
    p.add_argument(
        "--test_jsonl", required=True, type=Path, help="The test split: prompt, db_id, question, answer, ..."
    )
    p.add_argument("--database_root", required=True, type=Path, help="Holds <db_id>/<db_id>.sqlite per database.")
    p.add_argument(
        "--output_dir", required=True, type=Path, help="Receives databases/, messy_test.jsonl, report.json."
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    report = build_messy_test(args.test_jsonl, args.database_root, args.output_dir)
    print(json.dumps({key: report[key] for key in ("input_rows", "kept", "dropped", "drop_reasons")}, indent=2))


if __name__ == "__main__":
    main()
