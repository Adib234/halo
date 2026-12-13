#!/usr/bin/env python
"""``make_messy_sql_test.py``: renamed tables and columns, no FOREIGN KEY, extra columns in a new order, the same
data, and reference queries that return the same rows on the messy database."""

import json
import sqlite3

import pytest

pytest.importorskip("sqlglot")

from halo.environments.tasks.sql import QueryError, result_set  # noqa: E402
from scripts.environments.preparation import make_messy_sql_test as messy  # noqa: E402

_SCHEMA = """
CREATE TABLE "customers" (
  "customer_id" INTEGER /* Unique identifier for each customer */,
  "customer_name" TEXT /* Name of the customer */,
  "city_name" TEXT /* City the customer lives in */,
  PRIMARY KEY ("customer_id")
);
CREATE TABLE "orders" (
  "order_id" INTEGER /* Unique identifier for each order */,
  "customer_id" INTEGER /* The customer who placed the order */,
  "order_total" REAL /* Total of the order */,
  "order_date" TEXT /* Date of the order */,
  PRIMARY KEY ("order_id"),
  CONSTRAINT fk_orders_customer_id FOREIGN KEY ("customer_id") REFERENCES customers ("customer_id")
);
CREATE TABLE "order_notes" (
  "note_id" INTEGER,
  "order_id" INTEGER,
  "description" TEXT,
  "descr" TEXT,
  "to" TEXT,
  PRIMARY KEY ("note_id"),
  CONSTRAINT fk_order_notes_order_id FOREIGN KEY ("order_id") REFERENCES orders ("order_id")
);
INSERT INTO customers VALUES (1, 'Ada', 'Leeds'), (2, 'Bo', 'York'), (3, 'Cy', 'Leeds');
INSERT INTO orders VALUES (10, 1, 50.0, '2024-01-02'), (11, 1, 70.5, '2024-02-03'), (12, 2, 20.0, '2024-02-04');
INSERT INTO order_notes VALUES (1, 10, 'gift', 'g', 'x'), (2, 12, 'rush', 'r', 'y');
"""

_QUERIES = {
    "join_alias_group": (
        "SELECT c.customer_name, SUM(o.order_total) AS spent FROM customers c "
        "JOIN orders o ON o.customer_id = c.customer_id GROUP BY c.customer_name HAVING spent > 30"
    ),
    "unaliased_qualified": (
        "SELECT customers.city_name, COUNT(orders.order_id) FROM customers "
        "LEFT JOIN orders ON orders.customer_id = customers.customer_id GROUP BY customers.city_name"
    ),
    "cte_and_derived_star": (
        "WITH big AS (SELECT * FROM orders WHERE order_total > 25) "
        "SELECT b.order_id, b.order_total, t.customer_name FROM big b "
        "JOIN (SELECT * FROM customers) t ON t.customer_id = b.customer_id ORDER BY b.order_total DESC"
    ),
    "root_star": "SELECT * FROM customers WHERE city_name = 'Leeds'",
    "correlated_subquery": (
        "SELECT customer_name FROM customers c WHERE EXISTS "
        "(SELECT 1 FROM orders o WHERE o.customer_id = c.customer_id AND o.order_total > 60)"
    ),
    "union_order_by_output_name": (
        "SELECT customer_name FROM customers UNION SELECT city_name FROM customers ORDER BY customer_name"
    ),
    "trailing_semicolon_comment": "SELECT order_id FROM orders ORDER BY order_total DESC LIMIT 1;  -- the largest",
    "reserved_looking_column": 'SELECT "to", description, descr FROM order_notes',
}


@pytest.fixture
def databases(tmp_path):
    original = tmp_path / "source" / "shop" / "shop.sqlite"
    original.parent.mkdir(parents=True)
    connection = sqlite3.connect(original)
    connection.executescript(_SCHEMA)
    connection.commit()
    connection.close()
    tables = messy.build_messy_tables("shop", messy.load_tables(original))
    target = tmp_path / "messy" / "shop" / "shop.sqlite"
    messy.write_messy_database(original, target, tables)
    return original, target, tables


def _messy_table(tables, original_name):
    return next(t for t in tables if t.original.name == original_name)


@pytest.mark.parametrize("name", sorted(_QUERIES))
def test_rewritten_query_returns_the_same_rows_on_the_messy_database(databases, name):
    original, target, tables = databases
    expected = result_set(original, _QUERIES[name], timeout=10, max_rows=1000)
    rewritten = messy.rewrite_query(_QUERIES[name], tables)
    assert expected
    assert result_set(target, rewritten, timeout=10, max_rows=1000) == expected
    with pytest.raises(QueryError):
        result_set(target, _QUERIES[name], timeout=10, max_rows=1000)


def test_names_are_abbreviated_and_unique(databases):
    _, _, tables = databases
    customers = _messy_table(tables, "customers")
    assert customers.table.name == "custs"
    assert customers.renamed_columns == {"customer_id": "cust_id", "customer_name": "cust_nm", "city_name": "city_nm"}
    notes = _messy_table(tables, "order_notes")
    assert notes.renamed_columns["description"] == "descr"
    assert notes.renamed_columns["descr"] == "descr_2"
    assert notes.renamed_columns["to"] == "to_x"
    assert [messy.abbreviate(n) for n in ("52_week_low", "createdAt", "group")] == ["n52_wk_low", "crtd_at", "grp"]


def test_schema_has_no_foreign_key_extra_columns_new_order_and_the_comments(databases):
    original, target, tables = databases
    connection = sqlite3.connect(target)
    ddl = " ".join(sql for (sql,) in connection.execute("SELECT sql FROM sqlite_master WHERE type = 'table'"))
    assert "FOREIGN KEY" not in ddl.upper()
    for messy_table in tables:
        name = messy_table.table.name
        assert connection.execute(f'PRAGMA foreign_key_list("{name}")').fetchall() == []
        columns = [row[1] for row in connection.execute(f'PRAGMA table_info("{name}")')]
        assert columns == [c.name for c in messy_table.table.columns]
        added = [c for c in messy_table.table.columns if not c.source]
        assert 1 <= len(added) <= 3
        copied = [c.source for c in messy_table.table.columns if c.source]
        original_order = [c.name for c in messy_table.original.columns]
        assert sorted(copied) == sorted(original_order)
        assert copied != original_order
        for column in added:
            rows = connection.execute(f'SELECT DISTINCT "{column.name}" FROM "{name}"').fetchall()
            assert len(rows) == 1
    assert "/* Name of the customer */" in ddl
    assert '"cust_nm" TEXT /* Name of the customer */' in ddl
    connection.close()


def test_every_row_is_copied_to_the_renamed_column(databases):
    original, target, tables = databases
    source, copy = sqlite3.connect(original), sqlite3.connect(target)
    for messy_table in tables:
        for column in messy_table.original.columns:
            new_name = messy_table.renamed_columns[column.name.lower()]
            old_values = source.execute(f'SELECT "{column.name}" FROM "{messy_table.original.name}"').fetchall()
            new_values = copy.execute(f'SELECT "{new_name}" FROM "{messy_table.table.name}"').fetchall()
            assert old_values == new_values
    source.close()
    copy.close()


def test_build_is_deterministic(databases):
    original, _, tables = databases
    assert messy.build_messy_tables("shop", messy.load_tables(original)) == tables


def test_build_messy_test_keeps_agreeing_questions_and_records_every_drop(tmp_path, databases):
    original, _, _ = databases
    root = original.parents[1]
    rows = [
        {
            "prompt": "",
            "db_id": "shop",
            "question": "Who spent over 30?",
            "evidence": "`customer_name` is the buyer; order_total is the sum.",
            "answer": _QUERIES["join_alias_group"],
            "source": "synsql",
            "source_id": "kept",
        },
        {**_dummy_row("empty"), "answer": "SELECT order_id FROM orders WHERE order_total > 1000"},
        {**_dummy_row("broken"), "answer": "SELECT nope FROM orders"},
        {**_dummy_row("two_statements"), "answer": "SELECT 1; SELECT 2"},
    ]
    test_jsonl = tmp_path / "test.jsonl"
    test_jsonl.write_text("".join(json.dumps(row) + "\n" for row in rows))
    output_dir = tmp_path / "out"

    report = messy.build_messy_test(test_jsonl, root, output_dir)

    assert (report["kept"], report["dropped"]) == (1, 3)
    assert {d["source_id"]: d["reason"] for d in report["drops"]} == {
        "empty": "original_result_empty",
        "broken": "original_query_failed",
        "two_statements": "original_query_failed",
    }
    (kept,) = [json.loads(line) for line in (output_dir / "messy_test.jsonl").read_text().splitlines()]
    assert kept["evidence"] == "`cust_nm` is the buyer; ord_tot is the sum."
    assert 'CREATE TABLE "custs"' in kept["prompt"]
    assert "customer_name" not in kept["prompt"].replace("Name of the customer", "")
    assert kept["answer"] != rows[0]["answer"]
    assert json.loads((output_dir / "report.json").read_text())["kept"] == 1


def test_rewrite_refuses_a_second_statement(databases):
    _, _, tables = databases
    with pytest.raises(messy.RewriteError):
        messy.rewrite_query("SELECT order_id FROM orders; SELECT customer_id FROM customers", tables)


def _dummy_row(source_id):
    return {
        "prompt": "",
        "db_id": "shop",
        "question": "q",
        "evidence": "",
        "answer": "",
        "source": "synsql",
        "source_id": source_id,
    }


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
