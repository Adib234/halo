#!/usr/bin/env python
"""SQL dataset preparation: a held-out database gives the first candidate whose reference runs, BIRD train databases
that are missing or too large are left out, overlap with held-out questions is dropped, and the build refuses a
database that has rows in two splits."""

import json
import sqlite3

import pytest

from scripts.environments.preparation import prepare_sql_dataset
from scripts.environments.preparation.prepare_sql_dataset import (
    check_disjoint_databases,
    drop_overlap,
    first_valid_per_database,
    read_bird_train,
    unusable_databases,
)

_LIMITS = {"timeout": 5.0, "max_rows": 2}


def _database(root, db_id, rows=3):
    (root / db_id).mkdir(parents=True)
    connection = sqlite3.connect(root / db_id / f"{db_id}.sqlite")
    connection.execute("CREATE TABLE t (x INTEGER)")
    connection.executemany("INSERT INTO t VALUES (?)", [(i,) for i in range(rows)])
    connection.commit()
    connection.close()


def _row(db_id, source_id, answer, question=None):
    return {
        "db_id": db_id,
        "question": question or f"question {source_id} about {db_id}",
        "evidence": "",
        "answer": answer,
        "source": "synsql",
        "source_id": source_id,
    }


_VALID = "SELECT x FROM t WHERE x = 0"


def _valid(tag):
    """A distinct reference returning one row, so the exact-query overlap check does not match two of them."""
    return f"{_VALID} AND '{tag}' = '{tag}'"


_INVALID = ["SELECT nope FROM t", "SELECT x FROM t WHERE x < 0", "SELECT x FROM t"]  # error, no rows, over max_rows


def test_held_out_database_falls_back_to_its_next_valid_candidate(tmp_path):
    for db in ("a", "b", "c"):
        _database(tmp_path, db)
    by_database = {
        "a": [_row("a", str(i), sql) for i, sql in enumerate(_INVALID)] + [_row("a", "3", _VALID)],
        "b": [_row("b", str(i), sql) for i, sql in enumerate(_INVALID)],
        "c": [_row("c", "0", _VALID), _row("c", "1", "SELECT x FROM t WHERE x = 1")],
    }
    rows = first_valid_per_database(by_database, {"a", "b", "c"}, "salt", str(tmp_path), 10, **_LIMITS)
    assert sorted(row["db_id"] for row in rows) == ["a", "c"]
    assert next(row for row in rows if row["db_id"] == "a")["source_id"] == "3"
    assert all(row["prompt"].endswith(f"Question: {row['question']}") for row in rows)
    assert rows == first_valid_per_database(by_database, {"c", "b", "a"}, "salt", str(tmp_path), 10, **_LIMITS)
    assert len(first_valid_per_database(by_database, {"a", "b", "c"}, "salt", str(tmp_path), 1, **_LIMITS)) == 1


@pytest.mark.parametrize(
    "clock",
    ["julianday('now')", "DATE('now', '-5 years')", "strftime('%Y', 'NOW')", "CURRENT_DATE", "current_timestamp"],
)
def test_a_reference_that_reads_the_clock_is_never_kept(tmp_path, clock):
    _database(tmp_path, "a")
    reads_clock = _row("a", "0", f"SELECT x FROM t WHERE x = 0 AND {clock} IS NOT NULL")
    rows = first_valid_per_database({"a": [reads_clock]}, {"a"}, "salt", str(tmp_path), 10, **_LIMITS)
    assert rows == []
    fallback = _row("a", "1", _VALID)
    rows = first_valid_per_database({"a": [reads_clock, fallback]}, {"a"}, "salt", str(tmp_path), 10, **_LIMITS)
    assert [row["source_id"] for row in rows] == ["1"]


def test_unusable_bird_train_databases_are_missing_or_too_large(tmp_path):
    _database(tmp_path, "small", rows=1)
    _database(tmp_path, "large", rows=5000)
    max_bytes = (tmp_path / "small" / "small.sqlite").stat().st_size
    unusable = unusable_databases(str(tmp_path), {"small", "large", "gone"}, max_bytes=max_bytes)
    assert set(unusable) == {"large", "gone"}
    assert unusable["gone"] == "missing"


def test_read_bird_train_groups_by_database_with_stable_ids(tmp_path):
    path = tmp_path / "train.jsonl"
    items = [
        {"db_id": "x", "question": "q0", "evidence": "e0", "SQL": "SELECT 1"},
        {"db_id": "y", "question": "q1", "evidence": "", "SQL": "SELECT 2"},
        {"db_id": "x", "question": "q2", "evidence": "", "SQL": "SELECT 3"},
    ]
    path.write_text("".join(json.dumps(item) + "\n" for item in items))
    by_database = read_bird_train(str(path))
    assert [row["source_id"] for row in by_database["x"]] == ["bird_train-0", "bird_train-2"]
    assert by_database["x"][0]["answer"] == "SELECT 1" and by_database["x"][0]["evidence"] == "e0"
    assert by_database["y"][0]["source"] == "bird_train"


def test_overlap_drops_duplicate_questions_queries_and_near_duplicates():
    held_out = [_row("t", "0", "SELECT a FROM b", "How many singers are older than forty years in the club?")]
    train = [
        _row("x", "1", "SELECT z", "how many SINGERS are older than forty years in the club"),
        _row("x", "2", "select  a from B", "An unrelated question about trains"),
        _row("x", "3", "SELECT q", "How many singers are older than forty years in the club today?"),
        _row("x", "4", "SELECT r", "Which stadium has the largest capacity?"),
    ]
    kept, dropped = drop_overlap(train, held_out, threshold=0.6)
    assert [row["source_id"] for row in kept] == ["4"]
    assert [row["source_id"] for row in dropped] == ["1", "2", "3"]


def test_a_database_in_two_splits_stops_the_build():
    check_disjoint_databases({"train": [_row("a", "0", _VALID)], "validation": [_row("b", "1", _VALID)]})
    with pytest.raises(RuntimeError, match=r"a \(train, validation\)"):
        check_disjoint_databases({"train": [_row("a", "0", _VALID)], "validation": [_row("a", "1", _VALID)]})


def test_build_keeps_every_split_on_its_own_databases(tmp_path, monkeypatch):
    synsql_root, bird_root, bird_train_root = tmp_path / "synsql", tmp_path / "bird", tmp_path / "bird_train"
    synsql = {}
    for i in range(40):
        db = f"syn{i}"
        _database(synsql_root, db)
        synsql[db] = [
            _row(db, f"{i}-{j}", sql) for j, sql in enumerate([_INVALID[0], _valid(f"{i}-1"), _valid(f"{i}-2")])
        ]
    monkeypatch.setattr(prepare_sql_dataset, "read_synsql", lambda path, keep_fraction: synsql)

    _database(bird_root, "dev")
    bird_questions = tmp_path / "bird.jsonl"
    bird_questions.write_text(
        json.dumps({"db_id": "dev", "question": "How many rows?", "SQL": "SELECT count(*) FROM t", "question_id": 0})
        + "\n"
    )
    bird_train = []
    for i in range(6):
        _database(bird_train_root, f"bt{i}")
        bird_train += [
            {"db_id": f"bt{i}", "question": f"Question {j} on base {i}", "evidence": "", "SQL": sql}
            for j, sql in enumerate([_valid(f"bt{i}-0"), _INVALID[1], _valid(f"bt{i}-2"), _valid(f"bt{i}-3")])
        ]
    bird_train.append({"db_id": "absent", "question": "Lost?", "evidence": "", "SQL": _VALID})
    bird_train_questions = tmp_path / "bird_train.jsonl"
    bird_train_questions.write_text("".join(json.dumps(item) + "\n" for item in bird_train))

    output = tmp_path / "out"
    argv = ["prepare_sql_dataset.py", "--synsql_parquet", "unused", "--synsql_database_root", str(synsql_root)]
    argv += ["--bird_questions", str(bird_questions), "--bird_database_root", str(bird_root)]
    argv += ["--bird_train_questions", str(bird_train_questions), "--bird_train_database_root", str(bird_train_root)]
    argv += ["--output_dir", str(output), "--train_candidates", "10", "--synsql_validation", "5"]
    argv += ["--test_database_fraction", "0.25", "--bird_train_candidates", "100", "--bird_validation", "4"]
    argv += ["--bird_validation_databases", "2", "--max_reference_rows", "2"]
    monkeypatch.setattr("sys.argv", argv)
    prepare_sql_dataset.main()

    manifest = json.loads((output / "manifest.json").read_text())
    splits = {
        name: [json.loads(line) for line in (output / f"{name}.jsonl").read_text().splitlines()]
        for name in (
            "train_candidates",
            "bird_train_candidates",
            "synsql_validation",
            "bird_validation",
            "synsql_test",
            "bird_test",
        )
    }
    databases = [{row["db_id"] for row in rows} for rows in splits.values()]
    assert sum(map(len, databases)) == len(set().union(*databases))
    assert manifest["synsql_test"] == manifest["synsql_databases_held_out"] > 0  # every held-out db fell back
    assert {name: len(rows) for name, rows in splits.items()} == {
        "train_candidates": 10,
        "bird_train_candidates": 12,
        "synsql_validation": 5,
        "bird_validation": 4,
        "synsql_test": manifest["synsql_test"],
        "bird_test": 1,
    }
    assert {row["db_id"] for row in splits["bird_validation"]} <= set(manifest["bird_validation_databases"])
    assert len(manifest["bird_validation_databases"]) == 2
    assert manifest["bird_train_excluded_databases"] == {"absent": "missing"}
    assert all(row["answer"].startswith(_VALID) for rows in splits.values() for row in rows if row["db_id"] != "dev")
    assert manifest["dropped_overlap"] == dict.fromkeys(manifest["dropped_overlap"], 0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
