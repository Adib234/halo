#!/usr/bin/env python
"""Build the ``sql`` environment's datasets: SynSQL and BIRD-train training candidates, a validation split on
held-out SynSQL and BIRD-train databases, a SynSQL test on held-out databases and the BIRD mini-dev SQLite test,
every prompt rendered by ``render_sql_task``. No database is in two splits, validation questions that duplicate or
nearly duplicate a test question are dropped, and so are training questions that duplicate a validation or test one.

    python scripts/environments/preparation/prepare_sql_dataset.py \\
        --synsql_parquet hf://datasets/uiuc-kang-lab/RLVR-SynSQL-2.5M/data.parquet \\
        --synsql_database_root <dir>/databases \\
        --bird_questions hf://datasets/birdsql/bird_mini_dev/data/mini_dev_sqlite.jsonl \\
        --bird_database_root <dir>/MINIDEV/dev_databases \\
        --bird_train_questions hf://datasets/birdsql/bird23-train-filtered/data/train-00000-of-00001.jsonl \\
        --bird_train_database_root <dir>/train_databases --output_dir <dir>/sql-dataset
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

from halo.environments.tasks.sql import QueryError, render_sql_task, resolve_database_path, result_set

_KNOWLEDGE_MARKER = "\n\nExternal Knowledge:\n"
_QUESTION_MARKER = "\n\nQuestion:\n"
_WORD = re.compile(r"[a-z0-9]+")
_READS_CLOCK = re.compile(r"'now'|\bcurrent_(?:date|time|timestamp)\b", re.IGNORECASE)


def _open(path: str):
    """A local path, or an ``hf://`` path read through the Hub's file system."""
    if path.startswith("hf://"):
        return HfFileSystem().open(path.removeprefix("hf://"), "rb")
    return open(path, "rb")


def _fraction(*parts: object) -> float:
    """A stable value in [0, 1) for the given key, the same on every machine and Python version."""
    digest = hashlib.sha256("\x1f".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def _parse_synsql_turn(user_turn: str) -> tuple[str, str]:
    """The question and the external knowledge of an RLVR-SynSQL user turn."""
    head, _, question = user_turn.partition(_QUESTION_MARKER)
    evidence = head.partition(_KNOWLEDGE_MARKER)[2]
    return question.strip(), evidence.strip()


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def _shingles(text: str, size: int = 5) -> frozenset[tuple[str, ...]]:
    words = _words(text)
    return frozenset(tuple(words[i : i + size]) for i in range(max(1, len(words) - size + 1)))


def _reference_rows(database_path: Path, sql: str, *, timeout: float, max_rows: int) -> int | None:
    """The row count of a reference that runs and returns 1 to ``max_rows`` rows, else ``None``. A reference that
    reads the clock (``'now'``, ``CURRENT_DATE``) is ``None`` too: its rows change with the day it runs, so a later
    rerun would grade the same answer differently."""
    if _READS_CLOCK.search(sql):
        return None
    try:
        rows = result_set(database_path, sql, timeout=timeout, max_rows=max_rows)
    except QueryError:
        return None
    return len(rows) or None


def read_synsql(path: str, *, keep_fraction: float) -> dict[str, list[dict]]:
    """Every row whose stable key falls under ``keep_fraction``, grouped by database, read one batch at a time."""
    by_database: dict[str, list[dict]] = {}
    with _open(path) as handle:
        for batch in pq.ParquetFile(handle).iter_batches(
            columns=["db_id", "prompt", "reward_spec", "extra_info"], batch_size=20_000
        ):
            for row in batch.to_pylist():
                index = row["extra_info"]["index"]
                if _fraction("synsql-sample", index) >= keep_fraction:
                    continue
                question, evidence = _parse_synsql_turn(row["prompt"][-1]["content"])
                by_database.setdefault(row["db_id"], []).append(
                    {
                        "db_id": row["db_id"],
                        "question": question,
                        "evidence": evidence,
                        "answer": row["reward_spec"]["ground_truth"],
                        "source": "synsql",
                        "source_id": str(index),
                    }
                )
    return by_database


def first_valid_per_database(
    by_database: dict[str, list[dict]],
    databases: set[str],
    salt: str,
    database_root: str,
    count: int,
    *,
    timeout: float,
    max_rows: int,
) -> list[dict]:
    """One row from each of up to ``count`` databases, in a stable order of databases: the first candidate, in a
    stable order of candidates, whose reference runs. A database none of whose candidates runs gives no row."""
    rows = []
    for db in sorted(databases, key=lambda db: _fraction(salt, db)):
        if len(rows) == count:
            break
        ordered = sorted(by_database[db], key=lambda row: _fraction(salt, row["source_id"]))
        rows += build_rows(ordered, database_root, 1, timeout=timeout, max_rows=max_rows)
    return rows


def build_rows(candidates: list[dict], database_root: str, count: int, *, timeout: float, max_rows: int) -> list[dict]:
    """The first ``count`` candidates whose reference runs, with their rendered prompts."""
    rows = []
    for candidate in candidates:
        if len(rows) == count:
            break
        try:
            path = resolve_database_path(database_root, candidate["db_id"])
        except FileNotFoundError:
            continue
        if _reference_rows(path, candidate["answer"], timeout=timeout, max_rows=max_rows) is None:
            continue
        prompt = render_sql_task(path, candidate["question"], candidate["evidence"])
        rows.append({"prompt": prompt, **candidate})
    return rows


def read_bird(path: str, database_root: str, *, timeout: float) -> tuple[list[dict], int]:
    """Every BIRD mini-dev question whose reference runs, and how many were left out."""
    rows, dropped = [], 0
    with _open(path) as handle:
        for line in handle:
            item = json.loads(line)
            database_path = resolve_database_path(database_root, item["db_id"])
            try:
                result_set(database_path, item["SQL"], timeout=timeout, max_rows=1_000_000)
            except QueryError:
                dropped += 1
                continue
            rows.append(
                {
                    "prompt": render_sql_task(database_path, item["question"], item.get("evidence", "")),
                    "db_id": item["db_id"],
                    "question": item["question"],
                    "evidence": item.get("evidence", ""),
                    "answer": item["SQL"],
                    "source": "bird_mini_dev",
                    "source_id": str(item["question_id"]),
                    "difficulty": item.get("difficulty", ""),
                }
            )
    return rows, dropped


def read_bird_train(path: str) -> dict[str, list[dict]]:
    """Every BIRD train question, grouped by database; ``source_id`` is the question's line number in the file."""
    by_database: dict[str, list[dict]] = {}
    with _open(path) as handle:
        for index, line in enumerate(handle):
            item = json.loads(line)
            by_database.setdefault(item["db_id"], []).append(
                {
                    "db_id": item["db_id"],
                    "question": item["question"],
                    "evidence": item.get("evidence", ""),
                    "answer": item["SQL"],
                    "source": "bird_train",
                    "source_id": f"bird_train-{index}",
                }
            )
    return by_database


def unusable_databases(database_root: str, databases: set[str], *, max_bytes: int) -> dict[str, str]:
    """``db_id`` -> why it is left out: its file is missing, or larger than ``max_bytes``."""
    unusable = {}
    for db in sorted(databases):
        try:
            size = resolve_database_path(database_root, db).stat().st_size
        except FileNotFoundError:
            unusable[db] = "missing"
            continue
        if size > max_bytes:
            unusable[db] = f"{size} bytes"
    return unusable


def check_disjoint_databases(splits: dict[str, list[dict]]) -> None:
    """Raises when a database has rows in two splits."""
    owner: dict[str, str] = {}
    shared = set()
    for name, rows in splits.items():
        for db in {row["db_id"] for row in rows}:
            if owner.setdefault(db, name) != name:
                shared.add(f"{db} ({owner[db]}, {name})")
    if shared:
        raise RuntimeError(f"Databases in two splits: {sorted(shared)[:10]}")


def drop_overlap(train: list[dict], tests: list[dict], *, threshold: float) -> tuple[list[dict], list[dict]]:
    """Training rows whose question or reference query duplicates a test row, or whose question's word 5-grams
    overlap a test question's at Jaccard ``threshold`` or more, are dropped; returns the kept rows and the drops."""
    test_questions = {" ".join(_words(row["question"])) for row in tests}
    test_queries = {" ".join(row["answer"].lower().split()) for row in tests}
    test_shingles = [_shingles(row["question"]) for row in tests]
    kept, dropped = [], []
    for row in train:
        shingles = _shingles(row["question"])
        duplicate = (
            " ".join(_words(row["question"])) in test_questions
            or " ".join(row["answer"].lower().split()) in test_queries
            or any(len(shingles & other) / len(shingles | other) >= threshold for other in test_shingles)
        )
        (dropped if duplicate else kept).append(row)
    return kept, dropped


def _write(rows: list[dict], path: Path) -> None:
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build the sql environment's training and test datasets.")
    p.add_argument("--synsql_parquet", required=True, help="RLVR-SynSQL-2.5M parquet: a local path or hf:// path.")
    p.add_argument("--synsql_database_root", required=True, help="SynSQL-2.5M databases/ directory.")
    p.add_argument("--bird_questions", required=True, help="BIRD mini-dev SQLite JSONL: a local path or hf:// path.")
    p.add_argument("--bird_database_root", required=True, help="BIRD mini-dev dev_databases/ directory.")
    p.add_argument(
        "--bird_train_questions",
        required=True,
        help="BIRD train JSONL (db_id, question, evidence, SQL): local or hf://.",
    )
    p.add_argument("--bird_train_database_root", required=True, help="BIRD train_databases/ directory.")
    p.add_argument(
        "--output_dir", required=True, help="Where the JSONL splits, the overlap drops and manifest.json go."
    )
    p.add_argument("--train_candidates", type=int, default=3000, help="Training candidates, one per database.")
    p.add_argument("--synsql_test", type=int, default=500, help="SynSQL test questions, one per held-out database.")
    p.add_argument(
        "--synsql_validation", type=int, default=150, help="SynSQL validation questions, one per unused database."
    )
    p.add_argument("--bird_train_candidates", type=int, default=2000, help="BIRD train training candidates.")
    p.add_argument("--bird_validation", type=int, default=150, help="BIRD train validation questions.")
    p.add_argument(
        "--bird_validation_databases", type=int, default=9, help="BIRD train databases held out for validation."
    )
    p.add_argument(
        "--max_database_bytes", type=int, default=2**30, help="BIRD train databases larger than this are left out."
    )
    p.add_argument("--test_database_fraction", type=float, default=0.02, help="SynSQL databases held out.")
    p.add_argument("--keep_fraction", type=float, default=0.02, help="Share of SynSQL rows read as candidates.")
    p.add_argument("--max_reference_rows", type=int, default=1000, help="Cap on a SynSQL reference's rows.")
    p.add_argument("--query_timeout", type=float, default=10.0, help="Seconds a SynSQL reference query may run.")
    p.add_argument("--bird_query_timeout", type=float, default=120.0, help="Seconds a BIRD reference query may run.")
    p.add_argument(
        "--overlap_threshold",
        type=float,
        default=0.6,
        help="Word 5-gram Jaccard at or above which a training question counts as a test duplicate.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    by_database = read_synsql(args.synsql_parquet, keep_fraction=args.keep_fraction)
    held_out = {db for db in by_database if _fraction("synsql-test-database", db) < args.test_database_fraction}

    def one_per_database(databases: set[str], salt: str) -> list[dict]:
        firsts = [min(by_database[db], key=lambda row: _fraction(salt, row["source_id"])) for db in databases]
        return sorted(firsts, key=lambda row: _fraction(salt, row["db_id"]))

    limits = {"timeout": args.query_timeout, "max_rows": args.max_reference_rows}
    synsql_test = first_valid_per_database(
        by_database, held_out, "synsql-test", args.synsql_database_root, args.synsql_test, **limits
    )
    train = build_rows(
        one_per_database(set(by_database) - held_out, "synsql-train"),
        args.synsql_database_root,
        args.train_candidates,
        **limits,
    )
    unused = set(by_database) - held_out - {row["db_id"] for row in train}
    synsql_validation = first_valid_per_database(
        by_database, unused, "synsql-validation", args.synsql_database_root, args.synsql_validation, **limits
    )
    bird_test, bird_dropped = read_bird(args.bird_questions, args.bird_database_root, timeout=args.bird_query_timeout)

    bird_train_by_database = read_bird_train(args.bird_train_questions)
    excluded = unusable_databases(
        args.bird_train_database_root, set(bird_train_by_database), max_bytes=args.max_database_bytes
    )
    usable = sorted(set(bird_train_by_database) - set(excluded), key=lambda db: _fraction("bird-validation-db", db))
    bird_validation_databases = usable[: args.bird_validation_databases]
    bird_limits = {"timeout": args.bird_query_timeout, "max_rows": args.max_reference_rows}

    def bird_train_rows(databases: list[str], salt: str) -> list[dict]:
        rows = [row for db in databases for row in bird_train_by_database[db]]
        return sorted(rows, key=lambda row: _fraction(salt, row["source_id"]))

    tests = synsql_test + bird_test
    validation_candidates, bird_validation_overlap = drop_overlap(
        bird_train_rows(bird_validation_databases, "bird-validation"), tests, threshold=args.overlap_threshold
    )
    bird_validation = build_rows(
        validation_candidates, args.bird_train_database_root, args.bird_validation, **bird_limits
    )
    synsql_validation, synsql_validation_overlap = drop_overlap(
        synsql_validation, tests, threshold=args.overlap_threshold
    )
    held_out_rows = tests + synsql_validation + bird_validation
    bird_train_candidates, bird_train_overlap = drop_overlap(
        bird_train_rows(usable[args.bird_validation_databases :], "bird-train"),
        held_out_rows,
        threshold=args.overlap_threshold,
    )
    bird_train = build_rows(
        bird_train_candidates, args.bird_train_database_root, args.bird_train_candidates, **bird_limits
    )
    train, overlap = drop_overlap(train, held_out_rows, threshold=args.overlap_threshold)

    splits = {
        "train_candidates": train,
        "bird_train_candidates": bird_train,
        "synsql_validation": synsql_validation,
        "bird_validation": bird_validation,
        "synsql_test": synsql_test,
        "bird_test": bird_test,
    }
    check_disjoint_databases(splits)

    dropped = {
        "train_candidates": overlap,
        "bird_train_candidates": bird_train_overlap,
        "synsql_validation": synsql_validation_overlap,
        "bird_validation": bird_validation_overlap,
    }
    for name, rows in splits.items():
        _write(rows, output / f"{name}.jsonl")
    _write([row for rows in dropped.values() for row in rows], output / "overlap_dropped.jsonl")
    manifest = {
        "args": vars(args),
        "synsql_databases_read": len(by_database),
        "synsql_databases_held_out": len(held_out),
        **{name: len(rows) for name, rows in splits.items()},
        "bird_dropped_reference_failed": bird_dropped,
        "bird_train_questions_read": sum(map(len, bird_train_by_database.values())),
        "bird_train_databases_read": len(bird_train_by_database),
        "bird_train_excluded_databases": excluded,
        "bird_train_questions_excluded_database": sum(len(bird_train_by_database[db]) for db in excluded),
        "bird_validation_databases": bird_validation_databases,
        "dropped_overlap": {name: len(rows) for name, rows in dropped.items()},
        "shared_databases": 0,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: v for k, v in manifest.items() if k != "args"}, indent=2))


if __name__ == "__main__":
    main()
