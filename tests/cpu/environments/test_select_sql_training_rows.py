#!/usr/bin/env python
"""SQL training-row selection: a candidate solved 1 to 3 of 4 times is kept, 4 of 4 is dropped, and one solved 0 of 4
is kept only when the second screen's 4 more samples solve at least 1 of the 8."""

import json
import subprocess
import sys

import pytest

from scripts.environments.preparation import select_sql_training_rows as select
from tests.common.repo import REPO_ROOT

_SCRIPT = REPO_ROOT / "scripts/environments/preparation/select_sql_training_rows.py"


def _example(source_id, solved, total=4, errors=0):
    samples = [{"reward": float(i < solved), "success": i < solved} for i in range(total)]
    samples += [{"reward": 0.0, "success": None, "generation_error": "boom"}] * errors
    return {"group": None, "id": source_id, "samples": samples}


def _write(path, payload, lines=False):
    path.write_text("\n".join(json.dumps(r) for r in payload) + "\n" if lines else json.dumps(payload))
    return path


def _fixture(tmp_path):
    candidates = [{"source_id": str(i), "prompt": f"q{i}"} for i in range(8)]
    first = [
        _example("0", 4),  # solved every time: dropped
        _example("1", 1),  # kept on the first screen
        _example("2", 3),  # kept on the first screen
        _example("3", 0),  # second chance, solved once more: kept
        _example("4", 0),  # second chance, never solved: dropped
        _example("5", 0),  # second chance, no second-screen result: pending
        _example("6", 0, total=0, errors=4),  # every generation failed: unscreened
    ]  # candidate 7 was never screened
    second = [_example("3", 1), _example("4", 0)]
    return (
        _write(tmp_path / "candidates.jsonl", candidates, lines=True),
        _write(tmp_path / "screen.json", first),
        _write(tmp_path / "screen2.json", second),
    )


def test_second_chance_selection(tmp_path):
    candidates, first, second = _fixture(tmp_path)
    output = tmp_path / "train.jsonl"
    subprocess.run(
        [
            sys.executable,
            str(_SCRIPT),
            "--candidates",
            str(candidates),
            "--screen_results",
            str(first),
            "--second_screen_results",
            str(second),
            "--output",
            str(output),
        ],
        check=True,
        capture_output=True,
        cwd=REPO_ROOT,
        env={"PYTHONPATH": str(REPO_ROOT), "PATH": ""},
    )
    kept = {r["source_id"]: (r["base_solved"], r["base_samples"]) for r in map(json.loads, output.open())}
    assert kept == {"1": (1, 4), "2": (3, 4), "3": (1, 8)}
    report = json.loads(output.with_suffix(".report.json").read_text())
    assert report["screened"] == 6
    assert report["unscreened"] == 2
    assert report["kept_first_screen"] == 2
    assert report["second_chance"] == 3
    assert report["pending_second_screen"] == 1
    assert report["kept_second_chance"] == 1
    assert report["dropped_solved"] == 1
    assert report["dropped_unsolved"] == 1
    assert report["kept"] == 3


def test_without_a_second_screen_unsolved_candidates_stay_pending(tmp_path):
    candidates, first, _ = _fixture(tmp_path)
    kept, report = select.select_rows(
        select.read_rows(candidates), select.pass_rates(first), None, min_solved=1, max_unsolved=1
    )
    assert [r["source_id"] for r in kept] == ["1", "2"]
    assert report["pending_second_screen"] == 3
    assert report["dropped_unsolved"] == 0


def test_unsolved_rows_are_the_second_screen_input(tmp_path):
    candidates, first, _ = _fixture(tmp_path)
    rows = select.unsolved_rows(select.read_rows(candidates), select.pass_rates(first))
    assert [r["source_id"] for r in rows] == ["3", "4", "5"]


def test_generation_errors_count_as_no_sample(tmp_path):
    first = _write(tmp_path / "screen.json", [_example("a", 1, total=3, errors=1)])
    assert select.pass_rates(first) == {"a": (1, 3)}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
