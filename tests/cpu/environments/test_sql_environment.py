#!/usr/bin/env python
"""The ``sql`` environment: ``execute_sql`` explores a read-only database, and the grade compares the final query's
result rows with the reference query's as sets."""

import json
import sqlite3

import pytest

from halo.environments.episodes.episode_keys import EPISODE_INVALID_KEY, EPISODE_INVALID_REASON_KEY
from halo.environments.registry import build_environment
from halo.environments.tasks.sql import (
    FINAL_TURN_NOTE,
    QueryError,
    SqlEnvironment,
    execute_readonly_query,
    find_final_sql,
    render_sql_task,
)

_REFERENCE = "SELECT name FROM city WHERE population > 1000000"


@pytest.fixture
def database_root(tmp_path):
    root = tmp_path / "databases"
    (root / "geo").mkdir(parents=True)
    connection = sqlite3.connect(root / "geo" / "geo.sqlite")
    connection.executescript(
        """
        CREATE TABLE city (id INTEGER PRIMARY KEY, name TEXT, population INTEGER);
        INSERT INTO city VALUES (1, 'Toronto', 2794356), (2, 'Ottawa', 1017449), (3, 'Halifax', 439819);
        """
    )
    connection.commit()
    connection.close()
    return root


def _env(database_root, **kwargs):
    return build_environment("sql", {"database_root": str(database_root), **kwargs})


def _tool_call(query, call_id="call_1"):
    return {"id": call_id, "function": {"name": "execute_sql", "arguments": json.dumps({"query": query})}}


def _episode(env, reference=_REFERENCE, db_id="geo"):
    episode_ids, _ = env.reset(
        ["Which cities have more than a million people?"], [{"answer": reference, "db_id": db_id}]
    )
    return episode_ids


def _final_reward(env, episode_ids, reply):
    env.step(episode_ids, [reply])
    trajectory = env.get_trajectories(episode_ids)[0]
    assert trajectory.done
    return trajectory


def test_a_final_query_with_the_reference_rows_grades_1_in_any_order(database_root):
    env = _env(database_root)
    episode_ids = _episode(env)
    reply = "```sql\nSELECT name FROM city WHERE population >= 1017449 ORDER BY name DESC\n```"
    assert _final_reward(env, episode_ids, reply).total_reward == 1.0


def test_a_final_query_with_other_rows_or_extra_columns_grades_0(database_root):
    env = _env(database_root)
    wrong_rows = _episode(env)
    assert _final_reward(env, wrong_rows, "```sql\nSELECT name FROM city\n```").total_reward == 0.0
    extra_column = _episode(env)
    reply = "```sql\nSELECT name, population FROM city WHERE population > 1000000\n```"
    assert _final_reward(env, extra_column, reply).total_reward == 0.0


def test_a_reply_without_a_code_block_or_with_a_failing_query_grades_0(database_root):
    env = _env(database_root)
    no_block = _episode(env)
    assert _final_reward(env, no_block, "SELECT name FROM city WHERE population > 1000000").total_reward == 0.0
    failing = _episode(env)
    assert _final_reward(env, failing, "```sql\nSELECT name FROM town\n```").total_reward == 0.0


def test_execute_sql_shows_rows_and_reports_errors_as_observations(database_root):
    env = _env(database_root, max_result_rows=2)
    episode_ids = _episode(env)
    env.step(episode_ids, [""], [{"tool_calls": [_tool_call("SELECT name FROM city ORDER BY id")]}])
    env.step(episode_ids, [""], [{"tool_calls": [_tool_call("SELECT * FROM town", "call_2")]}])
    observations = [m.content for m in env.get_trajectories(episode_ids)[0].messages if m.role == "tool"]
    assert observations[0] == "name\nToronto\nOttawa\n(only the first 2 rows are shown)"
    assert observations[1].startswith("Error: no such table: town")


def test_the_turn_before_the_last_tells_the_model_to_answer(database_root):
    env = _env(database_root, max_turns=3)
    episode_ids = _episode(env)
    env.step(episode_ids, [""], [{"tool_calls": [_tool_call("SELECT 1")]}])
    env.step(episode_ids, [""], [{"tool_calls": [_tool_call("SELECT 2", "call_2")]}])
    observations = [m.content for m in env.get_trajectories(episode_ids)[0].messages if m.role == "tool"]
    assert not observations[0].endswith(FINAL_TURN_NOTE)
    assert observations[1].endswith(FINAL_TURN_NOTE)
    reply = "```sql\nSELECT name FROM city WHERE population > 1000000\n```"
    assert _final_reward(env, episode_ids, reply).total_reward == 1.0


def test_an_episode_that_ends_on_a_call_is_graded_by_its_last_query(database_root):
    env = _env(database_root, max_turns=2)
    right = _episode(env)
    env.step(right, [""], [{"tool_calls": [_tool_call("SELECT name FROM city")]}])
    env.step(right, [""], [{"tool_calls": [_tool_call(_REFERENCE, "call_2")]}])
    assert env.get_trajectories(right)[0].total_reward == 1.0
    wrong = _episode(env)
    env.step(wrong, [""], [{"tool_calls": [_tool_call(_REFERENCE)]}])
    env.step(wrong, [""], [{"tool_calls": [_tool_call("SELECT name FROM city", "call_2")]}])
    assert env.get_trajectories(wrong)[0].total_reward == 0.0


def test_tool_calls_earn_nothing_on_their_own(database_root):
    env = _env(database_root)
    episode_ids = _episode(env)
    env.step(episode_ids, [""], [{"tool_calls": [_tool_call("SELECT 1")]}])
    assert _final_reward(env, episode_ids, "no query").total_reward == 0.0


def test_the_database_cannot_be_written_or_attached(database_root, tmp_path):
    path = database_root / "geo" / "geo.sqlite"
    with pytest.raises(QueryError, match="readonly"):
        execute_readonly_query(path, "DELETE FROM city", timeout=5, max_rows=10)
    with pytest.raises(QueryError, match="not authorized"):
        execute_readonly_query(path, f"ATTACH DATABASE '{tmp_path / 'other.sqlite'}' AS other", timeout=5, max_rows=10)
    assert execute_readonly_query(path, "SELECT count(*) FROM city", timeout=5, max_rows=10)[1] == [(3,)]


def test_only_schema_pragmas_take_an_argument(database_root):
    path = database_root / "geo" / "geo.sqlite"
    columns = execute_readonly_query(path, "PRAGMA table_info(city)", timeout=5, max_rows=10)[1]
    assert [column[1] for column in columns] == ["id", "name", "population"]
    assert execute_readonly_query(path, "PRAGMA main.index_list('city')", timeout=5, max_rows=10)[1] == []
    assert execute_readonly_query(path, "PRAGMA journal_mode", timeout=5, max_rows=10)[1]
    for assignment in ("PRAGMA journal_mode=WAL", "PRAGMA query_only=0", "PRAGMA writable_schema = 1"):
        with pytest.raises(QueryError, match="not authorized"):
            execute_readonly_query(path, assignment, timeout=5, max_rows=10)


def test_execute_sql_returns_a_refused_pragma_as_an_error(database_root):
    env = _env(database_root)
    episode_ids = _episode(env)
    env.step(episode_ids, [""], [{"tool_calls": [_tool_call("PRAGMA query_only=0")]}])
    observations = [m.content for m in env.get_trajectories(episode_ids)[0].messages if m.role == "tool"]
    assert observations == ["Error: not authorized"]


def test_a_database_another_connection_locks_still_reads(database_root):
    path = database_root / "geo" / "geo.sqlite"
    writer = sqlite3.connect(path, isolation_level=None)
    try:
        writer.execute("BEGIN EXCLUSIVE")
        assert execute_readonly_query(path, "SELECT count(*) FROM city", timeout=5, max_rows=10)[1] == [(3,)]
        assert "CREATE TABLE city" in render_sql_task(path, "How many cities?")
    finally:
        writer.close()


def test_a_wide_result_is_cut_to_max_observation_chars(database_root):
    env = _env(database_root, max_observation_chars=4000)
    episode_ids = _episode(env)
    wide = "SELECT " + ", ".join(f"printf('%090d', {i}) AS c{i}" for i in range(100))
    env.step(episode_ids, [""], [{"tool_calls": [_tool_call(wide)]}])
    observation = next(m.content for m in env.get_trajectories(episode_ids)[0].messages if m.role == "tool")
    assert observation.startswith("c0 | c1 | ")
    head, marker = observation.split("\n…[truncated ")
    assert len(head) == 4000
    assert marker.endswith(" chars]")


def test_a_malformed_or_unknown_call_costs_nothing(database_root):
    env = _env(database_root)
    episode_ids = _episode(env)
    unknown = {"id": "call_1", "function": {"name": "run_query", "arguments": json.dumps({"query": "SELECT 1"})}}
    malformed = {"id": "call_2", "function": {"name": "execute_sql", "arguments": json.dumps({"sql": "SELECT 1"})}}
    env.step(episode_ids, [""], [{"tool_calls": [unknown]}])
    env.step(episode_ids, [""], [{"tool_calls": [malformed]}])
    reply = "```sql\nSELECT name FROM city WHERE population > 1000000\n```"
    assert _final_reward(env, episode_ids, reply).total_reward == 1.0


def test_graded_last_query_marks_an_episode_graded_on_its_last_call(database_root):
    env = _env(database_root, max_turns=2)
    on_call = _episode(env)
    env.step(on_call, [""], [{"tool_calls": [_tool_call("SELECT 1")]}])
    env.step(on_call, [""], [{"tool_calls": [_tool_call(_REFERENCE, "call_2")]}])
    assert env.rollout_metrics(env.get_trajectories(on_call)[0])["outcome/graded_last_query"] == 1.0
    on_reply = _episode(env)
    env.step(on_reply, [""], [{"tool_calls": [_tool_call(_REFERENCE)]}])
    trajectory = _final_reward(env, on_reply, f"```sql\n{_REFERENCE}\n```")
    assert env.rollout_metrics(trajectory)["outcome/graded_last_query"] == 0.0


def test_a_query_past_its_deadline_is_stopped(database_root):
    runaway = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT count(*) FROM n"
    with pytest.raises(QueryError, match="longer than"):
        execute_readonly_query(database_root / "geo" / "geo.sqlite", runaway, timeout=0.2, max_rows=10)


def test_a_failing_reference_leaves_the_baseline_instead_of_grading_the_episode(database_root):
    env = _env(database_root)
    episode_ids = _episode(env, reference="SELECT name FROM missing_table")
    trajectory = _final_reward(env, episode_ids, "```sql\nSELECT name FROM city\n```")
    assert trajectory.info[EPISODE_INVALID_KEY]


def test_a_reference_past_its_deadline_leaves_the_baseline(database_root):
    env = _env(database_root, query_timeout=0.2)
    runaway = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT count(*) FROM n"
    episode_ids = _episode(env, reference=runaway)
    trajectory = _final_reward(env, episode_ids, "```sql\nSELECT name FROM city\n```")
    assert trajectory.info[EPISODE_INVALID_KEY]
    assert trajectory.info[EPISODE_INVALID_REASON_KEY].startswith("reference_query_failed: the query ran longer than")


def test_a_graded_query_over_the_row_cap_grades_0(database_root):
    env = _env(database_root, max_grading_rows=2)
    episode_ids = _episode(env, reference="SELECT name FROM city WHERE id = 1")
    assert _final_reward(env, episode_ids, "```sql\nSELECT name FROM city\n```").total_reward == 0.0


def test_an_unknown_database_or_a_missing_db_id_fails_at_episode_start(database_root):
    env = _env(database_root)
    with pytest.raises(FileNotFoundError, match="nowhere"):
        env.reset(["q"], [{"answer": _REFERENCE, "db_id": "nowhere"}])
    with pytest.raises(ValueError, match="db_id"):
        env.reset(["q"], [{"answer": _REFERENCE}])


def test_the_backend_probe_refuses_a_missing_database_root(tmp_path, database_root):
    with pytest.raises(FileNotFoundError, match="database_root"):
        SqlEnvironment(database_root=str(tmp_path / "absent")).verify_backend()
    SqlEnvironment(database_root=str(database_root)).verify_backend()


def test_the_final_sql_is_the_last_sql_block():
    reply = "Draft:\n```sql\nSELECT 1\n```\nFinal:\n```sql\nSELECT 2;\n```\n```text\nnot sql\n```"
    assert find_final_sql(reply) == "SELECT 2;"
    assert find_final_sql("```\nSELECT 3\n```") == "SELECT 3"
    assert find_final_sql("no code here") is None


def test_the_task_shows_the_schema_example_rows_knowledge_and_question(database_root):
    task = render_sql_task(database_root / "geo" / "geo.sqlite", "How many cities?", "A city is a row of city.")
    assert "CREATE TABLE city (id INTEGER PRIMARY KEY, name TEXT, population INTEGER);" in task
    assert "id | name | population\n1 | Toronto | 2794356" in task
    assert task.endswith("External knowledge: A city is a row of city.\n\nQuestion: How many cities?")
    assert "External knowledge" not in render_sql_task(database_root / "geo" / "geo.sqlite", "How many cities?")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
