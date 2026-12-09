"""Text-to-SQL over SQLite databases: an ``execute_sql`` tool to explore a read-only database, and a grade that runs
the final query and the reference query and compares their result rows as sets (BIRD's execution accuracy)."""

import re
import sqlite3
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

from halo.config_validation import require_finite, require_int, require_text
from halo.environments.episodes.episode_keys import (
    ANSWER_KEY,
    COMPLETED_KEY,
    EPISODE_INVALID_KEY,
    EPISODE_INVALID_REASON_KEY,
)
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter

DB_ID_KEY = "db_id"
DATABASE_PATH_KEY = "database_path"
EXPECTED_SQL_KEY = "expected_sql"
FINAL_SQL_KEY = "final_sql"
LAST_QUERY_KEY = "last_query"

SQL_SYSTEM_PROMPT = (
    "You are an expert data analyst. You answer a question about a SQLite database by writing one SQLite query.\n\n"
    "You can call the execute_sql tool to run read-only queries on the database: use it to inspect values, check "
    "joins and test your draft query.\n\n"
    "When you are sure of the answer, reply with the final query in a ```sql code block and make no tool call. The "
    "final query must return exactly the columns the question asks for, in the order it asks for them."
)

# The VM instructions between two checks of the query deadline: frequent enough to stop a runaway join within
# milliseconds, rare enough to cost nothing on a normal query.
_PROGRESS_CHECK_INSTRUCTIONS = 10_000
_DENIED_ACTIONS = frozenset({sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH})
# The PRAGMAs that may take an argument: they read the schema. SQLite passes an argument, a table name or an assigned
# value alike, as the authorizer's second string, so any other PRAGMA runs only as a bare read of its value.
_SCHEMA_PRAGMAS = frozenset(
    {"table_info", "table_xinfo", "table_list", "index_list", "index_info", "index_xinfo", "foreign_key_list"}
)
_MAX_CELL_CHARS = 100
_FENCED_BLOCK = re.compile(r"```[ \t]*([A-Za-z]*)[ \t]*\n(.*?)```", re.DOTALL)
FINAL_TURN_NOTE = (
    "\n\nThis was the last tool call of this task. Reply now with your final query in a ```sql code block."
)


class QueryError(Exception):
    """A query that SQLite refused, that ran past its deadline, or whose result exceeded the row cap."""


def resolve_database_path(database_root: str | Path, db_id: str) -> Path:
    """``<root>/<db_id>/<db_id>.sqlite``, the layout of the BIRD, Spider and SynSQL releases; raises when it is
    missing."""
    path = Path(database_root) / db_id / f"{db_id}.sqlite"
    if not path.is_file():
        raise FileNotFoundError(
            f"No database for db_id {db_id!r} at {path}: check database_root and the db_id column."
        )
    return path


def _authorize(action: int, arg1: str | None, arg2: str | None, *_args: Any) -> int:
    if action in _DENIED_ACTIONS:
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_PRAGMA and arg2 is not None and arg1.lower() not in _SCHEMA_PRAGMAS:
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def _connect_readonly(database_path: str | Path, **kwargs: Any) -> sqlite3.Connection:
    """``immutable=1``: SQLite reads the file as one that never changes, so it takes no lock and looks for no journal,
    and a writer holding the file cannot block a read."""
    return sqlite3.connect(f"file:{database_path}?mode=ro&immutable=1", uri=True, **kwargs)


def execute_readonly_query(
    database_path: str | Path, query: str, *, timeout: float, max_rows: int
) -> tuple[list[str], list[tuple], bool]:
    """Runs one statement on a read-only connection. Returns the column names, at most ``max_rows`` rows and whether
    more rows exist. Raises :class:`QueryError` on an SQLite error or when the query runs past ``timeout`` seconds."""
    connection = _connect_readonly(database_path, check_same_thread=False)
    try:
        connection.set_authorizer(_authorize)
        deadline = time.monotonic() + timeout
        connection.set_progress_handler(lambda: int(time.monotonic() > deadline), _PROGRESS_CHECK_INSTRUCTIONS)
        try:
            cursor = connection.execute(query)
            rows = cursor.fetchmany(max_rows + 1)
        except sqlite3.Error as e:
            if time.monotonic() > deadline:
                raise QueryError(f"the query ran longer than {timeout:g} seconds and was stopped") from e
            raise QueryError(str(e)) from e
        columns = [description[0] for description in cursor.description or ()]
        return columns, rows[:max_rows], len(rows) > max_rows
    finally:
        connection.close()


def result_set(database_path: str | Path, query: str, *, timeout: float, max_rows: int) -> frozenset[tuple]:
    """The query's rows as a set; raises :class:`QueryError` when it fails or returns more than ``max_rows`` rows."""
    _, rows, more = execute_readonly_query(database_path, query, timeout=timeout, max_rows=max_rows)
    if more:
        raise QueryError(f"the result has more than {max_rows} rows")
    return frozenset(rows)


@lru_cache(maxsize=4096)
def _reference_result_set(database_path: str, query: str, timeout: float, max_rows: int) -> frozenset[tuple]:
    return result_set(database_path, query, timeout=timeout, max_rows=max_rows)


def find_final_sql(response: str) -> str | None:
    """The last fenced code block of a reply, a ```sql block preferred; ``None`` when the reply has none."""
    blocks = [(language.lower(), body.strip()) for language, body in _FENCED_BLOCK.findall(response or "")]
    blocks = [(language, body) for language, body in blocks if body]
    sql_blocks = [body for language, body in blocks if language in ("sql", "sqlite")]
    if sql_blocks:
        return sql_blocks[-1]
    return blocks[-1][1] if blocks else None


def _cell(value: Any) -> str:
    text = "NULL" if value is None else str(value)
    return text if len(text) <= _MAX_CELL_CHARS else text[: _MAX_CELL_CHARS - 3] + "..."


def format_query_result(columns: list[str], rows: list[tuple], more: bool) -> str:
    """A pipe-separated table: the header, the rows, and a closing line when rows were left out."""
    if not columns:
        return "The statement returned no result set."
    lines = [" | ".join(columns), *(" | ".join(_cell(value) for value in row) for row in rows)]
    if not rows:
        lines.append("(no rows)")
    if more:
        lines.append(f"(only the first {len(rows)} rows are shown)")
    return "\n".join(lines)


def render_sql_task(database_path: str | Path, question: str, evidence: str = "", *, sample_rows: int = 3) -> str:
    """The user turn of a task: every table's ``CREATE`` statement with ``sample_rows`` example rows, the external
    knowledge when there is any, then the question. Training and evaluation data render through it alike."""
    connection = _connect_readonly(database_path)
    try:
        tables = connection.execute(
            "SELECT name, sql FROM sqlite_master WHERE type = 'table' AND sql IS NOT NULL AND name NOT LIKE 'sqlite_%' "
            "ORDER BY rowid"
        ).fetchall()
        parts = ["Database schema (SQLite):"]
        for name, ddl in tables:
            parts.append(f"{ddl.strip()};")
            if sample_rows:
                quoted = name.replace('"', '""')
                cursor = connection.execute(f'SELECT * FROM "{quoted}" LIMIT {sample_rows}')
                rows = cursor.fetchall()
                if rows:
                    columns = [description[0] for description in cursor.description]
                    parts.append(f"/* Example rows from {name}:\n{format_query_result(columns, rows, False)}\n*/")
    finally:
        connection.close()
    if evidence and evidence.strip():
        parts.append(f"External knowledge: {evidence.strip()}")
    parts.append(f"Question: {question.strip()}")
    return "\n\n".join(parts)


class SqlEnvironment(NativeToolUseEnvironment):
    """Answer a question about one SQLite database. The row's ``db_id`` names the database under ``database_root``
    and its ``answer`` holds the reference query; the grade is 1 when the graded query's rows equal the reference's.
    The graded query is the final reply's, or the last one run when the episode reaches ``max_turns`` without one."""

    DEFAULT_MAX_TURNS = 6
    # Only the execution grade pays: a fee per successful call would pay exploring for its own sake.
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    # A malformed or unknown call costs nothing, as an SQL error does: the grade alone says what a call was worth.
    DEFAULT_TOOL_ERROR_PENALTY = 0.0
    requires_answer = True

    def __init__(
        self,
        database_root: str,
        query_timeout: float = 10.0,
        max_result_rows: int = 20,
        max_grading_rows: int = 100_000,
        system_prompt: str | None = None,
        **kwargs,
    ):
        """``max_result_rows`` caps the rows ``execute_sql`` shows; ``max_grading_rows`` caps the rows a graded query
        may return, past which it grades 0."""
        owner = type(self).__name__
        require_text(owner, database_root=database_root)
        require_finite(owner, gt=0, query_timeout=query_timeout)
        require_int(owner, ge=1, max_result_rows=max_result_rows, max_grading_rows=max_grading_rows)
        self.database_root = database_root
        self.query_timeout = float(query_timeout)
        self.max_result_rows = max_result_rows
        self.max_grading_rows = max_grading_rows
        registry = NativeToolRegistry().register(
            NativeTool(
                name="execute_sql",
                description="Run one read-only SQLite query on the task's database and return its first rows.",
                parameters=[ToolParameter(name="query", type="string", description="One SQLite statement")],
                handler=self._execute_sql,
            )
        )
        super().__init__(tool_registry=registry, system_prompt=system_prompt or SQL_SYSTEM_PROMPT, **kwargs)

    def verify_backend(self) -> None:
        """Raises when ``database_root`` is not a directory on this host, so a wrong path fails the launch."""
        super().verify_backend()
        if not Path(self.database_root).is_dir():
            raise FileNotFoundError(f"{type(self).__name__}: database_root {self.database_root!r} is not a directory.")

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        trajectory = super()._reset_single(prompt, context)
        context = context or {}
        db_id = context.get(DB_ID_KEY)
        if not db_id:
            raise ValueError(
                f"{type(self).__name__} needs a {DB_ID_KEY!r} column in the context: add it to context_fields."
            )
        trajectory.info[DATABASE_PATH_KEY] = str(resolve_database_path(self.database_root, db_id))
        trajectory.info[EXPECTED_SQL_KEY] = context.get(ANSWER_KEY)
        return trajectory

    def _execute_sql(self, query: str) -> str:
        trajectory = self.active_trajectory()
        if trajectory is None:
            raise RuntimeError("execute_sql runs only inside an episode, which names its database.")
        trajectory.info[LAST_QUERY_KEY] = query
        try:
            columns, rows, more = execute_readonly_query(
                trajectory.info[DATABASE_PATH_KEY], query, timeout=self.query_timeout, max_rows=self.max_result_rows
            )
        except QueryError as e:
            return f"Error: {e}"
        return format_query_result(columns, rows, more)

    def _record_tool_interaction(self, results, trajectory: Trajectory) -> dict[str, Any]:
        """The results of the turn before the last carry :data:`FINAL_TURN_NOTE`: an episode that spends its last turn
        on another call ends with no query to grade."""
        info = super()._record_tool_interaction(results, trajectory)
        if results and trajectory.num_turns == self.max_turns - 1:
            trajectory.messages[-1].content += FINAL_TURN_NOTE
        return info

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        metrics["outcome/graded_last_query"] = 1.0 if self._is_graded_on_last_query(trajectory) else 0.0
        return metrics

    def _is_graded_on_last_query(self, trajectory: Trajectory) -> bool:
        """The episode ended at the turn limit with no reply, after at least one query."""
        return (
            not trajectory.info.get(COMPLETED_KEY)
            and trajectory.num_turns >= self.max_turns
            and trajectory.info.get(LAST_QUERY_KEY) is not None
        )

    def _graded_query(self, trajectory: Trajectory) -> str | None:
        """The final reply's query, or the last query run when the episode ended at the turn limit with no reply."""
        if trajectory.info.get(COMPLETED_KEY):
            return find_final_sql(trajectory.info.get("final_response", ""))
        return trajectory.info[LAST_QUERY_KEY] if self._is_graded_on_last_query(trajectory) else None

    def _final_answer(self, trajectory: Trajectory) -> str | None:
        return self._graded_query(trajectory)

    def _scoring_reference(self, trajectory: Trajectory) -> Any:
        return trajectory.info.get(EXPECTED_SQL_KEY)

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        expected = trajectory.info.get(EXPECTED_SQL_KEY)
        if expected is None:
            return self._null_answer_grade(trajectory)
        final_sql = self._graded_query(trajectory)
        trajectory.info[FINAL_SQL_KEY] = final_sql
        if final_sql is None:
            return EpisodeGrade(0.0)
        database_path = trajectory.info[DATABASE_PATH_KEY]
        try:
            reference = _reference_result_set(database_path, expected, self.query_timeout, self.max_grading_rows)
        except QueryError as e:
            # A reference that cannot run gives the group no signal, so the episode leaves the baseline.
            trajectory.info[EPISODE_INVALID_KEY] = True
            trajectory.info[EPISODE_INVALID_REASON_KEY] = f"reference_query_failed: {e}"
            return EpisodeGrade(0.0)
        try:
            predicted = result_set(
                database_path, final_sql, timeout=self.query_timeout, max_rows=self.max_grading_rows
            )
        except QueryError:
            return EpisodeGrade(0.0)
        return EpisodeGrade(1.0 if predicted == reference else 0.0)
