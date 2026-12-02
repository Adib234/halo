# Text-to-SQL

`environment_type: sql` (`SqlEnvironment`, `halo/environments/tasks/sql.py`) asks one question about one SQLite database. The policy may explore the database with the `execute_sql` tool, then answers with a final query in a fenced code block; the episode grades 1 when that query's result rows equal the reference query's.

## Dataset

| Column | Contents |
|---|---|
| `prompt` | The task: the schema, example rows, any external knowledge and the question, rendered by `render_sql_task` |
| `answer` | The reference query |
| `db_id` | The database's directory name under `database_root` |

`db_id` reaches the environment only through `context_fields: [db_id]` (`--context_fields db_id` in the eval scripts). A row without it, or one naming no database, raises at episode start.

## Databases

`database_root` holds `<db_id>/<db_id>.sqlite`, the layout of the BIRD, Spider and SynSQL releases. Every actor node needs the directory at the same path; the backend probe (`verify_backend`) refuses a root that is not a directory on the launching host. Each query opens its own read-only connection; `ATTACH` and `DETACH` are refused, and a query running past `query_timeout` seconds is stopped.

## Reward

The graded query is the last fenced block of the final reply, a ```` ```sql ```` block preferred. An episode that reaches `max_turns` on a tool call has no reply, so its last `execute_sql` query is graded instead. Its rows and the reference's are compared as sets, BIRD's execution accuracy: row order and duplicates do not count, and the columns must match. A reply with no block, a query that fails or runs past `query_timeout`, or one returning more than `max_grading_rows` rows grades 0. A reference that cannot run voids the episode, so it leaves the group baseline. Reference results are cached per process. Tool calls earn nothing on their own (`tool_success_reward` defaults to 0), and the results of the turn before the last tell the policy to answer.

## Options

| Option | Default | Effect |
|---|---|---|
| `database_root` | required | The directory of databases |
| `query_timeout` | `10.0` | Seconds a tool or graded query may run |
| `max_result_rows` | `20` | Rows `execute_sql` shows; a closing line says when more exist |
| `max_grading_rows` | `100000` | Rows a graded query may return |
| `system_prompt` | `SQL_SYSTEM_PROMPT` | The system turn |

The class's turn budget is 6. The [common knobs](../README.md#common-knobs) apply.
