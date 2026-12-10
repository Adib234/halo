#!/usr/bin/env python
"""Assemble the multi-turn SQL SFT dataset for Halo from three strictly-disjoint sources:

1. Execution-verified multi-turn trajectories from a teacher model (OpenRouter Gemini 3 Flash) run through
   ``SqlEnvironment`` via ``eval_env.py --save_trajectories``. Keeps winning episodes (``success=True``);
   episodes that won with 0 tool calls are wrapped in a verified 2-turn ``execute_sql`` check when a database root is
   available, or kept if none is needed.
2. Execution-verified 2-turn gold-SQL tool trajectories from strictly-training BIRD-train, complex SynSQL, and
   messy-transformed SynSQL databases (for questions not already covered by a winning teacher trajectory).
3. General-skill replay conversations (UltraChat train_sft + GSM8K train) with ``tools: []`` so general benchmarks
   do not regress.

Every SQL row's ``tool_calls[].function.arguments`` is deserialized to a dict (required by ``gemma4-chat.jinja``),
tool outputs are capped to ``max_observation_chars``, and strict disjointness against all held-out validation and
test databases is asserted before writing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

from halo.environments.tasks.sql import (
    SQL_SYSTEM_PROMPT,
    QueryError,
    execute_readonly_query,
    format_query_result,
)

EXECUTE_SQL_TOOL = {
    "type": "function",
    "function": {
        "name": "execute_sql",
        "description": "Run one read-only SQLite query on the task's database and return its first rows.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "One SQLite statement",
                }
            },
            "required": ["query"],
        },
    },
}


def _stable_call_id(seed_text: str) -> str:
    return "call_" + hashlib.sha256(seed_text.encode()).hexdigest()[:16]


def _normalize_message(
    msg: dict[str, Any], max_obs_chars: int, *, allowed_tools: frozenset[str] = frozenset({"execute_sql"})
) -> dict[str, Any] | None:
    """Clean one message to the uniform schema expected by PyArrow and gemma4-chat.jinja."""
    role = msg.get("role")
    if role not in ("system", "user", "assistant", "tool"):
        return None
    content = msg.get("content")
    if content is None:
        content = ""
    elif not isinstance(content, str):
        content = str(content)

    if role == "tool":
        if len(content) > max_obs_chars:
            content = content[:max_obs_chars] + "\n... (truncated)"
        return {
            "role": "tool",
            "content": content,
            "name": str(msg.get("name") or "execute_sql"),
            "tool_call_id": str(msg.get("tool_call_id") or ""),
        }

    if role == "assistant":
        raw_tcs = msg.get("tool_calls") or []
        clean_tcs = []
        for idx, tc in enumerate(raw_tcs):
            fn = tc.get("function") or {}
            name = fn.get("name")
            if name not in allowed_tools:
                return None
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    return None
            if not isinstance(args, dict):
                return None
            if name == "execute_sql" and not isinstance(args.get("query"), str):
                return None
            clean_args = {"query": args["query"]} if name == "execute_sql" else args
            clean_tcs.append(
                {
                    "id": str(tc.get("id") or f"call_{idx}"),
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": clean_args,
                    },
                }
            )
        out: dict[str, Any] = {"role": "assistant", "content": content}
        if clean_tcs:
            out["tool_calls"] = clean_tcs
            # Only strip pre-call text on execute_sql turns; non-SQL tool replay (e.g. native_math) keeps its
            # intermediate reasoning text alongside tool calls.
            if all(tc["function"]["name"] == "execute_sql" for tc in clean_tcs):
                out["content"] = ""
        return out

    return {"role": role, "content": content}


def normalize_teacher_episode(episode: dict[str, Any], *, max_obs_chars: int = 4000) -> dict[str, Any] | None:
    """Convert one winning eval_env.py trajectory into a clean SFT row, or None if malformed."""
    if episode.get("type") != "episode" or not episode.get("success"):
        return None
    raw_msgs = episode.get("messages") or []
    msgs: list[dict[str, Any]] = []
    tool_calls_count = 0
    for m in raw_msgs:
        clean = _normalize_message(m, max_obs_chars)
        if clean is None:
            return None
        if clean["role"] == "assistant" and clean.get("tool_calls"):
            tool_calls_count += len(clean["tool_calls"])
        msgs.append(clean)
    if len(msgs) < 3 or msgs[-1]["role"] != "assistant" or msgs[-1].get("tool_calls"):
        return None
    if "```" not in msgs[-1]["content"]:
        return None
    return {
        "messages": msgs,
        "tools": [EXECUTE_SQL_TOOL],
        "tool_calls_count": tool_calls_count,
    }


def build_gold_two_turn(row: dict[str, Any], tool_output: str, *, max_obs_chars: int = 4000) -> dict[str, Any]:
    """One execution-verified 2-turn trajectory: test the gold query via execute_sql, read real output, reply."""
    sql = row["answer"].strip()
    obs = tool_output if len(tool_output) <= max_obs_chars else tool_output[:max_obs_chars] + "\n... (truncated)"
    cid = _stable_call_id(f"{row['source']}:{row['source_id']}")
    return {
        "messages": [
            {"role": "system", "content": SQL_SYSTEM_PROMPT},
            {"role": "user", "content": row["prompt"]},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": cid,
                        "type": "function",
                        "function": {"name": "execute_sql", "arguments": {"query": sql}},
                    }
                ],
            },
            {"role": "tool", "content": obs, "name": "execute_sql", "tool_call_id": cid},
            {"role": "assistant", "content": f"```sql\n{sql}\n```"},
        ],
        "tools": [EXECUTE_SQL_TOOL],
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open() if line.strip()]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build the multi-turn SQL SFT dataset.")
    p.add_argument("--teacher_trajectories", nargs="*", default=[], help="eval_env.py trajectory JSONLs.")
    p.add_argument("--bird_pool", type=Path, required=True)
    p.add_argument("--synsql_pool", type=Path, required=True)
    p.add_argument("--messy_pool", type=Path, required=True)
    p.add_argument("--messy_db_root", type=Path, required=True)
    p.add_argument("--general_replay", type=Path, required=True)
    p.add_argument(
        "--native_math_trajectories", type=Path, default=None, help="Optional winning native_math trajectory JSONL."
    )
    p.add_argument(
        "--json_string_columns",
        action="store_true",
        help="Serialize messages and tools as JSON strings for mixed-tool schemas.",
    )
    p.add_argument(
        "--held_out_splits", nargs="+", type=Path, required=True, help="Validation + test JSONLs for leak guard."
    )
    p.add_argument("--max_bird_gold", type=int, default=3200)
    p.add_argument("--max_synsql_gold", type=int, default=2200)
    p.add_argument("--max_messy_gold", type=int, default=800)
    p.add_argument("--max_obs_chars", type=int, default=4000)
    p.add_argument("--max_chars_row", type=int, default=38000, help="Drop outlier rows that would exceed ~12k tokens.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    return p.parse_args()


def _row_chars(row: dict[str, Any]) -> int:
    total = 0
    for m in row["messages"]:
        total += len(m.get("content") or "")
        for tc in m.get("tool_calls") or []:
            total += len(json.dumps(tc["function"]["arguments"]))
    return total


def main() -> None:
    args = parse_args()
    held_dbs: set[str] = set()
    for path in args.held_out_splits:
        for row in _load_jsonl(path):
            held_dbs.add(row["db_id"])

    # Index pools by source_id so we know db_id and gold fallback for every teacher trajectory.
    pools: dict[str, dict[str, Any]] = {}
    bt_rows = _load_jsonl(args.bird_pool)
    syn_rows = _load_jsonl(args.synsql_pool)
    ms_rows = _load_jsonl(args.messy_pool)
    for r in bt_rows + syn_rows + ms_rows:
        assert r["db_id"] not in held_dbs, f"Held-out database {r['db_id']!r} found in training pool!"
        pools[str(r["source_id"])] = r

    # 1. Winning multi-turn teacher trajectories (preferring tool_calls >= 1).
    teacher_rows: list[dict[str, Any]] = []
    teacher_covered_ids: set[str] = set()
    teacher_stats = {
        "total_episodes": 0,
        "won": 0,
        "kept_multiturn": 0,
        "skipped_zero_call": 0,
        "dropped_malformed_or_long": 0,
    }
    for tpath_str in args.teacher_trajectories:
        tpath = Path(tpath_str)
        if not tpath.is_file():
            continue
        for ep in _load_jsonl(tpath):
            if ep.get("type") != "episode":
                continue
            teacher_stats["total_episodes"] += 1
            if not ep.get("success"):
                continue
            teacher_stats["won"] += 1
            eid = str(ep.get("example_id") or ep.get("id") or "")
            if eid in teacher_covered_ids:
                continue
            # Check held-out guard if db_id is present in context or pool
            db_id = (ep.get("context") or {}).get("db_id") or (pools.get(eid) or {}).get("db_id")
            assert db_id not in held_dbs, f"Held-out database {db_id!r} in teacher trajectory {eid}!"
            norm = normalize_teacher_episode(ep, max_obs_chars=args.max_obs_chars)
            if norm is None or _row_chars(norm) > args.max_chars_row:
                teacher_stats["dropped_malformed_or_long"] += 1
                continue
            if norm["tool_calls_count"] == 0:
                # Let the verified 2-turn gold path cover this id so the model learns to always execute_sql.
                teacher_stats["skipped_zero_call"] += 1
                continue
            teacher_covered_ids.add(eid)
            teacher_rows.append({"messages": norm["messages"], "tools": norm["tools"]})
            teacher_stats["kept_multiturn"] += 1

    # 2. Execution-verified 2-turn gold trajectories for uncovered training questions.
    rng = random.Random(args.seed)

    def _gold_from_pool(rows: list[dict[str, Any]], cap: int, db_root: Path | None = None) -> list[dict[str, Any]]:
        uncovered = [r for r in rows if str(r["source_id"]) not in teacher_covered_ids]
        # Prefer longer/harder SQL first for BIRD & SynSQL, with deterministic shuffle inside length buckets.
        uncovered.sort(key=lambda r: (-len(r["answer"]), hashlib.sha256(str(r["source_id"]).encode()).hexdigest()))
        out: list[dict[str, Any]] = []
        for r in uncovered:
            if len(out) >= cap:
                break
            obs = r.get("tool_output")
            if obs is None and db_root is not None:
                dbp = db_root / r["db_id"] / f"{r['db_id']}.sqlite"
                try:
                    cols, qrows, more = execute_readonly_query(dbp, r["answer"], timeout=10.0, max_rows=20)
                except QueryError:
                    continue
                obs = format_query_result(cols, qrows, more)
            if not obs:
                continue
            item = build_gold_two_turn(r, obs, max_obs_chars=args.max_obs_chars)
            if _row_chars(item) <= args.max_chars_row:
                out.append(item)
        return out

    bird_gold = _gold_from_pool(bt_rows, args.max_bird_gold)
    syn_gold = _gold_from_pool(syn_rows, args.max_synsql_gold)
    messy_gold = _gold_from_pool(ms_rows, args.max_messy_gold, db_root=args.messy_db_root)

    # 3. General-skill replay + optional on-policy native_math tool-use replay.
    general_rows = [
        {"messages": r["messages"], "tools": []}
        for r in _load_jsonl(args.general_replay)
        if _row_chars(r) <= args.max_chars_row
    ]

    native_math_rows: list[dict[str, Any]] = []
    if args.native_math_trajectories and args.native_math_trajectories.is_file():
        nm_records = _load_jsonl(args.native_math_trajectories)
        nm_tools: list[dict[str, Any]] = []
        for rec in nm_records:
            if rec.get("type") in ("meta", "header") and rec.get("tools"):
                nm_tools = rec["tools"]
                break
        allowed_nm = frozenset(t["function"]["name"] for t in nm_tools if isinstance(t, dict) and "function" in t)
        for ep in nm_records:
            if ep.get("type") != "episode" or not ep.get("success"):
                continue
            cleaned: list[dict[str, Any]] = []
            ok = True
            for m in ep.get("messages") or []:
                cm = _normalize_message(m, args.max_obs_chars, allowed_tools=allowed_nm)
                if cm is None:
                    ok = False
                    break
                cleaned.append(cm)
            if not ok or len(cleaned) < 3 or cleaned[-1]["role"] != "assistant" or cleaned[-1].get("tool_calls"):
                continue
            item = {"messages": cleaned, "tools": nm_tools}
            if _row_chars(item) <= args.max_chars_row:
                native_math_rows.append(item)

    all_rows = teacher_rows + bird_gold + syn_gold + messy_gold + general_rows + native_math_rows
    rng.shuffle(all_rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as handle:
        for row in all_rows:
            out_row = (
                {
                    "messages": json.dumps(row["messages"], ensure_ascii=False),
                    "tools": json.dumps(row["tools"], ensure_ascii=False),
                }
                if args.json_string_columns
                else row
            )
            handle.write(json.dumps(out_row, ensure_ascii=False) + "\n")

    report = {
        "total_rows": len(all_rows),
        "teacher_multiturn": len(teacher_rows),
        "teacher_stats": teacher_stats,
        "bird_gold_2turn": len(bird_gold),
        "synsql_gold_2turn": len(syn_gold),
        "messy_gold_2turn": len(messy_gold),
        "general_replay": len(general_rows),
        "native_math_replay": len(native_math_rows),
        "held_out_dbs_checked": len(held_dbs),
    }
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
