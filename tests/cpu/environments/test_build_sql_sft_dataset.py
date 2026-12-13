#!/usr/bin/env python
"""SQL SFT dataset assembly: teacher trajectories deserialize JSON-string tool arguments to dicts, drop zero-call
shortcuts and malformed rows, cap tool observations, and refuse any held-out database."""

import json

import pytest

from scripts.environments.preparation.build_sql_sft_dataset import (
    EXECUTE_SQL_TOOL,
    build_gold_two_turn,
    normalize_teacher_episode,
)


def test_normalize_teacher_episode_deserializes_arguments_and_caps_observations():
    ep = {
        "type": "episode",
        "success": True,
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "q"},
            {
                "role": "assistant",
                "content": "stray pre-call text",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "execute_sql", "arguments": '{"query": "SELECT 1"}'},
                    }
                ],
            },
            {"role": "tool", "name": "execute_sql", "tool_call_id": "call_1", "content": "x" * 100},
            {"role": "assistant", "content": "```sql\nSELECT 1;\n```"},
        ],
    }
    row = normalize_teacher_episode(ep, max_obs_chars=20)
    assert row is not None
    assert row["tool_calls_count"] == 1
    assert row["tools"] == [EXECUTE_SQL_TOOL]
    asst_call = row["messages"][2]
    assert asst_call["content"] == ""
    assert asst_call["tool_calls"][0]["function"]["arguments"] == {"query": "SELECT 1"}
    assert row["messages"][3]["content"].startswith("x" * 20)
    assert "(truncated)" in row["messages"][3]["content"]


def test_normalize_teacher_episode_rejects_failed_or_non_sql_episodes():
    assert normalize_teacher_episode({"type": "episode", "success": False, "messages": []}) is None
    bad_args = {
        "type": "episode",
        "success": True,
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "q"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "1", "type": "function", "function": {"name": "execute_sql", "arguments": "{"}}],
            },
            {"role": "assistant", "content": "```sql\nSELECT 1\n```"},
        ],
    }
    assert normalize_teacher_episode(bad_args) is None


def test_build_gold_two_turn_matches_gemma4_tool_schema():
    row = {"source": "bird_train", "source_id": "bt-1", "prompt": "P", "answer": "SELECT 1"}
    item = build_gold_two_turn(row, "1\n1")
    assert item["tools"] == [EXECUTE_SQL_TOOL]
    assert [m["role"] for m in item["messages"]] == ["system", "user", "assistant", "tool", "assistant"]
    assert item["messages"][2]["tool_calls"][0]["function"]["arguments"] == {"query": "SELECT 1"}
    assert item["messages"][2]["tool_calls"][0]["id"] == item["messages"][3]["tool_call_id"]
    assert json.loads(json.dumps(item)) == item


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
