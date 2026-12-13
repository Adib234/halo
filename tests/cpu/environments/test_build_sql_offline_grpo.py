#!/usr/bin/env python
"""Offline GRPO group builder: extracts mixed-reward single-assistant-turn groups at turn 0 and at post-observation
divergence turns, skips degenerate all-win/all-loss or identical-completion groups, and deserializes tool arguments."""

import pytest

from scripts.environments.preparation.build_sql_offline_grpo import extract_groups_for_question


def _ep(calls_and_obs, final_sql, success):
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}]
    for i, (sql, obs) in enumerate(calls_and_obs):
        cid = f"c{i}"
        msgs.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": cid,
                        "type": "function",
                        "function": {"name": "execute_sql", "arguments": f'{{"query": "{sql}"}}'},
                    }
                ],
            }
        )
        msgs.append({"role": "tool", "name": "execute_sql", "tool_call_id": cid, "content": obs})
    msgs.append({"role": "assistant", "content": f"```sql\n{final_sql}\n```"})
    return {"type": "episode", "success": success, "reward": 1.0 if success else 0.0, "messages": msgs}


def test_extracts_turn0_and_post_observation_divergence_groups():
    eps = [
        _ep([("SELECT 1", "1")], "SELECT 1", True),
        _ep([("SELECT 1", "1")], "SELECT 2", False),
        _ep([("SELECT 3", "3")], "SELECT 3", False),
    ]
    groups = extract_groups_for_question(eps)
    assert len(groups) == 2
    # Turn 0: 3 rollouts diverge on the opening tool call
    g0 = next(g for g in groups if len(g["prompt"]) == 2)
    assert g0["rewards"] == [1.0, 0.0, 0.0]
    assert g0["completions"][0][0]["tool_calls"][0]["function"]["arguments"] == {"query": "SELECT 1"}
    # Turn 1: the two rollouts that shared SELECT 1 -> "1" diverge on the final answer
    g1 = next(g for g in groups if len(g["prompt"]) == 4)
    assert g1["rewards"] == [1.0, 0.0]
    assert g1["completions"][0][0]["content"] == "```sql\nSELECT 1\n```"
    assert g1["completions"][1][0]["content"] == "```sql\nSELECT 2\n```"


def test_drops_degenerate_or_identical_turn0_groups():
    all_win = [_ep([("SELECT 1", "1")], "SELECT 1", True), _ep([("SELECT 2", "1")], "SELECT 2", True)]
    assert extract_groups_for_question(all_win) == []
    # Same opening tool call -> turn 0 skipped, only turn 1 divergence emitted
    same_open = [_ep([("SELECT 1", "1")], "SELECT 1", True), _ep([("SELECT 1", "1")], "SELECT 2", False)]
    groups = extract_groups_for_question(same_open)
    assert len(groups) == 1
    assert len(groups[0]["prompt"]) == 4


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
