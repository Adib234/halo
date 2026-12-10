#!/usr/bin/env python
"""Build Halo Offline GRPO groups from multi-turn ``eval_env.py --save_trajectories`` rollouts.

Each training question is rolled out K times (``--num_samples K``) under ``SqlEnvironment``. For every question with
mixed outcomes (at least one success and one failure), we extract decision-point groups whose completions are single
assistant turns (either a tool call or the final SQL reply) — never spanning a ``<|tool_response>`` block:

1. Opening decision: ``prompt = [system, user]``, completions = each rollout's first assistant turn, rewards = each
   rollout's episode execution reward (1.0 / 0.0).
2. Post-observation divergence: when rollouts share an identical prefix ``(assistant_1, tool_1, ...)`` and diverge at
   the next assistant turn with mixed episode rewards, emit that prefix as ``prompt`` and the diverging assistant turns
   as ``completions``.

Every ``tool_calls[].function.arguments`` is deserialized to a dict (required by Gemma 4's chat template), and strict
disjointness against all held-out validation and test databases is asserted before writing.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from scripts.environments.preparation.build_sql_sft_dataset import (
    EXECUTE_SQL_TOOL,
    _normalize_message,
)


def _msg_key(msg: dict[str, Any]) -> str:
    return json.dumps(msg, sort_keys=True, ensure_ascii=False)


def _clean_episode_messages(ep: dict[str, Any], max_obs_chars: int) -> list[dict[str, Any]] | None:
    raw = ep.get("messages") or []
    msgs: list[dict[str, Any]] = []
    # Canonicalize random server-assigned tool_call_ids (e.g. chatcmpl-tool-...) so rollouts that make the same
    # exploration calls share identical prefixes for post-observation divergence grouping.
    id_map: dict[str, str] = {}
    for m in raw:
        c = _normalize_message(m, max_obs_chars)
        if c is None:
            return None
        if c["role"] == "assistant" and c.get("tool_calls"):
            for tc in c["tool_calls"]:
                old_id = tc["id"]
                new_id = id_map.setdefault(old_id, f"call_{len(id_map)}")
                tc["id"] = new_id
        elif c["role"] == "tool":
            c["tool_call_id"] = id_map.get(c["tool_call_id"], c["tool_call_id"])
        msgs.append(c)
    if len(msgs) < 3 or msgs[0]["role"] != "system" or msgs[1]["role"] != "user":
        return None
    if msgs[2]["role"] != "assistant":
        return None
    return msgs


def _assistant_positions(msgs: list[dict[str, Any]]) -> list[int]:
    return [i for i, m in enumerate(msgs) if m["role"] == "assistant"]


def extract_groups_for_question(
    episodes: list[dict[str, Any]],
    *,
    max_obs_chars: int = 4000,
    max_prompt_chars: int = 28000,
) -> list[dict[str, Any]]:
    """Extract mixed-reward single-assistant-turn Offline GRPO groups from one question's K rollouts."""
    cleaned: list[tuple[list[dict[str, Any]], float]] = []
    for ep in episodes:
        if ep.get("type") != "episode" or ep.get("reward") is None:
            continue
        if ep.get("invalid") or ep.get("generation_error"):
            continue
        msgs = _clean_episode_messages(ep, max_obs_chars)
        if msgs is None:
            continue
        cleaned.append((msgs, 1.0 if ep.get("success") else 0.0))

    if len(cleaned) < 2:
        return []
    rewards_all = [r for _, r in cleaned]
    if min(rewards_all) == max(rewards_all):
        return []

    groups: list[dict[str, Any]] = []

    # Group rollouts by shared prefix before each assistant decision turn (turn 0, 1, ...).
    # For turn t, a rollout contributes if it has at least t+1 assistant messages and its prefix up to that
    # assistant message matches other rollouts in the bucket.
    max_turns = max(len(_assistant_positions(m)) for m, _ in cleaned)
    for t in range(max_turns):
        buckets: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]], list[float]]] = {}
        for msgs, rew in cleaned:
            pos = _assistant_positions(msgs)
            if t >= len(pos):
                continue
            idx = pos[t]
            prefix = msgs[:idx]
            completion = msgs[idx]
            # Require non-empty assistant turn (either text or tool_calls)
            if not completion.get("content") and not completion.get("tool_calls"):
                continue
            pkey = json.dumps(prefix, sort_keys=True, ensure_ascii=False)
            if pkey not in buckets:
                buckets[pkey] = (prefix, [], [])
            buckets[pkey][1].append(completion)
            buckets[pkey][2].append(rew)

        for prefix, comps, rews in buckets.values():
            if len(comps) < 2 or min(rews) == max(rews):
                continue
            # Skip if every completion in the group is identical (divergence happens at a later turn).
            if len({_msg_key(c) for c in comps}) < 2:
                continue
            prompt_chars = sum(
                len(m.get("content") or "")
                + sum(len(tc["function"]["arguments"]["query"]) for tc in m.get("tool_calls") or [])
                for m in prefix
            )
            if prompt_chars > max_prompt_chars:
                continue
            groups.append(
                {
                    "prompt": prefix,
                    "completions": [[c] for c in comps],
                    "rewards": rews,
                    "tools": [EXECUTE_SQL_TOOL],
                }
            )
    return groups


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open() if line.strip()]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build Halo Offline GRPO groups from multi-sample SQL trajectories.")
    p.add_argument("--trajectories", nargs="+", type=Path, required=True, help="eval_env.py trajectory JSONL files.")
    p.add_argument(
        "--held_out_splits", nargs="+", type=Path, required=True, help="Validation + test JSONLs for leak guard."
    )
    p.add_argument("--max_obs_chars", type=int, default=4000)
    p.add_argument("--max_prompt_chars", type=int, default=28000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    held_dbs = {row["db_id"] for path in args.held_out_splits for row in _load_jsonl(path)}

    by_question: dict[str, list[dict[str, Any]]] = defaultdict(list)
    total_episodes = 0
    for path in args.trajectories:
        for ep in _load_jsonl(path):
            if ep.get("type") != "episode":
                continue
            total_episodes += 1
            db_id = (ep.get("context") or {}).get("db_id")
            if db_id:
                assert db_id not in held_dbs, f"Held-out database {db_id!r} found in {path}!"
            qid = f"{path.stem}::{ep.get('example_id') or ep.get('id')}"
            by_question[qid].append(ep)

    groups: list[dict[str, Any]] = []
    mixed_questions = 0
    turn0_groups = 0
    later_groups = 0
    for eps in by_question.values():
        g = extract_groups_for_question(eps, max_obs_chars=args.max_obs_chars, max_prompt_chars=args.max_prompt_chars)
        if g:
            mixed_questions += 1
            for item in g:
                if len(item["prompt"]) == 2:
                    turn0_groups += 1
                else:
                    later_groups += 1
            groups.extend(g)

    random.Random(args.seed).shuffle(groups)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as handle:
        for item in groups:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    report = {
        "total_episodes": total_episodes,
        "unique_questions": len(by_question),
        "mixed_questions_with_groups": mixed_questions,
        "total_groups": len(groups),
        "turn0_groups": turn0_groups,
        "later_turn_groups": later_groups,
        "mean_group_size": round(sum(len(g["completions"]) for g in groups) / max(1, len(groups)), 2),
        "held_out_dbs_checked": len(held_dbs),
    }
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
