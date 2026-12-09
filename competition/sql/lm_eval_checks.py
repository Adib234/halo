#!/usr/bin/env python
"""IFEval, GSM8K and a fixed 500-question MMLU-Pro sample through lm-evaluation-harness against an OpenAI-compatible
chat endpoint, greedy, thinking off. Run by general_checks.sh inside an environment that has lm_eval installed."""

import argparse
import json
import os
import sys
from pathlib import Path

from lm_eval import simple_evaluate
from lm_eval.tasks import TaskManager

TASK_DIR = Path(__file__).parent / "lm_eval_tasks"
# (task, metric key reported by lm_eval) behind each headline score
SCORES = {
    "ifeval": ("ifeval", "prompt_level_strict_acc,none"),
    "gsm8k": ("gsm8k", "exact_match,flexible-extract"),
    "mmlu_pro_500": ("mmlu_pro_500", "exact_match,custom-extract"),
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base_url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--limit", type=int, default=None, help="Questions per task (default: all).")
    p.add_argument("--num_concurrent", type=int, default=16)
    args = p.parse_args()

    gen_kwargs = {"temperature": 0.0, "do_sample": False, "chat_template_kwargs": {"enable_thinking": False}}
    gen_kwargs.update(json.loads(os.environ.get("EXTRA_BODY", "{}")))
    model_args = {
        "model": args.model,
        "base_url": args.base_url.rstrip("/") + "/chat/completions",
        "num_concurrent": args.num_concurrent,
        "max_retries": 3,
        "tokenized_requests": False,
    }
    results = simple_evaluate(
        model="local-chat-completions",
        model_args=model_args,
        tasks=[task for task, _ in SCORES.values()],
        apply_chat_template=True,
        fewshot_as_multiturn=True,
        gen_kwargs=gen_kwargs,
        limit=args.limit or None,
        task_manager=TaskManager(include_path=str(TASK_DIR)),
        log_samples=False,
    )
    scores = {name: results["results"][task][key] for name, (task, key) in SCORES.items()}
    detail = {task: results["results"][task] for task, _ in SCORES.values()}
    Path(args.output).write_text(
        json.dumps({"scores": scores, "detail": detail, "n_samples": results.get("n-samples")}, indent=2, default=str)
    )
    sys.stdout.write(json.dumps(scores, indent=2) + "\n")


if __name__ == "__main__":
    main()
