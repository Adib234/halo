#!/usr/bin/env python
"""Generate on-policy general-skill self-replay from base google/gemma-4-E4B-it against a served vLLM endpoint:
1. 1,500 UltraChat train_sft prompts + 500 AI2-ARC train MCQA prompts answered by base E4B (tools: []).
2. 600 GSM8K train prompts run through Halo's native_math environment (kept only when success=True, tools: [calculate]).
Strictly uses train splits — never IFEval, MMLU-Pro, or GSM8K test.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import subprocess
import sys
from pathlib import Path

from datasets import load_dataset
from openai import AsyncOpenAI


def build_prompt_files(work_dir: Path, n_uc: int, n_arc: int, n_gsm: int) -> tuple[Path, Path]:
    work_dir.mkdir(parents=True, exist_ok=True)
    gsm_path = work_dir / "gsm8k_train.jsonl"
    gs = load_dataset("openai/gsm8k", "main", split="train")
    idxs = list(range(len(gs)))
    random.Random(101).shuffle(idxs)
    with gsm_path.open("w") as f:
        for i in idxs[:n_gsm]:
            r = gs[i]
            ans = r["answer"].split("####")[-1].strip().replace(",", "")
            f.write(json.dumps({"prompt": r["question"], "answer": ans, "id": f"gsm8k_train-{i}"}) + "\n")

    gen_path = work_dir / "general_prompts.jsonl"
    prompts = []
    uc = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
    for idx, r in enumerate(uc):
        msgs = r.get("messages") or []
        if msgs and msgs[0]["role"] == "user":
            txt = msgs[0]["content"].strip()
            if 30 <= len(txt) <= 2500:
                prompts.append({"id": f"uc-{idx}", "prompt": txt, "kind": "ultrachat"})
                if len(prompts) >= n_uc:
                    break
    arc_added = 0
    for sub in ("ARC-Challenge", "ARC-Easy"):
        ds = load_dataset("allenai/ai2_arc", sub, split="train")
        for idx, r in enumerate(ds):
            ch = "\n".join(
                f"{lbl}. {txt}" for lbl, txt in zip(r["choices"]["label"], r["choices"]["text"], strict=True)
            )
            q = r["question"]
            prompts.append(
                {
                    "id": f"{sub}-{idx}",
                    "prompt": f"Answer the following multiple-choice question by reasoning step by step and ending with the final answer letter.\n\nQuestion: {q}\n{ch}",
                    "kind": "arc",
                }
            )
            arc_added += 1
            if arc_added >= n_arc:
                break
        if arc_added >= n_arc:
            break
    with gen_path.open("w") as f:
        for p in prompts:
            f.write(json.dumps(p) + "\n")
    sys.stdout.write(f"Prepared prompts: gsm8k_train={n_gsm}, ultrachat={n_uc}, arc={arc_added}\n")
    sys.stdout.flush()
    return gsm_path, gen_path


async def generate_general(base_url: str, model: str, gen_path: Path, out_path: Path, concurrency: int) -> int:
    client = AsyncOpenAI(base_url=base_url, api_key=os.environ["OPENAI_API_KEY"])
    rows = [json.loads(line) for line in gen_path.open() if line.strip()]
    sem = asyncio.Semaphore(concurrency)

    async def one(r: dict) -> dict | None:
        async with sem:
            try:
                resp = await client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": r["prompt"]}],
                    temperature=0.0,
                    max_tokens=1024,
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                )
                txt = (resp.choices[0].message.content or "").strip()
                if len(txt) >= 10:
                    return {
                        "messages": [
                            {"role": "user", "content": r["prompt"]},
                            {"role": "assistant", "content": txt},
                        ],
                        "tools": [],
                        "source": f"e4b_self_{r['kind']}",
                    }
            except Exception:
                return None
        return None

    results = [x for x in await asyncio.gather(*(one(r) for r in rows)) if x]
    with out_path.open("w") as f:
        for x in results:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    sys.stdout.write(f"general_self kept: {len(results)}/{len(rows)}\n")
    sys.stdout.flush()
    return len(results)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base_url", required=True)
    p.add_argument("--model", default="google/gemma-4-E4B-it")
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--n_uc", type=int, default=1500)
    p.add_argument("--n_arc", type=int, default=500)
    p.add_argument("--n_gsm", type=int, default=600)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    gsm_path, gen_path = build_prompt_files(Path("/tmp/self-replay-prompts"), args.n_uc, args.n_arc, args.n_gsm)

    nm_proc = subprocess.Popen(
        [
            sys.executable,
            "scripts/environments/inference/eval_env.py",
            "--env_type",
            "native_math",
            "--training_config",
            "competition/sql/native_math_nothink.yaml",
            "--dataset",
            str(gsm_path),
            "--prompt_field",
            "prompt",
            "--answer_field",
            "answer",
            "--id_field",
            "id",
            "--base_url",
            args.base_url,
            "--model",
            args.model,
            "--temperature",
            "0.0",
            "--top_p",
            "1.0",
            "--num_samples",
            "1",
            "--num_examples",
            "0",
            "--max_workers",
            "64",
            "--output_path",
            str(args.out_dir / "native_math.json"),
            "--save_trajectories",
            str(args.out_dir / "native_math.jsonl"),
        ]
    )
    asyncio.run(generate_general(args.base_url, args.model, gen_path, args.out_dir / "general_self.jsonl", 64))
    rc = nm_proc.wait()
    if rc != 0:
        raise SystemExit(f"native_math eval_env failed with rc={rc}")
    rows = json.loads((args.out_dir / "native_math.json").read_text())
    ok = sum(bool(r["samples"][0].get("success")) for r in rows)
    sys.stdout.write(f"native_math self-replay solved: {ok}/{len(rows)}\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
