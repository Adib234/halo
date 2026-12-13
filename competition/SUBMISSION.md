# Submission

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-E4B-it` (merged checkpoint: `adib233/gemma4-e4b-sql-agent`)
- Best-use tracks: `modal`, `openrouter`
- Team lead: `@Adib234`
- Branch of the public fork that holds the final code: `work`

## What changed and why

We added a read-only SQLite agent environment (`halo/environments/tasks/sql.py`), contamination-checked dataset builders (`scripts/environments/preparation/`), and an offline `sqlglot` messy-schema test generator to Halo 1.3.1. Base `google/gemma-4-E4B-it` skips calling `execute_sql` on 41.1% of BIRD mini-dev questions and scores 9.93%. We post-trained it in two stages on Halo 1.3.1: (1) all-linear language-model LoRA SFT (`examples/sft/gemma4/gemma4-e4b-sql-lora.yaml`) on 3,766 genuine execution-verified multi-turn SQL trajectories (from Gemma 4 26B-A4B on Modal and Gemini 3 Flash on OpenRouter) plus 4,187 on-policy base E4B general and `native_math` self-replay rows to prevent skill collapse, and (2) Halo Offline GRPO (`examples/grpo/offline/gemma4/offline-grpo-gemma4-e4b-sql-lora.yaml`, DAPO loss, `kl_beta=0.04`) on 433 on-policy mixed-reward decision groups from 6,000 Stage-1 rollouts. All 409 validation and test databases are strictly disjoint from training.

## Result

Headline metric: **BIRD mini-dev SQLite execution accuracy** rose from **9.93%** (base) to **15.80%** (trained), **+5.87 ± 2.2 pts** (+59% relative, 3 seeds, 0 generation errors). Conditions: 1× H200 serving `vllm-0.32.0-1.3.1` with E4B's stock chat template and `--tool-call-parser gemma4 --reasoning-parser gemma4`; `eval_env.py` `sql` env (`max_turns=6`, `max_observation_chars=4000`, `query_timeout=60s`, thinking off, `temperature=1.0`, `top_p=0.95`), mean over seeds `0, 1, 2`.

- BIRD mini-dev SQLite (500 q, 3 seeds): **9.93% → 15.80%** (+5.87 ± 2.2 pts; Stage 2 Offline GRPO added +2.4 ± 1.6 pts over Stage 1 SFT's 13.40%)
- SynSQL held-out test (239 q, 3 seeds): **44.63% → 51.05%** (+6.42 ± 3.9 pts)
- Messy fresh-DB test (239 q, 3 seeds): **39.33% → 46.44%** (+7.11 ± 3.5 pts)
- Validation SynSQL (150 q, 2 seeds): **52.00% → 58.00%**
- Validation BIRD-train (150 q, 2 seeds): **55.67% → 61.00%**
- General — Halo `native_math` GSM8K (1,319 q, greedy): **90.52% → 91.74%** (+1.22 pts)
- General — MMLU-Pro-500 (500 q, 5-shot greedy): **61.00% → 59.60%** (−1.40 pts)
- General — GSM8K (1,319 q, greedy): **76.27% → 74.83%** (−1.44 pts)
- General — IFEval (541 q, prompt strict greedy): **84.84% → 76.16%** (−8.68 pts)

## How to reproduce

```bash
bash competition/eval_sql.sh --base_url http://localhost:8000/v1 --model adib233/gemma4-e4b-sql-agent --split bird --seed 0 --out /tmp/sql-eval
```

Runs inside the public Halo 1.3.1 image (`hopper-1.3.1`) with no installs against 1× H200 running `vllm-0.32.0-1.3.1` (~5 minutes per 500-question BIRD seed; pass `--split synsql` or `--split messy` and `--seed 0/1/2` for all splits). Training configs live at `examples/sft/gemma4/gemma4-e4b-sql-lora.yaml` and `examples/grpo/offline/gemma4/offline-grpo-gemma4-e4b-sql-lora.yaml`; full writeup at `https://huggingface.co/spaces/adib233/gemma4-e4b-sql-agent`.

## What it builds on

- Models: `google/gemma-4-E4B-it`, `google/gemma-4-26B-A4B-it`
- Datasets: `birdsql/bird_mini_dev`, `birdsql/bird23-train-filtered`, `uiuc-kang-lab/RLVR-SynSQL-2.5M`, `HuggingFaceH4/ultrachat_200k`, `allenai/ai2_arc`, `openai/gsm8k`

## Limits

IFEval drops by 8.68 percentage points relative to base (partially recovered from 73.75% after Stage 2 Offline GRPO's KL anchor). Evaluation covers read-only SQLite with thinking disabled; other SQL dialects and thinking-enabled decoding were not tested. Because Halo 1.3.1 refuses online GRPO weight sync on dense Gemma 4 checkpoints, Stage 2 uses Halo Offline GRPO on on-policy rollouts.

## Acknowledgment

- Rules read and accepted by: @Adib234, 2026-12-01
