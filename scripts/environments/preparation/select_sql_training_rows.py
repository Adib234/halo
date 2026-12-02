#!/usr/bin/env python
"""Keep the training candidates the base model solves some of the time: a question solved by every sample or by none
gives a GRPO group no signal. The pass rates come from an ``eval_env.py`` run over the candidates with
``--num_samples`` above 1 and ``--id_field source_id``.

    python scripts/environments/preparation/select_sql_training_rows.py \\
        --candidates <dir>/train_candidates.jsonl --screen_results <dir>/screen.json --output <dir>/train.jsonl
"""

import argparse
import json
from collections import Counter
from pathlib import Path


def pass_rates(screen_results: Path) -> dict[str, tuple[int, int]]:
    """``source_id`` -> (samples solved, samples run), from an eval's per-example results."""
    rates = {}
    for example in json.loads(screen_results.read_text()):
        samples = example["samples"]
        rates[str(example["id"])] = (sum(bool(sample["success"]) for sample in samples), len(samples))
    return rates


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Keep the training candidates the base model solves some of the time.")
    p.add_argument(
        "--candidates", required=True, type=Path, help="train_candidates.jsonl from prepare_sql_dataset.py."
    )
    p.add_argument("--screen_results", required=True, type=Path, help="eval_env.py --output_path over the candidates.")
    p.add_argument(
        "--output", required=True, type=Path, help="The kept rows; a .report.json with the histogram goes beside it."
    )
    p.add_argument("--min_solved", type=int, default=1, help="Fewest solved samples a kept question has.")
    p.add_argument("--max_unsolved", type=int, default=1, help="Fewest unsolved samples a kept question has.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rates = pass_rates(args.screen_results)
    kept, histogram, unscreened = [], Counter(), 0
    with args.candidates.open() as handle:
        for line in handle:
            row = json.loads(line)
            if row["source_id"] not in rates:
                unscreened += 1
                continue
            solved, total = rates[row["source_id"]]
            histogram[f"{solved}/{total}"] += 1
            if solved >= args.min_solved and total - solved >= args.max_unsolved:
                kept.append({**row, "base_solved": solved, "base_samples": total})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as handle:
        for row in kept:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {
        "screened": sum(histogram.values()),
        "unscreened": unscreened,
        "kept": len(kept),
        "solved_histogram": dict(sorted(histogram.items())),
    }
    args.output.with_suffix(".report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
