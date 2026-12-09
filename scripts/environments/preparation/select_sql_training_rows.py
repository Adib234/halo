#!/usr/bin/env python
"""Keep the training candidates the base model solves some of the time: a question solved by every sample or by none
gives a GRPO group no signal. The pass rates come from an ``eval_env.py`` run over the candidates with
``--num_samples`` above 1 and ``--id_field source_id``.

A candidate solved 0 of the first screen's samples gets a second chance: ``--write_unsolved`` lists those rows, a second
``eval_env.py`` run screens them again, and ``--second_screen_results`` adds its samples to theirs. A candidate is kept
when its (combined) solved count is at least ``--min_solved`` and its unsolved count at least ``--max_unsolved``.

    python scripts/environments/preparation/select_sql_training_rows.py \\
        --candidates <dir>/train_candidates.jsonl --screen_results <dir>/screen.json --write_unsolved <dir>/unsolved.jsonl
    python scripts/environments/preparation/select_sql_training_rows.py \\
        --candidates <dir>/train_candidates.jsonl --screen_results <dir>/screen.json \\
        --second_screen_results <dir>/screen2.json --output <dir>/train.jsonl
"""

import argparse
import json
from collections import Counter
from pathlib import Path


def pass_rates(screen_results: Path) -> dict[str, tuple[int, int]]:
    """``source_id`` -> (samples solved, samples scored), from an eval's per-example results. A sample whose generation
    failed carries no signal and counts in neither."""
    rates = {}
    for example in json.loads(screen_results.read_text()):
        scored = [sample for sample in example["samples"] if "generation_error" not in sample]
        rates[str(example["id"])] = (sum(bool(sample["success"]) for sample in scored), len(scored))
    return rates


def read_rows(path: Path) -> list[dict]:
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def unsolved_rows(rows: list[dict], first: dict[str, tuple[int, int]]) -> list[dict]:
    """The candidates the first screen scored and solved 0 times: the second screen's input."""
    scored_zero = {source_id for source_id, (solved, total) in first.items() if total and not solved}
    return [row for row in rows if row["source_id"] in scored_zero]


def select_rows(
    rows: list[dict],
    first: dict[str, tuple[int, int]],
    second: dict[str, tuple[int, int]] | None,
    *,
    min_solved: int,
    max_unsolved: int,
) -> tuple[list[dict], dict]:
    """The kept rows (each with its combined ``base_solved`` / ``base_samples``) and the counts behind them.

    Only a candidate solved 0 times by the first screen takes the second screen's samples; ``second`` is None when no
    second screen ran, which leaves every such candidate pending rather than dropped."""
    kept, first_histogram, final_histogram = [], Counter(), Counter()
    counts = Counter()
    for row in rows:
        source_id = row["source_id"]
        if source_id not in first or first[source_id][1] == 0:
            counts["unscreened"] += 1
            continue
        solved, total = first[source_id]
        first_histogram[f"{solved}/{total}"] += 1
        if solved == 0:
            counts["second_chance"] += 1
            if second is None or second.get(source_id, (0, 0))[1] == 0:
                counts["pending_second_screen"] += 1
                continue
            extra_solved, extra_total = second[source_id]
            solved, total = solved + extra_solved, total + extra_total
        final_histogram[f"{solved}/{total}"] += 1
        if solved >= min_solved and total - solved >= max_unsolved:
            counts["kept_second_chance" if first[source_id][0] == 0 else "kept_first_screen"] += 1
            kept.append({**row, "base_solved": solved, "base_samples": total})
        elif solved == 0:
            counts["dropped_unsolved"] += 1
        else:
            counts["dropped_solved"] += 1
    report = {
        "screened": sum(first_histogram.values()),
        "unscreened": counts["unscreened"],
        "first_screen_histogram": dict(sorted(first_histogram.items())),
        "kept_first_screen": counts["kept_first_screen"],
        "second_chance": counts["second_chance"],
        "pending_second_screen": counts["pending_second_screen"],
        "kept_second_chance": counts["kept_second_chance"],
        "dropped_solved": counts["dropped_solved"],
        "dropped_unsolved": counts["dropped_unsolved"],
        "kept": len(kept),
        "solved_histogram": dict(sorted(final_histogram.items())),
    }
    return kept, report


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Keep the training candidates the base model solves some of the time.")
    p.add_argument(
        "--candidates", required=True, type=Path, help="train_candidates.jsonl from prepare_sql_dataset.py."
    )
    p.add_argument("--screen_results", required=True, type=Path, help="eval_env.py --output_path over the candidates.")
    p.add_argument(
        "--second_screen_results",
        type=Path,
        default=None,
        help="eval_env.py --output_path over the --write_unsolved rows; its samples join those of the candidates the "
        "first screen never solved.",
    )
    p.add_argument(
        "--write_unsolved",
        type=Path,
        default=None,
        help="Write the candidates the first screen solved 0 times to this JSONL (the second screen's input) and exit.",
    )
    p.add_argument(
        "--output", type=Path, default=None, help="The kept rows; a .report.json with the counts goes beside it."
    )
    p.add_argument("--min_solved", type=int, default=1, help="Fewest solved samples a kept question has.")
    p.add_argument("--max_unsolved", type=int, default=1, help="Fewest unsolved samples a kept question has.")
    args = p.parse_args()
    if args.write_unsolved is None and args.output is None:
        p.error("give --output, or --write_unsolved to list the second screen's candidates")
    return args


def main() -> None:
    args = parse_args()
    rows = read_rows(args.candidates)
    first = pass_rates(args.screen_results)
    if args.write_unsolved is not None:
        unsolved = unsolved_rows(rows, first)
        write_rows(args.write_unsolved, unsolved)
        print(f"{len(unsolved)} of {len(rows)} candidates solved 0 samples; wrote {args.write_unsolved}")
        return
    second = pass_rates(args.second_screen_results) if args.second_screen_results else None
    kept, report = select_rows(rows, first, second, min_solved=args.min_solved, max_unsolved=args.max_unsolved)
    write_rows(args.output, kept)
    args.output.with_suffix(".report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
