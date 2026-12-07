"""Runnable in-context-demonstration evaluation over spatial benchmarks.

End-to-end wiring of ``vqasynth.incontext``: select consensus-validated worked
examples from a VQASynth-produced dataset, prepend them to benchmark prompts at
inference time (``run_inference_with_demonstrations``), and score through the
UNCHANGED ``BenchmarkRunner.score`` path used by ``docker/eval_stage``. Beyond
accuracy, the run reports the paper's answer-letter-bias and unusable-response
diagnostics; ``--with_baseline`` adds the zero-shot condition (the real
``run_inference.run_inference_on_benchmark``) so the delta is measured in one
process — does VQASynth synthetic data help at inference time, not just at
fine-tuning time?

Two subcommands, mirroring ``experiments/visual_credit_audit``:

``demos``
    Build the demonstration pool. Input is either a JSONL of explicit records
    (``question`` + ``rationale`` or ``candidates`` + optional ``answer``) or a
    HuggingFace dataset whose rows carry an OpenSpaces-style ``messages`` list
    (question/response pairs are extracted with
    ``vqasynth.judge_dataset.iter_qa_pairs``; the response is the r1_reasoning
    trace). Ground-truth ``answer`` records enable the agreement filter; a
    ``--dataset`` run reads it from ``--answer-column`` when that column
    exists, else selection falls back to label-free consensus. Emits the
    demonstrations JSON consumed by ``run``.

``run``
    Evaluate a model on one or more benchmarks with the selected demonstrations
    prepended. Writes a report JSON next to the eval stage's format, extended
    with the diagnostics and (with ``--with_baseline``) the zero-shot deltas.

Usage
-----
Select demonstrations from a VQASynth reasoning dataset::

    python -m experiments.incontext_eval.run demos \\
        --dataset remyxai/SpaceThinker --messages-column messages \\
        --k 1 --output demonstrations.json

Evaluate with demonstrations and compare against zero-shot::

    python -m experiments.incontext_eval.run run \\
        --model remyxai/SpaceThinker-Qwen2.5VL-3B --benchmark space10 \\
        --demonstrations demonstrations.json --max-items 100 --with_baseline \\
        --output_dir ./cache
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict

from vqasynth.incontext import (
    Demonstration,
    format_prediction_summary,
    run_inference_with_demonstrations,
    select_demonstrations,
    summarize_predictions,
)
from vqasynth.judge_dataset import iter_qa_pairs


# --- demo pool loading --------------------------------------------------------

def _read_jsonl(path):
    """Yield JSON objects from a newline-delimited JSON file."""
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def pool_from_jsonl(path, max_pool):
    """Demo-pool records from an explicit JSONL (see module docstring)."""
    records = []
    for record in _read_jsonl(path):
        if len(records) >= max_pool:
            break
        candidates = record.get("candidates") or record.get("rationale") or ""
        if record.get("question") and candidates:
            records.append(
                {
                    "question": record["question"],
                    "candidates": candidates,
                    "answer": record.get("answer"),
                }
            )
    return records


def pool_from_dataset(repo_id, messages_column, answer_column, max_pool, cache_dir):
    """Demo-pool records from a HuggingFace VQASynth dataset.

    Question/response pairs come from the ``messages`` column via
    ``iter_qa_pairs`` (the response is the r1_reasoning trace). When the
    dataset carries an answer column, its value becomes the ground truth for
    the agreement filter; otherwise selection is label-free.
    """
    from datasets import DatasetDict

    from vqasynth.datasets import Dataloader

    dataset = Dataloader(cache_dir).load_dataset(repo_id)
    if isinstance(dataset, DatasetDict):  # DatasetDict -> first split
        dataset = dataset[next(iter(dataset.keys()))]

    records = []
    for row in dataset:
        if len(records) >= max_pool:
            break
        for question, response in iter_qa_pairs(row.get(messages_column, [])):
            if question and response:
                records.append(
                    {
                        "question": question,
                        "candidates": response,
                        "answer": row.get(answer_column) if answer_column else None,
                    }
                )
                break  # one demonstration source per row
    return records


def write_demonstrations(demonstrations, path):
    """Write selected demonstrations as JSON (one record per line)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for demonstration in demonstrations:
            handle.write(json.dumps(asdict(demonstration)) + "\n")
    return path


def read_demonstrations(path):
    """Read demonstrations written by :func:`write_demonstrations`."""
    demonstrations = []
    for record in _read_jsonl(path):
        final_answer = record.get("final_answer", [])
        demonstrations.append(
            Demonstration(
                question=record.get("question", ""),
                rationale=record.get("rationale", ""),
                answer=record.get("answer", ""),
                final_answer=tuple(final_answer) if final_answer else ("text", ""),
                n_candidates=int(record.get("n_candidates", 1)),
                agreement=int(record.get("agreement", 1)),
                consensus_margin=int(record.get("consensus_margin", 0)),
                structure=int(record.get("structure", 0)),
            )
        )
    return demonstrations


# --- subcommands ---------------------------------------------------------------

def demos(args):
    """Select consensus-validated demonstrations from a demo pool."""
    if args.dataset:
        pool = pool_from_dataset(
            args.dataset, args.messages_column, args.answer_column,
            args.max_pool, args.cache_dir,
        )
    else:
        pool = pool_from_jsonl(args.pool, args.max_pool)

    selected = select_demonstrations(pool, k=args.k)
    write_demonstrations(selected, args.output)
    print(
        f"selected {len(selected)} demonstration(s) from {len(pool)} pool task(s) "
        f"({sum(1 for d in selected if d.answer)} with ground-truth agreement)"
    )
    for demonstration in selected:
        print(
            f"  - structure={demonstration.structure}/3 margin="
            f"{demonstration.consensus_margin} :: {demonstration.question[:70]}"
        )
    print(f"demonstrations written to {args.output}")
    return 0


def run(args):
    """Run demonstration-conditioned inference and score it."""
    # Heavy imports (datasets / transformers / torch) are deferred to the
    # subcommand that needs them so `demos` stays runnable in constrained
    # environments — the same lazy pattern as vqasynth.curate.
    from vqasynth.benchmarks import BENCHMARK_LOADERS, BenchmarkRunner
    from vqasynth.inference import run_inference_on_benchmark

    if args.benchmark.lower() == "all":
        benchmark_names = list(BENCHMARK_LOADERS.keys())
    else:
        benchmark_names = [b.strip() for b in args.benchmark.split(",")]

    runner = BenchmarkRunner(benchmarks=benchmark_names)
    demonstrations = read_demonstrations(args.demonstrations)

    report = {"summary": {}, "benchmarks": {}}
    for bname in benchmark_names:
        try:
            items = runner.load(bname)
        except Exception as e:
            print(f"Warning: could not load benchmark '{bname}': {e}")
            continue
        if args.max_items > 0:
            items = items[: args.max_items]

        print(
            f"Running inference on {bname} ({len(items)} items) with "
            f"{len(demonstrations)} demonstration(s)..."
        )
        preds = run_inference_with_demonstrations(
            args.model, items, demonstrations, max_new_tokens=args.max_new_tokens
        )
        result = runner.score(bname, items, preds)
        diagnostics = summarize_predictions(preds)
        entry = {
            "overall_accuracy": result["overall_accuracy"],
            "total": result["total"],
            "by_category": result["by_category"],
            "by_subcategory": result["by_subcategory"],
            "per_item": result["per_item"],
            "diagnostics": diagnostics,
        }
        report["benchmarks"][result["benchmark"]] = entry
        report["summary"][result["benchmark"]] = result["overall_accuracy"]

        print(
            f"  {bname}: accuracy {result['overall_accuracy']:.3f} "
            f"({len(preds)} predictions)"
        )
        print(format_prediction_summary(f"  {bname} +demos", diagnostics))

        if args.with_baseline:
            base_preds = run_inference_on_benchmark(
                model_name=args.model,
                benchmark_items=items,
                max_new_tokens=args.max_new_tokens,
            )
            base_result = runner.score(bname, items, base_preds)
            base_diagnostics = summarize_predictions(base_preds)
            entry["baseline"] = {
                "overall_accuracy": base_result["overall_accuracy"],
                "diagnostics": base_diagnostics,
            }
            entry["delta"] = {
                "accuracy": result["overall_accuracy"] - base_result["overall_accuracy"],
                "answer_letter_bias": diagnostics["answer_letter_bias"]
                - base_diagnostics["answer_letter_bias"],
                "unusable_rate": diagnostics["unusable_rate"]
                - base_diagnostics["unusable_rate"],
            }
            print(format_prediction_summary(f"  {bname} zero-shot", base_diagnostics))
            print(
                f"  {bname} delta: accuracy "
                f"{entry['delta']['accuracy']:+.3f}, letter bias "
                f"{entry['delta']['answer_letter_bias']:+.3f}, unusable "
                f"{entry['delta']['unusable_rate']:+.1%}"
            )

    os.makedirs(args.output_dir, exist_ok=True)
    summary_path = os.path.join(args.output_dir, "incontext_report.json")
    with open(summary_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"In-context report saved to {summary_path}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    demos_parser = sub.add_parser(
        "demos", help="Select consensus-validated demonstrations from a pool."
    )
    demos_parser.add_argument("--pool", default=None,
                              help="Demo-pool JSONL (question/rationale[/answer]).")
    demos_parser.add_argument("--dataset", default=None,
                              help="HuggingFace VQASynth dataset repo id.")
    demos_parser.add_argument("--messages-column", default="messages",
                              help="Column holding the OpenSpaces-style messages list.")
    demos_parser.add_argument("--answer-column", default=None,
                              help="Optional ground-truth answer column for the agreement filter.")
    demos_parser.add_argument("--max-pool", type=int, default=200,
                              help="Cap on pool tasks read (selection order is pool order).")
    demos_parser.add_argument("--k", type=int, default=1,
                              help="Demonstrations to select (paper ablation: 1 suffices).")
    demos_parser.add_argument("--cache-dir", default="./cache",
                              help="Dataset cache directory.")
    demos_parser.add_argument("--output", default="demonstrations.json",
                              help="Output demonstrations JSON.")
    demos_parser.set_defaults(func=demos)

    run_parser = sub.add_parser(
        "run", help="Evaluate a model with demonstrations prepended."
    )
    run_parser.add_argument("--model", type=str, required=True,
                            help="HuggingFace VLM model slug to evaluate")
    run_parser.add_argument("--benchmark", type=str, default="all",
                            help="Benchmark(s) to evaluate: comma-separated, or 'all' "
                                 "(SpatialScore, OmniSpatial, SpaCE-10, MindCube)")
    run_parser.add_argument("--demonstrations", type=str, required=True,
                            help="Demonstrations JSON from the demos subcommand")
    run_parser.add_argument("--max_new_tokens", type=int, default=256)
    run_parser.add_argument("--max_items", type=int, default=0,
                            help="Cap items per benchmark (0 = no cap)")
    run_parser.add_argument("--with_baseline", action="store_true",
                            help="Also run the zero-shot condition and report deltas")
    run_parser.add_argument("--output_dir", type=str, required=True)
    run_parser.set_defaults(func=run)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
