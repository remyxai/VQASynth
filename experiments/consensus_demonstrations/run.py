"""Consensus-filtered reasoning traces and in-context demonstration pools.

End-to-end wiring of ``vqasynth.rationale_consensus`` (SCoRE-adapted,
arXiv:2612.07901) over the pre-existing r1 reasoning stage: sample ``K``
rationale traces per (question, ground-truth answer, image) via
``vqasynth.r1_reasoning.R1Reasoner``, keep the best-grounded one — the sample
whose deduced ``<answer>`` agrees with the constructed ground truth, breaking
ties by majority consensus — and format the survivors as worked examples for
in-context evaluation runs.

Model inference is maintainer-run (the same split as
``experiments/visual_credit_audit``): ``sample`` performs the K-sample VLM
calls, while ``select`` and ``demos`` are pure/offline and re-runnable on
collected JSONL.

QA JSONL record shape (input to ``sample``)::

    {"question": "How far is the chair from the desk?",
     "answer": "2 feet",
     "image": "/path/to/image.png"}

Selected JSONL record shape (output of ``sample``/``select``, input to
``demos``)::

    {"question": "...",
     "ground_truth": "2 feet",
     "rationale": "<think>...</think> <answer>2 feet</answer>",
     "answer": "2 feet",                  # normalized deduced answer
     "agrees": true, "votes": 2, "usable": 3, "total": 3, "fallback": false}

Candidates JSONL record shape (input to ``select``, e.g. collected from any
sampler)::

    {"question": "...", "ground_truth": "2 feet",
     "candidates": ["<think>...</think>...", ...]}

Usage
-----
Sample with consensus selection over a QA JSONL::

    python -m experiments.consensus_demonstrations.run sample \\
        --qa qa.jsonl --output selected.jsonl \\
        --api-key "$OPENAI_API_KEY" --model gpt-4o --num-samples 8

Build an in-context demonstration pool from the selected traces::

    python -m experiments.consensus_demonstrations.run demos \\
        --selected selected.jsonl --output demos.jsonl --limit 64
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from vqasynth.r1_reasoning import R1Reasoner
from vqasynth.rationale_consensus import (
    RationaleSelection,
    build_demonstration_pool,
    select_rationale,
)


def _read_jsonl(path):
    """Yield JSON objects from a newline-delimited JSON file."""
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def _write_jsonl(records, path):
    """Write one JSON object per line to ``path`` (creating parent dirs)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


def _selection_row(question, ground_truth, selection):
    """Flatten a RationaleSelection into a JSON-friendly selected record."""
    return {
        "question": question,
        "ground_truth": ground_truth,
        "rationale": selection.rationale,
        "answer": selection.answer,
        "agrees": selection.agrees,
        "votes": selection.votes,
        "usable": selection.usable,
        "total": selection.total,
        "fallback": selection.fallback,
    }


def _selection_from_row(row):
    """Rebuild a RationaleSelection from a selected JSONL record."""
    return RationaleSelection(
        rationale=row.get("rationale"),
        answer=row.get("answer"),
        agrees=bool(row.get("agrees", False)),
        votes=int(row.get("votes", 0)),
        usable=int(row.get("usable", row.get("total", 0))),
        total=int(row.get("total", 0)),
        fallback=bool(row.get("fallback", False)),
    )


def _print_summary(rows, label):
    """Print agreement/usability stats over selected records."""
    count = len(rows)
    if not count:
        print(f"{label}: no records")
        return
    agrees = sum(row["agrees"] for row in rows)
    selected = sum(1 for row in rows if not row["fallback"] and row["rationale"])
    usable_samples = sum(row["usable"] for row in rows)
    total_samples = sum(row["total"] for row in rows)
    print(
        f"{label}: {count} questions | ground-truth agreement "
        f"{agrees}/{count} ({100.0 * agrees / count:.1f}%) | usable samples "
        f"{usable_samples}/{total_samples} ({100.0 * usable_samples / total_samples:.1f}%) | "
        f"fallback rows {count - selected}"
    )


def cmd_sample(args):
    """Run the K-sample consensus r1 reasoning stage over a QA JSONL."""
    reasoner = R1Reasoner(
        api_key=args.api_key,
        model=args.model,
        image_column="image",
        text_column="messages",
        num_samples=args.num_samples,
    )
    rows = []
    for record in _read_jsonl(args.qa):
        rationale = reasoner.run(
            record["question"], record["answer"], record["image"]
        )
        rows.append(
            _selection_row(record["question"], record["answer"], reasoner.last_selection)
        )
        print(
            f"[{len(rows)}] agrees={rows[-1]['agrees']} votes={rows[-1]['votes']}"
            f"/{rows[-1]['total']}"
        )
    _write_jsonl(rows, args.output)
    _print_summary(rows, f"sampled {args.num_samples}x -> {args.output}")


def cmd_select(args):
    """Offline selection over collected candidate JSONL (no VLM calls)."""
    rows = []
    for record in _read_jsonl(args.candidates):
        selection = select_rationale(record["candidates"], record["ground_truth"])
        rows.append(_selection_row(record["question"], record["ground_truth"], selection))
    _write_jsonl(rows, args.output)
    _print_summary(rows, f"selected -> {args.output}")


def cmd_demos(args):
    """Build an in-context demonstration pool from selected JSONL."""
    selections = [
        (row["question"], _selection_from_row(row)) for row in _read_jsonl(args.selected)
    ]
    pool = build_demonstration_pool(
        selections, require_agreement=not args.no_require_agreement, limit=args.limit
    )
    _write_jsonl(pool, args.output)
    mode = "all selected" if args.no_require_agreement else "ground-truth-agreeing only"
    print(f"demos ({mode}): wrote {len(pool)} demonstrations -> {args.output}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Consensus rationale selection and demonstration pooling."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    sample = subparsers.add_parser(
        "sample", help="Sample K rationales per QA pair and keep the best-grounded one"
    )
    sample.add_argument("--qa", required=True, help="QA JSONL (question/answer/image)")
    sample.add_argument("--output", required=True, help="Selected JSONL to write")
    sample.add_argument("--api-key", required=True, help="OpenAI-compatible API key")
    sample.add_argument("--model", default="gpt-4o", help="Model to sample from")
    sample.add_argument(
        "--num-samples", type=int, default=8, help="Rationales to sample per question (K)"
    )
    sample.set_defaults(func=cmd_sample)

    select = subparsers.add_parser(
        "select", help="Run consensus selection offline over collected candidates"
    )
    select.add_argument(
        "--candidates", required=True, help="Candidates JSONL (question/ground_truth/candidates)"
    )
    select.add_argument("--output", required=True, help="Selected JSONL to write")
    select.set_defaults(func=cmd_select)

    demos = subparsers.add_parser(
        "demos", help="Build an in-context demonstration pool from selected JSONL"
    )
    demos.add_argument("--selected", required=True, help="Selected JSONL to read")
    demos.add_argument("--output", required=True, help="Demonstration pool JSONL to write")
    demos.add_argument(
        "--no-require-agreement",
        action="store_true",
        help="Keep non-agreeing rationales too (label-free pool)",
    )
    demos.add_argument("--limit", type=int, default=None, help="Cap the pool size")
    demos.set_defaults(func=cmd_demos)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
