"""Consensus-based selection of reasoning traces for synthetic spatial VQA.

The r1 reasoning stage samples one unverified chain-of-thought per
(question, ground-truth answer, image) triple — its own prompt admits that
"some information may be partially incorrect". This module implements the
selection layer that stage was missing, adapted from SCoRE (Spatial
Consensus-based Rationale Extraction, arXiv:2612.07901): sample ``K`` rationale
trajectories, then keep the best-grounded one by

1. usability — a trajectory is usable only when it carries the full
   ``<think> ... </think> <answer> ... </answer>`` structure the stage's
   prompt mandates (recovers otherwise-unusable rows instead of shipping them),
2. ground-truth agreement — the trajectory's deduced final answer matches the
   constructed ground-truth answer VQASynth already has, and
3. majority consensus — among usable trajectories, prefer the answer shared by
   the most samples (the paper's label-free signal, used as tie-break).

Selected rationales double as worked examples: ``build_demonstration_pool``
formats them as in-context demonstrations for benchmark runs.

Everything here is pure stdlib operating on strings, so it is unit-testable
without a GPU, a model download, or network access.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)

_NUMBER_RE = re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)$")

# Equivalence classes for the units VQASynth answers are phrased in. Applied
# symmetrically to both the extracted and the ground-truth answer, so an alias
# only ever merges spellings, never interprets them.
_UNIT_ALIASES = {
    "m": "meters", "meter": "meters", "meters": "meters",
    "metre": "meters", "metres": "meters",
    "cm": "centimeters", "centimeter": "centimeters",
    "centimeters": "centimeters", "centimetre": "centimeters",
    "centimetres": "centimeters",
    "mm": "millimeters", "millimeter": "millimeters",
    "millimeters": "millimeters",
    "km": "kilometers", "kilometer": "kilometers", "kilometers": "kilometers",
    "ft": "feet", "foot": "feet", "feet": "feet",
    "in": "inches", "inch": "inches", "inches": "inches",
    "yd": "yards", "yard": "yards", "yards": "yards",
}

_DROP_TOKENS = {"the", "a", "an"}


@dataclass
class RationaleSelection:
    """Outcome of selecting one rationale out of ``K`` sampled candidates."""

    rationale: str | None
    answer: str | None  # normalized final answer of the selected candidate
    agrees: bool  # selected answer matches the ground truth
    votes: int  # usable candidates deducing the same answer
    usable: int  # candidates carrying the full think+answer structure
    total: int  # candidates offered
    fallback: bool  # nothing usable; rationale is the raw first candidate

    @property
    def selected(self) -> bool:
        """True when a usable candidate was chosen (no fallback)."""
        return self.rationale is not None and not self.fallback


def extract_answer(trace: str) -> str | None:
    """Return the stripped text of the final ``<answer>`` block, or None.

    The r1 reasoning prompt asks for the final answer inside ``<answer>``
    tokens; when a trace emits several, the last one is its final answer.
    """
    if not trace:
        return None
    matches = ANSWER_RE.findall(trace)
    if not matches:
        return None
    answer = matches[-1].strip()
    return answer or None


def has_reasoning(trace: str) -> bool:
    """True when the trace carries a non-empty ``<think>`` block."""
    if not trace:
        return False
    return any(m.strip() for m in THINK_RE.findall(trace))


def is_usable(trace: str) -> bool:
    """True when the trace is a complete trajectory: reasoning plus answer."""
    return extract_answer(trace) is not None and has_reasoning(trace)


def normalize_answer(text: str) -> str:
    """Canonicalize a free-text answer for comparison.

    Casefolds, strips punctuation and articles, canonicalizes numbers
    (``1.50`` -> ``1.5``, ``2,000`` -> ``2000``) and merges unit spellings
    (``ft``/``feet``, ``m``/``meters``) so that ``"2.5m"`` and ``"2.5 Meters."``
    compare equal. Applied to both sides of every comparison.
    """
    lowered = text.casefold()
    lowered = re.sub(r"(?<=\d),(?=\d)", "", lowered)  # 2,000 -> 2000
    # Split digit/letter runs so "2.5m" and "10ft" tokenize like "2.5 m".
    lowered = re.sub(r"(?<=\d)(?=[a-z])", " ", lowered)
    lowered = re.sub(r"(?<=[a-z])(?=\d)", " ", lowered)
    tokens = []
    for token in re.split(r"[^\w.]+", lowered):
        token = token.strip(".")
        if not token or token in _DROP_TOKENS:
            continue
        if _NUMBER_RE.fullmatch(token):
            token = "%g" % float(token)
        else:
            token = _UNIT_ALIASES.get(token, token)
        tokens.append(token)
    return " ".join(tokens)


def select_rationale(candidates, ground_truth):
    """Pick the best-grounded rationale out of ``candidates``.

    Ranking follows SCoRE: ground-truth agreement first, then majority
    consensus among usable candidates, then earliest sample (deterministic).
    Unusable candidates never win while any usable one exists. When nothing is
    usable the first raw candidate is returned with ``fallback=True`` so the
    caller keeps the stage's str contract instead of dropping the row.

    Args:
        candidates: sampled rationale strings (the stage's raw generations).
        ground_truth: the constructed ground-truth answer for the question.

    Returns:
        RationaleSelection
    """
    candidates = list(candidates)
    usable = [
        (trace, normalize_answer(extract_answer(trace)))
        for trace in candidates
        if is_usable(trace)
    ]
    if not usable:
        return RationaleSelection(
            rationale=candidates[0] if candidates else None,
            answer=None,
            agrees=False,
            votes=0,
            usable=0,
            total=len(candidates),
            fallback=bool(candidates),
        )

    truth = normalize_answer(ground_truth)
    votes = {}
    for _, answer in usable:
        votes[answer] = votes.get(answer, 0) + 1

    best_index = None
    best_key = None
    for index, (trace, answer) in enumerate(usable):
        key = (answer == truth, votes[answer], -index)
        if best_key is None or key > best_key:
            best_key = key
            best_index = index

    trace, answer = usable[best_index]
    return RationaleSelection(
        rationale=trace,
        answer=answer,
        agrees=answer == truth,
        votes=votes[answer],
        usable=len(usable),
        total=len(candidates),
        fallback=False,
    )


def format_demonstration(question: str, rationale: str) -> str:
    """Format a selected rationale as a worked example for in-context use."""
    return f"Q: {question.strip()}\nA: {rationale.strip()}"


def build_demonstration_pool(selections, require_agreement=True, limit=None):
    """Turn selected rationales into an in-context demonstration pool.

    Args:
        selections: iterable of ``(question, RationaleSelection)`` pairs.
        require_agreement: keep only demonstrations whose deduced answer
            matches the ground truth (the paper's best-grounded setting).
        limit: cap the pool size after filtering.

    Returns:
        List of demonstration records (JSON-friendly dicts) shaped as
        ``{"question", "demonstration", "answer", "agrees", "votes"}``.
    """
    pool = []
    for question, selection in selections:
        if selection.rationale is None:
            continue
        if require_agreement and not selection.agrees:
            continue
        pool.append(
            {
                "question": question,
                "demonstration": format_demonstration(question, selection.rationale),
                "answer": selection.answer,
                "agrees": selection.agrees,
                "votes": selection.votes,
            }
        )
    return pool[:limit] if limit is not None else pool
