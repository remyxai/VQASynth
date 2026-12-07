"""
In-context demonstrations for spatial VQA benchmarks — consensus-selected
worked examples built from synthetic data.

Adapted from "Hit or Miss? Synthetic In-Context Demonstrations for Spatial
Reasoning in Vision-Language Models" (arXiv:2612.07901), which introduces
SCoRE: turn synthetic spatial tasks into worked examples by keeping, per task,
the best-grounded rationale among K candidates — chosen by ground-truth
agreement or label-free majority consensus — and prepending the selected
demonstration(s) to the benchmark prompt at inference time. Beyond accuracy,
the paper reports that demonstrations recover otherwise-unusable responses and
reduce answer-letter bias on forced-choice items; both diagnostics ship here.

This is an ADAPTED PORT (Mode 2):

  * kept at full fidelity — consensus-based rationale extraction (per-task
    ground-truth-agreement filter, label-free majority vote over extracted
    final answers, structure-based tie-break), worked-example prompt
    construction ahead of the benchmark question, and the answer-letter-bias /
    unusable-response diagnostics;
  * substituted — the paper's per-task VLM trajectory sampler (K sampled CoTs
    from the eval model) becomes the rationale candidates a VQASynth dataset
    already carries (the r1_reasoning trace; K=1 unless a list of candidates
    is provided), leaning on the paper's ablation that the simplest synthetic
    source suffices, and the paper's EmbSpatial-Bench / SpatialMQA suites
    become this repo's benchmark loaders via
    :mod:`vqasynth.benchmarks` (the score path is untouched);
  * cut — the paper's answer-stability-across-samples metric, which needs
    repeated stochastic sampling; ``VLMInference.predict`` decodes greedily.

Final-answer extraction reuses the :mod:`vqasynth.evaluation` extractors so
consensus votes agree with how ``BenchmarkRunner`` scores the same text.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from vqasynth.evaluation import (
    extract_numeric_with_unit,
    extract_option,
    extract_yes_no,
    normalize_to_cm,
)


# ---------------------------------------------------------------------------
# Final-answer extraction (consensus votes must mirror benchmark scoring)
# ---------------------------------------------------------------------------

_ANSWER_YESNO = "yesno"
_ANSWER_OPTION = "option"
_ANSWER_NUMBER = "number"   # distance answers, normalized to centimeters
_ANSWER_TEXT = "text"


def extract_final_answer(text):
    """
    Reduce a rationale or prediction to its final answer for consensus voting.

    Returns a hashable ``(kind, value)`` tuple, cascading yes/no -> option
    letter -> unit-normalized number -> lowered text. The first two branches
    reuse :mod:`vqasynth.evaluation` extractors (the same ones
    ``BenchmarkRunner`` scores with); the numeric branch normalizes distance
    answers to centimeters via ``normalize_to_cm`` so "about 2 meters" and
    "approximately 200 cm" vote together.
    """
    yesno = extract_yes_no(text)
    if yesno is not None:
        return (_ANSWER_YESNO, bool(yesno))
    option = extract_option(text)
    if option is not None:
        return (_ANSWER_OPTION, option)
    numeric = extract_numeric_with_unit(text)
    if numeric is not None:
        value_cm = normalize_to_cm(*numeric)
        if value_cm is not None:
            return (_ANSWER_NUMBER, round(value_cm, 1))
    return (_ANSWER_TEXT, (text or "").strip().lower())


def answers_agree(answer_a, answer_b):
    """Do two free-text answers reduce to the same final answer?"""
    return extract_final_answer(answer_a) == extract_final_answer(answer_b)


# ---------------------------------------------------------------------------
# Trajectory structure score (parameter-free grounding proxy)
# ---------------------------------------------------------------------------

# The paper's trajectories follow spatial grounding -> spatial projection ->
# deduction. Coverage of those phases is scored with keyword evidence — a
# parameter-free proxy for the paper's "best-grounded rationale" criterion.
_GROUNDING_RE = re.compile(
    r"\b(left|right|above|below|behind|in front of|near|next to|between|"
    r"closer|farther|beside|on the)\b",
    re.IGNORECASE,
)
_PROJECTION_RE = re.compile(
    r"\d+\s*(cm|centimeters?|m|meters?|metres?|ft|feet|foot|in|inch(es)?)\b|"
    r"\b(distance|apart|away)\b",
    re.IGNORECASE,
)
_DEDUCTION_RE = re.compile(
    r"\b(therefore|thus|hence|so the|in conclusion|the answer|overall|"
    r"combining)\b",
    re.IGNORECASE,
)


def structure_score(text):
    """
    Number of spatial-reasoning phases (0-3) evidenced in a rationale.

    Grounding (relational language), projection (metric content), and
    deduction (conclusion markers). Used to break consensus ties and to rank
    which selected demonstrations become in-context examples.
    """
    text = text or ""
    return (
        int(bool(_GROUNDING_RE.search(text)))
        + int(bool(_PROJECTION_RE.search(text)))
        + int(bool(_DEDUCTION_RE.search(text)))
    )


# ---------------------------------------------------------------------------
# Consensus-based rationale selection
# ---------------------------------------------------------------------------

@dataclass
class Demonstration:
    """One consensus-selected worked example, ready to prepend to a prompt."""

    question: str
    rationale: str          # winning candidate trajectory
    answer: str             # gold answer text; "" when selection was label-free
    final_answer: tuple     # extracted from the winning rationale
    n_candidates: int       # candidates considered (after the GT filter)
    agreement: int          # votes for the winning final answer
    consensus_margin: int   # winning votes - runner-up votes (0 when unopposed)
    structure: int          # phases covered by the winning rationale


def _as_candidate_list(candidates):
    """Normalize ``candidates`` (str or iterable of str) to a list of strings."""
    if isinstance(candidates, str):
        candidates = [candidates]
    return [c for c in candidates if c and str(c).strip()]


def select_demonstration(question, candidates, answer=None):
    """
    SCoRE selection for one synthetic task: the best-grounded rationale among
    ``candidates`` that the pool can agree on.

    Args:
        question: the synthetic task's question text.
        candidates: one rationale trajectory (str) or several (K > 1).
        answer: optional ground-truth answer text. When given, candidates
            whose extracted final answer disagrees with it are dropped first
            (the paper's ground-truth-agreement filter); a task where no
            candidate agrees is unusable and returns ``None``. When omitted,
            selection falls back to the paper's label-free majority consensus.

    Selection: majority vote over extracted final answers, ties and single-
    candidate pools broken by :func:`structure_score` (earliest candidate on
    equal scores). Deterministic for a fixed candidate order.
    """
    pool = _as_candidate_list(candidates)
    if answer is not None and str(answer).strip():
        pool = [c for c in pool if answers_agree(c, answer)]
    if not pool:
        return None

    votes = Counter(extract_final_answer(c) for c in pool)
    ranked = votes.most_common()
    winner, agreement = ranked[0]
    # Margin vs the runner-up; an unopposed vote has no runner-up to beat.
    margin = agreement - ranked[1][1] if len(ranked) > 1 else 0

    best = None
    for candidate in pool:  # first candidate wins structure ties
        if extract_final_answer(candidate) != winner:
            continue
        if best is None or structure_score(candidate) > structure_score(best):
            best = candidate

    return Demonstration(
        question=question,
        rationale=best,
        answer="" if answer is None else str(answer).strip(),
        final_answer=winner,
        n_candidates=len(pool),
        agreement=agreement,
        consensus_margin=margin,
        structure=structure_score(best),
    )


def select_demonstrations(pool, k=1):
    """
    Select the ``k`` best-grounded worked examples from a pool of tasks.

    Args:
        pool: iterable of dicts with ``question`` and ``candidates`` keys, and
            an optional ``answer`` (ground truth) key — the record shape the
            ``demos`` subcommand of ``experiments/incontext_eval`` emits.
        k: number of demonstrations to keep. The paper's ablation found a
            single demonstration suffices, hence the default of 1.

    Tasks whose selection returns ``None`` (no ground-truth-agreeing
    rationale) are dropped. Survivors are ranked by structure score, then
    consensus margin, so the most grounded demonstrations are used first.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k!r}")
    winners = [
        select_demonstration(
            task.get("question", ""),
            task.get("candidates") or task.get("rationale") or "",
            answer=task.get("answer"),
        )
        for task in pool
    ]
    selected = sorted(
        (d for d in winners if d is not None),
        key=lambda d: (-d.structure, -d.consensus_margin),
    )
    return selected[:k]


# ---------------------------------------------------------------------------
# Worked-example prompt construction
# ---------------------------------------------------------------------------

_DEMO_HEADER = (
    "The following worked example(s) show the expected spatial reasoning "
    "style. Study them, then answer the final question."
)


def _render_answer(final_answer):
    """Render an extracted ``(kind, value)`` tuple as answer text."""
    kind, value = final_answer
    if kind == _ANSWER_YESNO:
        return "yes" if value else "no"
    if kind == _ANSWER_NUMBER:
        return f"{value:g} cm"
    return str(value)


def format_demonstration(demonstration):
    """Format one :class:`Demonstration` as a worked-example block."""
    answer = demonstration.answer or _render_answer(demonstration.final_answer)
    return (
        f"Question: {demonstration.question}\n"
        f"Reasoning: {demonstration.rationale}\n"
        f"Answer: {answer}"
    )


def format_mcq_question(question, options):
    """
    Format a benchmark question with its options.

    Byte-identical to the option formatting inside
    :func:`vqasynth.inference.run_inference_on_benchmark` (including the
    ``"Answer with the letter only."`` directive) so that the prepended
    demonstration block is the ONLY prompt difference from the zero-shot
    baseline. Keep the two in sync.
    """
    if not options:
        return question
    option_text = "\n".join(
        f"({chr(65 + i)}) {opt}" for i, opt in enumerate(options)
    )
    return f"{question}\n{option_text}\nAnswer with the letter only."


def build_incontext_prompt(question, options, demonstrations):
    """
    Prepend worked examples ahead of a benchmark question.

    With no demonstrations this is exactly :func:`format_mcq_question`, so a
    caller can use one code path for both conditions of an A/B evaluation.
    """
    mcq = format_mcq_question(question, options)
    if not demonstrations:
        return mcq
    blocks = "\n\n".join(format_demonstration(d) for d in demonstrations)
    return f"{_DEMO_HEADER}\n\n{blocks}\n\n{mcq}"


def run_inference_with_demonstrations(model_name, benchmark_items, demonstrations,
                                      max_new_tokens=256, device=None, vlm=None):
    """
    Mirror of :func:`vqasynth.inference.run_inference_on_benchmark` that
    prepends consensus-selected worked examples to each prompt.

    Same item contract (``"question"`` / ``"options"`` / ``"images"`` keys),
    same return shape (``{item id: prediction}``), so the downstream
    ``BenchmarkRunner.score`` path is unchanged.

    Args:
        model_name: HuggingFace model slug (used only when ``vlm`` is None).
        benchmark_items: normalized benchmark items.
        demonstrations: list from :func:`select_demonstrations` (empty list =
            zero-shot baseline prompts).
        max_new_tokens: max generation length.
        device: torch device.
        vlm: optional prebuilt client exposing ``predict(image, question)``
            (e.g. a :class:`~vqasynth.inference.VLMInference`); inject a stub
            to exercise the wiring without a GPU.

    Imports :mod:`vqasynth.inference` lazily so the selection and diagnostics
    halves of this module stay importable without torch.
    """
    from tqdm.auto import tqdm

    from vqasynth.inference import VLMInference, _to_pil

    if vlm is None:
        vlm = VLMInference(model_name, device=device, max_new_tokens=max_new_tokens)

    predictions = {}
    for item in tqdm(benchmark_items, desc="inference+demo", unit="item"):
        prompt = build_incontext_prompt(
            item["question"], item.get("options", []), demonstrations
        )
        images = item.get("images", [])
        image = _to_pil(images[0]) if images else None
        predictions[item["id"]] = vlm.predict(image, prompt) if image is not None else ""
    return predictions


# ---------------------------------------------------------------------------
# Answer-bias / usability diagnostics (the paper's beyond-accuracy wins)
# ---------------------------------------------------------------------------

def _prediction_values(predictions):
    """Accept a ``{id: text}`` dict or any iterable of prediction strings."""
    if isinstance(predictions, dict):
        return list(predictions.values())
    return list(predictions)


def letter_distribution(predictions):
    """Distribution of extracted option letters across predictions."""
    return Counter(
        letter
        for letter in (
            extract_option(text) for text in _prediction_values(predictions)
        )
        if letter is not None
    )


def answer_letter_bias(predictions):
    """
    Max share held by a single option letter among extractable responses.

    ``1 / n_letters`` is an unbiased uniform distribution; ``1.0`` means every
    extractable response chose the same letter. Returns ``0.0`` when no
    response yields a letter (see :func:`unusable_rate` for that condition).
    """
    distribution = letter_distribution(predictions)
    total = sum(distribution.values())
    return (max(distribution.values()) / total) if total else 0.0


def unusable_rate(predictions):
    """
    Fraction of responses that yield neither an option letter nor any text.

    The paper's "recovers otherwise unusable responses": empty or letter-free
    answers to the forced-choice prompt that no scorer can credit.
    """
    values = _prediction_values(predictions)
    if not values:
        return 0.0
    unusable = sum(
        1 for text in values if not str(text).strip() or extract_option(text) is None
    )
    return unusable / len(values)


def summarize_predictions(predictions):
    """Bundle the diagnostics for one prediction set into a reportable dict."""
    return {
        "n": len(_prediction_values(predictions)),
        "answer_letter_bias": round(answer_letter_bias(predictions), 4),
        "unusable_rate": round(unusable_rate(predictions), 4),
        "letter_distribution": dict(letter_distribution(predictions)),
    }


def format_prediction_summary(title, summary):
    """Format one :func:`summarize_predictions` dict as report lines."""
    distribution = summary["letter_distribution"]
    shown = ", ".join(f"{k}:{v}" for k, v in sorted(distribution.items())) or "-"
    return (
        f"{title} ({summary['n']} predictions)\n"
        f"  answer-letter bias (max share): {summary['answer_letter_bias']:.3f}\n"
        f"  unusable responses:             {summary['unusable_rate']:.1%}\n"
        f"  letter distribution:            {shown}"
    )
