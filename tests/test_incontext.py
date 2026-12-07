"""Structural tests for vqasynth.incontext.

Verifies the consensus-based rationale selection, worked-example prompt
construction, and answer-bias diagnostics against hand-computed small
examples — no CUDA, no model download. Mirrors the dependency-light style of
``tests/test_visual_credit.py``.

Integration with PRE-EXISTING modules is asserted directly rather than
self-testing the new file:

* ``vqasynth.evaluation`` — final-answer extraction for consensus votes must
  agree with the extractors ``BenchmarkRunner`` scores with, including
  unit-normalized numeric answers;
* ``vqasynth.inference`` — the demonstration prompt must be the REAL
  ``run_inference_on_benchmark`` prompt (captured via a stubbed
  ``VLMInference``) with the worked-example block prepended and nothing else
  changed, and ``run_inference_with_demonstrations`` must reuse the same
  ``_to_pil`` image coercion and empty-image behavior;
* ``vqasynth.judge_dataset`` — the demo pool must be buildable from an
  OpenSpaces-style ``messages`` row via ``iter_qa_pairs``.
"""
from __future__ import annotations

from PIL import Image

from vqasynth import inference as inference_module
from vqasynth.evaluation import extract_option, extract_yes_no
from vqasynth.incontext import (
    answer_letter_bias,
    answers_agree,
    build_incontext_prompt,
    extract_final_answer,
    format_mcq_question,
    format_prediction_summary,
    letter_distribution,
    run_inference_with_demonstrations,
    select_demonstration,
    select_demonstrations,
    summarize_predictions,
    unusable_rate,
)
from vqasynth.judge_dataset import iter_qa_pairs


# --- final-answer extraction (must track vqasynth.evaluation) ---------------

def test_extract_final_answer_cascades_yesno_option_number_text():
    assert extract_final_answer("Yes, it is.") == ("yesno", True)
    assert extract_final_answer("Nope.") == ("yesno", False)
    assert extract_final_answer("The answer is B.") == ("option", "B")
    # Unit-normalized numeric answers vote together at 200 cm.
    assert extract_final_answer("about 2 meters") == ("number", 200.0)
    assert extract_final_answer("the table") == ("text", "the table")


def test_extraction_reuses_evaluation_extractors():
    # The consensus extractor must not disagree with the scoring extractors
    # on yes/no and option-letter responses.
    for text in ("Yes, it is.", "Nope.", "The answer is B.", "(C)"):
        final = extract_final_answer(text)
        if final[0] == "yesno":
            assert final[1] == extract_yes_no(text)
        if final[0] == "option":
            assert final[1] == extract_option(text)


def test_answers_agree_normalizes_units():
    assert answers_agree("about 2 meters", "approximately 200 cm") is True
    assert answers_agree("about 2 meters", "roughly 3 meters") is False


# --- consensus selection ------------------------------------------------------

def test_select_demonstration_majority_with_ground_truth_filter():
    candidates = [
        "The cup is left of the book, roughly 30 cm away, therefore 30 cm.",
        "The cup is near the book so the answer is 30 cm.",
        "The objects are 3 meters apart.",  # disagrees with ground truth
    ]
    demo = select_demonstration("How far is the cup from the book?",
                                candidates, answer="approximately 30 centimeters")
    assert demo is not None
    # The ground-truth-disagreeing candidate was filtered before the vote.
    assert demo.n_candidates == 2
    assert demo.agreement == 2
    # Both survivors vote together -> unopposed consensus has zero margin.
    assert demo.consensus_margin == 0
    assert "3 meters" not in demo.rationale
    assert demo.answer == "approximately 30 centimeters"


def test_select_demonstration_returns_none_when_no_candidate_agrees():
    demo = select_demonstration("q?", ["The answer is 5 meters."], answer="2 meters")
    assert demo is None


def test_select_demonstration_label_free_consensus():
    # No ground truth: majority consensus over all candidates.
    candidates = ["It is 2 meters.", "It is two meters apart, so 2 m.", "3 meters."]
    demo = select_demonstration("How far?", candidates)
    assert demo is not None
    assert demo.n_candidates == 3
    assert demo.agreement == 2
    assert demo.answer == ""


def test_select_demonstration_structure_tiebreak():
    candidates = [
        "It is 2 meters.",                                   # 0 phases
        "The goal is left of the player, 2 meters away, "
        "therefore the answer is 2 meters.",                 # 3 phases
    ]
    demo = select_demonstration("How far?", candidates)
    assert demo.rationale.startswith("The goal is")
    assert demo.structure == 3


def test_select_demonstrations_ranks_and_caps():
    pool = [
        {"question": "q1", "candidates": "yes, it is", "answer": "yes"},
        {"question": "q2",
         "candidates": "The chair is beside the desk, about 1 foot away, "
                       "therefore 1 foot.", "answer": "1 foot"},
    ]
    demos = select_demonstrations(pool, k=1)
    assert len(demos) == 1
    # The most grounded demonstration (q2) is used first.
    assert demos[0].question == "q2"
    # Unanimous single-candidate consensus has zero margin.
    assert demos[0].consensus_margin == 0


# --- prompt construction ------------------------------------------------------

def test_format_mcq_question_matches_inference_prompt():
    question = "Which object is closer to the camera?"
    options = ["the cup", "the book"]
    assert format_mcq_question(question, options) == (
        "Which object is closer to the camera?\n"
        "(A) the cup\n(B) the book\nAnswer with the letter only."
    )
    assert format_mcq_question(question, []) == question


def test_build_incontext_prompt_prepends_demos_only():
    question, options = "Which is left?", ["the cup", "the book"]
    demos = select_demonstrations(
        [{"question": "How far is the cup from the book?",
          "candidates": "The cup is left of the book, 30 cm away, therefore 30 cm.",
          "answer": "30 cm"}],
        k=1,
    )
    prompt = build_incontext_prompt(question, options, demos)
    baseline = format_mcq_question(question, options)
    # The demo block is strictly prepended; the MCQ body is untouched.
    assert prompt.endswith(baseline)
    assert "Question: How far is the cup from the book?" in prompt
    assert "Reasoning:" in prompt and "Answer: 30 cm" in prompt
    # No demonstrations -> exactly the baseline prompt.
    assert build_incontext_prompt(question, options, []) == baseline


# --- wiring against the real inference path -----------------------------------

class _StubVLM:
    """Records the prompts it is asked; returns a fixed letter answer."""

    def __init__(self, model_name, device=None, max_new_tokens=256):
        self.questions = []

    def predict(self, image, question):
        self.questions.append(question)
        return "(A)"


def _benchmark_item():
    return [{
        "id": "item-1",
        "question": "Which object is closer to the camera?",
        "options": ["the cup", "the book"],
        "images": [Image.new("RGB", (4, 4))],
    }]


def test_prompt_is_baseline_plus_demos_on_real_inference_path(monkeypatch):
    instances = []
    real_cls = inference_module.VLMInference

    class _Capturing(_StubVLM):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            instances.append(self)

    monkeypatch.setattr(inference_module, "VLMInference", _Capturing)
    demos = select_demonstrations(
        [{"question": "How far is the cup from the book?",
          "candidates": "The cup is left of the book, 30 cm away, therefore 30 cm.",
          "answer": "30 cm"}],
        k=1,
    )

    # Zero-shot baseline through the PRE-EXISTING inference entry point.
    baseline_preds = inference_module.run_inference_on_benchmark(
        "stub/model", _benchmark_item()
    )
    # Same item through the demonstration path.
    demo_preds = run_inference_with_demonstrations(
        "stub/model", _benchmark_item(), demos
    )

    assert baseline_preds == {"item-1": "(A)"}
    assert demo_preds == {"item-1": "(A)"}
    baseline_q, demo_q = instances[0].questions[0], instances[1].questions[0]
    # The only delta vs the real zero-shot prompt is the prepended block.
    assert demo_q.endswith(baseline_q)
    assert demo_q == build_incontext_prompt(
        "Which object is closer to the camera?", ["the cup", "the book"], demos
    )
    assert real_cls is not _Capturing  # sanity: patch was scoped


def test_run_inference_with_demonstrations_accepts_injected_vlm():
    stub = _StubVLM("stub/model")
    item = _benchmark_item()[0]
    preds = run_inference_with_demonstrations(
        "stub/model", [item], [], vlm=stub
    )
    # Empty demonstrations -> the stub saw the plain MCQ prompt.
    assert preds == {"item-1": "(A)"}
    assert stub.questions == [
        "Which object is closer to the camera?\n"
        "(A) the cup\n(B) the book\nAnswer with the letter only."
    ]
    # Imageless items mirror run_inference_on_benchmark: empty prediction.
    assert run_inference_with_demonstrations(
        "stub/model", [{"id": "no-img", "question": "q?", "images": []}],
        [], vlm=stub,
    ) == {"no-img": ""}


# --- demo pool from an OpenSpaces-style messages row --------------------------

def test_pool_records_from_messages_via_iter_qa_pairs():
    row = {"messages": [
        {"role": "user", "content": "How far is the chair from the desk?"},
        {"role": "assistant",
         "content": "The chair is beside the desk, about 1 foot away, "
                    "therefore the answer is 1 foot."},
    ]}
    pool = [
        {"question": question, "candidates": response, "answer": "1 foot"}
        for question, response in iter_qa_pairs(row["messages"])
    ]
    demos = select_demonstrations(pool, k=1)
    assert len(demos) == 1
    assert demos[0].final_answer == ("number", 30.5)  # 1 foot -> 30.48 cm


# --- diagnostics ---------------------------------------------------------------

def test_letter_bias_and_unusable_rate():
    uniform = {"a": "(A)", "b": "(B)"}
    skewed = {"a": "(A)", "b": "A", "c": "Answer: A"}
    assert letter_distribution(uniform) == {"A": 1, "B": 1}
    assert answer_letter_bias(uniform) == 0.5
    assert answer_letter_bias(skewed) == 1.0
    assert unusable_rate(uniform) == 0.0
    # Empty or letter-free forced-choice responses are unusable.
    assert unusable_rate({"a": "", "b": "the cup", "c": "(B)"}) == 2 / 3
    summary = summarize_predictions(skewed)
    assert summary["n"] == 3
    assert summary["answer_letter_bias"] == 1.0
    assert summary["unusable_rate"] == 0.0
    text = format_prediction_summary("with demos", summary)
    assert "with demos (3 predictions)" in text and "A:3" in text
