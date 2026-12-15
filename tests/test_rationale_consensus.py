"""Structural tests for vqasynth.rationale_consensus.

Verifies the SCoRE-adapted selection layer (arXiv:2612.07901): usability
filtering, ground-truth agreement, majority-consensus tie-breaks, and
in-context demonstration pooling — hand-computed small examples, no CUDA, no
model download, no network. Mirrors the dependency-free style of
``tests/test_visual_credit.py``.

Integration with the PRE-EXISTING ``vqasynth.r1_reasoning`` stage (the
single-shot rationale generator this selection layer upgrades) is asserted
directly: ``R1Reasoner`` is driven through a fake OpenAI-compatible client so
the consensus path — sampling K traces under the stage's own prompt contract
and returning the best-grounded one — runs end-to-end, including the
``apply_transform`` dataset-map entry point. ``vqasynth.r1_reasoning`` is not
created by this PR, so those tests exercise real integrated behavior rather
than self-testing the new file.
"""
from __future__ import annotations

from types import SimpleNamespace

from PIL import Image

from vqasynth.r1_reasoning import R1Reasoner
from vqasynth.rationale_consensus import (
    build_demonstration_pool,
    extract_answer,
    format_demonstration,
    has_reasoning,
    is_usable,
    normalize_answer,
    select_rationale,
)


def _trace(answer, think="Let me work through the scene."):
    """A sample shaped like the r1 reasoning stage's mandated output format."""
    return f"<think>{think}</think> Working it out... <answer>{answer}</answer>"


def _fake_client(responses):
    """Stand-in for the OpenAI client that pops canned trace contents."""
    stub = SimpleNamespace(responses=list(responses), calls=[])

    def create(**kwargs):
        stub.calls.append(kwargs)
        message = SimpleNamespace(content=stub.responses.pop(0))
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    stub.create = create
    return SimpleNamespace(chat=SimpleNamespace(completions=stub))


def _reasoner(num_samples=1, responses=()):
    reasoner = R1Reasoner(
        api_key="test-key",
        model="test-model",
        image_column="image",
        text_column="messages",
        num_samples=num_samples,
    )
    reasoner.client = _fake_client(responses)
    return reasoner


# --- answer extraction and normalization --------------------------------------

def test_extract_answer_takes_final_block():
    trace = "<think>hmm</think> <answer>2 feet</answer> then <answer>3 feet</answer>"
    assert extract_answer(trace) == "3 feet"


def test_extract_answer_missing_or_empty():
    assert extract_answer("no tags at all") is None
    assert extract_answer("<think>only reasoning</think>") is None
    assert extract_answer("<answer>   </answer>") is None
    assert extract_answer("") is None


def test_is_usable_requires_think_and_answer():
    assert is_usable(_trace("2 feet")) is True
    assert is_usable("<answer>2 feet</answer>") is False  # no reasoning
    assert is_usable("<think></think><answer>2 feet</answer>") is False
    assert is_usable("<think>only reasoning</think>") is False
    assert has_reasoning("<think>only reasoning</think>") is True
    assert has_reasoning("<answer>2 feet</answer>") is False


def test_normalize_answer_equivalence_classes():
    assert normalize_answer("2.5 Meters.") == normalize_answer("2.5m")
    assert normalize_answer("1.50 feet") == normalize_answer("1.5 ft")
    assert normalize_answer("2,000 mm") == normalize_answer("2000 millimeters")
    assert normalize_answer("The cup is on the left.") == normalize_answer("cup is on left")
    assert normalize_answer("10-15 meters") == normalize_answer("10–15 meters")
    assert normalize_answer("Yes.") == normalize_answer("yes")
    assert normalize_answer("2 feet") != normalize_answer("3 feet")


# --- selection ----------------------------------------------------------------

def test_select_prefers_ground_truth_agreement():
    wrong = _trace("3 feet")
    right = _trace("2 feet")
    selection = select_rationale([wrong, right], "2 feet")
    assert selection.rationale == right
    assert selection.agrees is True
    assert selection.selected is True
    assert (selection.usable, selection.total) == (2, 2)


def test_select_tiebreak_by_majority_consensus():
    # No candidate matches the ground truth -> the modal answer wins,
    # earliest sample among the modal ones.
    left_a = _trace("left")
    right = _trace("right")
    left_b = _trace("left")
    selection = select_rationale([left_a, right, left_b], "behind")
    assert selection.rationale == left_a
    assert selection.agrees is False
    assert selection.votes == 2


def test_select_prefers_usable_over_earlier_unusable():
    unusable = "I think it is about two feet away."  # no think/answer tags
    usable = _trace("2 feet")
    selection = select_rationale([unusable, usable], "2 feet")
    assert selection.rationale == usable
    assert selection.usable == 1


def test_select_all_unusable_falls_back_to_first_raw_candidate():
    selection = select_rationale(["raw one", "raw two"], "2 feet")
    assert selection.rationale == "raw one"
    assert selection.fallback is True
    assert selection.selected is False
    assert selection.answer is None


def test_select_empty_candidates():
    selection = select_rationale([], "2 feet")
    assert selection.rationale is None
    assert selection.fallback is False


# --- demonstration pool --------------------------------------------------------

def test_format_demonstration():
    assert format_demonstration("How far?  ", _trace("2 feet")) == (
        "Q: How far?\nA: <think>Let me work through the scene.</think> "
        "Working it out... <answer>2 feet</answer>"
    )


def test_build_demonstration_pool_filters_and_formats():
    good = (_trace("2 feet"), select_rationale([_trace("2 feet")], "2 feet"))
    bad = (_trace("3 feet"), select_rationale([_trace("3 feet")], "2 feet"))
    pool = build_demonstration_pool([("q1", good[1]), ("q2", bad[1])])
    assert len(pool) == 1
    assert pool[0]["question"] == "q1"
    assert pool[0]["demonstration"].startswith("Q: q1\nA: <think>")
    assert pool[0]["agrees"] is True
    # Label-free setting keeps both, capped by limit.
    relaxed = build_demonstration_pool(
        [("q1", good[1]), ("q2", bad[1])], require_agreement=False, limit=1
    )
    assert [record["question"] for record in relaxed] == ["q1"]


# --- integration with the pre-existing r1 reasoning stage ---------------------

def test_r1_reasoner_default_remains_single_shot():
    reasoner = _reasoner(responses=[_trace("2 feet")])
    result = reasoner.run("How far is the chair from the desk?", "2 feet", Image.new("RGB", (4, 4)))
    assert result == _trace("2 feet")
    calls = reasoner.client.chat.completions.calls
    assert len(calls) == 1
    assert "temperature" not in calls[0]  # legacy call signature untouched
    assert reasoner.last_selection.agrees is True


def test_r1_reasoner_consensus_returns_best_grounded_trace():
    responses = [_trace("3 feet"), _trace("2 feet"), _trace("2 feet")]
    reasoner = _reasoner(num_samples=3, responses=responses)
    result = reasoner.run("How far is the chair from the desk?", "2 feet", Image.new("RGB", (4, 4)))
    assert result == _trace("2 feet")

    calls = reasoner.client.chat.completions.calls
    assert len(calls) == 3
    assert all(call["temperature"] == 0.7 for call in calls)
    # Every sample is drawn under the stage's own prompt contract: same
    # messages, carrying the QA pair, the image, and the mandated
    # <think>/<answer> format the selection layer parses.
    assert [call["messages"] for call in calls] == [calls[0]["messages"]] * 3
    payload = calls[0]["messages"][0]["content"][0]["text"]
    assert "Question: How far is the chair from the desk? Answer: 2 feet" in payload
    assert "inside of <think> tokens" in payload
    assert calls[0]["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")

    selection = reasoner.last_selection
    assert (selection.agrees, selection.votes, selection.usable, selection.total) == (True, 2, 3, 3)


def test_r1_reasoner_consensus_survives_all_unusable_samples():
    reasoner = _reasoner(num_samples=2, responses=["no tags", "still no tags"])
    result = reasoner.run("How far?", "2 feet", Image.new("RGB", (4, 4)))
    assert result == "no tags"  # keeps the stage's str contract
    assert reasoner.last_selection.fallback is True


def test_r1_reasoner_apply_transform_wires_consensus():
    responses = [_trace("3 feet"), _trace("2 feet"), _trace("2 feet")]
    reasoner = _reasoner(num_samples=3, responses=responses)
    examples = {
        "image": Image.new("RGB", (4, 4)),
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "How far is the chair from the desk?"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "2 feet"}]},
        ],
    }
    transformed = reasoner.apply_transform(examples)
    assert transformed["output"] == _trace("2 feet")
    assert transformed["reasoning"] == "on"
    assert transformed["input"].endswith("<|start_header_id|>assistant<|end_header_id|>")


def test_selection_report_round_trips_into_demonstration_pool():
    # The audit surface the experiments wiring consumes: last_selection from
    # the stage feeds build_demonstration_pool directly.
    reasoner = _reasoner(num_samples=2, responses=[_trace("2 feet"), _trace("2 feet")])
    question = "How far is the chair from the desk?"
    reasoner.run(question, "2 feet", Image.new("RGB", (4, 4)))
    pool = build_demonstration_pool([(question, reasoner.last_selection)])
    assert len(pool) == 1
    assert pool[0]["answer"] == normalize_answer("2 feet")
