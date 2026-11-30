"""Structural tests for vqasynth.camera_relations.

Verifies the camera-object relation Q&A families (adapted from Ultimate3D,
arXiv:2611.24795) against hand-computed small examples — no CUDA, no model
download, no open3d. Mirrors the dependency-free style of
tests/test_visual_credit.py.

Integration with PRE-EXISTING modules is asserted directly rather than
self-testing the new file:

- ``vqasynth.orientation.decode_angles`` (the orientation-stage column
  writer) must feed the bucketing: logits decoded through it are bucketed,
  so the QA ground truth provably rides the pipeline's own signal.
- ``vqasynth.prompt_templates`` (the existing question vocabulary) must not
  already cover the new families — the change is additive.
- ``experiments.augment_with_camera_relations`` (the wiring call site this
  PR edits into the experiments package) must append to prompt-stage
  examples in the exact message schema ``vqasynth.prompts`` documents.
"""
from __future__ import annotations

import re

import numpy as np
import pytest

import experiments  # pre-existing package — the wiring call site
from vqasynth import prompt_templates  # pre-existing module — question vocabulary
from vqasynth.camera_relations import (
    CLOSE_UP_MAX,
    MEDIUM_SHOT_MAX,
    ORIENTATION_LABELS,
    SHOT_LABELS,
    VIEWPOINT_LABELS,
    CameraRelationGenerator,
    bucket_camera_shot,
    bucket_camera_viewpoint,
    bucket_object_orientation,
    camera_object_distance_over_size,
)
from vqasynth.orientation import decode_angles  # pre-existing module — column writer

# The prompt contract vqasynth.prompts extracts with
# ``result.split(" Answer: ", 1)`` (prompts.py): one separator, non-empty
# halves, options segment of the paper's MC form "(a) front (b) front left ...".
OPTION_RE = re.compile(r"\(([a-z])\) ([a-z- ]+?)(?= \([a-h]\)|$)")
ANSWER_RE = re.compile(r"^\(([a-z])\) ([a-z- ]+)\.")


def _logits(azimuth, polar, rotation=0, confident=True):
    """One-hot Orient-Anything head layout (902 logits, see orientation.py)."""
    logits = np.zeros(902, dtype=np.float32)
    logits[int(azimuth) % 360] = 1.0
    logits[360 + int(polar) + 90] = 1.0
    logits[540 + int(rotation) + 180] = 1.0
    logits[900 if confident else 901] = 8.0
    return logits


def _cube_cloud(center, size, n=400, seed=0):
    rng = np.random.default_rng(seed)
    return np.asarray(center) + rng.uniform(-size / 2, size / 2, (n, 3))


def _parse_prompt(prompt):
    question, answer = prompt.split(" Answer: ", 1)
    assert question.strip() and answer.strip()
    options = dict(OPTION_RE.findall(question.split("Options: ", 1)[1]))
    match = ANSWER_RE.match(answer)
    assert match, answer
    return question, options, match.group(1), match.group(2)


# --- bucketing rules (paper Sec. 3.4) ----------------------------------------

@pytest.mark.parametrize("azimuth,label", [
    (0, "front"), (45, "front left"), (90, "left"), (135, "back left"),
    (180, "back"), (225, "back right"), (270, "right"), (315, "front right"),
    (22.4, "front"), (22.5, "front left"), (-10, "front"), (350, "front"),
])
def test_orientation_bucket_covers_paper_labels(azimuth, label):
    assert bucket_object_orientation(azimuth) == label
    assert set(ORIENTATION_LABELS) == {
        "front", "front left", "left", "back left",
        "back", "back right", "right", "front right",
    }


def test_orientation_bucket_in_alternate_azimuth_frame():
    # The paper's own annotations quote the ImageNet3D spherical frame
    # ("azimuth of 181.518 degree, facing Front"): front_azimuth relocates
    # the front bin without changing the label cycle.
    assert bucket_object_orientation(181.5, front_azimuth=180.0) == "front"
    assert bucket_object_orientation(315.0, front_azimuth=180.0) == "back left"
    assert bucket_object_orientation(90.0, front_azimuth=180.0) == "right"


@pytest.mark.parametrize("polar,label", [
    (0, "horizontal"), (14.9, "horizontal"), (15, "top"), (89, "top"),
    (-14.9, "horizontal"), (-15, "bottom"), (-90, "bottom"),
])
def test_viewpoint_bucket_bands(polar, label):
    assert bucket_camera_viewpoint(polar) == label


@pytest.mark.parametrize("distance,label", [
    (0.5, "close-up"), (CLOSE_UP_MAX - 0.01, "close-up"),
    (CLOSE_UP_MAX, "medium-shot"), (2.9, "medium-shot"),
    (MEDIUM_SHOT_MAX, "long-shot"), (10.0, "long-shot"),
])
def test_shot_bucket_cutoffs(distance, label):
    assert bucket_camera_shot(distance) == label


def test_distance_over_size_from_camera_frame_clouds():
    # Unit cube one unit ahead: D ~ 1 -> close-up territory, per the paper's
    # "D ~ 1 corresponds to the object spanning the full image frame".
    assert camera_object_distance_over_size(_cube_cloud((0, 0, 1), 1)) == pytest.approx(1.0, abs=0.1)
    assert camera_object_distance_over_size(_cube_cloud((0, 0, 2), 1)) == pytest.approx(2.0, abs=0.1)
    assert camera_object_distance_over_size(_cube_cloud((0, 0, 6), 2)) == pytest.approx(3.0, abs=0.1)
    assert camera_object_distance_over_size(np.zeros((1, 3))) is None
    assert camera_object_distance_over_size(np.zeros((0, 3))) is None
    assert camera_object_distance_over_size(None) is None


def test_saved_pcd_paths_still_yield_shot_questions(tmp_path):
    # The dataset column stores per-object clouds as .pcd paths, not arrays.
    o3d = pytest.importorskip("open3d")
    pcd_path = str(tmp_path / "pointcloud_img_0.pcd")
    o3d.io.write_point_cloud(pcd_path, o3d.geometry.PointCloud(
        o3d.utility.Vector3dVector(_cube_cloud((0, 0, 2), 1))))
    assert camera_object_distance_over_size(pcd_path) == pytest.approx(2.0, abs=0.1)

    prompts = CameraRelationGenerator(seed=0).run(
        ["a red motorcycle"],
        [{"azimuth": 3.0, "polar": 2.0, "rotation": 0.0, "confidence": 0.93}],
        [pcd_path],
        [False],
    )
    assert len(prompts) == 3  # all three families fire off a saved path


# --- interop with the pre-existing orientation stage --------------------------

def test_orientation_stage_logits_feed_the_bucketing():
    front = decode_angles(_logits(azimuth=3, polar=2))
    assert bucket_object_orientation(front["azimuth"]) == "front"
    assert bucket_camera_viewpoint(front["polar"]) == "horizontal"

    top_left = decode_angles(_logits(azimuth=100, polar=40))
    assert bucket_object_orientation(top_left["azimuth"]) == "left"
    assert bucket_camera_viewpoint(top_left["polar"]) == "top"

    back_below = decode_angles(_logits(azimuth=181, polar=-30))
    assert bucket_object_orientation(back_below["azimuth"]) == "back"
    assert bucket_camera_viewpoint(back_below["polar"]) == "bottom"


def test_low_confidence_head_gates_the_estimates():
    low = decode_angles(_logits(azimuth=181, polar=2, confident=False))
    assert low["confidence"] < 0.5
    assert CameraRelationGenerator(seed=0).confidence_threshold > low["confidence"]


# --- generated prompts --------------------------------------------------------

def _object0_example(**overrides):
    example = {
        "captions": ["a red motorcycle"],
        "orientation": [{"azimuth": 3.0, "polar": 2.0, "rotation": 0.0, "confidence": 0.93}],
        "pointclouds": [_cube_cloud((0, 0, 2), 1)],
        "is_canonicalized": [False],
    }
    example.update(overrides)
    return example


def test_prompts_are_paper_style_multiple_choice():
    generator = CameraRelationGenerator(seed=0)
    prompts = generator.run(**_object0_example())
    assert len(prompts) == 3
    families = {}
    for prompt in prompts:
        question, options, letter, label = _parse_prompt(prompt)
        assert letter in options
        assert options[letter] == label  # the lettered answer IS the GT label
        assert len(options) in (3, 8)
        if len(options) == 8:
            families["orientation"] = label
            assert set(options.values()) == set(ORIENTATION_LABELS)
            assert label == "front"
        elif "shot" in question.lower() or "framing" in question.lower():
            families["shot"] = label
            assert set(options.values()) == set(SHOT_LABELS)
            assert label == "medium-shot"
            assert re.search(r"about [0-9]+\.[0-9]{2} times the size", prompt)
        else:
            families["viewpoint"] = label
            assert set(options.values()) == set(VIEWPOINT_LABELS)
            assert label == "horizontal"
            assert "elevation of 2.0 degrees" in prompt
    assert set(families) == {"orientation", "viewpoint", "shot"}


def test_confidence_and_canonicalization_gating():
    gated = CameraRelationGenerator(seed=0).run(
        ["a red motorcycle", "a wooden table"],
        [{"azimuth": 3.0, "polar": 2.0, "rotation": 0.0, "confidence": 0.1}, None],
        [_cube_cloud((0, 0, 2), 1), _cube_cloud((0, 0, 8), 1)],
        [False],
    )
    # Object 0 fails the confidence gate, object 1 has no estimate at all:
    # shots still fire (geometry needs no orientation), angles do not.
    assert len(gated) == 2
    assert all("facing" not in p for p in gated)

    canonicalized = CameraRelationGenerator(seed=0).run(
        **_object0_example(is_canonicalized=True)
    )
    assert len(canonicalized) == 2  # shot family suppressed: camera moved


def test_misaligned_clouds_skip_shots_not_angles():
    prompts = CameraRelationGenerator(seed=0).run(
        ["a red motorcycle"],
        [{"azimuth": 3.0, "polar": 2.0, "rotation": 0.0, "confidence": 0.93}],
        [_cube_cloud((0, 0, 2), 1), _cube_cloud((0, 0, 3), 1)],  # wrong length
        [False],
    )
    assert len(prompts) == 2  # orientation + viewpoint only


def test_apply_transform_and_seed_determinism():
    example = _object0_example()
    first = CameraRelationGenerator(seed=7, max_prompts=2).apply_transform(example)
    second = CameraRelationGenerator(seed=7, max_prompts=2).apply_transform(example)
    assert first == second
    assert len(first["camera_relation_prompts"]) == 2  # truncated
    assert len(first["camera_relation_messages"]) == 4  # user+assistant pairs

    broken = CameraRelationGenerator(seed=0).apply_transform({"orientation": []})
    assert broken == {"camera_relation_prompts": [], "camera_relation_messages": []}


def test_existing_template_families_do_not_cover_camera_relations():
    vocabulary = " ".join(
        s for v in vars(prompt_templates).values() if isinstance(v, list)
        for s in v if isinstance(s, str)
    ).lower()
    for term in ("viewpoint", "facing", "direction", "orientation",
                 "close-up", "medium-shot", "long-shot"):
        assert term not in vocabulary  # additive coverage, no duplicates


# --- the wiring call site (experiments/__init__.py) ---------------------------

def _schema_ok(messages):
    for message in messages:
        assert set(message) == {"role", "content"}
        assert message["role"] in ("user", "assistant")
        for item in message["content"]:
            assert set(item) == {"index", "text", "type"}


def test_wiring_appends_to_a_prompt_stage_example():
    example = _object0_example(
        prompts=["Is the mug to the left of the kettle? Answer: Yes, the mug is to the left of the kettle."],
        messages=[
            {"content": [{"index": 0, "text": None, "type": "image"},
                         {"index": None, "text": "Is the mug to the left of the kettle?", "type": "text"}],
             "role": "user"},
            {"content": [{"index": None, "text": "Yes, the mug is to the left of the kettle.", "type": "text"}],
             "role": "assistant"},
        ],
    )
    out = experiments.augment_with_camera_relations(example, seed=0)
    assert set(out) == {"prompts", "messages"}
    assert len(out["prompts"]) == len(example["prompts"]) + 3
    assert out["prompts"][:1] == example["prompts"]
    new_messages = out["messages"][len(example["messages"]):]
    assert len(new_messages) == 6
    _schema_ok(out["messages"])
    # The image already rides the first existing message; appended turns are
    # text-only, exactly like PromptGenerator's non-first prompts.
    assert all(item["type"] == "text" and item["index"] is None
               for m in new_messages for item in m["content"])


def test_wiring_on_example_without_messages_puts_image_first():
    out = experiments.augment_with_camera_relations(_object0_example(), seed=0)
    _schema_ok(out["messages"])
    first = out["messages"][0]
    assert first["role"] == "user"
    assert first["content"][0] == {"index": 0, "text": None, "type": "image"}
    assert out["messages"][1]["role"] == "assistant"
    for message in out["messages"][2:]:
        assert all(item["type"] == "text" for item in message["content"])


def test_wiring_respects_max_prompts():
    out = experiments.augment_with_camera_relations(_object0_example(), max_prompts=1, seed=0)
    assert len(out["prompts"]) == 1
    assert len(out["messages"]) == 2
