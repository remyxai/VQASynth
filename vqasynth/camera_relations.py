"""Camera-object relation VQA generation.

Adapted from Ultimate3D (He et al., arXiv:2611.24795), which shows MLLMs
systematically fail three camera-object relation tasks — object orientation,
camera viewpoint, camera shots — and fixes them with targeted
visual-instruction data. This module ports the paper's Q&A taxonomy and
ground-truth bucketing rules (Sec. 3.4), deriving ground truth from
VQASynth's estimated geometry instead of the paper's renderer metadata:

- orientation phi: eight 45-degree azimuth bins. Substitution: render camera
  -> the per-object azimuth the orientation stage already writes
  (Orient-Anything), gated by that head's in-distribution confidence.
- viewpoint theta: top/horizontal/bottom bands of camera elevation.
  Substitution: renderer elevation -> the Orient-Anything polar angle (same
  constrained relative pose). The paper says pi/3 bands in Sec. 3.4 but ships
  +/-15-degree edges (its Appendix 17); the default follows the shipped labels.
- camera shot D: close-up (< 1.25 object sizes) / medium-shot (< 3.0) /
  long-shot, one "object size" = largest AABB extent. Substitution: the
  per-object fused point cloud with the camera at the origin — which only
  holds when scene canonicalization did NOT fire, so shots are skipped for
  canonicalized scenes (the gate ``PromptGenerator`` uses for floor-relative
  predicates).

The paper's rendering + diffusion image pipeline and benchmark are out of
scope; see experiments/camera_relation_qa/README.md for the full mapping,
convention knobs (azimuth frame/chirality), and scoping decisions.

Pure numpy + stdlib: importable without torch/open3d/vggt (same split as
``vqasynth.prompt_templates``).
"""
from __future__ import annotations

import random

import numpy as np

# Paper Sec. 3.4, listed CCW from front (phi = 0).
ORIENTATION_LABELS = (
    "front", "front left", "left", "back left",
    "back", "back right", "right", "front right",
)
VIEWPOINT_LABELS = ("top", "horizontal", "bottom")
SHOT_LABELS = ("close-up", "medium-shot", "long-shot")

# Paper Sec. 3.4 cutoffs for D = camera-object distance / object size.
CLOSE_UP_MAX = 1.25
MEDIUM_SHOT_MAX = 3.0

# Camera elevation band edge for top/bottom (see module docstring).
DEFAULT_ELEVATION_THRESHOLD = 15.0
# Orient-Anything in-distribution confidence below which we trust neither
# the azimuth nor the polar estimate (paper GT is exact; ours is not, so the
# confidence head is what keeps mislabeled QAs out of the dataset).
DEFAULT_CONFIDENCE_THRESHOLD = 0.5

DEFAULT_MAX_PROMPTS = 5

_ORIENTATION_QUESTIONS = (
    "From the camera's perspective, which direction is the {obj} facing?",
    "Which direction is the {obj} facing in the image?",
)
_VIEWPOINT_QUESTIONS = (
    "What is the elevation viewpoint of the image with respect to the {obj}?",
    "From which elevation viewpoint was the {obj} photographed?",
)
_SHOT_QUESTIONS = (
    "Which camera shot type is the image of the {obj}?",
    "How would you describe the framing of the {obj} in the photo?",
)


def bucket_object_orientation(azimuth, front_azimuth=0.0):
    """Map an azimuth in degrees to one of the eight ``ORIENTATION_LABELS``.

    ``front_azimuth`` is the heading at which the object's front points at
    the camera. Defaults to 0 (Orient-Anything's convention per its render
    demo). The Ultimate3D paper quotes its own annotations in the
    ImageNet3D spherical frame instead (azimuth 181.5 = "facing Front");
    pass ``front_azimuth=180`` for labels in that frame.
    """
    offset = (float(azimuth) - front_azimuth) % 360.0
    return ORIENTATION_LABELS[int((offset + 22.5) // 45) % 8]


def bucket_camera_viewpoint(polar, elevation_threshold=DEFAULT_ELEVATION_THRESHOLD):
    """Map a camera elevation in degrees to top/horizontal/bottom."""
    if polar >= elevation_threshold:
        return "top"
    if polar <= -elevation_threshold:
        return "bottom"
    return "horizontal"


def bucket_camera_shot(distance_over_size):
    """Map D (camera-object distance in object sizes) to a shot label."""
    if distance_over_size >= MEDIUM_SHOT_MAX:
        return "long-shot"
    if distance_over_size >= CLOSE_UP_MAX:
        return "medium-shot"
    return "close-up"


def camera_object_distance_over_size(points):
    """D from an ``(N, 3)`` per-object cloud (or open3d point cloud).

    The camera sits at the origin; D is the centroid norm divided by the
    largest axis-aligned bounding-box extent, the paper's object size.
    Returns ``None`` for degenerate clouds (empty / single point / zero
    extent) rather than a nonsense ratio.
    """
    points = _as_points(points)
    if points is None or len(points) < 2:
        return None
    extent = points.max(axis=0) - points.min(axis=0)
    size = float(extent.max())
    if size <= 0.0:
        return None
    centroid = points.mean(axis=0)
    return float(np.linalg.norm(centroid) / size)


def _as_points(cloud):
    """Coerce a per-object cloud (path / open3d / array-like) to (N, 3)."""
    if cloud is None:
        return None
    if isinstance(cloud, str):
        # The dataset column stores per-object clouds as .pcd paths. Read
        # them with open3d directly rather than scene_fusion's
        # restore_pointclouds, whose module drags in the vggt chain; a host
        # without open3d simply gets no shot questions.
        try:
            import open3d as o3d
        except ImportError:
            return None
        cloud = o3d.io.read_point_cloud(cloud)
    points = getattr(cloud, "points", cloud)
    try:
        points = np.asarray(points, dtype=float)
    except (TypeError, ValueError):
        return None
    if points.size == 0 or points.ndim != 2 or points.shape[1] != 3:
        return None
    return points


def _is_canonicalized(value):
    # ``[False]``/``[None]`` lists are truthy as lists, so the flag has to be
    # reduced over the batched form the fusion stage writes.
    if isinstance(value, (list, tuple)):
        return any(bool(v) for v in value)
    return bool(value)


def _multiple_choice(question, labels, answer, rng):
    """Build one paper-style MC prompt: shuffled options, lettered answer."""
    options = list(labels)
    rng.shuffle(options)
    letter = chr(ord("a") + options.index(answer))
    option_str = " ".join(
        "({}) {}".format(chr(ord("a") + i), label) for i, label in enumerate(options)
    )
    return "{} Options: {} Answer: ({}) {}.".format(question, option_str, letter, answer)


class CameraRelationGenerator:
    """Generates camera-object relation prompts for one pipeline example.

    Mirrors the ``PromptGenerator`` contract (``run`` -> prompt strings of the
    form ``question + " Answer: " + answer``, ``create_messages_from_prompts``
    -> message dicts, ``apply_transform`` -> ``datasets.map``-shaped dict) so
    the output composes with the existing prompt-stage columns unchanged.
    """

    def __init__(
        self,
        seed=None,
        confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
        elevation_threshold=DEFAULT_ELEVATION_THRESHOLD,
        max_prompts=DEFAULT_MAX_PROMPTS,
    ):
        self.rng = random.Random(seed)
        self.confidence_threshold = confidence_threshold
        self.elevation_threshold = elevation_threshold
        self.max_prompts = max_prompts

    def run(self, captions, orientation, pointclouds=None, is_canonicalized=None):
        """Build up to three camera-object relation prompts per object.

        Args match the pipeline columns: ``captions`` (per-object strings),
        ``orientation`` (per-object dicts as written by
        ``vqasynth.orientation.OrientationEstimator.apply_transform``),
        ``pointclouds`` (per-object clouds), ``is_canonicalized`` (fusion flag).
        """
        prompts = []
        clouds = self._align_pointclouds(pointclouds, captions, is_canonicalized)
        for idx, (caption, estimate) in enumerate(zip(captions, orientation)):
            obj = str(caption).strip().rstrip(".")
            if not obj:
                continue
            if isinstance(estimate, dict) and all(
                k in estimate for k in ("azimuth", "polar", "confidence")
            ):
                conf = float(estimate["confidence"])
                if conf >= self.confidence_threshold:
                    azimuth = float(estimate["azimuth"])
                    polar = float(estimate["polar"])
                    prompts.append(self._ask(
                        obj, _ORIENTATION_QUESTIONS, ORIENTATION_LABELS,
                        bucket_object_orientation(azimuth),
                        "The {} is oriented with an azimuth of {:.1f} degrees.".format(obj, azimuth),
                    ))
                    prompts.append(self._ask(
                        obj, _VIEWPOINT_QUESTIONS, VIEWPOINT_LABELS,
                        bucket_camera_viewpoint(polar, self.elevation_threshold),
                        "The camera sits at an elevation of {:.1f} degrees relative to the {}.".format(polar, obj),
                    ))
            if clouds is not None:
                distance = camera_object_distance_over_size(clouds[idx])
                if distance is not None:
                    prompts.append(self._ask(
                        obj, _SHOT_QUESTIONS, SHOT_LABELS,
                        bucket_camera_shot(distance),
                        "The camera-object distance is about {:.2f} times the size of the {}.".format(distance, obj),
                    ))
        self.rng.shuffle(prompts)
        return prompts

    def apply_transform(self, example):
        """``datasets.map`` transform adding camera-relation prompt columns."""
        try:
            prompts = self.run(
                example["captions"],
                example["orientation"],
                example.get("pointclouds"),
                example.get("is_canonicalized"),
            )[: self.max_prompts]
            return {
                "camera_relation_prompts": prompts,
                "camera_relation_messages": self.create_messages_from_prompts(prompts),
            }
        except Exception as e:
            print("Error generating camera-object relation prompts, skipping: {}".format(e))
            return {"camera_relation_prompts": [], "camera_relation_messages": []}

    def create_messages_from_prompts(self, prompts, include_image=True):
        """Format-identical to ``PromptGenerator.create_messages_from_prompts``.

        The image content item rides only on the first prompt; pass
        ``include_image=False`` when appending to messages that already carry
        the image on their first user turn.
        """
        messages = []
        for prompt in prompts:
            if " Answer: " not in prompt:
                continue
            question, answer = prompt.split(" Answer: ", 1)
            content = [{"index": None, "text": question.strip(), "type": "text"}]
            if include_image:
                content.insert(0, {"index": 0, "text": None, "type": "image"})
                include_image = False
            messages.append({"content": content, "role": "user"})
            messages.append({
                "content": [{"index": None, "text": answer.strip(), "type": "text"}],
                "role": "assistant",
            })
        return messages

    def _align_pointclouds(self, pointclouds, captions, is_canonicalized):
        """Per-object clouds usable for shot estimation, else ``None``.

        Shot questions need the camera at the origin, which only holds for
        non-canonicalized clouds; and clouds are only index-aligned with
        captions when the fusion stage emitted one per mask.
        """
        if pointclouds is None or _is_canonicalized(is_canonicalized):
            return None
        if isinstance(pointclouds, (list, tuple)) and len(pointclouds) != len(captions):
            return None
        return pointclouds

    def _ask(self, obj, templates, labels, answer, justification):
        question = self.rng.choice(templates).format(obj=obj)
        return "{} {}".format(
            _multiple_choice(question, labels, answer, self.rng), justification
        )
