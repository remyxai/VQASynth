"""Experiments built on the vqasynth pipeline.

Kept import-light (numpy-level vqasynth modules only) so ``import
experiments`` — and every ``experiments.*`` subpackage — stays cheap on hosts
without torch/open3d/vggt; heavy imports belong inside the subprojects.

``augment_with_camera_relations`` is the wiring point for the camera-object
relation question family (vqasynth.camera_relations, adapted from Ultimate3D,
arXiv:2611.24795): it plays the role of one more PromptGenerator category,
appending those prompts to the columns the prompt stage already produced
instead of modifying vqasynth/prompts.py, whose column set does not include
the orientation signal the family consumes.
"""
from __future__ import annotations

from vqasynth.camera_relations import CameraRelationGenerator

__all__ = ["CameraRelationGenerator", "augment_with_camera_relations"]


def augment_with_camera_relations(
    example,
    max_prompts=5,
    confidence_threshold=0.5,
    seed=None,
):
    """Append camera-object relation prompts to a prompt-stage example.

    Extends ``example["prompts"]`` / ``example["messages"]`` (as written by
    ``vqasynth.prompts.PromptGenerator.apply_transform``) with object
    orientation, camera viewpoint, and camera shot questions derived from the
    ``orientation`` column (orientation stage) and the per-object point
    clouds. ``datasets.map``-shaped: returns only the updated columns.
    """
    generator = CameraRelationGenerator(
        seed=seed, confidence_threshold=confidence_threshold
    )
    camera_prompts = generator.run(
        example["captions"],
        example["orientation"],
        example.get("pointclouds"),
        example.get("is_canonicalized"),
    )[:max_prompts]
    prompts = list(example.get("prompts") or []) + camera_prompts
    # The image content item already rides on the first existing message, if
    # any; only a message list that is still empty needs it on the new first.
    messages = list(example.get("messages") or []) + generator.create_messages_from_prompts(
        camera_prompts, include_image=not example.get("messages")
    )
    return {"prompts": prompts, "messages": messages}
