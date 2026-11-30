"""Runnable camera-object relation QA augmentation over a prompt-stage dataset.

End-to-end wiring of ``vqasynth.camera_relations``: given a dataset that has
been through the orientation stage (it carries ``captions``, ``pointclouds``,
``is_canonicalized``, and the ``orientation`` column that
``vqasynth.orientation.OrientationEstimator.apply_transform`` writes), append
Ultimate3D-style object-orientation / camera-viewpoint / camera-shot
questions to the ``prompts`` and ``messages`` columns the prompt stage
already produced.

This script only owns I/O (same split as ``docker/prompt_stage/
process_prompts.py``, whose main() flow it mirrors); the bucketing, gating,
and QA formatting live in the unit-tested ``vqasynth.camera_relations``, and
the per-example merge in ``experiments.augment_with_camera_relations``.

Usage
-----
::

    python -m experiments.camera_relation_qa.run \
        --output_dir ./dataset_cache \
        --source_repo_id <user>/dataset_with_orientation \
        --target_repo_name <user>/dataset_camera_relations \
        --images image
"""
from __future__ import annotations

import argparse

from experiments import augment_with_camera_relations


def main(output_dir, source_repo_id, target_repo_name, images,
         confidence_threshold, seed):
    # Heavy imports stay inside main() so --help (and importing this module
    # from tests) works without datasets/torch installed — same doctrine as
    # experiments/nooa_agent/tools/*.
    from vqasynth.datasets import Dataloader

    dataloader = Dataloader(output_dir)
    dataset = dataloader.load_dataset(source_repo_id)

    for col in ("camera_relation_prompts", "camera_relation_messages"):
        if col in dataset.column_names:
            dataset = dataset.remove_columns(col)

    dataset = dataset.map(
        lambda example: augment_with_camera_relations(
            example, confidence_threshold=confidence_threshold, seed=seed
        ),
        batched=False,
    )

    dataloader.save_to_disk(dataset)
    dataloader.push_to_hub(dataset, "{}_full".format(target_repo_name))

    final_dataset = dataset.select_columns([images, "messages"])
    dataloader.push_to_hub(final_dataset, target_repo_name)

    print("Augmented dataset with camera-object relation prompts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Append camera-object relation VQA to a prompt-stage dataset",
        add_help=True,
    )
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Path to local dataset cache")
    parser.add_argument("--source_repo_id", type=str, required=True,
                        help="Source huggingface dataset repo id (post orientation stage)")
    parser.add_argument("--target_repo_name", type=str, required=True,
                        help="Target huggingface dataset repo id")
    parser.add_argument("--images", type=str, required=True,
                        help="Column containing PIL.Image images")
    parser.add_argument("--confidence_threshold", type=float, default=0.5,
                        help="Min Orient-Anything in-distribution confidence to keep a QA")
    parser.add_argument("--seed", type=int, default=None,
                        help="Optional RNG seed for reproducible option shuffles")
    args = parser.parse_args()

    main(args.output_dir, args.source_repo_id, args.target_repo_name, args.images,
         args.confidence_threshold, args.seed)
