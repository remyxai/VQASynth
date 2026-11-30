# Camera-Object Relation QA

Augments the spatial-VQA prompt stage with the three camera-object relation
question families from [Ultimate3D](https://arxiv.org/abs/2611.24795)
(He et al.): **object orientation**, **camera viewpoint**, and **camera
shots** — the relations MLLMs are shown to systematically fail. Each object
that survives confidence gating gets up to three multiple-choice prompts in
the paper's style (all options listed in shuffled order, lettered answer that
also states the numeric ground truth, e.g. *"The motorcycle is oriented with
an azimuth of 181.5 degrees."*).

This is an **adapted port**: the paper's Q&A taxonomy and ground-truth
bucketing rules are kept; the ground truth is derived from VQASynth's
estimated geometry rather than rendered camera metadata. The paper's image
side (3D-asset rendering + ControlNet photorealism) is out of scope — the
pipeline already has images and geometry.

## Paper mapping

| Paper (Sec. 3.4) | VQASynth signal | Rule |
|---|---|---|
| orientation angle φ, 8 bins of 45° | `orientation[i]["azimuth"]` (Orient-Anything) | `front … front right`, CCW from front; gated by the head's in-distribution `confidence` |
| viewpoint angle θ, 3 bands | `orientation[i]["polar"]` | `top` / `horizontal` / `bottom` at a ±15° band edge |
| camera-object distance D, 3 shots | per-object point cloud, camera at origin | `close-up` < 1.25 ≤ `medium-shot` < 3.0 ≤ `long-shot`, D in object-size units (largest AABB extent) |

## Usage

```bash
python -m experiments.camera_relation_qa.run \
    --output_dir ./dataset_cache \
    --source_repo_id <user>/dataset_with_orientation \
    --target_repo_name <user>/dataset_camera_relations \
    --images image
```

The source dataset must have been through the orientation stage
(`orientation` column) and the prompt stage (`prompts` / `messages`
columns). The logic lives in `vqasynth.camera_relations` (pure numpy) and
the per-example merge in `experiments.augment_with_camera_relations`, which
appends to the existing prompt/message columns like one more
`PromptGenerator` category. Unit tests: `pytest tests/test_camera_relations.py`.

## Assumptions & scoping decisions

- **Azimuth frame** — Orient-Anything's azimuth is treated as the CCW
  heading of the object's facing direction with 0° = facing the camera (per
  its render demo), so 90° reads as "left". The paper quotes its own
  annotations in the ImageNet3D spherical frame instead (azimuth 181.5° =
  "facing Front"); `bucket_object_orientation(..., front_azimuth=180)`
  relocates the front bin for labels in that frame, and reversing
  `ORIENTATION_LABELS` flips the chirality if a deployment is mirrored.
- **Viewpoint band edge** — the paper says π/3 bands in Sec. 3.4 but ships
  ±15° edges (its Appendix 17: "16° of elevation is Top, 14° is
  Horizontal"). The default follows the shipped labels; pass
  `elevation_threshold` to change it.
- **Shot questions need the raw camera frame** — a canonicalized point cloud
  lives in a floor-aligned world frame whose camera position is not
  recoverable from the stored columns, so shots are only generated when
  `is_canonicalized` is falsy (the same gate `PromptGenerator` uses for
  floor-relative predicates). Deriving shots from image framing — the
  paper's own real-image fallback — is left as future work.
- **Roll is ignored** — the paper constrains camera roll to zero, so the
  `rotation` field is unused for QAs.
