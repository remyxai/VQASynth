# In-Context Demonstrations — do synthetic traces help at inference time?

**Status:** experimental. Runnable wiring of `vqasynth.incontext`: select
consensus-validated worked examples from a VQASynth-produced dataset, prepend
them to benchmark prompts at inference time, and score through the unchanged
`BenchmarkRunner` path the eval stage already uses. `--with_baseline` runs the
zero-shot condition in the same process, so the report directly answers the
question the multi-benchmark evaluation stage can't: **does VQASynth synthetic
data improve real-image reasoning without fine-tuning at all?**

Adapted from *Hit or Miss? Synthetic In-Context Demonstrations for Spatial
Reasoning in Vision-Language Models*
([arXiv:2612.07901](https://arxiv.org/abs/2612.07901)) — the SCoRE recipe. The
pure selection/prompt/diagnostics logic lives in `vqasynth.incontext` and is
unit-tested in `tests/test_incontext.py`; this package only owns I/O (demo-pool
reading, HF dataset loading via `vqasynth.datasets`, report writing). Final-answer
extraction reuses the existing extractors in `vqasynth.evaluation`, so consensus
votes agree with how the benchmarks are scored. No changes to the `vqasynth/`
core.

## What this is (and isn't)

This is an **adapted port** of the paper's core mechanism, not a reproduction
of its experiments:

- **Kept at full fidelity** — consensus-based rationale extraction (per-task
  ground-truth-agreement filter, label-free majority vote over extracted final
  answers, structure-scored tie-break), worked examples prepended ahead of the
  benchmark question, and the beyond-accuracy diagnostics (answer-letter bias,
  unusable-response rate).
- **Substituted** — the paper samples K CoT trajectories per task from the eval
  VLM; here the candidates are the rationale traces a VQASynth dataset already
  carries (the r1_reasoning output; K=1 unless a `candidates` list is given),
  leaning on the paper's ablation that the simplest synthetic source suffices.
  The paper's EmbSpatial-Bench / SpatialMQA suites become this repo's benchmark
  loaders (SpatialScore, OmniSpatial, SpaCE-10, MindCube).
- **Out of scope** — the paper's answer-stability-across-samples metric (needs
  repeated stochastic sampling; `VLMInference.predict` decodes greedily) and its
  fine-tuned-model comparisons.

## Prerequisites

- **Python 3.10+**, `vqasynth` installed (`pip install -e .` from the repo root)
- A GPU (or long patience) for the `run` subcommand — it loads the eval VLM via
  `vqasynth.inference.VLMInference`, the same path as `docker/eval_stage`

## 1. Select demonstrations

From a HuggingFace VQASynth reasoning dataset (questions/traces read from the
`messages` column via `vqasynth.judge_dataset.iter_qa_pairs`):

```bash
python -m experiments.incontext_eval.run demos \
    --dataset remyxai/SpaceThinker --messages-column messages \
    --k 1 --output demonstrations.json
```

Or from an explicit JSONL pool (`question` + `rationale` or `candidates`, plus
an optional ground-truth `answer` that enables the agreement filter):

```json
{"question": "How far is the cup from the book?",
 "candidates": ["The cup is left of the book, 30 cm away, therefore 30 cm.",
                "The cup is near the book, so the answer is 30 cm."],
 "answer": "approximately 30 centimeters"}
```

```bash
python -m experiments.incontext_eval.run demos --pool pool.jsonl \
    --k 1 --output demonstrations.json
```

Tasks where no candidate agrees with the ground truth are dropped; survivors
are ranked by structure score (grounding / projection / deduction coverage), so
`--k 1` picks the best-grounded worked example. The paper's ablation found a
single demonstration suffices.

## 2. Evaluate with (and without) demonstrations

```bash
python -m experiments.incontext_eval.run run \
    --model remyxai/SpaceThinker-Qwen2.5VL-3B --benchmark space10 \
    --demonstrations demonstrations.json --max-items 100 --with_baseline \
    --output_dir ./cache
```

Scores come from the unchanged `BenchmarkRunner.score`, so per-category /
per-subcategory / per-item breakdowns match the eval stage's
`benchmark_report.json`. The report adds `diagnostics` per benchmark
(answer-letter bias = max share held by one option letter, unusable-response
rate = letter-free or empty answers) and, with `--with_baseline`, the
zero-shot condition plus `delta` for accuracy / bias / unusable — negative
bias and unusable deltas are the paper's headline side-benefits.

### Reading the numbers

- **Accuracy delta (+demos vs zero-shot)** — the paper's main estimand; gains
  were largest for the weakest zero-shot models, and elsewhere within
  statistical uncertainty. Treat small deltas accordingly (`--max-items 0` for
  the full benchmark before believing a sign).
- **Answer-letter bias** — with the forced-choice
  `Answer with the letter only.` prompt, weaker VLMs collapse onto one letter;
  demonstrations that model an explicit reasoning-then-answer shape reduce it.
- **Unusable rate** — responses no scorer can credit; the paper recovers a
  chunk of these purely through the demonstration's format pressure.

## Testing

Structural tests for the selection, prompt construction, and diagnostics run
without CUDA or model weights (CPU-only):

```bash
pytest tests/test_incontext.py
```
