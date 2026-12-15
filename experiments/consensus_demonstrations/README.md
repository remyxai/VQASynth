# Consensus Rationale Selection

Sample `K` reasoning traces per synthetic QA pair with the r1 reasoning stage
(`vqasynth.r1_reasoning.R1Reasoner`) and keep the **best-grounded** one: the
sample whose deduced `<answer>` agrees with the constructed ground-truth
answer, breaking ties by majority consensus across samples. Unusable samples
(missing `<think>`/`<answer>` structure) never win while a usable one exists,
and a row where *no* sample is usable falls back to the raw first sample so
the stage's output contract is preserved.

Selected rationales double as worked examples — `demos` formats them into an
in-context demonstration pool for benchmark runs (zero-shot vs one-shot
comparisons).

Adapted from *Hit or Miss? Synthetic In-Context Demonstrations for Spatial
Reasoning in Vision-Language Models* (SCoRE, arXiv:2612.07901): the paper's
ground-truth-agreement / majority-consensus selection is kept at full
fidelity; its multi-model sampling is substituted with the repo's own
OpenAI-compatible client, and its benchmark evaluation is left to the
existing `pipelines/spatialvqa_eval.yaml` stage.

## Usage

```bash
# 1. Sample with consensus selection (VLM calls, maintainer-run)
python -m experiments.consensus_demonstrations.run sample \
    --qa qa.jsonl --output selected.jsonl \
    --api-key "$OPENAI_API_KEY" --model gpt-4o --num-samples 8

# 2. Build the demonstration pool (offline)
python -m experiments.consensus_demonstrations.run demos \
    --selected selected.jsonl --output demos.jsonl --limit 64
```

Input `qa.jsonl` (one per question):

```json
{"question": "How far is the chair from the desk?", "answer": "2 feet", "image": "/path/to/img.png"}
```

`select` re-runs the same selection offline over collected candidates
(`{"question", "ground_truth", "candidates": [...]}` rows), e.g. to replay a
pool at a different K without re-paying for inference.

The pure selection logic lives in `vqasynth.rationale_consensus` and is
unit-tested in `tests/test_rationale_consensus.py`, including integration
with the pre-existing `R1Reasoner` stage via a fake OpenAI client.
