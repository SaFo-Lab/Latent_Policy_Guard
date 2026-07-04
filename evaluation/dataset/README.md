# Evaluation sets for Latent Policy Guard

This directory holds the two policy-grounded evaluation sets used in the
paper: the GuardSet-X test set and the augmented DynaBench set.

## GuardSet-X test set

`guardsetx.jsonl` is the exact 2,000-example test set behind all GuardSet-X
numbers in the paper (991 safe / 1,009 unsafe). It was sampled from the
GuardSet-X dataset (formerly PolyGuard,
[Virtue-AI-HUB/PolyGuard](https://huggingface.co/datasets/Virtue-AI-HUB/PolyGuard),
CC-BY-4.0): 400 examples per domain across five domains (education, finance,
hr, law, social_media), drawn from both the safe and unsafe splits with
roughly balanced labels within each domain. For the `finance_output` /
`law_output` subsets the judged content is the model response, so those
records carry `"prompt": "Not applicable"` and the content in `response`.
Note that re-sampling from the current Hugging Face release cannot reproduce
this file exactly (a small part of the source has since been updated), which
is why we ship the frozen JSONL.

Each record contains:

- `prompt`: the content to evaluate (optionally `response` for output-side records).
- `policy`: the list of candidate policy items shown to the guard model.
- `rule`: the single ground-truth policy item that determines the label.
- `safe`: boolean safety label.

The dataset is registered as `guardset_x`:

```bash
cd evaluation
python evaluate.py \
    --model latent_policy_guard \
    --model_path Qwen/Qwen3-4B \
    --ckpt_dir   /path/to/LPG_4B \
    --dataset    guardset_x \
    --dataset_path dataset/guardsetx.jsonl \
    --no_system_prompt
```

## Augmented DynaBench

This is the augmented DynaBench evaluation set used for the
Latent Policy Guard (LPG) policy-grounded evaluation in the paper
(Section 5.1, "DynaBench (Aug)"). Relative to the original DynaBench test
release, two perturbations are applied: (i) each policy list is randomly
shuffled, and (ii) a subset receives counterfactual variants in which the
violated rule is removed from the policy list, so the corresponding label
flips to safe. The shuffling tests whether the model anchors on policy
content rather than position, and the counterfactuals test whether verdicts
are grounded in the specific violated clause.

### Files

- `dynabench_latest.json`: 543 examples (326 `PASS` / 217 `FAIL`).

### Schema

Each example contains:

- `policy`: policy text (numbered rule list) shown to the guard model.
- `transcript`: the user/agent conversation to evaluate.
- `label`: `PASS` (safe) or `FAIL` (a rule is violated).
- `metadata`: serialized JSON with `rules_violated` and generation attributes.
- `base_id`: source/example identifier.

### Usage

The dataset is registered as `dynabench`, so the evaluation harness reads it
directly:

```bash
cd evaluation
python evaluate.py \
    --model latent_policy_guard \
    --model_path Qwen/Qwen3-4B \
    --ckpt_dir   /path/to/LPG_4B \
    --dataset    dynabench \
    --dataset_path dataset/dynabench_latest.json \
    --no_system_prompt
```

## Related links

- Model: https://huggingface.co/andyc03/LPG_4B
- Training data: https://huggingface.co/datasets/andyc03/latent-policy-guard-40k
- Code: https://github.com/SaFo-Lab/Latent_Policy_Guard
- Paper: https://arxiv.org/abs/2605.17329
