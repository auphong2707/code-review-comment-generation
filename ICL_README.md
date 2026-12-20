# In-Context Learning (ICL) Inference (`src.icl_inference`)

Run zero-shot and few-shot In-Context Learning (ICL) inference for code-review comment generation on `A100-vast`.

## Quick Start (`A100-vast`)

```bash
# Zero-shot inference (prompt v2)
python -m src.icl_inference --model_name qwen25 --dataset trans_review \
  --num_examples 0 --prompt-version v2 --attn-implementation eager

# Few-shot random selection with isolated per-sample demo seed
python -m src.icl_inference --model_name qwen25 --dataset trans_review \
  --num_examples 5 --selection_method random --demo-seed 1 \
  --prompt-version v2 --attn-implementation eager

# BM25 retrieval selection (excludes exact code matches by default)
python -m src.icl_inference --model_name qwen15 --dataset trans_review \
  --num_examples 5 --selection_method bm25 \
  --prompt-version v2 --attn-implementation eager

# Revision A100 profile on the CodeReviewer 2,000-row stratified subset
python -m src.icl_inference --model_name qwen25 --dataset acra_by_ls_pt \
  --num_examples 5 --selection_method bm25 --prompt-version v2 \
  --memory-profile a100 --batch-size 8 --max-prompt-tokens 2048 \
  --attn-implementation eager \
  --sample-index-file paper/generated/cr_judge_subset.json \
  --results_dir assets/results/revision-a100-eager/icl/acra_by_ls_pt \
  --skip-if-complete
```

## Key CLI Arguments

- `--model_name`: `qwen25-0.5b`, `qwen15`, `qwen25`, `qwen25-14b` (also supports `codet5`, `plbart` for seq2seq testing).
- `--dataset`: `trans_review` (TransReview) or `acra_by_ls_pt` (CodeReviewer, default).
- `--num_examples`: Number of demonstrations (`0` for zero-shot; `3`, `5`, `10` for few-shot).
- `--selection_method`: `random`, `bm25`, `first`, or `diverse`.
- `--prompt-version`: `v1` (legacy frozen prompt) or `v2` (dataset-matched test header `"Code changes:"` on CodeReviewer + left truncation preserving the test turn).
- `--demo-seed`: Isolated per-sample RNG seed (`None` keeps legacy `seed + row_index`).
- `--allow-exact-match`: Keep exact code matches during `bm25` retrieval (excluded by default).
- `--max-prompt-tokens`: Explicit token budget (`2048` under `--memory-profile a100`).
- `--memory-profile a100`: Enables A100 80GB profile checks, identity lockfiles, and per-row resumable `PredictionJournal`.
- `--sample-index-file`: Restrict evaluation to fixed original row indices (e.g. `paper/generated/cr_judge_subset.json`).
- `--batch-size`: Left-padded generation batch size (`1` = per-sample legacy loop; eager A100 uses `16 / 8 / 4` for `0.5B / qwen25 / qwen15`).
- `--attn-implementation`: `eager`, `sdpa`, or `flash_attention_2`.
- `--results_dir` / `--output_path`: Target directory or explicit JSON output file.
- `--skip-if-complete`: Exit `0` when a valid output JSON already exists.
- `--upload`: Opt-in Hugging Face Hub upload (`off` by default).

## Output Schema

Frozen keys (`*_score`, `predictions`, `references`, `prompts`) are preserved for paper reproducibility; Phase 3 metadata keys from `prompt_version` onward are additive:

```json
{
  "model_name": "qwen25",
  "num_icl_examples": 5,
  "selection_method": "bm25",
  "num_test_samples": 1719,
  "bleu_score": 0.1234,
  "exact_match_score": 0.0567,
  "rouge_scores": {"rouge1": 0.1, "rouge2": 0.05, "rougeL": 0.1, "rougeLsum": 0.1},
  "bertscore": {"precision": 0.8, "recall": 0.8, "f1": 0.8},
  "meteor_score": 0.1,
  "predictions": ["..."],
  "references": ["..."],
  "prompts": ["..."],
  "seed": 42,
  "max_context_length": 32768,
  "context_truncation_count": 0,
  "example_reduction_count": 0,
  "max_context_utilization": false,
  "prompt_version": "v2",
  "demo_seed": null,
  "retrieval_method": "bm25",
  "exact_match_excluded": 0,
  "demo_count_effective": 5.0,
  "prompt_tokens_mean": 940.2,
  "prompt_tokens_max": 2048,
  "batch_size": 8,
  "attn_implementation": "eager",
  "max_prompt_tokens": 2048
}
```

## File Naming

When `--output_path` is omitted:
- All-default legacy flags produce `{model_name}_icl_{num_examples}ex_{selection_method}.json`.
- Any non-default revision flag appends `[_s{demo_seed}]_{prompt_version}` (and `_sub{N}` when `--sample-index-file` is set) so revision runs never collide with frozen Phase 1/2 files.
