# LLM-as-Judge Evaluation

This package (`src/llm_as_judge/`) provides post-hoc rubric evaluation alongside BLEU-4, Exact Match, ROUGE, BERTScore, and METEOR for automated code-review comment generation. Judge scores serve as complementary automatic evidence and do not alter training, checkpoint selection, or generated predictions.

## Judge Models (Downloaded via Hugging Face on `A100-vast`)

Fetch judge weights on the `A100-vast` login node from Hugging Face:

```bash
bash scripts/pool/fetch_judge_models.sh
```

This populates:
- **Primary judge (Phase 2 & 3)**: `assets/models/llm-judge/Qwen2.5-Coder-3B-Instruct` (`--judge-backend qwen`, prefix `qwen_judge_`)
- **Cross-family judge (Phase 3 revision)**: `assets/models/llm-judge/Llama-3.1-8B-Instruct` (`--judge-backend hf-chat`, prefix `llama_judge_`)

## Rubric and Score Aggregation

Each sample is scored pointwise (`qwen_judge_v1` prompt) on five integer dimensions (`1` to `5`):
- `c` (`0.35`): Technical correctness
- `g` (`0.25`): Groundedness in the visible code or diff
- `a` (`0.20`): Actionability
- `s` (`0.10`): Specificity
- `q` (`0.10`): Conciseness

Hard caps apply after the weighted sum (`0.35*c + 0.25*g + 0.20*a + 0.10*s + 0.10*q`):
- If `c <= 2` or `g <= 2`: `score = min(score, 2.5)`
- If `a <= 2`: `score = min(score, 3.5)`
- If `q <= 2`: `score = min(score, 4.0)`

Across valid runs for a sample, the aggregator emits 11 columns (`<prefix>` defaults to `qwen_judge_`, or `llama_judge_` for the Llama judge):
`<prefix>score` (`mean - 0.25 * std`), `<prefix>mean`, `<prefix>median`, `<prefix>std`, `<prefix>agreement`, `<prefix>norm`, `<prefix>k`, `<prefix>valid_runs`, `<prefix>parse_errors`, `<prefix>model`, and `<prefix>prompt_version`.

## Standalone CLI (`src.llm_as_judge.cli`)

Score a `.jsonl` or `.csv` file on `A100-vast`:

```bash
python -m src.llm_as_judge.cli input.jsonl output.jsonl \
  --judge-model-path assets/models/llm-judge/Qwen2.5-Coder-3B-Instruct \
  --judge-local-files-only --judge-k 3
```

Run a deterministic mock check without loading model weights:

```bash
python -m src.llm_as_judge.cli input.jsonl /tmp/judge_mock_out.jsonl \
  --mock --judge-k 1 --judge-temperature 0.0 --judge-no-sample
```

## Integrated Evaluation (`re_eval_model` & `icl_inference`)

Re-evaluate a trained checkpoint with judge columns written to a separate JSON file:

```bash
python -m src.re_eval_model \
  --model_directory assets/models/review-code-generation/codet5_fmft_official_0.0005 \
  --model_name codet5 \
  --model_method fmft \
  --dataset trans_review \
  --llm-judge \
  --judge-model-path assets/models/llm-judge/Qwen2.5-Coder-3B-Instruct \
  --judge-local-files-only \
  --judge-output-path /tmp/codet5_fmft_judged.json
```

Run ICL inference with optional judge scoring:

```bash
python -m src.icl_inference \
  --model_name qwen25 \
  --num_examples 3 \
  --selection_method random \
  --attn-implementation eager \
  --llm-judge \
  --judge-model-path assets/models/llm-judge/Qwen2.5-Coder-3B-Instruct \
  --judge-local-files-only \
  --judge-output-path /tmp/qwen25_icl_judged.json
```

## Batch Table Scoring (`tools/update_llm_judge_tables.py`)

`tools/update_llm_judge_tables.py` scores saved result artifacts without rerunning generation. Frozen paper Tables 1–5 live under `assets/models/llm-as-judge/table-results/` (read-only; produced at `k=3`). Always pass `--out-root` when testing or running new passes so frozen artifacts stay untouched.

### Mock Table Verification (No GPU Required)

```bash
python tools/update_llm_judge_tables.py \
  --mock \
  --job-group trans-review-finetuned \
  --limit-jobs 1 \
  --limit-samples 3 \
  --judge-batch-size 3 \
  --out-root /tmp/rcg-tables-mock
```

### Split Table Run on `A100-vast`

```bash
OUT_ROOT="assets/results/a100-eager-judges/qwen-tables"
COMMON_ARGS="--judge-model-path assets/models/llm-judge/Qwen2.5-Coder-3B-Instruct --judge-local-files-only --judge-device cuda --judge-batch-size 2 --judge-k 3 --out-root $OUT_ROOT --log-level INFO"

python tools/update_llm_judge_tables.py --job-group trans-review-finetuned $COMMON_ARGS
python tools/update_llm_judge_tables.py --job-group code-reviewer-finetuned $COMMON_ARGS
python tools/update_llm_judge_tables.py --job-group trans-review-icl $COMMON_ARGS
python tools/update_llm_judge_tables.py --job-group code-reviewer-icl $COMMON_ARGS
python tools/update_llm_judge_tables.py --job-group all --summary-only --out-root "$OUT_ROOT" --log-level INFO
```

For the Llama-3.1-8B-Instruct cross-judge pass (Phase 3 revision), pass `--judge-backend hf-chat --judge-column-prefix llama_judge_ --judge-model-path assets/models/llm-judge/Llama-3.1-8B-Instruct --judge-top-k 20 --judge-repetition-penalty 1.05` and `--sample-index-file paper/generated/cr_judge_subset.json` on CodeReviewer jobs (automated in `scripts/pool/split_work.sh`).
