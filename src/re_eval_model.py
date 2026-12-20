"""Re-evaluate a trained checkpoint on the test set and optionally score with LLM-as-Judge.

Example:
    python -m src.re_eval_model \
        --model_directory assets/models/review-code-generation/codet5_fmft_official_0.0005 \
        --model_name codet5 --model_method fmft --dataset trans_review
"""

import json
import os
import sys
from pathlib import Path

# Keep direct-script invocation (python src/re_eval_model.py) working
sys.path.insert(0, str(Path(__file__).absolute().parent.parent))

import torch
from tqdm import tqdm

from src.evaluation.metrics import EMPTY_PLACEHOLDER, as_test_results, compute_generation_metrics
from src.llm_as_judge.integration import (
    add_judge_arguments,
    append_judge_results,
    build_judge_config,
    save_json_result,
)
from src.utils.constants import (
    DATASET_CONFIGS,
    DATASET_NAME,
    NUM_BEAMS,
    OUTPUT_MAX_LENGTH,
    OUTPUT_MIN_LENGTH,
    get_dataset_config,
)
from src.utils.helper import (
    load_dataset_for_eval,
    load_model_and_tokenizer,
    normalize_model_name,
    set_seed,
)


def main(model_directory, model_name, model_method, test_dataset_directory,
         judge_config=None, judge_args=None, dataset_name=None, verbose=False,
         attn_implementation="flash_attention_2"):
    set_seed()
    dataset_name = dataset_name or DATASET_NAME
    model_name = normalize_model_name(model_name)

    model, tokenizer = load_model_and_tokenizer(
        model_directory, model_name, model_method, attn_implementation=attn_implementation
    )
    test_dataset = load_dataset_for_eval(
        test_dataset_directory, model_name, tokenizer, dataset_name=dataset_name
    )

    print("Starting test set evaluation with text generation...")
    model.eval()

    predictions = []
    references = []

    with torch.no_grad():
        for i, batch in enumerate(tqdm(test_dataset, desc="Evaluating test set")):
            input_ids = torch.tensor([batch["input_ids"]]).to(model.device)
            attention_mask = torch.tensor([batch["attention_mask"]]).to(model.device)

            if model_name in ["qwen15", "qwen25", "qwen25-0.5b-instruct", "qwen25-14b"]:
                input_length = len(batch["input_ids"])

                with torch.autocast("cuda", dtype=torch.bfloat16):
                    generated_ids = model.generate(
                        input_ids,
                        max_new_tokens=OUTPUT_MAX_LENGTH,
                        min_new_tokens=OUTPUT_MIN_LENGTH,
                        num_beams=NUM_BEAMS,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )

                generated_ids = generated_ids[0][input_length:]
                if verbose:
                    print(f"Generated IDs: {generated_ids}")
                generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)

                if "labels" in batch:
                    labels = [token_id for token_id in batch["labels"] if token_id != -100]
                    reference_text = tokenizer.decode(labels, skip_special_tokens=True)
                else:
                    reference_text = tokenizer.decode(
                        batch["input_ids"][input_length:], skip_special_tokens=True
                    )
            else:
                with torch.autocast("cuda"):
                    generated_ids = model.generate(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        max_new_tokens=OUTPUT_MAX_LENGTH,
                        min_new_tokens=OUTPUT_MIN_LENGTH,
                        num_beams=NUM_BEAMS,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                        decoder_start_token_id=(
                            tokenizer.bos_token_id
                            if model_name == "plbart"
                            else model.config.decoder_start_token_id
                        ),
                    )
                generated_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
                labels = [token_id for token_id in batch["labels"] if token_id != -100]
                reference_text = tokenizer.decode(labels, skip_special_tokens=True)

            if len(generated_text.strip()) == 0:
                print(f"WARNING: Empty generation at sample {i}")
                generated_text = EMPTY_PLACEHOLDER

            predictions.append(generated_text)
            references.append(reference_text)

            if verbose:
                print(f"Example {i + 1}:")
                print(f"  Generated: {generated_text}")
                print(f"  Reference: {reference_text}")
                print()

    metrics = compute_generation_metrics(predictions, references)

    print("Test Results:")
    print(f"  BLEU-4: {metrics['bleu_4']}")
    print(f"  Exact Match: {metrics['exact_match']}")
    print(f"  ROUGE: {metrics['rouge']}")
    print(f"  BERTScore: {metrics['bertscore']}")
    print(f"  METEOR: {metrics['meteor']}")

    raw_data = [{"prediction": pred, "reference": ref} for pred, ref in zip(predictions, references)]
    complete_results = {**as_test_results(metrics), "raw_data": raw_data}
    results_file = os.path.join(model_directory, "re_evaluate_test_results.json")

    if judge_config is None:
        with open(results_file, "w") as stream:
            json.dump(complete_results, stream, indent=2)
        print(f"Complete results saved to: {results_file}")
        return complete_results

    if judge_args.judge_output_path:
        save_json_result(results_file, complete_results)
        print(f"Unjudged results saved to: {results_file}")
        append_judge_results(raw_data, test_dataset_directory, dataset_name, judge_config, judge_args)
        save_json_result(judge_args.judge_output_path, complete_results)
        print(f"Judged results saved to: {judge_args.judge_output_path}")
        return complete_results

    append_judge_results(raw_data, test_dataset_directory, dataset_name, judge_config, judge_args)
    save_json_result(results_file, complete_results)
    print(f"Judged results saved to: {results_file}")
    return complete_results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate trained models on test dataset")
    parser.add_argument("--model_directory", type=str, required=True,
                        help="Directory containing the trained model files")
    parser.add_argument("--model_name", type=str, required=True,
                        choices=["codet5", "plbart", "qwen15", "qwen25", "qwen25-0.5b-instruct",
                                 "qwen25-0.5b", "qwen25-14b", "qwen25_14b"],
                        help="Name of the model architecture")
    parser.add_argument("--model_method", type=str, required=True,
                        choices=["fmft", "lora", "qlora", "ia3", "dora", "galore", "ptuning"],
                        help="Training method used for the model")
    parser.add_argument("--test_dataset_directory", type=str, default=None,
                        help="Path to test dataset JSONL file (default: from the --dataset registry)")
    parser.add_argument("--dataset", type=str, default=DATASET_NAME,
                        choices=sorted(DATASET_CONFIGS),
                        help="Dataset the test file belongs to (default: constants.DATASET_NAME)")
    parser.add_argument("--attn-implementation", dest="attn_implementation",
                        default="flash_attention_2",
                        help="Attention backend for causal models (default: flash_attention_2; "
                             "pass eager or sdpa on A100-vast)")
    parser.add_argument("--verbose", action="store_true",
                        help="Print per-sample generations during evaluation")
    add_judge_arguments(parser)

    args = parser.parse_args()
    judge_config = build_judge_config(args) if args.llm_judge else None

    if args.test_dataset_directory is None:
        args.test_dataset_directory = str(get_dataset_config(args.dataset)["data_files"]["test"])

    results = main(
        model_directory=args.model_directory,
        model_name=args.model_name,
        model_method=args.model_method,
        test_dataset_directory=args.test_dataset_directory,
        judge_config=judge_config,
        judge_args=args if args.llm_judge else None,
        dataset_name=args.dataset,
        verbose=args.verbose,
        attn_implementation=args.attn_implementation,
    )

    print("Evaluation completed successfully!")
    print(f"Final Results: {results}")
