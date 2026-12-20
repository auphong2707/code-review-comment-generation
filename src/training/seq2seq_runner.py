"""Training pipeline for the seq2seq family (codet5, plbart), reproducing the
legacy per-script behavior from the spec table.

Accepted deviations (cosmetic / bug fixes, logged in
plans/refactor-source/equivalence-report.md):
- wandb trainable-params key unified to "trainable_params";
- only the first 3 test examples (and no raw generated ids) are printed;
- torch.autocast replaces deprecated torch.cuda.amp.autocast;
- HF upload is skipped for placeholder repo ids instead of failing.
"""

import json
import os
import time


def run(model_name, method, spec, run_info, subset=1.0, dataset_name=None,
        smoke=False, attn_implementation=None, seed=None, protocol="archived",
        protocol_overrides=None, gen_batch_size=1, eval_max_samples=None,
        peft_overrides=None, probe=False, memory_profile=None,
        recovery_steps=100, upload=False):
    import torch
    from peft import PeftModel, get_peft_model, prepare_model_for_kbit_training
    from torch.utils.data import DataLoader
    from tqdm import tqdm
    from transformers import DataCollatorForSeq2Seq, Seq2SeqTrainer

    from src.evaluation.metrics import EMPTY_PLACEHOLDER, as_eval_results, compute_generation_metrics
    from src.utils import helper
    from src.utils.constants import NUM_BEAMS, OUTPUT_MAX_LENGTH, OUTPUT_MIN_LENGTH
    from src.utils.custom_modified_api import TimeMemoryCallback
    from .peft_setup import (
        add_tokenizer_markers,
        build_generation_config,
        build_peft_config,
        latest_checkpoint,
        load_base_model,
        static_marker_context,
    )
    from .recovery import (
        PredictionJournal,
        attach_recovery,
        generation_identity,
        latest_recovery_checkpoint,
        model_revision,
        recovery_trainer_class,
        stop_if_requested,
    )
    from .runner_common import (
        apply_peft_overrides,
        build_runner_training_args,
        configure_tracking_and_metrics,
        emit_probe_result,
        finalize_run,
        record_trainable_params,
        slice_datasets_for_mode,
    )

    recover = run_info.get("recovery", False)
    lifecycle = run_info.get("lifecycle_probe", False)
    min_new_tokens = OUTPUT_MAX_LENGTH if lifecycle else OUTPUT_MIN_LENGTH
    checkpoint_finder = latest_recovery_checkpoint if recover else latest_checkpoint

    experiment_name = run_info["experiment_name"]
    experiment_results_dir = run_info["experiment_results_dir"]
    spec = apply_peft_overrides(spec, peft_overrides)
    ctx = static_marker_context(run_info, spec)

    # 1. Tracking & metric resource configuration
    metric_policy = configure_tracking_and_metrics(
        experiment_name, experiment_results_dir, memory_profile, smoke, probe, upload
    )

    # 2. Dataset & tokenizer
    prepare = getattr(helper, spec["dataset_prep"])
    train_dataset, val_dataset, test_dataset, tokenizer = prepare(
        spec["tokenizer_id"], subset_percentage=subset, dataset_name=dataset_name
    )
    train_dataset, val_dataset, test_dataset = slice_datasets_for_mode(
        train_dataset, val_dataset, test_dataset, spec, protocol_overrides,
        gen_batch_size, eval_max_samples, smoke, probe, lifecycle
    )
    if lifecycle:
        # CodeT5 targets are variable-length; pad probe targets to OUTPUT_MAX_LENGTH
        # with ignored -100 labels so forward/backward covers the full decoder bound.
        def pad_probe_targets(row):
            labels = list(row["labels"])
            return {"labels": labels + [-100] * max(0, OUTPUT_MAX_LENGTH - len(labels))}

        train_dataset = train_dataset.map(pad_probe_targets)
        val_dataset = val_dataset.map(pad_probe_targets)
    add_tokenizer_markers(ctx, tokenizer)

    checkpoint = checkpoint_finder(experiment_results_dir)

    # 3. Model assembly (per-method, mirroring legacy scripts)
    def load(model_id_override=None):
        s = spec if model_id_override is None else {**spec, "model_id": model_id_override}
        return load_base_model(s, ctx, attn_implementation=attn_implementation)

    if method == "fmft":
        model = load(checkpoint) if checkpoint else load()
        if checkpoint:
            print(f"Resumed from checkpoint: {checkpoint}")
    elif method in ("lora", "dora"):
        base_model = load()
        base_model.generation_config.num_beams = NUM_BEAMS
        base_model.generation_config.max_new_tokens = OUTPUT_MAX_LENGTH
        if checkpoint:
            model = PeftModel.from_pretrained(base_model, checkpoint, is_trainable=True)
            print(f"Resumed from checkpoint: {checkpoint}")
        else:
            model = get_peft_model(base_model, build_peft_config(spec, ctx))
            print("Created new LoRA model")
    elif method == "qlora":
        base_model = load()
        base_model.generation_config.num_beams = NUM_BEAMS
        base_model.generation_config.max_new_tokens = OUTPUT_MAX_LENGTH
        base_model = prepare_model_for_kbit_training(base_model)
        if checkpoint:
            model = PeftModel.from_pretrained(base_model, checkpoint, is_trainable=True)
            print(f"Resumed from checkpoint: {checkpoint}")
        else:
            model = get_peft_model(base_model, build_peft_config(spec, ctx))
        if spec["grad_checkpoint_enable"]:
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()
    elif method == "ia3":
        base_model = load()
        model = (PeftModel.from_pretrained(base_model, checkpoint, is_trainable=True)
                 if checkpoint else get_peft_model(base_model, build_peft_config(spec, ctx)))
    elif method == "ptuning":
        base_model = load()
        if checkpoint:
            model = PeftModel.from_pretrained(base_model, checkpoint, is_trainable=True)
            print(f"Resumed from checkpoint: {checkpoint}")
        else:
            ctx["<model.config.hidden_size>"] = base_model.config.hidden_size
            model = get_peft_model(base_model, build_peft_config(spec, ctx))
    else:
        raise ValueError(f"unknown seq2seq method: {method}")

    trainable_params, total_params = record_trainable_params(model)

    # 4-5. TrainingArguments & Seq2SeqTrainer
    ctx["<GENERATION_CONFIG>"] = _nested_generation_config(spec, ctx, model, tokenizer, build_generation_config)
    training_args = build_runner_training_args(
        spec, ctx, protocol_overrides, seed, smoke, probe, lifecycle
    )
    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model, label_pad_token_id=-100)

    def compute_metrics(eval_preds):
        preds, labels = eval_preds
        preds = [[p for p in pred_seq if p != -100] for pred_seq in preds]
        decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
        labels = [[l for l in label_seq if l != -100] for label_seq in labels]
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

        print("Result of first example in the eval batch:")
        print(f"Decoded Predictions Sample: {decoded_preds[0]}")
        print(f"Decoded Labels Sample: {decoded_labels[0]}")
        return as_eval_results(compute_generation_metrics(decoded_preds, decoded_labels))

    time_cb = TimeMemoryCallback()
    trainer_cls = recovery_trainer_class(Seq2SeqTrainer) if recover else Seq2SeqTrainer
    trainer = trainer_cls(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[time_cb],
    )

    if recover:
        trainer.recovery_model_revision = model_revision(
            experiment_results_dir, spec["model_id"], getattr(model.config, "_commit_hash", None),
            resumed=bool(checkpoint),
        )
        attach_recovery(trainer, recovery_steps, run_info.get("probe_stop_after_step"))
        stop_if_requested()

    resumed_from_step = 0
    if recover and checkpoint:
        with open(os.path.join(checkpoint, "trainer_state.json")) as state_file:
            resumed_from_step = json.load(state_file)["global_step"]
    train_result = trainer.train(resume_from_checkpoint=checkpoint) if checkpoint else trainer.train()

    if probe:
        return emit_probe_result(time_cb, train_result, training_args, trainable_params, total_params)

    # 6. Test set evaluation with text generation
    print("Starting test set evaluation with text generation...")
    model.eval()

    journal = (
        PredictionJournal(
            os.path.join(experiment_results_dir, "test_progress"),
            generation_identity(trainer, run_info["fingerprint"]),
            len(test_dataset),
        )
        if recover else None
    )
    predictions = []
    references = []

    test_loader = DataLoader(
        test_dataset,
        batch_size=gen_batch_size,
        shuffle=False,
        collate_fn=data_collator,
    )
    decoder_start = (
        tokenizer.bos_token_id
        if spec["test_decoder_start"] == "tokenizer.bos"
        else model.config.decoder_start_token_id
    )

    test_gen_start = time.time()
    with torch.no_grad():
        for i, batch in enumerate(tqdm(test_loader, desc="Evaluating test set")):
            first = i * gen_batch_size
            if journal:
                stop_if_requested()
                saved = [journal.get(first + j) for j in range(batch["input_ids"].shape[0])]
                if all(row is not None for row in saved):
                    predictions.extend(row["prediction"] for row in saved)
                    references.extend(row["reference"] for row in saved)
                    continue
            labels = batch["labels"]
            batch = {k: v.to(model.device) for k, v in batch.items()}

            with torch.autocast("cuda"):
                generated_ids = model.generate(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    max_new_tokens=OUTPUT_MAX_LENGTH,
                    min_new_tokens=min_new_tokens,
                    num_beams=NUM_BEAMS,
                    do_sample=False,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id,
                    decoder_start_token_id=decoder_start,
                )

            if gen_batch_size == 1:
                generated_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
                if len(generated_text.strip()) == 0:
                    print(f"WARNING: Empty generation at sample {i}")
                    generated_text = EMPTY_PLACEHOLDER
                reference_text = tokenizer.decode(labels[0], skip_special_tokens=True)
                predictions.append(generated_text)
                references.append(reference_text)
                if journal:
                    journal.put(i, {"prediction": generated_text, "reference": reference_text})
                if i < 3:
                    print(f"Example {i + 1}:")
                    print(f"  Generated: {generated_text}")
                    print(f"  Reference: {reference_text}")
                    print()
            else:
                for j in range(generated_ids.shape[0]):
                    generated_text = tokenizer.decode(generated_ids[j], skip_special_tokens=True)
                    if len(generated_text.strip()) == 0:
                        generated_text = EMPTY_PLACEHOLDER
                    ref_ids = [t for t in labels[j].tolist() if t != -100]
                    reference_text = tokenizer.decode(ref_ids, skip_special_tokens=True)
                    predictions.append(generated_text)
                    references.append(reference_text)
                    if journal:
                        journal.put(first + j, {"prediction": generated_text, "reference": reference_text})

    test_generation_time_s = time.time() - test_gen_start

    # 7. Save, log, and optional HF upload
    return finalize_run(
        predictions=predictions,
        references=references,
        journal=journal,
        metric_policy=metric_policy,
        model=model,
        tokenizer=tokenizer,
        trainer=trainer,
        training_args=training_args,
        train_result=train_result,
        time_cb=time_cb,
        test_generation_time_s=test_generation_time_s,
        trainable_params=trainable_params,
        total_params=total_params,
        experiment_name=experiment_name,
        experiment_results_dir=experiment_results_dir,
        dataset_name=dataset_name,
        seed=seed,
        protocol=protocol,
        protocol_overrides=protocol_overrides,
        eval_max_samples=eval_max_samples,
        gen_batch_size=gen_batch_size,
        memory_profile=memory_profile,
        lifecycle=lifecycle,
        resumed_from_step=resumed_from_step,
        attn_implementation=attn_implementation,
        recover=recover,
        run_info=run_info,
        expected_test_rows=len(test_dataset),
        spec=spec,
        smoke=smoke,
        upload=upload,
    )


def _nested_generation_config(spec, ctx, model, tokenizer, build_generation_config):
    """Build embedded Seq2Seq GenerationConfig (codet5: model config, plbart: tokenizer.bos)."""
    ctx["<decoder_start>"] = (
        tokenizer.bos_token_id
        if spec["test_decoder_start"] == "tokenizer.bos"
        else model.config.decoder_start_token_id
    )
    return build_generation_config(spec, ctx)
