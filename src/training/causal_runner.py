"""Training pipeline for the causal family (qwen15, qwen25, qwen25-0.5b, qwen25-14b),
reproducing the legacy per-script behavior from the spec table.

Accepted deviations from the legacy scripts (cosmetic / bug fixes, logged in
plans/refactor-source/equivalence-report.md):
- p-tuning test eval now trims the prompt from generations (legacy kept it);
- wandb trainable-params key unified to "trainable_params";
- only the first 3 test examples are printed;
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
    from tqdm import tqdm
    from transformers import DataCollatorForLanguageModeling

    from src.evaluation.metrics import EMPTY_PLACEHOLDER
    from src.utils import helper
    from src.utils.constants import NUM_BEAMS, OUTPUT_MAX_LENGTH, OUTPUT_MIN_LENGTH
    from src.utils.custom_modified_api import LLMCustomTrainer, TimeMemoryCallback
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
    train_ds, val_ds, test_ds, tokenizer = prepare(
        spec["tokenizer_id"], subset_percentage=subset, dataset_name=dataset_name
    )
    train_ds, val_ds, test_ds = slice_datasets_for_mode(
        train_ds, val_ds, test_ds, spec, protocol_overrides,
        gen_batch_size, eval_max_samples, smoke, probe, lifecycle
    )
    add_tokenizer_markers(ctx, tokenizer)

    # 3. Model assembly (resume if checkpoint exists)
    ckpt_path = checkpoint_finder(experiment_results_dir)

    def set_generation_defaults(m):
        m.generation_config.num_beams = NUM_BEAMS
        m.generation_config.max_new_tokens = OUTPUT_MAX_LENGTH

    if method in ("fmft", "galore"):
        if ckpt_path:
            print(f"Resuming from checkpoint: {ckpt_path}")
            model = load_base_model({**spec, "model_id": ckpt_path}, ctx,
                                    attn_implementation=attn_implementation)
        else:
            model = load_base_model(spec, ctx, attn_implementation=attn_implementation)
            set_generation_defaults(model)
        model.resize_token_embeddings(len(tokenizer))
        if spec["grad_checkpoint_enable"]:
            model.gradient_checkpointing_enable()
    else:
        base_model = load_base_model(spec, ctx, attn_implementation=attn_implementation)
        set_generation_defaults(base_model)
        if method != "qlora":
            base_model.resize_token_embeddings(len(tokenizer))

        if method in ("lora", "dora"):
            lora_cfg = build_peft_config(spec, ctx)
            model = get_peft_model(base_model, lora_cfg)
            if ckpt_path:
                print(f"Resuming from checkpoint: {ckpt_path}")
                model.load_adapter(ckpt_path, adapter_name="default", is_trainable=True)
                model.set_adapter("default")
            for name, param in model.named_parameters():
                if "lora_" in name.lower() and param.requires_grad:
                    param.requires_grad_(True)

        elif method == "qlora":
            base_model = prepare_model_for_kbit_training(base_model)
            if ckpt_path:
                print(f"Resuming from checkpoint: {ckpt_path}")
                model = PeftModel.from_pretrained(base_model, ckpt_path, is_trainable=True)
            else:
                model = get_peft_model(base_model, build_peft_config(spec, ctx))
            if spec["grad_checkpoint_enable"]:
                model.gradient_checkpointing_enable()

        elif method == "ia3":
            if hasattr(base_model, "gradient_checkpointing_disable"):
                base_model.gradient_checkpointing_disable()
            if hasattr(base_model, "config"):
                base_model.config.use_cache = True
            model = get_peft_model(base_model, build_peft_config(spec, ctx))
            model.train()
            if hasattr(model, "gradient_checkpointing_disable"):
                model.gradient_checkpointing_disable()
            if hasattr(model, "config"):
                model.config.use_cache = True
            if hasattr(model, "base_model") and hasattr(model.base_model, "gradient_checkpointing_disable"):
                model.base_model.gradient_checkpointing_disable()
            if hasattr(model, "base_model") and hasattr(model.base_model, "config"):
                model.base_model.config.use_cache = True
            for name, param in model.named_parameters():
                if "ia3" in name.lower():
                    param.requires_grad_(True)
                    with torch.no_grad():
                        if torch.all(param.data == 0.0):
                            param.data.fill_(1.0)

        elif method == "ptuning":
            if ckpt_path:
                print(f"Resuming from checkpoint: {ckpt_path}")
                model = PeftModel.from_pretrained(base_model, ckpt_path, is_trainable=True)
            else:
                ctx["<model.config.hidden_size>"] = base_model.config.hidden_size
                model = get_peft_model(base_model, build_peft_config(spec, ctx))
        else:
            raise ValueError(f"unknown causal method: {method}")

    trainable_params, total_params = record_trainable_params(model)

    # 4-5. TrainingArguments + LLMCustomTrainer
    training_args = build_runner_training_args(
        spec, ctx, protocol_overrides, seed, smoke, probe, lifecycle
    )
    if "galore" in str(training_args.optim).lower():
        try:
            import galore_torch  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "optim is a GaLore variant but galore-torch is not installed; "
                "pip install galore-torch (see requirements.txt)"
            ) from exc
    collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)
    generation_config = build_generation_config(spec, ctx)

    time_cb = TimeMemoryCallback()
    trainer_cls = recovery_trainer_class(LLMCustomTrainer) if recover else LLMCustomTrainer
    trainer = trainer_cls(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        tokenizer_gen=tokenizer,
        generation_config=generation_config,
        debug=not smoke,
        gen_batch_size=gen_batch_size,
        callbacks=[time_cb],
    )

    if recover:
        trainer.recovery_model_revision = model_revision(
            experiment_results_dir, spec["model_id"], getattr(model.config, "_commit_hash", None),
            resumed=bool(ckpt_path),
        )
        attach_recovery(trainer, recovery_steps, run_info.get("probe_stop_after_step"))
        stop_if_requested()

    resumed_from_step = 0
    if recover and ckpt_path:
        with open(os.path.join(ckpt_path, "trainer_state.json")) as state_file:
            resumed_from_step = json.load(state_file)["global_step"]
    train_result = trainer.train(resume_from_checkpoint=ckpt_path) if ckpt_path else trainer.train()

    if probe:
        return emit_probe_result(time_cb, train_result, training_args, trainable_params, total_params)

    # 6. Test set evaluation with text generation
    print("Starting test set evaluation with text generation...")
    model.eval()

    journal = (
        PredictionJournal(
            os.path.join(experiment_results_dir, "test_progress"),
            generation_identity(trainer, run_info["fingerprint"]),
            len(test_ds),
        )
        if recover else None
    )
    predictions = []
    references = []
    test_gen_start = time.time()

    if gen_batch_size > 1:
        pad_id = tokenizer.pad_token_id
        with torch.no_grad():
            for start in tqdm(range(0, len(test_ds), gen_batch_size),
                              desc=f"Evaluating test set (batched x{gen_batch_size})"):
                if journal:
                    stop_if_requested()
                    saved = [journal.get(i) for i in range(start, min(start + gen_batch_size, len(test_ds)))]
                    if all(row is not None for row in saved):
                        predictions.extend(row["prediction"] for row in saved)
                        references.extend(row["reference"] for row in saved)
                        continue
                rows = test_ds[start:start + gen_batch_size]
                input_ids = torch.tensor(rows["input_ids"]).to(model.device)
                attention_mask = (input_ids != pad_id).long()
                input_length = input_ids.shape[1]

                with torch.autocast("cuda", dtype=torch.bfloat16):
                    generated_ids = model.generate(
                        input_ids,
                        attention_mask=attention_mask,
                        max_new_tokens=OUTPUT_MAX_LENGTH,
                        min_new_tokens=min_new_tokens,
                        num_beams=NUM_BEAMS,
                        do_sample=False,
                        eos_token_id=tokenizer.eos_token_id,
                        pad_token_id=tokenizer.pad_token_id,
                    )

                for i in range(input_ids.shape[0]):
                    generated_text = tokenizer.decode(
                        generated_ids[i][input_length:], skip_special_tokens=True
                    )
                    if len(generated_text.strip()) == 0:
                        generated_text = EMPTY_PLACEHOLDER
                    labels = [t for t in rows["labels"][i] if t != -100]
                    reference_text = tokenizer.decode(labels, skip_special_tokens=True)
                    predictions.append(generated_text)
                    references.append(reference_text)
                    if journal:
                        journal.put(start + i, {"prediction": generated_text, "reference": reference_text})
    else:
        with torch.no_grad():
            for i, batch in enumerate(tqdm(test_ds, desc="Evaluating test set")):
                if journal:
                    stop_if_requested()
                    previous = journal.get(i)
                    if previous is not None:
                        predictions.append(previous["prediction"])
                        references.append(previous["reference"])
                        continue
                input_ids = torch.tensor([batch["input_ids"]]).to(model.device)
                input_length = len(batch["input_ids"])

                with torch.autocast("cuda", dtype=torch.bfloat16):
                    generated_ids = model.generate(
                        input_ids,
                        max_new_tokens=OUTPUT_MAX_LENGTH,
                        min_new_tokens=min_new_tokens,
                        num_beams=NUM_BEAMS,
                        do_sample=False,
                        eos_token_id=tokenizer.eos_token_id,
                        pad_token_id=tokenizer.pad_token_id,
                    )

                generated_ids = generated_ids[0][input_length:]
                generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)

                if len(generated_text.strip()) == 0:
                    print(f"WARNING: Empty generation at sample {i}")
                    generated_text = EMPTY_PLACEHOLDER

                if "labels" in batch:
                    labels = [t for t in batch["labels"] if t != -100]
                    reference_text = tokenizer.decode(labels, skip_special_tokens=True)
                else:
                    reference_text = tokenizer.decode(batch["input_ids"][input_length:], skip_special_tokens=True)

                predictions.append(generated_text)
                references.append(reference_text)
                if journal:
                    journal.put(i, {"prediction": generated_text, "reference": reference_text})

                if i < 3:
                    print(f"Example {i + 1}:")
                    print(f"  Generated: {generated_text}")
                    print(f"  Reference: {reference_text}")
                    print()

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
        expected_test_rows=len(test_ds),
        spec=spec,
        smoke=smoke,
        upload=upload,
    )
