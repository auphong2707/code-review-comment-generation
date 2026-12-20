"""Shared lifecycle helpers for causal_runner.py and seq2seq_runner.py.

Centralizes experiment setup, dataset slicing, trainable-parameter validation,
TrainingArguments override assembly, --probe reporting, and post-evaluation
result persistence/upload while keeping family-specific model assembly and
generation loops separate.
"""

import json
import os


def apply_peft_overrides(spec, peft_overrides):
    """Return a copy of spec with pinned PEFT kwargs (never mutates LEGACY_SPECS)."""
    if not peft_overrides:
        return spec
    return {
        **spec,
        "peft_config": {
            **spec["peft_config"],
            "kwargs": {**spec["peft_config"]["kwargs"], **peft_overrides},
        },
    }


def configure_tracking_and_metrics(experiment_name, experiment_results_dir,
                                   memory_profile, smoke, probe, upload):
    """Configure metric resources, create output/W&B directories, and initialize W&B."""
    import huggingface_hub
    import wandb

    from src.evaluation.metrics import configure_metric_resources
    from src.utils.constants import WANDB_DIR, WANDB_PROJECT
    from .memory_profile import metric_resources

    metric_policy = metric_resources(memory_profile) or {}
    configure_metric_resources(**metric_policy)

    if not smoke and not probe:
        if os.getenv("WANDB_MODE", "offline") == "online":
            wandb.login(key=os.getenv("WANDB_API_KEY"))
        if upload:
            huggingface_hub.login(token=os.getenv("HUGGINGFACE_TOKEN"))

    os.makedirs(experiment_results_dir, exist_ok=True)
    os.makedirs(WANDB_DIR, exist_ok=True)
    wandb.init(
        project=WANDB_PROJECT,
        name=experiment_name,
        dir=WANDB_DIR,
        group=os.getenv("WANDB_GROUP") or None,
        tags=[t for t in os.getenv("WANDB_TAGS", "").split(",") if t] or None,
    )
    return metric_policy


def slice_datasets_for_mode(train_ds, val_ds, test_ds, spec, protocol_overrides,
                            gen_batch_size, eval_max_samples, smoke, probe, lifecycle):
    """Apply smoke, probe, eval_max_samples, and lifecycle-probe dataset caps."""
    if smoke or probe:
        test_cap = 2 if eval_max_samples is None else eval_max_samples
        train_ds = train_ds.select(range(min(8, len(train_ds))))
        val_ds = val_ds.select(range(min(2, len(val_ds))))
        test_ds = test_ds.select(range(min(test_cap, len(test_ds))))
    elif eval_max_samples is not None:
        val_ds = val_ds.select(range(min(eval_max_samples, len(val_ds))))

    if lifecycle:
        resolved_args = {**spec["training_args"], **(protocol_overrides or {})}
        pilot_train_rows = max(
            8,
            2 * resolved_args["per_device_train_batch_size"]
            * resolved_args.get("gradient_accumulation_steps", 1),
        )
        pilot_eval_rows = max(
            2,
            resolved_args.get("per_device_eval_batch_size", 1),
            gen_batch_size,
        )
        train_ds = train_ds.select(range(min(pilot_train_rows, len(train_ds))))
        val_ds = val_ds.select(range(min(pilot_eval_rows, len(val_ds))))
        test_ds = test_ds.select(range(min(pilot_eval_rows, len(test_ds))))

    return train_ds, val_ds, test_ds


def record_trainable_params(model):
    """Count (trainable_params, total_params), assert trainable > 0, and log to W&B."""
    import wandb

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    if trainable_params == 0:
        raise ValueError("No trainable parameters found! This will cause the gradient error.")
    wandb.config.update({"trainable_params": trainable_params}, allow_val_change=True)
    print(f"Trainable parameters: {trainable_params / 1e6:.2f} M")
    return trainable_params, total_params


def build_runner_training_args(spec, ctx, protocol_overrides, seed, smoke, probe, lifecycle):
    """Assemble overrides and build Hugging Face TrainingArguments."""
    from .peft_setup import build_training_args

    overrides = dict(protocol_overrides or {})
    if seed is not None:
        overrides.update(seed=seed, data_seed=seed)
    if lifecycle:
        overrides.update(
            max_steps=2,
            eval_strategy="steps",
            eval_steps=1,
            save_strategy="steps",
            save_steps=1,
            report_to="none",
            load_best_model_at_end=True,
        )
    if probe:
        overrides.update(
            max_steps=1,
            eval_strategy="no",
            save_strategy="no",
            load_best_model_at_end=False,
            report_to="none",
        )
    return build_training_args(spec, ctx, smoke=smoke, overrides=overrides or None)


def emit_probe_result(time_cb, train_result, training_args, trainable_params, total_params):
    """Print one-step memory probe summary JSON and return an empty dict."""
    summary = time_cb.summary()
    print("PROBE RESULT: " + json.dumps({
        "peak_vram_allocated_gb": summary["peak_vram_allocated_gb"],
        "peak_vram_reserved_gb": summary["peak_vram_reserved_gb"],
        "trainable_params": trainable_params,
        "total_params": total_params,
        "train_runtime_s": train_result.metrics.get("train_runtime"),
        "per_device_train_batch_size": training_args.per_device_train_batch_size,
        "optim": str(training_args.optim),
    }))
    return {}


def finalize_run(*, predictions, references, journal, metric_policy, model, tokenizer,
                 trainer, training_args, train_result, time_cb, test_generation_time_s,
                 trainable_params, total_params, experiment_name, experiment_results_dir,
                 dataset_name, seed, protocol, protocol_overrides, eval_max_samples,
                 gen_batch_size, memory_profile, lifecycle, resumed_from_step,
                 attn_implementation, recover, run_info, expected_test_rows,
                 spec, smoke, upload):
    """Compute test metrics, save checkpoints/results, and handle opt-in HF upload."""
    import huggingface_hub
    import torch
    import wandb

    from src.evaluation.metrics import as_test_results, compute_generation_metrics
    from src.utils.constants import (
        DATASET_NAME,
        HUGGINGFACE_REPO_ID,
        NUM_WORKERS,
        is_placeholder_repo,
    )
    from .recovery import atomic_json, defer_if_short, metric_seconds, stop_if_requested
    from .resources import collect_resources

    if journal:
        journal.values()  # Require full coverage before corpus metrics/final publication.
        stop_if_requested()
        defer_if_short(metric_seconds(len(predictions), metric_policy.get("device")), "test corpus metrics")

    metrics = compute_generation_metrics(predictions, references)
    print("Test Results:")
    print(f"  BLEU-4: {metrics['bleu_4']}")
    print(f"  Exact Match: {metrics['exact_match']}")
    print(f"  ROUGE: {metrics['rouge']}")
    print(f"  BERTScore: {metrics['bertscore']}")
    print(f"  METEOR: {metrics['meteor']}")

    raw_data = [{"prediction": pred, "reference": ref} for pred, ref in zip(predictions, references)]
    complete_results = {**as_test_results(metrics), "raw_data": raw_data}
    wandb.log(as_test_results(metrics))

    model.save_pretrained(experiment_results_dir)
    tokenizer.save_pretrained(experiment_results_dir)

    complete_results["resources"] = collect_resources(
        train_result,
        time_cb.summary(),
        test_generation_time_s=test_generation_time_s,
        trainable_params=trainable_params,
        total_params=total_params,
        hardware=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        experiment_name=experiment_name,
        dataset=dataset_name or DATASET_NAME,
        seed=seed if seed is not None else 42,
        protocol=protocol,
        protocol_overrides=protocol_overrides,
        eval_max_samples=eval_max_samples,
        gen_batch_size=gen_batch_size,
        results_dir=experiment_results_dir,
    )

    if memory_profile:
        complete_results["resources"].update(
            memory_profile=memory_profile,
            lifecycle_probe=lifecycle,
            resumed_from_step=resumed_from_step,
            global_step=trainer.state.global_step,
            metric_device=metric_policy.get("device"),
            metric_batch_size=metric_policy.get("batch_size"),
            train_microbatch=training_args.per_device_train_batch_size,
            eval_microbatch=training_args.per_device_eval_batch_size,
            gradient_accumulation_steps=training_args.gradient_accumulation_steps,
            gradient_checkpointing=training_args.gradient_checkpointing,
            gradient_checkpointing_kwargs=training_args.gradient_checkpointing_kwargs,
            attn_implementation=attn_implementation,
        )

    with open(os.path.join(experiment_results_dir, "training_args.txt"), "w") as stream:
        stream.write(str(training_args))

    results_path = os.path.join(experiment_results_dir, "complete_results.json")
    if recover:
        complete_results["resources"]["model_revision"] = trainer.recovery_model_revision
        complete_results["run_fingerprint"] = run_info["fingerprint"]
        complete_results["expected_test_rows"] = expected_test_rows
        stop_if_requested()
        atomic_json(results_path, complete_results)
    else:
        with open(results_path, "w") as stream:
            json.dump(complete_results, stream, indent=2)

    if upload and "official" in experiment_name and not smoke:
        upload_folder = spec["results_dir"]
        if not experiment_results_dir.startswith(spec["results_dir"]):
            upload_folder = os.path.dirname(experiment_results_dir) or "."
        if is_placeholder_repo(HUGGINGFACE_REPO_ID):
            print(f"WARNING: HUGGINGFACE_REPO_ID is a placeholder ({HUGGINGFACE_REPO_ID}); skipping upload.")
        else:
            api = huggingface_hub.HfApi()
            api.upload_large_folder(
                folder_path=upload_folder,
                repo_id=HUGGINGFACE_REPO_ID,
                repo_type="model",
                private=False,
                num_workers=NUM_WORKERS,
                allow_patterns="*official*/**",
            )

    return complete_results
