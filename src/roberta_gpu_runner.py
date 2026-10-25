"""Resumable CUDA runner for the frozen experiment5 RoBERTa protocol."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, recall_score

from .baseline import write_json
from .data import PROJECT_ROOT, sha256
from .nested_evaluation import paired_prompt_bootstrap
from .roberta_experiment import (DEFAULT_CONFIG, hardware, infer, load_config, load_data,
    make_loader, model_from_original, require_snapshot, set_seed, train_epochs)
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    write_json(temporary, value)
    os.replace(temporary, path)


def require_cuda(config: dict) -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("This command requires CUDA. No paid compute is provisioned by this project.")
    device = torch.device("cuda:0")
    total = torch.cuda.get_device_properties(device).total_memory
    if total < config["hardware_gate"]["minimum_cuda_memory_gib"] * 2**30:
        raise RuntimeError(f"GPU has {total / 2**30:.1f} GiB; configured minimum is 8 GiB.")
    return device


def protocol_identity(config_path: Path, config: dict) -> dict:
    root = PROJECT_ROOT / config["evaluation_artifacts"]
    snapshot = require_snapshot(config)
    return {"config_sha256": sha256(config_path),
        "outer_assignments_sha256": sha256(root / "outer_fold_assignments.parquet"),
        "inner_assignments_sha256": sha256(root / "inner_fold_assignments.parquet"),
        "train_sha256": sha256(PROJECT_ROOT / config["data_path"]),
        "model_revision": config["model"]["revision"],
        "model_weights_sha256": sha256(snapshot / "model.safetensors")}


def state_path(config: dict) -> Path:
    return PROJECT_ROOT / config["output_dir"] / "gpu_jobs" / "job_status.json"


def update_status(config: dict, identity: dict, event: dict) -> None:
    path = state_path(config)
    if path.exists():
        state = json.loads(path.read_text(encoding="utf-8"))
        if state["protocol_identity"] != identity:
            raise RuntimeError("Existing GPU job state belongs to a different frozen protocol.")
    else:
        state = {"status": "initialized", "protocol_identity": identity, "events": []}
    state["events"].append(event); state["status"] = event["status"]
    atomic_json(path, state)


def indices_for_outer(outer: pd.DataFrame, repeat: int, outer_fold: int, n_rows: int):
    assignment = outer.loc[outer.repeat.eq(repeat)].set_index("row_index")["outer_fold"].reindex(range(n_rows)).to_numpy()
    return np.flatnonzero(assignment != outer_fold), np.flatnonzero(assignment == outer_fold)


def fit_result_path(config: dict, repeat: int, outer_fold: int, lr: float, inner_fold: int) -> Path:
    return PROJECT_ROOT / config["output_dir"] / "gpu_jobs" / f"repeat_{repeat}" / f"outer_{outer_fold}" / "inner" / f"lr_{lr:.0e}_fold_{inner_fold}.json"


def completed_result(path: Path, identity: dict) -> dict | None:
    if not path.exists(): return None
    result = json.loads(path.read_text(encoding="utf-8"))
    if result.get("protocol_identity") != identity or result.get("status") != "completed":
        raise RuntimeError(f"Incompatible or incomplete saved result: {path}")
    return result


def run_one_inner(config: dict, config_path: Path, repeat: int, outer_fold: int,
                  lr: float, inner_fold: int) -> dict:
    identity = protocol_identity(config_path, config); path = fit_result_path(config, repeat, outer_fold, lr, inner_fold)
    saved = completed_result(path, identity)
    if saved is not None:
        print(f"SKIP completed {path}", flush=True); return saved
    device = require_cuda(config); train, labels, _, inner = load_data(config)
    rows = inner.loc[(inner.repeat == repeat) & (inner.outer_fold == outer_fold)].set_index("row_index")["inner_fold"]
    fit = rows.index[~rows.eq(inner_fold)].to_numpy(dtype=int); valid = rows.index[rows.eq(inner_fold)].to_numpy(dtype=int)
    if set(train.prompt_id.iloc[fit]) & set(train.prompt_id.iloc[valid]): raise RuntimeError("Inner prompt leakage.")
    label2id = {label: i for i, label in enumerate(labels)}; tokenizer = AutoTokenizer.from_pretrained(require_snapshot(config), local_files_only=True, use_fast=True)
    seed = config["training"]["seed"] + repeat * 100 + outer_fold * 10 + inner_fold
    set_seed(seed); torch.cuda.reset_peak_memory_stats(device); model = model_from_original(config, labels).to(device)
    t = config["training"]
    fit_loader = make_loader(train.text.iloc[fit], [label2id[x] for x in train.model.iloc[fit]], tokenizer, t["per_device_batch_size"], True, seed)
    valid_loader = make_loader(train.text.iloc[valid], [label2id[x] for x in train.model.iloc[valid]], tokenizer, t["per_device_batch_size"], False, seed)
    started = time.perf_counter()
    curves = train_epochs(model, fit_loader, valid_loader, device, lr, t["max_epochs"], t["gradient_accumulation_steps"], t["weight_decay"], t["gradient_clip_norm"], t["mixed_precision_on_cuda"])
    result = {"status": "completed", "protocol_identity": identity, "repeat": repeat, "outer_fold": outer_fold,
        "inner_fold": inner_fold, "learning_rate": lr, "seed": seed, "fit_rows": len(fit), "validation_rows": len(valid),
        "curves": curves, "wall_seconds": time.perf_counter() - started,
        "peak_gpu_memory_bytes": int(torch.cuda.max_memory_allocated(device)), "precision": "fp16 autocast with fp32 GradScaler" if t["mixed_precision_on_cuda"] else "fp32"}
    atomic_json(path, result); del model; torch.cuda.empty_cache(); return result


def select_inner(config: dict, config_path: Path, repeat: int, outer_fold: int) -> dict:
    t = config["training"]; results = []
    for lr in t["learning_rates"]:
        for inner_fold in t["inner_folds"]:
            result = completed_result(fit_result_path(config, repeat, outer_fold, lr, inner_fold), protocol_identity(config_path, config))
            if result is None: raise RuntimeError("All four declared inner fits must complete before selection.")
            results.append(result)
    choices = []
    for lr in t["learning_rates"]:
        matching = [x for x in results if x["learning_rate"] == lr]
        for epoch in range(1, t["max_epochs"] + 1):
            values = [x["curves"][epoch - 1]["validation_balanced_accuracy"] for x in matching]
            choices.append({"learning_rate": lr, "epoch": epoch, "fold_values": values,
                            "mean_inner_balanced_accuracy": float(np.mean(values))})
    selected = sorted(choices, key=lambda x: (-x["mean_inner_balanced_accuracy"], x["epoch"], x["learning_rate"]))[0]
    output = {"status": "selected", "protocol_identity": protocol_identity(config_path, config),
              "repeat": repeat, "outer_fold": outer_fold, "rule": "max mean inner balanced accuracy; ties: lower epoch, then lower LR",
              "selected": selected, "all_choices": choices}
    path = PROJECT_ROOT / config["output_dir"] / "gpu_jobs" / f"repeat_{repeat}" / f"outer_{outer_fold}" / "inner_selection.json"
    atomic_json(path, output); return output


def stage_first_outer(config: dict, config_path: Path) -> dict:
    identity = protocol_identity(config_path, config); update_status(config, identity, {"status": "first_outer_inner_running", "time": time.time()})
    for lr in config["training"]["learning_rates"]:
        for inner_fold in config["training"]["inner_folds"]:
            run_one_inner(config, config_path, 0, 0, lr, inner_fold)
    selection = select_inner(config, config_path, 0, 0)
    update_status(config, identity, {"status": "first_outer_inner_complete_review_required", "time": time.time(), "selection": selection["selected"]})
    return selection


def review_first_outer(config: dict, config_path: Path) -> dict:
    selection = select_inner(config, config_path, 0, 0); all_values = selection["all_choices"]
    finite = all(np.isfinite(x["mean_inner_balanced_accuracy"]) for x in all_values)
    result_paths = [fit_result_path(config, 0, 0, lr, f) for lr in config["training"]["learning_rates"] for f in config["training"]["inner_folds"]]
    results = [json.loads(x.read_text()) for x in result_paths]
    losses_finite = all(np.isfinite(e["train_loss"]) and np.isfinite(e["validation_loss"]) for r in results for e in r["curves"])
    review = {"status": "review_ready", "automatic_integrity_pass": bool(finite and losses_finite),
        "selected": selection["selected"], "best_at_epoch_limit": selection["selected"]["epoch"] == config["training"]["max_epochs"],
        "notes": "Review curves for loss divergence, chance-level learning, or validation collapse. Epoch-limit selection may indicate underfitting but is not itself a code failure. No outer labels were read."}
    path = PROJECT_ROOT / config["output_dir"] / "gpu_jobs" / "first_outer_inner_review.json"; atomic_json(path, review)
    return review


def outer_result_path(config: dict, repeat: int, outer_fold: int) -> Path:
    return PROJECT_ROOT / config["output_dir"] / "gpu_jobs" / f"repeat_{repeat}" / f"outer_{outer_fold}" / "outer_result.json"


def run_one_outer(config: dict, config_path: Path, repeat: int, outer_fold: int, selection: dict) -> dict:
    identity = protocol_identity(config_path, config); path = outer_result_path(config, repeat, outer_fold)
    saved = completed_result(path, identity)
    checkpoint = path.parent / "checkpoint"
    prediction_path, probability_path = path.parent / "predictions.parquet", path.parent / "probabilities.parquet"
    if saved is not None:
        if not checkpoint.exists() or not prediction_path.exists() or not probability_path.exists():
            raise RuntimeError("Outer result is marked complete but an output is missing.")
        print(f"SKIP completed {path}", flush=True); return saved
    device = require_cuda(config); train, labels, outer, _ = load_data(config); fit, valid = indices_for_outer(outer, repeat, outer_fold, len(train))
    if set(train.prompt_id.iloc[fit]) & set(train.prompt_id.iloc[valid]): raise RuntimeError("Outer prompt leakage.")
    label2id = {label: i for i, label in enumerate(labels)}; tokenizer = AutoTokenizer.from_pretrained(require_snapshot(config), local_files_only=True, use_fast=True)
    t = config["training"]; seed = t["seed"] + repeat * 100 + outer_fold; set_seed(seed); torch.cuda.reset_peak_memory_stats(device)
    model = model_from_original(config, labels).to(device)
    fit_loader = make_loader(train.text.iloc[fit], [label2id[x] for x in train.model.iloc[fit]], tokenizer, t["per_device_batch_size"], True, seed)
    valid_loader = make_loader(train.text.iloc[valid], [label2id[x] for x in train.model.iloc[valid]], tokenizer, t["per_device_batch_size"], False, seed)
    started = time.perf_counter(); curve = train_epochs(model, fit_loader, None, device, selection["learning_rate"], selection["epoch"], t["gradient_accumulation_steps"], t["weight_decay"], t["gradient_clip_norm"], t["mixed_precision_on_cuda"])
    model.save_pretrained(checkpoint, safe_serialization=True); probabilities, truth, validation_loss = infer(model, valid_loader, device)
    predicted_ids = probabilities.argmax(1); predicted = np.asarray(labels, dtype=object)[predicted_ids]
    pred_frame = pd.DataFrame({"repeat": repeat, "outer_fold": outer_fold, "row_index": valid,
        "id": train.id.iloc[valid].to_numpy(), "prompt_id": train.prompt_id.iloc[valid].to_numpy(),
        "true_model": train.model.iloc[valid].to_numpy(), "predicted_model": predicted})
    prob_frame = pd.DataFrame(probabilities, columns=labels); prob_frame.insert(0, "id", train.id.iloc[valid].to_numpy()); prob_frame.insert(0, "row_index", valid); prob_frame.insert(0, "outer_fold", outer_fold); prob_frame.insert(0, "repeat", repeat)
    pred_frame.to_parquet(prediction_path, index=False); prob_frame.to_parquet(probability_path, index=False)
    result = {"status": "completed", "protocol_identity": identity, "repeat": repeat, "outer_fold": outer_fold,
        "selected_learning_rate": selection["learning_rate"], "selected_epochs": selection["epoch"], "seed": seed,
        "fit_rows": len(fit), "validation_rows": len(valid), "validation_loss": validation_loss,
        "balanced_accuracy": float(balanced_accuracy_score(truth, predicted_ids)), "ordinary_accuracy": float(accuracy_score(truth, predicted_ids)),
        "per_class_recall": dict(zip(labels, recall_score(truth, predicted_ids, labels=range(len(labels)), average=None, zero_division=0).tolist())),
        "training_curve": curve, "wall_seconds": time.perf_counter() - started,
        "peak_gpu_memory_bytes": int(torch.cuda.max_memory_allocated(device)), "checkpoint": str(checkpoint.relative_to(PROJECT_ROOT))}
    atomic_json(path, result); del model; torch.cuda.empty_cache(); return result


def finalize(config: dict, config_path: Path) -> dict:
    train, labels, outer, _ = load_data(config); repeats = sorted(outer.repeat.unique()); all_pred, all_prob, fold_results = [], [], []
    identity = protocol_identity(config_path, config)
    for repeat in repeats:
        for outer_fold in sorted(outer.outer_fold.unique()):
            path = outer_result_path(config, int(repeat), int(outer_fold)); fold_results.append(completed_result(path, identity))
            all_pred.append(pd.read_parquet(path.parent / "predictions.parquet")); all_prob.append(pd.read_parquet(path.parent / "probabilities.parquet"))
    pred = pd.concat(all_pred).sort_values(["repeat", "row_index"]).reset_index(drop=True); prob = pd.concat(all_prob).sort_values(["repeat", "row_index"]).reset_index(drop=True)
    if len(pred) != len(train) * len(repeats) or not pred.groupby(["repeat", "row_index"]).size().eq(1).all(): raise RuntimeError("Final outer row coverage is invalid.")
    if prob.columns.tolist()[4:] != labels or not np.isfinite(prob[labels].to_numpy()).all() or not np.allclose(prob[labels].sum(1), 1, atol=1e-5): raise RuntimeError("Final probabilities are invalid or misaligned.")
    if not np.array_equal(prob[labels].idxmax(axis=1), pred.predicted_model): raise RuntimeError("Probability argmax does not match predictions.")
    output = PROJECT_ROOT / config["output_dir"]; pred.to_parquet(output / "outer_predictions.parquet", index=False); prob.to_parquet(output / "outer_probabilities.parquet", index=False)
    matrix = pred.predicted_model.to_numpy().reshape(len(repeats), len(train)); champion_frame = pd.read_parquet(PROJECT_ROOT / config["champion_artifacts"] / "repeated_oof_predictions.parquet").sort_values(["repeat", "row_index"])
    champion = champion_frame.predicted_model.to_numpy().reshape(len(repeats), len(train)); repeat_metrics = []
    for repeat in repeats:
        recalls = recall_score(train.model, matrix[repeat], labels=labels, average=None, zero_division=0)
        repeat_metrics.append({"repeat": int(repeat), "balanced_accuracy": float(balanced_accuracy_score(train.model, matrix[repeat])),
            "ordinary_accuracy": float(accuracy_score(train.model, matrix[repeat])), "per_class_recall": dict(zip(labels, recalls.tolist()))})
    comparison = paired_prompt_bootstrap(train, {"fixed_champion": champion, "roberta_base": matrix}, "fixed_champion", labels, 10000, .95, config["training"]["seed"])["roberta_base"]
    metrics = {"status": "completed", "protocol_identity": identity, "roberta_repeat_metrics": repeat_metrics,
        "fixed_champion_repeat_balanced_accuracy": [float(balanced_accuracy_score(train.model, champion[r])) for r in repeats],
        "paired_prompt_comparison": comparison, "outer_fold_results": fold_results,
        "warnings": "Repeated predictions are not independent; bootstrap resamples prompts and averages repeats within each draw."}
    atomic_json(output / "gpu_metrics.json", metrics); return metrics


def resume_full(config: dict, config_path: Path) -> dict:
    output = PROJECT_ROOT / config["output_dir"]; diagnostic_path = output / "gpu_diagnostics" / "results.json"; benchmark_path = output / "gpu_benchmark.json"; review_path = output / "gpu_jobs" / "first_outer_inner_review.json"
    if not diagnostic_path.exists() or json.loads(diagnostic_path.read_text())["status"] != "passed": raise RuntimeError("Passing GPU diagnostics are required first.")
    if not benchmark_path.exists(): raise RuntimeError("GPU benchmark is required first.")
    if not review_path.exists() or not json.loads(review_path.read_text())["automatic_integrity_pass"]: raise RuntimeError("Run and inspect --review-first-inner before resuming.")
    identity = protocol_identity(config_path, config); update_status(config, identity, {"status": "full_protocol_running", "time": time.time()})
    _, _, outer, _ = load_data(config)
    for repeat in sorted(outer.repeat.unique()):
        for outer_fold in sorted(outer.outer_fold.unique()):
            for lr in config["training"]["learning_rates"]:
                for inner_fold in config["training"]["inner_folds"]:
                    run_one_inner(config, config_path, int(repeat), int(outer_fold), lr, inner_fold)
            selection = select_inner(config, config_path, int(repeat), int(outer_fold))
            run_one_outer(config, config_path, int(repeat), int(outer_fold), selection["selected"])
    metrics = finalize(config, config_path); update_status(config, identity, {"status": "completed", "time": time.time()}); return metrics


def gpu_diagnostics(config: dict, config_path: Path) -> dict:
    device = require_cuda(config); train, labels, _, _ = load_data(config); label2id = {x: i for i, x in enumerate(labels)}
    tokenizer = AutoTokenizer.from_pretrained(require_snapshot(config), local_files_only=True, use_fast=True); seed = config["training"]["seed"]; set_seed(seed)
    indices = train.groupby("model", sort=True).head(2).index.to_numpy(); texts = train.text.iloc[indices]; targets = [label2id[x] for x in train.model.iloc[indices]]
    loader = make_loader(texts, targets, tokenizer, 4, False, seed); model = model_from_original(config, labels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01); model.train(); batch = next(iter(loader)); batch = {k: v.to(device) for k, v in batch.items()}; loss = model(**batch).loss; loss.backward(); optimizer.step(); optimizer.zero_grad(set_to_none=True)
    model.eval(); before, _, _ = infer(model, loader, device)
    checkpoint = PROJECT_ROOT / config["output_dir"] / "gpu_diagnostics" / "reload_checkpoint"; model.save_pretrained(checkpoint, safe_serialization=True)
    reloaded = AutoModelForSequenceClassification.from_pretrained(checkpoint, local_files_only=True).to(device); reloaded.eval(); after, _, _ = infer(reloaded, loader, device)
    reload = {"predictions_identical": bool(np.array_equal(before.argmax(1), after.argmax(1))), "max_probability_absolute_difference": float(np.max(np.abs(before - after))), "tolerance": 1e-6}
    # Tiny-set memorization diagnostic; deliberately not a validation experiment.
    tiny_idx = train.groupby("model", sort=True).head(1).index.to_numpy()[:16]; tiny_text = train.text.iloc[tiny_idx]; tiny_y = [label2id[x] for x in train.model.iloc[tiny_idx]]
    set_seed(seed); tiny_model = model_from_original(config, labels).to(device); tiny_loader = make_loader(tiny_text, tiny_y, tokenizer, 4, True, seed)
    opt = torch.optim.AdamW(tiny_model.parameters(), lr=2e-5, weight_decay=0.01); history = []
    for epoch in range(1, 101):
        tiny_model.train()
        for tiny_batch in tiny_loader:
            tiny_batch = {k: v.to(device) for k, v in tiny_batch.items()}; tiny_loss = tiny_model(**tiny_batch).loss; tiny_loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
        probs, truth, eval_loss = infer(tiny_model, make_loader(tiny_text, tiny_y, tokenizer, 4, False, seed), device); accuracy = float((probs.argmax(1) == truth).mean())
        history.append({"epoch": epoch, "loss": eval_loss, "training_accuracy": accuracy})
        if accuracy >= 0.99: break
    result = {"status": "passed" if reload["predictions_identical"] and reload["max_probability_absolute_difference"] <= 1e-6 and history[-1]["training_accuracy"] >= .99 else "failed",
        "protocol_identity": protocol_identity(config_path, config), "reload_check": reload,
        "tiny_overfit": {"rows": len(tiny_idx), "diagnostic_only": True, "history": history, "final_training_accuracy": history[-1]["training_accuracy"]},
        "peak_gpu_memory_bytes": int(torch.cuda.max_memory_allocated(device))}
    atomic_json(PROJECT_ROOT / config["output_dir"] / "gpu_diagnostics" / "results.json", result); return result


def benchmark(config: dict, config_path: Path) -> dict:
    device = require_cuda(config); train, labels, outer, _ = load_data(config); label2id = {x: i for i, x in enumerate(labels)}; t = config["training"]
    fit, _ = indices_for_outer(outer, 0, 0, len(train)); tokenizer = AutoTokenizer.from_pretrained(require_snapshot(config), local_files_only=True, use_fast=True)
    seed = t["seed"]; set_seed(seed); model = model_from_original(config, labels).to(device); loader = make_loader(train.text.iloc[fit], [label2id[x] for x in train.model.iloc[fit]], tokenizer, t["per_device_batch_size"], True, seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=.01); scaler = torch.amp.GradScaler("cuda", enabled=t["mixed_precision_on_cuda"]); torch.cuda.reset_peak_memory_stats(device)
    warmup, measured, accumulation = 2, 10, t["gradient_accumulation_steps"]; iterator = iter(loader); samples = tokens = 0; started = None
    optimizer.zero_grad(set_to_none=True)
    for update in range(warmup + measured):
        for _ in range(accumulation):
            batch = next(iterator); samples += batch["input_ids"].shape[0] if update >= warmup else 0; tokens += int(batch["attention_mask"].sum()) if update >= warmup else 0
            batch = {k: v.to(device) for k, v in batch.items()}; context = torch.autocast("cuda", dtype=torch.float16) if t["mixed_precision_on_cuda"] else nullcontext()
            with context: loss = model(**batch).loss / accumulation
            scaler.scale(loss).backward()
        scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
        if update == warmup - 1: torch.cuda.synchronize(); started = time.perf_counter()
    torch.cuda.synchronize(); seconds = time.perf_counter() - started
    seconds_per_update = seconds / measured
    inner_rows = [899, 900]; inner_updates_epoch = [math.ceil(math.ceil(n / t["per_device_batch_size"]) / accumulation) for n in inner_rows]
    outer_updates_epoch = math.ceil(math.ceil(1800 / t["per_device_batch_size"]) / accumulation)
    upper_updates = 9 * (2 * sum(inner_updates_epoch) * t["max_epochs"] + outer_updates_epoch * t["max_epochs"])
    result = {"status": "completed", "protocol_identity": protocol_identity(config_path, config), "dynamic_padding": True,
        "max_length": 512, "per_device_batch_size": 4, "gradient_accumulation_steps": 4, "effective_batch_size": 16,
        "precision": "fp16 autocast with fp32 GradScaler" if t["mixed_precision_on_cuda"] else "fp32",
        "measured_optimizer_steps": measured, "seconds": seconds, "seconds_per_optimizer_step": seconds_per_update,
        "samples_per_second": samples / seconds, "nonpadding_tokens_per_second": tokens / seconds,
        "peak_gpu_memory_bytes": int(torch.cuda.max_memory_allocated(device)),
        "estimated_full_protocol_upper_bound_hours": seconds_per_update * upper_updates / 3600,
        "estimate_note": "Compute-only estimate from measured optimizer steps; excludes validation, checkpoint I/O and startup. Outer refits use selected epochs, so the 10-epoch value is an upper bound."}
    atomic_json(PROJECT_ROOT / config["output_dir"] / "gpu_benchmark.json", result); return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--gpu-diagnostics", action="store_true"); actions.add_argument("--benchmark", action="store_true")
    actions.add_argument("--stage-first-outer", action="store_true"); actions.add_argument("--review-first-inner", action="store_true")
    actions.add_argument("--resume-full", action="store_true")
    args = parser.parse_args(); config = load_config(args.config)
    if args.gpu_diagnostics: result = gpu_diagnostics(config, args.config)
    elif args.benchmark: result = benchmark(config, args.config)
    elif args.stage_first_outer: result = stage_first_outer(config, args.config)
    elif args.review_first_inner: result = review_first_outer(config, args.config)
    else: result = resume_full(config, args.config)
    print(json.dumps(result, indent=2))


if __name__ == "__main__": main()
