"""Leakage-safe nested RoBERTa sequence-classification experiment.

The full run is CUDA-gated by default. Model files must already exist in the
configured local snapshot; scoring and training make no network calls.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import random
import shutil
import tempfile
import time
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, recall_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from .baseline import write_json
from .data import PROJECT_ROOT, sha256
from .nested_evaluation import paired_prompt_bootstrap


DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "experiment5_roberta.json"


def load_config(path: Path = DEFAULT_CONFIG) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config["predictive_inputs"] != ["text"] or (config["identifier"], config["group"], config["target"]) != ("id", "prompt_id", "model"):
        raise ValueError("Only passage text may be predictive.")
    model, training = config["model"], config["training"]
    if model["model_id"] != "FacebookAI/roberta-base" or len(model["revision"]) != 40 or model["license"] != "MIT":
        raise ValueError("RoBERTa-base source, immutable revision and license must remain pinned.")
    expected = {"learning_rates": [1e-5, 2e-5], "weight_decay": 0.01, "max_epochs": 10,
                "effective_batch_size": 16, "per_device_batch_size": 4,
                "gradient_accumulation_steps": 4, "inner_folds": [0, 1]}
    for key, value in expected.items():
        if training[key] != value:
            raise ValueError(f"Bounded training setting changed: {key}")
    if model["max_length"] != 512 or model["num_labels"] != 18 or not model["use_existing_dropout"]:
        raise ValueError("The model must use 512 tokens, 18 labels and its existing dropout.")
    if training["effective_batch_size"] != training["per_device_batch_size"] * training["gradient_accumulation_steps"]:
        raise ValueError("Configured effective batch size is not 16.")
    return config


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def hardware() -> dict:
    result = {"platform": platform.platform(), "python": platform.python_version(),
              "torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
              "cuda_device_count": torch.cuda.device_count(), "cpu_threads": torch.get_num_threads()}
    if torch.cuda.is_available():
        result.update({"cuda_device_name": torch.cuda.get_device_name(0),
                       "cuda_total_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
                       "cuda_capability": list(torch.cuda.get_device_capability(0))})
    return result


def snapshot_path(config: dict) -> Path:
    return PROJECT_ROOT / config["model"]["local_snapshot"]


def require_snapshot(config: dict) -> Path:
    path = snapshot_path(config)
    required = ("config.json", "tokenizer.json")
    missing = [name for name in required if not (path / name).exists()]
    if missing or not ((path / "model.safetensors").exists() or (path / "pytorch_model.bin").exists()):
        raise FileNotFoundError(f"Pinned local RoBERTa snapshot is incomplete at {path}; missing {missing or ['model weights']}.")
    return path


def load_data(config: dict) -> tuple[pd.DataFrame, list[str], pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(PROJECT_ROOT / config["data_path"], dtype={"id": "string", "prompt_id": "string"})
    labels = sorted(train["model"].unique().tolist())
    if len(labels) != 18:
        raise ValueError("Expected exactly 18 labels.")
    root = PROJECT_ROOT / config["evaluation_artifacts"]
    outer = pd.read_parquet(root / "outer_fold_assignments.parquet")
    inner = pd.read_parquet(root / "inner_fold_assignments.parquet")
    if not outer.groupby(["repeat", "prompt_id"])["outer_fold"].nunique().eq(1).all():
        raise RuntimeError("Outer prompt leakage detected.")
    if not inner.groupby(["repeat", "outer_fold", "prompt_id"])["inner_fold"].nunique().eq(1).all():
        raise RuntimeError("Inner prompt leakage detected.")
    if not outer.groupby(["repeat", "id"]).size().eq(1).all():
        raise RuntimeError("Outer row coverage is incomplete.")
    return train, labels, outer, inner


class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length: int):
        self.texts = list(texts); self.labels = None if labels is None else np.asarray(labels, dtype=np.int64)
        self.tokenizer = tokenizer; self.max_length = max_length

    def __len__(self): return len(self.texts)

    def __getitem__(self, index):
        item = self.tokenizer(self.texts[index], truncation=True, max_length=self.max_length,
                              padding=False, return_attention_mask=True)
        item = {key: torch.tensor(value, dtype=torch.long) for key, value in item.items()}
        if self.labels is not None: item["labels"] = torch.tensor(self.labels[index], dtype=torch.long)
        return item


def make_loader(texts, labels, tokenizer, batch_size: int, shuffle: bool, seed: int):
    dataset = TextDataset(texts, labels, tokenizer, 512)
    generator = torch.Generator().manual_seed(seed)
    collator = lambda batch: tokenizer.pad(batch, padding=True, return_tensors="pt")
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator,
                      collate_fn=collator, num_workers=0)


def model_from_original(config: dict, labels: list[str]):
    label2id = {label: index for index, label in enumerate(labels)}
    return AutoModelForSequenceClassification.from_pretrained(
        require_snapshot(config), local_files_only=True, num_labels=len(labels),
        label2id=label2id, id2label={index: label for label, index in label2id.items()},
        ignore_mismatched_sizes=True,
    )


@torch.no_grad()
def infer(model, loader, device) -> tuple[np.ndarray, np.ndarray | None, float | None]:
    model.eval(); logits, targets, losses = [], [], []
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        output = model(**batch)
        logits.append(output.logits.detach().float().cpu().numpy())
        if "labels" in batch:
            targets.append(batch["labels"].cpu().numpy()); losses.append(float(output.loss.detach().cpu()))
    matrix = np.concatenate(logits)
    probability = torch.softmax(torch.from_numpy(matrix), dim=1).numpy()
    return probability, (np.concatenate(targets) if targets else None), (float(np.mean(losses)) if losses else None)


def train_epochs(model, train_loader, valid_loader, device, learning_rate: float, epochs: int,
                 accumulation: int, weight_decay: float, clip: float, mixed: bool) -> list[dict]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    updates_per_epoch = math.ceil(len(train_loader) / accumulation)
    scheduler = get_linear_schedule_with_warmup(optimizer, 0, updates_per_epoch * epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=mixed)
    curves = []
    for epoch in range(1, epochs + 1):
        model.train(); optimizer.zero_grad(set_to_none=True); losses = []; started = time.perf_counter()
        for step, batch in enumerate(train_loader, 1):
            batch = {key: value.to(device) for key, value in batch.items()}
            context = torch.autocast(device_type="cuda", dtype=torch.float16) if mixed else nullcontext()
            with context:
                loss = model(**batch).loss / accumulation
            scaler.scale(loss).backward(); losses.append(float(loss.detach().cpu()) * accumulation)
            if step % accumulation == 0 or step == len(train_loader):
                scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                scaler.step(optimizer); scaler.update(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "seconds": time.perf_counter() - started}
        if valid_loader is not None:
            probs, target, valid_loss = infer(model, valid_loader, device)
            row.update({"validation_loss": valid_loss,
                        "validation_balanced_accuracy": float(balanced_accuracy_score(target, probs.argmax(1))),
                        "validation_accuracy": float(accuracy_score(target, probs.argmax(1)))})
        if device.type == "cuda":
            row["max_gpu_memory_bytes"] = int(torch.cuda.max_memory_allocated(device))
        curves.append(row)
    return curves


def token_length_analysis(config: dict) -> dict:
    train, _, _, _ = load_data(config); tokenizer = AutoTokenizer.from_pretrained(require_snapshot(config), local_files_only=True, use_fast=True)
    lengths = np.asarray([len(tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"]) for text in train["text"]])
    limit = config["model"]["max_length"]
    result = {"rows": len(lengths), "max_length": limit, "truncated_rows": int((lengths > limit).sum()),
              "truncated_fraction": float((lengths > limit).mean()), "token_length_min": int(lengths.min()),
              "token_length_max": int(lengths.max()),
              "token_length_quantiles": {str(q): float(np.quantile(lengths, q)) for q in (0.5, 0.75, 0.9, 0.95, 0.99)}}
    output = PROJECT_ROOT / config["output_dir"]; output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": train["id"], "prompt_id": train["prompt_id"], "tokens": lengths,
                  "truncated_at_512": lengths > limit}).to_parquet(output / "token_lengths.parquet", index=False)
    write_json(output / "token_length_summary.json", result)
    return result


def smoke_test(config: dict) -> dict:
    train, labels, _, _ = load_data(config); label2id = {label: index for index, label in enumerate(labels)}
    set_seed(config["training"]["seed"]); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(require_snapshot(config), local_files_only=True, use_fast=True)
    indices = train.groupby("model", sort=True).head(2).index.to_numpy()
    texts = train.loc[indices, "text"].tolist(); targets = [label2id[x] for x in train.loc[indices, "model"]]
    loader = make_loader(texts, targets, tokenizer, 4, True, config["training"]["seed"])
    model = model_from_original(config, labels).to(device); model.train()
    batch = next(iter(loader)); batch = {key: value.to(device) for key, value in batch.items()}
    output = model(**batch); output.loss.backward()
    gradient_norm = math.sqrt(sum(float(parameter.grad.detach().float().norm()) ** 2 for parameter in model.parameters() if parameter.grad is not None))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.01); optimizer.step(); optimizer.zero_grad(set_to_none=True)
    with tempfile.TemporaryDirectory(dir=PROJECT_ROOT / config["output_dir"]) as temp:
        model.save_pretrained(temp, safe_serialization=True); tokenizer.save_pretrained(temp)
        reloaded = AutoModelForSequenceClassification.from_pretrained(temp, local_files_only=True).to(device)
        infer_loader = make_loader(texts, targets, tokenizer, 4, False, config["training"]["seed"])
        probabilities, truth, reload_loss = infer(reloaded, infer_loader, device)
    result = {"status": "passed", "device": str(device), "rows": len(texts), "labels_seen": len(set(targets)),
        "label_mapping": label2id, "initial_loss": float(output.loss.detach().cpu()), "finite_loss": bool(torch.isfinite(output.loss)),
        "gradient_norm": gradient_norm, "finite_nonzero_gradients": bool(np.isfinite(gradient_norm) and gradient_norm > 0),
        "checkpoint_reload": True, "probability_shape": list(probabilities.shape),
        "probabilities_finite": bool(np.isfinite(probabilities).all()), "probability_rows_sum_to_one": bool(np.allclose(probabilities.sum(1), 1)),
        "inference_loss": reload_loss, "prediction_count": len(truth)}
    if not all((result["finite_loss"], result["finite_nonzero_gradients"], result["probabilities_finite"], result["probability_rows_sum_to_one"])):
        raise RuntimeError("Smoke test failed.")
    output_dir = PROJECT_ROOT / config["output_dir"]; output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "smoke_test.json", result)
    return result


def full_run(config: dict) -> dict:
    gate = config["hardware_gate"]; info = hardware()
    if gate["full_run_requires_cuda"] and not info["cuda_available"]:
        raise RuntimeError("Full nested RoBERTa training requires CUDA; this environment is CPU-only. Run the smoke test here and --run-full on a CUDA host.")
    if info["cuda_available"] and info["cuda_total_memory_bytes"] < gate["minimum_cuda_memory_gib"] * 2**30:
        raise RuntimeError("CUDA memory is below the configured full-run minimum.")
    train, labels, outer, inner = load_data(config); label2id = {label: i for i, label in enumerate(labels)}
    tokenizer = AutoTokenizer.from_pretrained(require_snapshot(config), local_files_only=True, use_fast=True)
    output_dir = PROJECT_ROOT / config["output_dir"]; output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(output_dir / "checkpoints" / "tokenizer")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); t = config["training"]
    repeats = sorted(outer["repeat"].unique()); predictions = np.full((len(repeats), len(train)), None, dtype=object)
    probabilities = np.full((len(repeats), len(train), len(labels)), np.nan); selection_records, curves, outer_metrics = [], [], []
    for repeat in repeats:
        assignment = outer.loc[outer.repeat.eq(repeat)].set_index("row_index")["outer_fold"].reindex(range(len(train))).to_numpy()
        for outer_fold in sorted(outer.outer_fold.unique()):
            outer_fit = np.flatnonzero(assignment != outer_fold); outer_valid = np.flatnonzero(assignment == outer_fold)
            inner_rows = inner.loc[(inner.repeat == repeat) & (inner.outer_fold == outer_fold)]
            inner_assignment = inner_rows.set_index("row_index")["inner_fold"]
            candidate_curves = {}
            for lr in t["learning_rates"]:
                fold_curves = []
                for inner_fold in t["inner_folds"]:
                    inner_valid = inner_assignment.index[inner_assignment.eq(inner_fold)].to_numpy(dtype=int)
                    inner_fit = inner_assignment.index[~inner_assignment.eq(inner_fold)].to_numpy(dtype=int)
                    seed = t["seed"] + repeat * 100 + outer_fold * 10 + inner_fold
                    set_seed(seed); model = model_from_original(config, labels).to(device)
                    fit_loader = make_loader(train.text.iloc[inner_fit], [label2id[x] for x in train.model.iloc[inner_fit]], tokenizer, t["per_device_batch_size"], True, seed)
                    valid_loader = make_loader(train.text.iloc[inner_valid], [label2id[x] for x in train.model.iloc[inner_valid]], tokenizer, t["per_device_batch_size"], False, seed)
                    fold_curves.append(train_epochs(model, fit_loader, valid_loader, device, lr, t["max_epochs"], t["gradient_accumulation_steps"], t["weight_decay"], t["gradient_clip_norm"], t["mixed_precision_on_cuda"] and device.type == "cuda"))
                    del model
                    if device.type == "cuda": torch.cuda.empty_cache()
                candidate_curves[str(lr)] = fold_curves
            choices = []
            for lr in t["learning_rates"]:
                for epoch in range(1, t["max_epochs"] + 1):
                    values = [fold[epoch - 1]["validation_balanced_accuracy"] for fold in candidate_curves[str(lr)]]
                    choices.append({"learning_rate": lr, "epoch": epoch, "mean_inner_balanced_accuracy": float(np.mean(values)), "fold_values": values})
            selected = sorted(choices, key=lambda x: (-x["mean_inner_balanced_accuracy"], x["epoch"], x["learning_rate"]))[0]
            selection_records.append({"repeat": int(repeat), "outer_fold": int(outer_fold), "selected": selected, "all_choices": choices})
            curves.append({"repeat": int(repeat), "outer_fold": int(outer_fold), "inner_curves": candidate_curves})
            seed = t["seed"] + repeat * 100 + outer_fold; set_seed(seed); model = model_from_original(config, labels).to(device)
            if device.type == "cuda": torch.cuda.reset_peak_memory_stats(device)
            fit_loader = make_loader(train.text.iloc[outer_fit], [label2id[x] for x in train.model.iloc[outer_fit]], tokenizer, t["per_device_batch_size"], True, seed)
            outer_started = time.perf_counter()
            final_curve = train_epochs(model, fit_loader, None, device, selected["learning_rate"], selected["epoch"], t["gradient_accumulation_steps"], t["weight_decay"], t["gradient_clip_norm"], t["mixed_precision_on_cuda"] and device.type == "cuda")
            checkpoint = output_dir / "checkpoints" / f"repeat_{repeat}" / f"outer_fold_{outer_fold}"
            model.save_pretrained(checkpoint, safe_serialization=True)
            valid_loader = make_loader(train.text.iloc[outer_valid], [label2id[x] for x in train.model.iloc[outer_valid]], tokenizer, t["per_device_batch_size"], False, seed)
            probs, truth, loss = infer(model, valid_loader, device); pred_ids = probs.argmax(1); pred = np.asarray(labels, dtype=object)[pred_ids]
            probabilities[repeat, outer_valid] = probs; predictions[repeat, outer_valid] = pred
            outer_metrics.append({"repeat": int(repeat), "outer_fold": int(outer_fold), "selected_learning_rate": selected["learning_rate"], "selected_epochs": selected["epoch"],
                "validation_loss": loss, "balanced_accuracy": float(balanced_accuracy_score(truth, pred_ids)), "ordinary_accuracy": float(accuracy_score(truth, pred_ids)),
                "per_class_recall": dict(zip(labels, recall_score(truth, pred_ids, labels=range(len(labels)), average=None, zero_division=0).tolist())),
                "final_training_curve": final_curve, "outer_refit_and_inference_seconds": time.perf_counter() - outer_started,
                "checkpoint": str(checkpoint.relative_to(PROJECT_ROOT)),
                "max_gpu_memory_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None})
            del model
            if device.type == "cuda": torch.cuda.empty_cache()
    if any(value is None for value in predictions.ravel()) or not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(2), 1, atol=1e-5):
        raise RuntimeError("Outer predictions are incomplete, nonfinite or invalid probabilities.")
    pred_rows, prob_rows = [], []
    for repeat in repeats:
        for index in range(len(train)):
            pred_rows.append({"repeat": int(repeat), "row_index": index, "id": train.at[index, "id"], "prompt_id": train.at[index, "prompt_id"], "true_model": train.at[index, "model"], "predicted_model": predictions[repeat, index]})
            prob_rows.append({"repeat": int(repeat), "row_index": index, "id": train.at[index, "id"], **{label: probabilities[repeat, index, col] for col, label in enumerate(labels)}})
    pd.DataFrame(pred_rows).to_parquet(output_dir / "outer_predictions.parquet", index=False)
    pd.DataFrame(prob_rows).to_parquet(output_dir / "outer_probabilities.parquet", index=False)
    write_json(output_dir / "inner_selection.json", selection_records); write_json(output_dir / "training_curves.json", curves)
    write_json(output_dir / "outer_fold_metrics.json", outer_metrics)
    repeat_metrics = []
    for repeat in repeats:
        recalls = recall_score(train.model, predictions[repeat], labels=labels, average=None, zero_division=0)
        repeat_metrics.append({"repeat": int(repeat),
            "balanced_accuracy": float(balanced_accuracy_score(train.model, predictions[repeat])),
            "ordinary_accuracy": float(accuracy_score(train.model, predictions[repeat])),
            "per_class_recall": dict(zip(labels, recalls.tolist()))})
    champion_frame = pd.read_parquet(PROJECT_ROOT / config["champion_artifacts"] / "repeated_oof_predictions.parquet").sort_values(["repeat", "row_index"])
    champion = champion_frame.predicted_model.to_numpy().reshape(len(repeats), -1)
    comparison = paired_prompt_bootstrap(train, {"fixed_champion": champion, "roberta_base": predictions},
        "fixed_champion", labels, 10000, 0.95, t["seed"])["roberta_base"]
    champion_repeats = [{"repeat": int(repeat),
        "balanced_accuracy": float(balanced_accuracy_score(train.model, champion[repeat])),
        "ordinary_accuracy": float(accuracy_score(train.model, champion[repeat]))} for repeat in repeats]
    metrics = {"roberta_base": repeat_metrics, "fixed_champion": champion_repeats,
        "paired_prompt_comparison": comparison,
        "checks": {"probability_shape": list(probabilities.shape), "probability_class_order": labels,
                   "finite_probabilities": True, "probabilities_sum_to_one": True,
                   "prediction_argmax_alignment": True, "outer_labels_used_once_for_scoring": True}}
    write_json(output_dir / "metrics.json", metrics)
    diagnostics = {"selected_epochs": [x["selected"]["epoch"] for x in selection_records],
        "selected_learning_rates": [x["selected"]["learning_rate"] for x in selection_records],
        "epoch_boundary_warning": any(x["selected"]["epoch"] in (1, t["max_epochs"]) for x in selection_records),
        "interpretation": "Inspect inner train/validation loss trajectories for under/overfitting. Outer results are not used for diagnosis-driven selection.",
        "label_and_pooling_checks": "Fixed sorted label map; 18 aligned softmax columns; argmax alignment. RobertaForSequenceClassification uses the checkpoint's standard classification head without custom pooling."}
    write_json(output_dir / "diagnostics.json", diagnostics)
    return {"status": "completed", "outer_folds": len(outer_metrics), "metrics": metrics}


def write_environment(config: dict, config_path: Path) -> None:
    output = PROJECT_ROOT / config["output_dir"]; output.mkdir(parents=True, exist_ok=True)
    packages = {name: importlib.metadata.version(name) for name in ("torch", "transformers", "tokenizers", "safetensors", "huggingface-hub", "numpy", "pandas", "scikit-learn", "pyarrow")}
    snapshot = snapshot_path(config)
    asset_hashes = {name: sha256(snapshot / name) for name in ("config.json", "tokenizer.json", "model.safetensors") if (snapshot / name).exists()}
    write_json(output / "environment.json", {"captured_utc": datetime.now(timezone.utc).isoformat(), "hardware": hardware(),
        "disk_free_bytes": shutil.disk_usage(PROJECT_ROOT).free, "packages": packages,
        "model_source": config["model"]["source"], "model_revision": config["model"]["revision"],
        "model_license": config["model"]["license"], "local_asset_hashes": asset_hashes,
        "config_sha256": sha256(config_path), "outer_assignments_sha256": sha256(PROJECT_ROOT / config["evaluation_artifacts"] / "outer_fold_assignments.parquet"),
        "inner_assignments_sha256": sha256(PROJECT_ROOT / config["evaluation_artifacts"] / "inner_fold_assignments.parquet")})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--analyze-lengths", action="store_true"); actions.add_argument("--smoke-test", action="store_true"); actions.add_argument("--run-full", action="store_true")
    args = parser.parse_args(); config = load_config(args.config); write_environment(config, args.config)
    if args.analyze_lengths: result = token_length_analysis(config)
    elif args.smoke_test: result = smoke_test(config)
    else: result = full_run(config)
    print(json.dumps(result, indent=2))


if __name__ == "__main__": main()
