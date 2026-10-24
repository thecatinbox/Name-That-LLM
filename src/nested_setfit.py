"""Nested prompt-grouped evaluation of SetFit and the existing classical pipeline."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import pandas as pd
from sklearn.metrics import recall_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from .baseline import build_pipeline, write_json
from .data import PROJECT_ROOT, sha256, training_inputs
from .style_experiments import combine_blocks, paired_prompt_bootstrap
from .style_features import build_style_pipeline, make_style_block
from .validation import score_predictions


def _grouped_splits(train: pd.DataFrame, indices: np.ndarray, n_splits: int, seed: int,
                    labels: list[str]) -> list[tuple[np.ndarray, np.ndarray]]:
    inputs = training_inputs(train)
    subset_y = inputs.y.iloc[indices].reset_index(drop=True)
    subset_groups = inputs.groups.iloc[indices].reset_index(drop=True)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    result = []
    for local_fit, local_valid in splitter.split(np.zeros(len(indices)), subset_y, subset_groups):
        fit_index, valid_index = indices[local_fit], indices[local_valid]
        if set(train["prompt_id"].iloc[fit_index]) & set(train["prompt_id"].iloc[valid_index]):
            raise RuntimeError("Prompt leakage in nested validation split.")
        if set(train["model"].iloc[fit_index]) != set(labels) or set(train["model"].iloc[valid_index]) != set(labels):
            raise ValueError("A nested split does not contain every class in both partitions.")
        result.append((fit_index, valid_index))
    if len(result) != n_splits:
        raise RuntimeError("Nested splitter did not produce the configured number of folds.")
    return result


def _parameter_grid(config: dict) -> list[dict]:
    grid = [
        {"style_weight": float(weight), "C": float(c_value)}
        for weight in config["classical_grid"]["style_weights"]
        for c_value in config["classical_grid"]["classifier_C_values"]
    ]
    if not grid or any(not np.isfinite(item[key]) or item[key] <= 0 for item in grid for key in ("style_weight", "C")):
        raise ValueError("Classical style weights and C values must be positive finite values.")
    return grid


def _select_by_inner_score(candidate_metrics: list[dict], score_key: str) -> int:
    if not candidate_metrics:
        raise ValueError("At least one candidate is required for inner-fold selection.")
    if any(not np.isfinite(candidate[score_key]) for candidate in candidate_metrics):
        raise ValueError("Inner-fold candidate scores must be finite.")
    return max(range(len(candidate_metrics)), key=lambda index: (candidate_metrics[index][score_key], -index))


def _fit_setfit(texts: pd.Series, targets: pd.Series, validation_texts: pd.Series,
                labels: list[str], options: dict, seed: int) -> tuple[np.ndarray, int]:
    import torch
    from datasets import Dataset
    from setfit import SetFitModel, Trainer, TrainingArguments

    torch.set_num_threads(options["torch_threads"])
    torch.manual_seed(seed)
    label_to_id = {label: index for index, label in enumerate(labels)}
    encoded_targets = [label_to_id[label] for label in targets]
    dataset = Dataset.from_dict({"text": texts.tolist(), "label": encoded_targets})
    model = SetFitModel.from_pretrained(
        options["model_id"],
        revision=options["model_revision"],
        labels=labels,
        device=options["device"],
        local_files_only=True,
    )
    with tempfile.TemporaryDirectory(prefix="nested-setfit-") as temporary:
        arguments = TrainingArguments(
            output_dir=temporary,
            batch_size=options["batch_size"],
            num_epochs=1,
            max_steps=options["max_steps"],
            num_iterations=options["num_iterations"],
            body_learning_rate=options["body_learning_rate"],
            max_length=options["max_length"],
            seed=seed,
            report_to="none",
            logging_strategy="no",
            save_strategy="no",
            show_progress_bar=False,
        )
        trainer = Trainer(model=model, args=arguments, train_dataset=dataset)
        trainer.train()
        raw_predictions = np.asarray(model.predict(
            validation_texts.tolist(),
            batch_size=options["inference_batch_size"],
            show_progress_bar=False,
        ))
    if raw_predictions.ndim != 1 or len(raw_predictions) != len(validation_texts):
        raise ValueError("SetFit returned predictions with an unexpected shape.")
    if np.issubdtype(raw_predictions.dtype, np.integer):
        if not np.isin(raw_predictions, np.arange(len(labels))).all():
            raise ValueError("SetFit returned class IDs outside the fixed label mapping.")
        predictions = np.asarray(labels, dtype=object)[raw_predictions.astype(int)]
    else:
        predictions = raw_predictions.astype(str)
        if not set(predictions).issubset(set(labels)):
            raise ValueError("SetFit returned labels outside the fixed label mapping.")
    return predictions, int(options["max_steps"])


def _select_classical(train: pd.DataFrame, inputs, inner_splits: list[tuple[np.ndarray, np.ndarray]],
                      grid: list[dict], base_config: dict, outer_fold: int) -> tuple[dict, list[dict]]:
    scores = {index: [] for index in range(len(grid))}
    for inner_fold, (fit_index, valid_index) in enumerate(inner_splits):
        template = build_pipeline(base_config)
        text_union = template.named_steps["features"]
        text_fit = text_union.fit_transform(inputs.X.iloc[fit_index], inputs.y.iloc[fit_index]).tocsr()
        text_valid = text_union.transform(inputs.X.iloc[valid_index]).tocsr()
        style_block = make_style_block(include_raw_lengths=False)
        style_fit = style_block.fit_transform(inputs.X.iloc[fit_index], inputs.y.iloc[fit_index])
        style_valid = style_block.transform(inputs.X.iloc[valid_index])
        for candidate_index, candidate in enumerate(grid):
            blocks = {"tfidf": True, "style": True, "style_weight": candidate["style_weight"]}
            classifier = build_pipeline(base_config).named_steps["classifier"].set_params(C=candidate["C"])
            classifier.fit(combine_blocks(text_fit, style_fit, blocks), inputs.y.iloc[fit_index])
            predictions = classifier.predict(combine_blocks(text_valid, style_valid, blocks))
            scores[candidate_index].append(score_predictions(inputs.y.iloc[valid_index], predictions))
        print(
            f"  outer {outer_fold + 1}, inner {inner_fold + 1}/{len(inner_splits)} "
            f"classical grid complete",
            flush=True,
        )
    details = [
        {
            **grid[index],
            "inner_fold_balanced_accuracy": values,
            "mean_inner_balanced_accuracy": float(np.mean(values)),
        }
        for index, values in scores.items()
    ]
    best_index = _select_by_inner_score(details, "mean_inner_balanced_accuracy")
    return grid[best_index], details


def _select_setfit(train: pd.DataFrame, inputs, inner_splits: list[tuple[np.ndarray, np.ndarray]],
                   labels: list[str], options: dict, outer_fold: int) -> tuple[dict, list[dict]]:
    details = []
    for learning_rate_index, learning_rate in enumerate(options["learning_rates"]):
        fold_scores, steps = [], []
        for inner_fold, (fit_index, valid_index) in enumerate(inner_splits):
            started = time.perf_counter()
            candidate_options = {**options, "body_learning_rate": float(learning_rate)}
            predictions, step_count = _fit_setfit(
                inputs.X.iloc[fit_index],
                inputs.y.iloc[fit_index],
                inputs.X.iloc[valid_index],
                labels,
                candidate_options,
                seed=options["seed"] + outer_fold * 100 + inner_fold,
            )
            score = score_predictions(inputs.y.iloc[valid_index], predictions)
            fold_scores.append(score)
            steps.append(step_count)
            print(
                f"  outer {outer_fold + 1}, inner {inner_fold + 1}/{len(inner_splits)} "
                f"SetFit lr={learning_rate:g}: {score:.4%} ({time.perf_counter() - started:.1f}s)",
                flush=True,
            )
        details.append({
            "body_learning_rate": float(learning_rate),
            "inner_fold_balanced_accuracy": fold_scores,
            "mean_inner_balanced_accuracy": float(np.mean(fold_scores)),
            "training_step_budget": steps,
        })
    best = details[_select_by_inner_score(details, "mean_inner_balanced_accuracy")]
    return {"body_learning_rate": best["body_learning_rate"]}, details


def _load_inputs(config: dict):
    baseline_dir = PROJECT_ROOT / config["baseline_artifacts"]
    style_dir = PROJECT_ROOT / config["style_artifacts"]
    baseline_hashes = {path.name: sha256(path) for path in baseline_dir.iterdir() if path.is_file()}
    style_hashes = {
        str(path.relative_to(style_dir)): sha256(path)
        for path in style_dir.rglob("*") if path.is_file()
    }
    base_config = json.loads((baseline_dir / "config.json").read_text(encoding="utf-8"))
    baseline_status = json.loads((baseline_dir / "run_status.json").read_text(encoding="utf-8"))
    baseline_manifest = json.loads((baseline_dir / "output_manifest.json").read_text(encoding="utf-8"))
    if baseline_status["status"] != "completed" or any(baseline_hashes.get(name) != digest for name, digest in baseline_manifest.items()):
        raise ValueError("The existing baseline is not complete or its artifacts changed.")
    style_status = json.loads((style_dir / "run_status.json").read_text(encoding="utf-8"))
    selection = json.loads((style_dir / "selected_model.json").read_text(encoding="utf-8"))
    if style_status["status"] != "completed" or style_status["selected_variant"] != selection["selected_variant"]:
        raise ValueError("The saved selected style model is not a completed experiment.")
    if selection["selected_variant"] != "tfidf_style_no_length_w1" or not selection["retain_style"]:
        raise ValueError("Expected the existing retained TF-IDF plus length-ablated style model.")
    raw = PROJECT_ROOT / "data" / "raw" / "train.csv"
    baseline_provenance = json.loads((baseline_dir / "provenance.json").read_text(encoding="utf-8"))
    if sha256(raw) != baseline_provenance["training_file_sha256"]:
        raise ValueError("Source training data differs from the verified baseline input.")
    train = pd.read_csv(raw, dtype="string", keep_default_na=False)
    inputs = training_inputs(train)
    old_oof = pd.read_parquet(style_dir / selection["selected_variant"] / "oof_predictions.parquet")
    if (old_oof["id"].tolist() != train["id"].tolist() or
            old_oof["true_model"].tolist() != train["model"].tolist() or
            not np.array_equal(old_oof["held_out_prediction_count"].to_numpy(), np.ones(len(train), dtype=int))):
        raise ValueError("The saved selected model predictions are not aligned with training rows.")
    return train, inputs, base_config, old_oof, baseline_hashes, style_hashes


def _run(config_path: Path, config: dict, output: Path, report_dir: Path) -> dict:
    train, inputs, base_config, old_oof, baseline_hashes, style_hashes = _load_inputs(config)
    labels = base_config["class_labels"]
    if set(inputs.y) != set(labels):
        raise ValueError("Training labels do not match the baseline's canonical mapping.")
    if config["outer_folds"] < 2 or config["inner_folds"] < 2:
        raise ValueError("Nested validation requires at least two outer and inner folds.")

    full_indices = np.arange(len(train))
    outer_splits = _grouped_splits(train, full_indices, config["outer_folds"], config["random_state"], labels)
    class_grid = _parameter_grid(config)
    setfit_options = {
        **config["setfit"],
        "seed": config["random_state"],
    }
    classical_oof = np.full(len(train), None, dtype=object)
    setfit_oof = np.full(len(train), None, dtype=object)
    counts = np.zeros(len(train), dtype=int)
    outer_folds = np.full(len(train), -1, dtype=int)
    fold_results, nested_selections = [], []
    assignment_rows = []

    output.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    write_json(output / "config.json", config)
    with threadpool_limits(limits=1):
        for outer_fold, (outer_fit, outer_valid) in enumerate(outer_splits):
            inner_splits = _grouped_splits(
                train, outer_fit, config["inner_folds"],
                config["random_state"] + outer_fold + 1, labels,
            )
            with threadpool_limits(limits=1):
                selected_classical, classical_details = _select_classical(
                    train, inputs, inner_splits, class_grid, base_config, outer_fold,
                )
            selected_encoder, setfit_details = _select_setfit(
                train, inputs, inner_splits, labels, setfit_options, outer_fold,
            )
            classical = build_style_pipeline(
                base_config,
                include_tfidf=True,
                include_raw_lengths=False,
                style_weight=selected_classical["style_weight"],
            ).set_params(classifier__C=selected_classical["C"])
            started = time.perf_counter()
            with threadpool_limits(limits=1):
                classical.fit(inputs.X.iloc[outer_fit], inputs.y.iloc[outer_fit])
                classical_predictions = classical.predict(inputs.X.iloc[outer_valid])
            classical_seconds = time.perf_counter() - started

            started = time.perf_counter()
            encoder_options = {**setfit_options, **selected_encoder}
            encoder_predictions, encoder_steps = _fit_setfit(
                inputs.X.iloc[outer_fit],
                inputs.y.iloc[outer_fit],
                inputs.X.iloc[outer_valid],
                labels,
                encoder_options,
                seed=config["random_state"] + 1000 + outer_fold,
            )
            encoder_seconds = time.perf_counter() - started

            classical_oof[outer_valid] = classical_predictions
            setfit_oof[outer_valid] = encoder_predictions
            counts[outer_valid] += 1
            outer_folds[outer_valid] = outer_fold
            classical_score = score_predictions(inputs.y.iloc[outer_valid], classical_predictions)
            encoder_score = score_predictions(inputs.y.iloc[outer_valid], encoder_predictions)
            classical_recall = recall_score(
                inputs.y.iloc[outer_valid], classical_predictions, labels=labels, average=None, zero_division=0,
            )
            encoder_recall = recall_score(
                inputs.y.iloc[outer_valid], encoder_predictions, labels=labels, average=None, zero_division=0,
            )
            fold_results.append({
                "outer_fold": outer_fold,
                "train_rows": len(outer_fit),
                "validation_rows": len(outer_valid),
                "train_prompts": int(train["prompt_id"].iloc[outer_fit].nunique()),
                "validation_prompts": int(train["prompt_id"].iloc[outer_valid].nunique()),
                "overlapping_prompts": 0,
                "classical_parameters": selected_classical,
                "setfit_parameters": selected_encoder,
                "classical_balanced_accuracy": classical_score,
                "setfit_balanced_accuracy": encoder_score,
                "classical_fit_seconds": classical_seconds,
                "setfit_fit_seconds": encoder_seconds,
                "setfit_training_step_budget": encoder_steps,
                "classical_per_class_recall": dict(zip(labels, classical_recall.tolist())),
                "setfit_per_class_recall": dict(zip(labels, encoder_recall.tolist())),
            })
            nested_selections.append({
                "outer_fold": outer_fold,
                "classical_inner_candidates": classical_details,
                "setfit_inner_candidates": setfit_details,
            })
            print(
                f"Outer {outer_fold + 1}/{len(outer_splits)}: "
                f"classical {classical_score:.4%}; SetFit {encoder_score:.4%}",
                flush=True,
            )

    if (counts != 1).any() or (outer_folds < 0).any():
        raise RuntimeError("Nested outer predictions do not cover each row exactly once.")
    outer_assignment = train[["id", "prompt_id", "model"]].copy()
    outer_assignment["fold"] = outer_folds
    bootstrap = paired_prompt_bootstrap(
        train,
        outer_assignment,
        {"nested_classical": classical_oof, "setfit": setfit_oof},
        labels,
        config["bootstrap"],
        reference_name="nested_classical",
        number_of_comparisons=1,
    )["setfit"]
    classical_ba = score_predictions(inputs.y, classical_oof)
    setfit_ba = score_predictions(inputs.y, setfit_oof)
    old_ba = score_predictions(inputs.y, old_oof["predicted_model"].to_numpy())
    classical_recall = recall_score(inputs.y, classical_oof, labels=labels, average=None, zero_division=0)
    setfit_recall = recall_score(inputs.y, setfit_oof, labels=labels, average=None, zero_division=0)
    result = {
        "status": "completed",
        "model_id": setfit_options["model_id"],
        "model_revision": setfit_options["model_revision"],
        "outer_strategy": f"{config['outer_folds']}-fold StratifiedGroupKFold; prompt_id groups held out once",
        "inner_strategy": f"{config['inner_folds']}-fold StratifiedGroupKFold within each outer training partition",
        "class_labels": labels,
        "pooled_outer_balanced_accuracy": {
            "nested_classical": classical_ba,
            "setfit": setfit_ba,
            "selected_model_previous_development_oof": old_ba,
        },
        "setfit_gain_vs_nested_classical_percentage_points": (setfit_ba - classical_ba) * 100,
        "setfit_gain_vs_previous_development_oof_percentage_points": (setfit_ba - old_ba) * 100,
        "pooled_outer_per_class_recall": {
            "nested_classical": dict(zip(labels, classical_recall.tolist())),
            "setfit": dict(zip(labels, setfit_recall.tolist())),
        },
        "paired_prompt_bootstrap_vs_nested_classical": bootstrap,
        "outer_folds": fold_results,
        "all_rows_predicted_once": True,
        "max_overlapping_prompts": 0,
        "model_selection": "Inner-fold balanced accuracy only; outer folds are held out for reported predictions.",
    }
    oof = train[["id", "prompt_id", "model"]].rename(columns={"model": "true_model"})
    oof["outer_fold"] = outer_folds
    oof["nested_classical_prediction"] = classical_oof
    oof["setfit_prediction"] = setfit_oof
    oof["held_out_prediction_count"] = counts
    oof.to_parquet(output / "oof_predictions.parquet", index=False)
    pd.DataFrame(fold_results).drop(columns=["classical_per_class_recall", "setfit_per_class_recall"]).to_csv(
        output / "outer_fold_metrics.csv", index=False,
    )
    write_json(output / "metrics.json", result)
    write_json(output / "inner_selections.json", nested_selections)
    assignment = train[["id", "prompt_id", "model"]].copy()
    assignment["outer_fold"] = outer_folds
    assignment.to_csv(output / "outer_folds.csv", index=False)
    write_json(output / "provenance.json", {
        "training_file_sha256": sha256(PROJECT_ROOT / "data" / "raw" / "train.csv"),
        "baseline_artifacts_unchanged": True,
        "baseline_file_sha256": baseline_hashes,
        "style_artifacts_unchanged": True,
        "style_file_sha256": style_hashes,
        "source_sha256": {
            name: sha256(PROJECT_ROOT / name)
            for name in ("src/nested_setfit.py", "src/style_experiments.py", "src/style_features.py", "src/baseline.py")
        },
        "package_versions": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "pandas", "scikit-learn", "torch", "setfit", "sentence-transformers", "datasets")
        },
    })
    _write_report(report_dir / "nested_setfit.md", result)
    if baseline_hashes != {path.name: sha256(path) for path in (PROJECT_ROOT / config["baseline_artifacts"]).iterdir() if path.is_file()}:
        raise RuntimeError("Original baseline artifacts changed during nested evaluation.")
    current_style_hashes = {
        str(path.relative_to(PROJECT_ROOT / config["style_artifacts"])): sha256(path)
        for path in (PROJECT_ROOT / config["style_artifacts"]).rglob("*") if path.is_file()
    }
    if style_hashes != current_style_hashes:
        raise RuntimeError("Original style experiment artifacts changed during nested evaluation.")
    return result


def _write_report(path: Path, result: dict) -> None:
    scores = result["pooled_outer_balanced_accuracy"]
    ci = result["paired_prompt_bootstrap_vs_nested_classical"]["simultaneous_ci95_pp"]
    lines = [
        "# Nested prompt-grouped SetFit experiment",
        "",
        "Each row is predicted once by a model whose parameters were selected only within that row's outer-training prompts. All transforms and model fitting remain within the corresponding training split.",
        "",
        "## Pooled outer-fold balanced accuracy",
        "",
        "| Model | Balanced accuracy | Change vs nested classical (pp) |",
        "| --- | ---: | ---: |",
        f"| Nested-tuned classical TF-IDF + style | {scores['nested_classical'] * 100:.4f}% | reference |",
        f"| Nested-tuned SetFit | {scores['setfit'] * 100:.4f}% | {result['setfit_gain_vs_nested_classical_percentage_points']:+.4f} |",
        "",
        f"SetFit gain paired whole-prompt bootstrap interval vs nested classical: "
        f"[{ci[0]:+.4f}, {ci[1]:+.4f}] pp.",
        f"Previous selected-model development OOF balanced accuracy was "
        f"{scores['selected_model_previous_development_oof'] * 100:.4f}%; SetFit's "
        f"descriptive difference is {result['setfit_gain_vs_previous_development_oof_percentage_points']:+.4f} pp. "
        "That earlier value is not an independent estimate because it was used for model selection.",
        "",
        "## Outer folds and per-class recall",
        "",
        "| Outer fold | Classical BA | SetFit BA | Selected SetFit learning rate |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for fold in result["outer_folds"]:
        lines.append(
            f"| {fold['outer_fold']} | {fold['classical_balanced_accuracy'] * 100:.4f}% | "
            f"{fold['setfit_balanced_accuracy'] * 100:.4f}% | "
            f"{fold['setfit_parameters']['body_learning_rate']:g} |"
        )
    labels = result["class_labels"]
    lines.extend([
        "",
        "| Label | Nested classical recall | SetFit recall |",
        "| --- | ---: | ---: |",
    ])
    for label in labels:
        classical_recall = result["pooled_outer_per_class_recall"]["nested_classical"][label]
        setfit_recall = result["pooled_outer_per_class_recall"]["setfit"][label]
        lines.append(f"| {label} | {classical_recall * 100:.2f}% | {setfit_recall * 100:.2f}% |")
    lines.extend([
        "",
        "## Protocol and limitations",
        "",
        f"Outer validation uses {result['outer_strategy']}; inner selection uses {result['inner_strategy']}. "
        "Both keep prompt_id groups intact. "
        "Inner balanced accuracy selects classical (style weight, C) and SetFit learning rate independently per outer fold. "
        "The SetFit candidate uses the pinned compact all-MiniLM-L6-v2 checkpoint, CPU execution, fixed label IDs, one epoch, and the configured small step budget.",
        "",
        "The bootstrap resamples whole prompts within outer folds and is paired between the two nested systems. Only three outer folds are available; intervals remain uncertain and do not test future-domain shift. The selected model's earlier 35.37% OOF score is shown for context only and is not a second independent comparator.",
        "",
        "The existing baseline, selected model, and Kaggle notebook remain unchanged. This experiment does not create a competition submission.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(config_path: Path | None = None) -> dict:
    config_path = config_path or PROJECT_ROOT / "configs" / "nested_setfit.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    output = PROJECT_ROOT / config["output_dir"]
    report_dir = PROJECT_ROOT / config["report_dir"]
    output.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    write_json(output / "run_status.json", {"status": "running", "started_utc": datetime.now(timezone.utc).isoformat()})
    try:
        result = _run(config_path, config, output, report_dir)
        write_json(output / "run_status.json", {"status": "completed", "finished_utc": datetime.now(timezone.utc).isoformat()})
        return result
    except Exception as error:
        write_json(output / "run_status.json", {"status": "failed", "error": str(error)})
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
