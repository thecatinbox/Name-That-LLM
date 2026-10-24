"""Prompt-grouped TF-IDF and style ablations with repeated nested validation."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import recall_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from .baseline import build_pipeline, write_json
from .data import PROJECT_ROOT, sha256, training_inputs
from .folds import load_or_create_folds, verify_fold_assignments
from .style_features import make_style_block
from .validation import score_predictions


def _validate_candidates(config: dict) -> list[dict]:
    candidates = config["candidates"]
    names = [item["name"] for item in candidates]
    if len(names) != len(set(names)) or not candidates:
        raise ValueError("Feature-ablation candidate names must be unique and nonempty.")
    valid_blocks = {"char", "word", "style"}
    for item in candidates:
        blocks = item["blocks"]
        if not blocks or len(blocks) != len(set(blocks)) or not set(blocks) <= valid_blocks:
            raise ValueError(f"Invalid feature blocks for candidate {item['name']}.")
    required = {"char_tfidf", "word_tfidf", "char_word_tfidf", "style_only", "char_word_style"}
    if set(names) != required:
        raise ValueError("The predeclared ablation must contain exactly the five configured feature families.")
    expected_blocks = {
        "char_tfidf": ["char"],
        "word_tfidf": ["word"],
        "char_word_tfidf": ["char", "word"],
        "style_only": ["style"],
        "char_word_style": ["char", "word", "style"],
    }
    if {item["name"]: item["blocks"] for item in candidates} != expected_blocks:
        raise ValueError("Candidate names must map to their documented feature blocks.")
    if config["reproduction_candidates"] != ["char_word_tfidf", "char_word_style"]:
        raise ValueError("The saved TF-IDF and retained-model reproduction candidates are fixed.")
    C_values = config["classifier_C_values"]
    if not C_values or len(C_values) != len(set(C_values)) or any(
        not np.isfinite(value) or value <= 0 for value in C_values
    ):
        raise ValueError("Classifier C values must be positive and finite.")
    if not np.isfinite(config["style_weight"]) or config["style_weight"] <= 0:
        raise ValueError("Style block weight must be positive and finite.")
    if config["inner_folds"] < 2 or config["outer_folds"] < 2:
        raise ValueError("Repeated nested validation requires at least two inner and outer folds.")
    seeds = config["repeated_random_states"]
    if len(seeds) < 2 or len(seeds) != len(set(seeds)):
        raise ValueError("Repeated validation requires at least two unique random states.")
    bootstrap = config["bootstrap"]
    if (bootstrap["resamples"] < 1 or not 0 < bootstrap["confidence"] < 1):
        raise ValueError("Bootstrap resamples and confidence must be valid.")
    return candidates


def _prompt_splits(train: pd.DataFrame, indices: np.ndarray, n_splits: int,
                   seed: int, labels: list[str]) -> list[tuple[np.ndarray, np.ndarray]]:
    targets = train["model"].iloc[indices].reset_index(drop=True)
    groups = train["prompt_id"].iloc[indices].reset_index(drop=True)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = []
    for local_fit, local_valid in splitter.split(np.zeros(len(indices)), targets, groups):
        fit, valid = indices[local_fit], indices[local_valid]
        if set(train["prompt_id"].iloc[fit]) & set(train["prompt_id"].iloc[valid]):
            raise RuntimeError("Prompt overlap found in grouped validation.")
        if set(train["model"].iloc[fit]) != set(labels) or set(train["model"].iloc[valid]) != set(labels):
            raise ValueError("A grouped split does not contain all configured labels in both partitions.")
        splits.append((fit, valid))
    if len(splits) != n_splits:
        raise RuntimeError("Grouped splitter returned an unexpected number of folds.")
    return splits


def _fit_blocks(base_config: dict, texts: pd.Series, targets: pd.Series,
                valid_texts: pd.Series) -> tuple[dict[str, sparse.csr_matrix], dict[str, sparse.csr_matrix]]:
    vectorizers = dict(build_pipeline(base_config).named_steps["features"].transformer_list)
    fit_blocks, valid_blocks = {}, {}
    for name in ("char", "word"):
        vectorizer = clone(vectorizers[name])
        fit_blocks[name] = vectorizer.fit_transform(texts, targets).tocsr()
        valid_blocks[name] = vectorizer.transform(valid_texts).tocsr()
    style = make_style_block(include_raw_lengths=False)
    fit_blocks["style"] = style.fit_transform(texts, targets).tocsr()
    valid_blocks["style"] = style.transform(valid_texts).tocsr()
    if any(not sparse.issparse(block) for block in (*fit_blocks.values(), *valid_blocks.values())):
        raise RuntimeError("All ablation feature blocks must remain sparse.")
    return fit_blocks, valid_blocks


def _combine(blocks: dict[str, sparse.csr_matrix], candidate: dict,
             style_weight: float) -> sparse.csr_matrix:
    selected = []
    for name in candidate["blocks"]:
        block = blocks[name]
        selected.append(block * style_weight if name == "style" else block)
    if len(selected) == 1:
        return selected[0].tocsr()
    return sparse.hstack(selected, format="csr")


def _fit_classifier(base_config: dict, C: float, X_fit: sparse.csr_matrix,
                    y_fit: pd.Series) -> tuple[object, list[str]]:
    classifier = clone(build_pipeline(base_config).named_steps["classifier"])
    classifier.set_params(C=float(C))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        classifier.fit(X_fit, y_fit)
    return classifier, [str(item.message) for item in caught]


def _select_candidate(candidate_means: list[dict], candidate_order: list[str]) -> dict:
    if not candidate_means:
        raise ValueError("Inner validation must score at least one candidate.")
    order = {name: index for index, name in enumerate(candidate_order)}
    if any(not np.isfinite(item["mean_inner_balanced_accuracy"]) for item in candidate_means):
        raise ValueError("Inner-fold balanced accuracies must be finite.")
    return max(candidate_means, key=lambda item: (
        item["mean_inner_balanced_accuracy"], -order[item["candidate"]], -item["C"],
    ))


def _candidate_metrics(train: pd.DataFrame, predictions: dict[str, np.ndarray],
                       labels: list[str], folds: pd.DataFrame,
                       candidate_names: list[str]) -> dict:
    result = {}
    for name in candidate_names:
        predicted = predictions[name]
        if len(predicted) != len(train) or pd.isna(predicted).any():
            raise RuntimeError(f"OOF predictions are incomplete for {name}.")
        fold_scores = []
        for fold in sorted(folds["fold"].unique()):
            valid = folds["fold"].to_numpy() == fold
            fold_scores.append({
                "fold": int(fold),
                "balanced_accuracy": score_predictions(train["model"].to_numpy()[valid], predicted[valid]),
            })
        recalls = recall_score(
            train["model"], predicted, labels=labels, average=None, zero_division=0,
        )
        result[name] = {
            "pooled_balanced_accuracy": score_predictions(train["model"], predicted),
            "per_fold_balanced_accuracy": fold_scores,
            "per_class_recall": dict(zip(labels, recalls.tolist())),
        }
    return result


def _paired_bootstrap(train: pd.DataFrame, folds: pd.DataFrame,
                      predictions: dict[str, np.ndarray], reference: str,
                      confidence: float, resamples: int, seed: int) -> dict:
    prompts = sorted(train["prompt_id"].unique())
    prompt_index = {prompt: index for index, prompt in enumerate(prompts)}
    labels = sorted(train["model"].unique())
    label_index = {label: index for index, label in enumerate(labels)}
    group_ids = np.asarray([prompt_index[value] for value in train["prompt_id"]])
    class_ids = np.asarray([label_index[value] for value in train["model"]])
    presence = np.zeros((len(prompts), len(labels)), dtype=np.float64)
    np.add.at(presence, (group_ids, class_ids), 1)
    fold_groups = {
        int(fold): [prompt_index[value] for value in sorted(
            train.loc[folds["fold"].eq(fold), "prompt_id"].unique()
        )]
        for fold in sorted(folds["fold"].unique())
    }
    random = np.random.default_rng(seed)
    weights = np.zeros((resamples, len(prompts)), dtype=np.float64)
    for group_indices in fold_groups.values():
        weights[:, group_indices] = random.multinomial(
            len(group_indices), np.full(len(group_indices), 1 / len(group_indices)),
            size=resamples,
        )
    support = weights @ presence
    if not (support > 0).all():
        raise RuntimeError("A paired bootstrap sample is missing a true class.")
    reference_correct = predictions[reference] == train["model"].to_numpy()
    comparison_count = max(1, len(predictions) - 1)
    alpha = 1 - confidence
    output = {}
    for name, values in predictions.items():
        if name == reference:
            continue
        delta = (values == train["model"].to_numpy()).astype(float) - reference_correct.astype(float)
        prompt_class_delta = np.zeros((len(prompts), len(labels)), dtype=np.float64)
        np.add.at(prompt_class_delta, (group_ids, class_ids), delta)
        draws = ((weights @ prompt_class_delta) / support).mean(axis=1) * 100
        output[name] = {
            "paired_ci95_pp": np.quantile(draws, [alpha / 2, 1 - alpha / 2]).tolist(),
            "simultaneous_ci95_pp": np.quantile(
                draws, [alpha / (2 * comparison_count), 1 - alpha / (2 * comparison_count)],
            ).tolist(),
            "comparison_count": comparison_count,
        }
    return output


def _repeat_bootstrap(train: pd.DataFrame, selected: np.ndarray, reference: np.ndarray,
                      repeats: list[dict], config: dict) -> list[float]:
    prompts = sorted(train["prompt_id"].unique())
    prompt_index = {prompt: index for index, prompt in enumerate(prompts)}
    labels = sorted(train["model"].unique())
    label_index = {label: index for index, label in enumerate(labels)}
    group_ids = np.asarray([prompt_index[value] for value in train["prompt_id"]])
    class_ids = np.asarray([label_index[value] for value in train["model"]])
    presence = np.zeros((len(prompts), len(labels)), dtype=np.float64)
    np.add.at(presence, (group_ids, class_ids), 1)
    rng = np.random.default_rng(config["bootstrap"]["random_state"])
    weights = rng.multinomial(
        len(prompts), np.full(len(prompts), 1 / len(prompts)),
        size=config["bootstrap"]["resamples"],
    ).astype(np.float64)
    support = weights @ presence
    deltas = []
    target = train["model"].to_numpy()
    for repeat_index in range(len(repeats)):
        prompt_delta = np.zeros((len(prompts), len(labels)), dtype=np.float64)
        row_delta = (selected[repeat_index] == target).astype(float) - (reference[repeat_index] == target).astype(float)
        np.add.at(prompt_delta, (group_ids, class_ids), row_delta)
        deltas.append((weights @ prompt_delta) / support)
    draws = np.mean(deltas, axis=0).mean(axis=1) * 100
    alpha = 1 - config["bootstrap"]["confidence"]
    return np.quantile(draws, [alpha / 2, 1 - alpha / 2]).tolist()


def _load_source(config: dict):
    baseline_dir = PROJECT_ROOT / config["baseline_artifacts"]
    style_dir = PROJECT_ROOT / config["style_artifacts"]
    baseline_hashes = {path.name: sha256(path) for path in baseline_dir.iterdir() if path.is_file()}
    style_hashes = {
        str(path.relative_to(style_dir)): sha256(path)
        for path in style_dir.rglob("*") if path.is_file()
    }
    status = json.loads((baseline_dir / "run_status.json").read_text(encoding="utf-8"))
    manifest = json.loads((baseline_dir / "output_manifest.json").read_text(encoding="utf-8"))
    if status["status"] != "completed" or any(
        baseline_hashes.get(name) != digest for name, digest in manifest.items()
    ):
        raise ValueError("Baseline outputs are incomplete or fail their saved manifest.")
    selection = json.loads((style_dir / "selected_model.json").read_text(encoding="utf-8"))
    style_status = json.loads((style_dir / "run_status.json").read_text(encoding="utf-8"))
    if (style_status["status"] != "completed" or
            style_status["selected_variant"] != selection["selected_variant"]):
        raise ValueError("The retained style model is not a completed validated selection.")
    if selection["selected_variant"] != "tfidf_style_no_length_w1":
        raise ValueError("Unexpected retained style model; refusing to compare against another selection.")
    options = selection["selected_pipeline_options"]
    if (options["tfidf"] is not True or options["style"] is not True or
            options["include_raw_lengths"] is not False or options["style_weight"] != 1.0):
        raise ValueError("The retained-model settings differ from the expected length-ablated style model.")
    base_config = json.loads((baseline_dir / "config.json").read_text(encoding="utf-8"))
    train = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "train.csv", dtype="string", keep_default_na=False)
    inputs = training_inputs(train)
    baseline_oof = pd.read_parquet(baseline_dir / "oof_predictions.parquet")
    style_oof = pd.read_parquet(style_dir / selection["selected_variant"] / "oof_predictions.parquet")
    baseline_provenance = json.loads((baseline_dir / "provenance.json").read_text(encoding="utf-8"))
    if sha256(PROJECT_ROOT / "data" / "raw" / "train.csv") != baseline_provenance["training_file_sha256"]:
        raise ValueError("Source training data differs from the data used for the verified baseline.")
    for table in (baseline_oof, style_oof):
        if (table["id"].tolist() != train["id"].tolist() or
                table["true_model"].tolist() != train["model"].tolist() or
                not table["held_out_prediction_count"].eq(1).all()):
            raise ValueError("Saved reference predictions are incomplete or not aligned to training IDs.")
    return train, inputs, base_config, baseline_oof, style_oof, baseline_hashes, style_hashes


def _run(config: dict, config_path: Path, output: Path, report_dir: Path) -> dict:
    candidates = _validate_candidates(config)
    train, inputs, base_config, baseline_oof, style_oof, baseline_hashes, style_hashes = _load_source(config)
    labels = base_config["class_labels"]
    if set(inputs.y) != set(labels):
        raise ValueError("Training labels differ from the baseline's fixed class mapping.")
    folds, fold_metadata, summaries = load_or_create_folds(
        train, PROJECT_ROOT / config["fold_assignments"], labels,
        n_splits=base_config["validation"]["n_splits"],
    )
    verify_fold_assignments(train, folds, labels, base_config["validation"]["n_splits"])
    output.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    predictions = {candidate["name"]: np.full(len(train), None, dtype=object) for candidate in candidates}
    warnings_by_candidate = {candidate["name"]: [] for candidate in candidates}
    all_indices = np.arange(len(train))
    c_value = float(base_config["classifier"]["C"])
    with threadpool_limits(limits=1):
        for fold_summary in summaries:
            fold = fold_summary["fold"]
            valid = np.flatnonzero(folds["fold"].to_numpy() == fold)
            fit = np.flatnonzero(folds["fold"].to_numpy() != fold)
            fit_blocks, valid_blocks = _fit_blocks(
                base_config, inputs.X.iloc[fit], inputs.y.iloc[fit], inputs.X.iloc[valid],
            )
            for candidate in candidates:
                started = time.perf_counter()
                classifier, caught = _fit_classifier(
                    base_config, c_value, _combine(fit_blocks, candidate, config["style_weight"]),
                    inputs.y.iloc[fit],
                )
                predicted = classifier.predict(_combine(valid_blocks, candidate, config["style_weight"]))
                predictions[candidate["name"]][valid] = predicted
                score = score_predictions(inputs.y.iloc[valid], predicted)
                warnings_by_candidate[candidate["name"]].extend(caught)
            print(f"Fixed fold {fold + 1}/{len(summaries)} ablations complete.", flush=True)

    reference_name = "char_word_tfidf"
    if not np.array_equal(predictions[reference_name], baseline_oof["predicted_model"].to_numpy()):
        raise RuntimeError("Character+word TF-IDF did not reproduce the saved baseline OOF predictions.")
    retained_name = "char_word_style"
    if not np.array_equal(predictions[retained_name], style_oof["predicted_model"].to_numpy()):
        raise RuntimeError("Character+word+style did not reproduce the retained model OOF predictions.")
    stage_metrics = _candidate_metrics(
        train, predictions, labels, folds, [item["name"] for item in candidates],
    )
    stage_comparisons = _paired_bootstrap(
        train, folds, predictions, reference_name,
        config["bootstrap"]["confidence"], config["bootstrap"]["resamples"],
        config["bootstrap"]["random_state"],
    )
    ranked = sorted(candidates, key=lambda item: (
        -stage_metrics[item["name"]]["pooled_balanced_accuracy"],
        [candidate["name"] for candidate in candidates].index(item["name"]),
    ))
    shortlist = [item["name"] for item in ranked[:2]]

    repeats = []
    repeated_predictions, reference_predictions = [], []
    repeat_outer_records, repeat_assignments = [], []
    for repeat_number, seed in enumerate(config["repeated_random_states"]):
        outer_splits = _prompt_splits(train, all_indices, config["outer_folds"], seed, labels)
        selected_oof = np.full(len(train), None, dtype=object)
        reference_oof = np.full(len(train), None, dtype=object)
        repeat_fold_ids = np.full(len(train), -1, dtype=int)
        for outer_fold, (outer_fit, outer_valid) in enumerate(outer_splits):
            inner_splits = _prompt_splits(
                train, outer_fit, config["inner_folds"],
                seed + 10_000 + outer_fold, labels,
            )
            candidate_scores = {name: [] for name in shortlist}
            for inner_fold, (inner_fit, inner_valid) in enumerate(inner_splits):
                train_blocks, valid_blocks = _fit_blocks(
                    base_config, inputs.X.iloc[inner_fit], inputs.y.iloc[inner_fit],
                    inputs.X.iloc[inner_valid],
                )
                for candidate_name in shortlist:
                    candidate = next(item for item in candidates if item["name"] == candidate_name)
                    X_fit = _combine(train_blocks, candidate, config["style_weight"])
                    X_valid = _combine(valid_blocks, candidate, config["style_weight"])
                    for C in config["classifier_C_values"]:
                        classifier, _ = _fit_classifier(base_config, C, X_fit, inputs.y.iloc[inner_fit])
                        candidate_scores[candidate_name].append({
                            "inner_fold": inner_fold,
                            "C": float(C),
                            "balanced_accuracy": score_predictions(
                                inputs.y.iloc[inner_valid], classifier.predict(X_valid),
                            ),
                        })
            candidate_means = [
                {
                    "candidate": name,
                    "C": float(C),
                    "mean_inner_balanced_accuracy": float(np.mean([
                        item["balanced_accuracy"] for item in candidate_scores[name]
                        if item["C"] == float(C)
                    ])),
                }
                for name in shortlist for C in config["classifier_C_values"]
            ]
            selected = _select_candidate(candidate_means, shortlist)
            chosen_candidate = next(item for item in candidates if item["name"] == selected["candidate"])
            outer_fit_blocks, outer_valid_blocks = _fit_blocks(
                base_config, inputs.X.iloc[outer_fit], inputs.y.iloc[outer_fit],
                inputs.X.iloc[outer_valid],
            )
            selected_classifier, selected_warnings = _fit_classifier(
                base_config, selected["C"],
                _combine(outer_fit_blocks, chosen_candidate, config["style_weight"]),
                inputs.y.iloc[outer_fit],
            )
            selected_prediction = selected_classifier.predict(
                _combine(outer_valid_blocks, chosen_candidate, config["style_weight"]),
            )
            baseline_candidate = next(item for item in candidates if item["name"] == reference_name)
            reference_classifier, reference_warnings = _fit_classifier(
                base_config, c_value,
                _combine(outer_fit_blocks, baseline_candidate, config["style_weight"]),
                inputs.y.iloc[outer_fit],
            )
            reference_prediction = reference_classifier.predict(
                _combine(outer_valid_blocks, baseline_candidate, config["style_weight"]),
            )
            selected_oof[outer_valid] = selected_prediction
            reference_oof[outer_valid] = reference_prediction
            repeat_fold_ids[outer_valid] = outer_fold
            record = {
                "repeat": repeat_number,
                "seed": seed,
                "outer_fold": outer_fold,
                "train_prompts": int(train["prompt_id"].iloc[outer_fit].nunique()),
                "validation_prompts": int(train["prompt_id"].iloc[outer_valid].nunique()),
                "overlapping_prompts": 0,
                "selected_candidate": selected["candidate"],
                "selected_C": selected["C"],
                "mean_inner_balanced_accuracy": selected["mean_inner_balanced_accuracy"],
                "selected_balanced_accuracy": score_predictions(inputs.y.iloc[outer_valid], selected_prediction),
                "reference_balanced_accuracy": score_predictions(inputs.y.iloc[outer_valid], reference_prediction),
                "selected_warnings": selected_warnings,
                "reference_warnings": reference_warnings,
                "inner_candidate_scores": candidate_scores,
            }
            repeat_outer_records.append(record)
        if pd.isna(selected_oof).any() or pd.isna(reference_oof).any() or (repeat_fold_ids < 0).any():
            raise RuntimeError("Repeated nested validation did not predict each row exactly once.")
        selected_ba = score_predictions(inputs.y, selected_oof)
        reference_ba = score_predictions(inputs.y, reference_oof)
        repeats.append({
            "repeat": repeat_number, "seed": seed,
            "selected_balanced_accuracy": selected_ba,
            "reference_balanced_accuracy": reference_ba,
            "gain_percentage_points": (selected_ba - reference_ba) * 100,
            "selected_per_class_recall": dict(zip(labels, recall_score(
                inputs.y, selected_oof, labels=labels, average=None, zero_division=0,
            ).tolist())),
            "reference_per_class_recall": dict(zip(labels, recall_score(
                inputs.y, reference_oof, labels=labels, average=None, zero_division=0,
            ).tolist())),
            "all_rows_predicted_once": True,
        })
        repeated_predictions.append(selected_oof)
        reference_predictions.append(reference_oof)
        repeat_assignments.append(repeat_fold_ids)
        print(
            f"Repeated nested run {repeat_number + 1}/{len(config['repeated_random_states'])}: "
            f"selected {selected_ba:.4%}; fixed TF-IDF {reference_ba:.4%}",
            flush=True,
        )

    selected_matrix = np.stack(repeated_predictions)
    reference_matrix = np.stack(reference_predictions)
    bootstrap_interval = _repeat_bootstrap(
        train, selected_matrix, reference_matrix, repeats, config,
    )
    repeated_metrics = {
        "shortlisted_candidates": shortlist,
        "repeats": repeats,
        "mean_selected_balanced_accuracy": float(np.mean([item["selected_balanced_accuracy"] for item in repeats])),
        "mean_reference_balanced_accuracy": float(np.mean([item["reference_balanced_accuracy"] for item in repeats])),
        "mean_gain_percentage_points": float(np.mean([item["gain_percentage_points"] for item in repeats])),
        "paired_prompt_bootstrap_ci95_pp": bootstrap_interval,
        "outer_fold_selections": repeat_outer_records,
        "all_rows_predicted_once_per_repeat": True,
    }
    result = {
        "status": "completed",
        "fixed_fold_protocol": "Saved three-fold GroupKFold assignments by prompt_id; same folds for every ablation.",
        "repeated_protocol": (
            "Three repeated 3-fold StratifiedGroupKFold outer runs by prompt_id; "
            "two inner grouped folds select among the fixed-fold top two candidates and C values."
        ),
        "class_labels": labels,
        "fixed_fold_ablation": stage_metrics,
        "fixed_fold_warnings": warnings_by_candidate,
        "fixed_fold_paired_comparisons_vs_char_word_tfidf": stage_comparisons,
        "ranked_fixed_fold_candidates": [item["name"] for item in ranked],
        "repeated_nested_validation": repeated_metrics,
        "baseline_reproduction_exact": True,
        "retained_model_reproduction_exact": True,
        "character_ngrams": {
            "already_in_baseline": True,
            "analyzer": base_config["features"]["char"]["analyzer"],
            "ngram_range": base_config["features"]["char"]["ngram_range"],
            "candidate": "char_tfidf",
        },
        "fold_assignment_sha256": fold_metadata["assignment_sha256"],
        "fixed_fold_summaries": summaries,
    }
    oof_table = train[["id", "prompt_id", "model"]].rename(columns={"model": "true_model"})
    oof_table["fold"] = folds["fold"].to_numpy()
    for candidate in candidates:
        oof_table[candidate["name"] + "_prediction"] = predictions[candidate["name"]]
    oof_table.to_parquet(output / "fixed_fold_predictions.parquet", index=False)
    write_json(output / "fixed_fold_metrics.json", [
        {"variant": name, **metrics}
        for name, metrics in stage_metrics.items()
    ])
    repeat_table = train[["id", "prompt_id", "model"]].rename(columns={"model": "true_model"})
    for index, (selected, reference, assignment) in enumerate(
        zip(repeated_predictions, reference_predictions, repeat_assignments)
    ):
        repeat_table[f"repeat_{index}_fold"] = assignment
        repeat_table[f"repeat_{index}_selected_prediction"] = selected
        repeat_table[f"repeat_{index}_reference_prediction"] = reference
    repeat_table.to_parquet(output / "repeated_nested_predictions.parquet", index=False)
    write_json(output / "metrics.json", result)
    write_json(output / "inner_selections.json", {
        "shortlisted_candidates": shortlist,
        "outer_fold_selections": repeat_outer_records,
    })
    write_json(output / "provenance.json", {
        "training_file_sha256": sha256(PROJECT_ROOT / "data" / "raw" / "train.csv"),
        "experiment_config_sha256": sha256(config_path),
        "baseline_artifacts_unchanged": True,
        "baseline_file_sha256": baseline_hashes,
        "style_artifacts_unchanged": True,
        "style_file_sha256": style_hashes,
        "fold_assignment_sha256": fold_metadata["assignment_sha256"],
        "source_sha256": {
            name: sha256(PROJECT_ROOT / name)
            for name in ("src/feature_ablation.py", "src/baseline.py", "src/folds.py", "src/style_features.py")
        },
        "package_versions": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "pandas", "scipy", "scikit-learn", "pyarrow")
        },
    })
    _write_report(report_dir / "feature_ablation.md", result)
    current_baseline = {path.name: sha256(path) for path in (PROJECT_ROOT / config["baseline_artifacts"]).iterdir() if path.is_file()}
    current_style = {
        str(path.relative_to(PROJECT_ROOT / config["style_artifacts"])): sha256(path)
        for path in (PROJECT_ROOT / config["style_artifacts"]).rglob("*") if path.is_file()
    }
    if baseline_hashes != current_baseline or style_hashes != current_style:
        raise RuntimeError("An existing baseline or selected-model artifact changed during the experiment.")
    return result


def _write_report(path: Path, result: dict) -> None:
    fixed = result["fixed_fold_ablation"]
    reference = fixed["char_word_tfidf"]["pooled_balanced_accuracy"]
    comparisons = result["fixed_fold_paired_comparisons_vs_char_word_tfidf"]
    lines = [
        "# Prompt-grouped feature ablation",
        "",
        "## Fixed-fold feature ablation",
        "",
        "All five candidates use the existing immutable GroupKFold-by-prompt assignments, the same labels, "
        "LinearSVC C=1.0, and text-only inputs. Character and word vocabularies/IDF, plus style scaling, "
        "are fitted on each training fold only. The existing baseline and retained-model predictions were "
        "reproduced exactly before proceeding.",
        "",
        "| Feature set | Balanced accuracy | Fold 0 | Fold 1 | Fold 2 | Change vs char+word (pp) | Paired prompt CI 95% (pp) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in result["ranked_fixed_fold_candidates"]:
        metric = fixed[name]
        fold_scores = [item["balanced_accuracy"] * 100 for item in metric["per_fold_balanced_accuracy"]]
        gain = (metric["pooled_balanced_accuracy"] - reference) * 100
        interval = "reference"
        if name in comparisons:
            lower, upper = comparisons[name]["paired_ci95_pp"]
            interval = f"[{lower:+.2f}, {upper:+.2f}]"
        lines.append(
            f"| {name} | {metric['pooled_balanced_accuracy'] * 100:.4f}% | "
            f"{fold_scores[0]:.2f}% | {fold_scores[1]:.2f}% | {fold_scores[2]:.2f}% | "
            f"{gain:+.4f} | {interval} |"
        )
    lines.extend([
        "",
        "The existing baseline already uses character 3–5-grams and word 1–2-grams. "
        "The character-only row isolates that existing character signal; no new character range was introduced.",
        "",
        "## Repeated nested grouped validation",
        "",
        f"Fixed-fold top two candidates: {', '.join(result['repeated_nested_validation']['shortlisted_candidates'])}. "
        "For each outer training split, two inner prompt-grouped folds choose a candidate/C pair; "
        "the selected system is then scored on held-out prompts. The fixed character+word TF-IDF C=1.0 "
        "model is the paired reference.",
        "",
        "| Repeat seed | Nested-selected system BA | Fixed char+word TF-IDF BA | Change (pp) |",
        "| ---: | ---: | ---: | ---: |",
    ])
    for repeat in result["repeated_nested_validation"]["repeats"]:
        lines.append(
            f"| {repeat['seed']} | {repeat['selected_balanced_accuracy'] * 100:.4f}% | "
            f"{repeat['reference_balanced_accuracy'] * 100:.4f}% | "
            f"{repeat['gain_percentage_points']:+.4f} |"
        )
    repeated = result["repeated_nested_validation"]
    lines.extend([
        "",
        "Inner-fold choices and outer scores by repeat/fold:",
        "",
        "| Seed | Outer fold | Selected candidate | C | Mean inner BA | Held-out BA |",
        "| ---: | ---: | --- | ---: | ---: | ---: |",
    ])
    for fold in repeated["outer_fold_selections"]:
        lines.append(
            f"| {fold['seed']} | {fold['outer_fold']} | {fold['selected_candidate']} | "
            f"{fold['selected_C']:g} | {fold['mean_inner_balanced_accuracy'] * 100:.2f}% | "
            f"{fold['selected_balanced_accuracy'] * 100:.2f}% |"
        )
    lower, upper = repeated["paired_prompt_bootstrap_ci95_pp"]
    lines.extend([
        "",
        f"Mean repeated nested balanced accuracy: {repeated['mean_selected_balanced_accuracy'] * 100:.4f}%; "
        f"mean reference: {repeated['mean_reference_balanced_accuracy'] * 100:.4f}%; "
        f"mean change: {repeated['mean_gain_percentage_points']:+.4f} pp.",
        f"Paired whole-prompt bootstrap interval for the mean change: [{lower:+.4f}, {upper:+.4f}] pp.",
        "",
        "## Per-class recall",
        "",
        "| Label | Nested-selected mean recall | Fixed reference mean recall |",
        "| --- | ---: | ---: |",
    ])
    labels = result["class_labels"]
    for label in labels:
        selected_recall = np.mean([
            item["selected_per_class_recall"][label]
            for item in repeated["repeats"]
        ])
        reference_recall = np.mean([
            item["reference_per_class_recall"][label]
            for item in repeated["repeats"]
        ])
        lines.append(f"| {label} | {selected_recall * 100:.2f}% | {reference_recall * 100:.2f}% |")
    lines.extend([
        "",
        "## Interpretation and limitations",
        "",
        "The repeated-stage shortlist was selected using the fixed-fold ablation, so the repeated results "
        "are a robustness check, not an untouched final test. Prompt groups are kept intact in all inner "
        "and outer splits. Only 150 prompts are available; repeated folds reuse those prompts and do not "
        "measure future-topic or future-model distribution shift. The nested selector's per-fold choices "
        "and inner scores are saved in `artifacts/feature_ablation/inner_selections.json`.",
        "",
        "Balanced accuracy is the primary metric; the report also includes per-class recalls. The selected "
        "model and baseline artifacts remain unchanged. No Kaggle submission was made.",
        "",
        "Reproduce with `.\u005c.venv\u005cScripts\u005cpython.exe -m src.feature_ablation`.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(config_path: Path | None = None) -> dict:
    config_path = config_path or PROJECT_ROOT / "configs" / "feature_ablation.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    output = PROJECT_ROOT / config["output_dir"]
    report_dir = PROJECT_ROOT / config["report_dir"]
    output.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    write_json(output / "run_status.json", {
        "status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
    })
    try:
        result = _run(config, config_path, output, report_dir)
    except Exception as error:
        write_json(output / "run_status.json", {"status": "failed", "error": str(error)})
        raise
    write_json(output / "run_status.json", {
        "status": "completed", "finished_utc": datetime.now(timezone.utc).isoformat(),
    })
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
