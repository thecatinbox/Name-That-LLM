"""Run the reproducible text-only baseline: python -m src.baseline."""

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import time
import warnings

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".cache" / "matplotlib"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, recall_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_info, threadpool_limits

from .data import PROJECT_ROOT, extract_archive, load_config, load_tables, sha256, training_inputs
from .folds import load_or_create_folds, verify_fold_assignments
from .validation import score_predictions


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_baseline_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config["predictive_inputs"] != ["text"] or config["target"] != "model" or config["identifier"] != "id":
        raise ValueError("Only text can be predictive; model is the target and id is the output identifier.")
    expected = {"strategy": "GroupKFold", "n_splits": 3, "shuffle": False, "group_column": "prompt_id"}
    if config["validation"] != expected:
        raise ValueError("This baseline requires three-fold GroupKFold grouped by prompt_id, shuffle=False.")
    if len(config["class_labels"]) != 18 or len(set(config["class_labels"])) != 18:
        raise ValueError("Exactly 18 distinct, exact model labels are required.")
    if config["evaluation"]["metric"] != "balanced_accuracy":
        raise ValueError("The baseline evaluation metric must be balanced_accuracy.")
    if config["evaluation"]["fold_standard_deviation_ddof"] not in (0, 1):
        raise ValueError("Specify standard-deviation ddof as 0 or 1.")
    return config


def build_pipeline(config: dict) -> Pipeline:
    """Build a fresh, unfitted pair of vectorizers and classifier for each fold."""
    transformers = []
    for name in ("char", "word"):
        parameters = dict(config["features"][name])
        parameters["ngram_range"] = tuple(parameters["ngram_range"])
        # Explicit defaults keep tokenization, IDF and normalization reproducible.
        vectorizer = TfidfVectorizer(
            input="content", encoding="utf-8", decode_error="strict",
            strip_accents=None, preprocessor=None, tokenizer=None,
            stop_words=None, token_pattern=r"(?u)\b\w\w+\b",
            max_df=1.0, vocabulary=None, binary=False,
            dtype=np.float64, norm="l2", use_idf=True, smooth_idf=True,
            **parameters,
        )
        transformers.append((name, vectorizer))
    return Pipeline([
        ("features", FeatureUnion(transformers, n_jobs=1, transformer_weights=None)),
        ("classifier", LinearSVC(random_state=config["random_state"], **config["classifier"])),
    ])


def resolved_parameters(config: dict) -> dict:
    pipeline = build_pipeline(config)
    vectorizers = dict(pipeline.named_steps["features"].transformer_list)
    parameters = {name: vectorizers[name].get_params(deep=False) for name in ("char", "word")}
    for name in parameters:
        parameters[name]["dtype"] = "numpy.float64"
    return {
        "predictive_inputs": ["text"],
        "vectorizers": parameters,
        "feature_union": {"order": ["char", "word"], "n_jobs": 1, "transformer_weights": None},
        "classifier": pipeline.named_steps["classifier"].get_params(deep=False),
    }


def aligned_decision_scores(pipeline: Pipeline, texts: pd.Series, labels: list[str]) -> np.ndarray:
    fitted_labels = pipeline.named_steps["classifier"].classes_.tolist()
    if len(fitted_labels) != len(labels) or set(fitted_labels) != set(labels):
        raise ValueError("A fitted classifier does not contain every exact model label.")
    scores = np.asarray(pipeline.decision_function(texts), dtype=np.float64)
    if scores.ndim != 2 or scores.shape != (len(texts), len(labels)):
        raise ValueError("Expected a multiclass decision matrix with one column per label.")
    return scores[:, [fitted_labels.index(label) for label in labels]]


def evaluate_oof(train: pd.DataFrame, folds: pd.DataFrame, config: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    """Fit only on training text in each fold and fill each held-out row once."""
    inputs = training_inputs(train)
    labels = config["class_labels"]
    fold_summaries = verify_fold_assignments(train, folds, labels, config["validation"]["n_splits"])
    prediction_counts = np.zeros(len(train), dtype=np.int64)
    predictions = np.full(len(train), None, dtype=object)
    decision_scores = np.full((len(train), len(labels)), np.nan, dtype=np.float64)
    fold_metrics = []
    for summary in fold_summaries:
        fold = summary["fold"]
        valid_index = np.flatnonzero(folds["fold"].to_numpy() == fold)
        fit_index = np.flatnonzero(folds["fold"].to_numpy() != fold)
        if prediction_counts[valid_index].any():
            raise RuntimeError("Attempted to overwrite existing held-out predictions.")
        print(f"Fold {fold + 1}/{len(fold_summaries)}: fitting {len(fit_index)} passages; holding out {len(valid_index)}.", flush=True)
        pipeline = build_pipeline(config)
        started = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            # Both vectorizers and their IDF weights see only these training texts.
            pipeline.fit(inputs.X.iloc[fit_index], inputs.y.iloc[fit_index])
        fit_seconds = time.perf_counter() - started
        held_out_text = inputs.X.iloc[valid_index]
        fold_predictions = pipeline.predict(held_out_text)
        fold_scores = aligned_decision_scores(pipeline, held_out_text, labels)
        score_predictions_argmax = np.asarray(labels, dtype=object)[fold_scores.argmax(axis=1)]
        if not np.array_equal(fold_predictions, score_predictions_argmax):
            raise RuntimeError("Predicted labels differ from the class-aligned decision-score argmax.")
        predictions[valid_index] = fold_predictions
        decision_scores[valid_index] = fold_scores
        prediction_counts[valid_index] += 1
        feature_union = pipeline.named_steps["features"]
        feature_counts = {name: len(vectorizer.vocabulary_) for name, vectorizer in feature_union.transformer_list}
        metric = {
            **summary,
            "balanced_accuracy": score_predictions(inputs.y.iloc[valid_index], fold_predictions),
            "per_class_recall": dict(zip(labels, recall_score(inputs.y.iloc[valid_index], fold_predictions, labels=labels, average=None, zero_division=0).tolist())),
            "train_class_counts": {label: int(inputs.y.iloc[fit_index].eq(label).sum()) for label in labels},
            "validation_class_counts": {label: int(inputs.y.iloc[valid_index].eq(label).sum()) for label in labels},
            "features": feature_counts,
            "classifier_n_iter": int(pipeline.named_steps["classifier"].n_iter_),
            "fit_seconds": fit_seconds,
            "warnings": [str(item.message) for item in caught],
        }
        fold_metrics.append(metric)
        print(f"Fold {fold + 1}: balanced accuracy {metric['balanced_accuracy']:.6%}; "
              f"features {feature_counts}; fit {fit_seconds:.1f}s.", flush=True)
    if not np.all(prediction_counts == 1):
        raise RuntimeError("Every training row must receive exactly one held-out prediction.")
    if not np.isfinite(decision_scores).all() or any(value is None for value in predictions):
        raise RuntimeError("OOF predictions or decision scores are incomplete or nonfinite.")
    if not set(predictions).issubset(labels):
        raise RuntimeError("An OOF prediction is not an exact model label.")
    return predictions, decision_scores, prediction_counts, fold_metrics


def plot_confusion(matrix: np.ndarray, labels: list[str], path: Path) -> None:
    normalized = matrix / matrix.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(13, 11))
    plot = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(labels)), labels=labels, rotation=70, ha="right")
    ax.set_yticks(np.arange(len(labels)), labels=labels)
    ax.set(xlabel="Predicted model", ylabel="True model", title="Pooled out-of-fold confusion matrix (row-normalized)")
    for row in range(len(labels)):
        for column in range(len(labels)):
            if matrix[row, column]:
                ax.text(column, row, str(matrix[row, column]), ha="center", va="center", fontsize=7,
                        color="white" if normalized[row, column] > 0.5 else "black")
    fig.colorbar(plot, ax=ax, label="Fraction of each true class", shrink=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def make_report(metrics: dict, report_dir: Path) -> None:
    lines = [
        "# Three-fold GroupKFold baseline",
        "Character and word TF-IDF in a FeatureUnion, followed by LinearSVC(C=1.0). Only passage text is predictive.",
        "",
        "| Fold (zero-based) | Training rows | Validation rows | Validation prompts | Balanced accuracy |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for fold in metrics["folds"]:
        lines.append(f"| {fold['fold']} | {fold['train_rows']} | {fold['validation_rows']} | {fold['validation_prompts']} | {fold['balanced_accuracy']:.4%} |")
    comparison = metrics["reference_comparison"]
    lines.extend([
        "",
        f"Fold mean: **{metrics['fold_mean_balanced_accuracy']:.4%}**; standard deviation "
        f"(ddof={metrics['fold_standard_deviation_ddof']}): **{metrics['fold_std_balanced_accuracy']:.4%}**.",
        f"Pooled OOF balanced accuracy: **{metrics['pooled_oof_balanced_accuracy']:.4%}**.",
        f"Reference: approximately {comparison['reference']:.2%}; difference: "
        f"{comparison['difference_percentage_points']:+.4f} percentage points. " + comparison["interpretation"],
        "",
        "## Per-class recall",
        "",
        "| Exact model label | True support | Predicted support | OOF recall |",
        "| --- | ---: | ---: | ---: |",
    ])
    for item in metrics["per_class"]:
        lines.append(f"| {item['model']} | {item['support']} | {item['predicted_support']} | {item['recall']:.4%} |")
    checks = metrics["checks"]
    lines.extend([
        "",
        "## Validation and reproducibility checks",
        "",
        f"- All {checks['training_rows']} rows received exactly one held-out prediction; prediction counts "
        f"range from {checks['min_predictions_per_row']} to {checks['max_predictions_per_row']}.",
        "- Prompt overlap is zero in every fold. All 18 exact labels occur in both partitions of every fold.",
        "- A fresh pipeline is fitted separately in each fold. Vocabulary, document frequencies, IDF weights, "
        "feature selection by frequency, and classifier parameters use only the training passages.",
        "- Three-fold GroupKFold uses shuffle=False. The original five-fold stratified audit assignments are separate.",
        "- Shared folds are persisted in `artifacts/folds/groupkfold_3.csv`, validated by content hashes, and reused by ID. "
        "The run also saves `artifacts/baseline/fold_assignments.csv` in current row order.",
        f"- Shared assignment SHA-256: `{metrics['fold_assignment_sha256']}`.",
        "- Decision-score columns are the exact model labels in the saved `class_labels.json` order. "
        "Every score argmax matches the saved predicted label. These are raw SVM margins, not probabilities.",
        "- Random seed is fixed, thread count is limited, and the full resolved pipeline parameters and package versions are saved.",
        f"- Solver warnings: {sum(len(fold['warnings']) for fold in metrics['folds'])}.",
        "",
        "## Confusion matrix",
        "",
        "Rows are true labels; columns are predicted labels. Cell annotations are counts, while color is row-normalized.",
        "",
        "![OOF confusion matrix](confusion_matrix.png)",
        "",
        "## Saved outputs",
        "",
        "`artifacts/baseline/` contains OOF predictions (CSV and Parquet), class-aligned decision scores "
        "(Parquet), metrics (JSON), per-class recall (CSV), count and normalized confusion matrices (CSV), "
        "configuration, full resolved parameters, exact labels, package versions, data/fold provenance, "
        "current-order fold assignments, output checksums, and a completed run status. No full-data model or test submission is fitted in this validation run.",
        "",
        "Run from the project root:",
        "",
        "```powershell\n.\\.venv\\Scripts\\python.exe -m src.baseline\n```",
        "",
        "To compare with a prior run, compare its saved fold hash and package versions first. "
        "GroupKFold's ordering of equally sized groups has changed across scikit-learn versions; "
        "different held-out prompts can materially change this small-data estimate. The reference has not been used to choose folds or tune the model.",
    ])
    (report_dir / "baseline_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_baseline(config_path: Path | None = None) -> dict:
    config_path = config_path or PROJECT_ROOT / "configs" / "baseline.json"
    config = read_baseline_config(config_path)
    np.random.seed(config["random_state"])
    output_dir = PROJECT_ROOT / config["output_dir"]
    report_dir = PROJECT_ROOT / config["report_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "run_status.json", {"status": "running", "started_utc": datetime.now(timezone.utc).isoformat()})
    try:
        return _run_baseline(config_path, config, output_dir, report_dir)
    except Exception as error:
        write_json(output_dir / "run_status.json", {"status": "failed", "error": str(error)})
        raise


def _run_baseline(config_path: Path, config: dict, output_dir: Path, report_dir: Path) -> dict:
    started = time.perf_counter()
    data_config = load_config(PROJECT_ROOT / config["data_config"])
    raw_dir = PROJECT_ROOT / data_config["raw_dir"]
    data_manifest = extract_archive(PROJECT_ROOT / data_config["archive"], raw_dir)
    train, _, _ = load_tables(raw_dir, data_config["schemas"])
    labels = config["class_labels"]
    folds, fold_metadata, _ = load_or_create_folds(
        train, PROJECT_ROOT / config["fold_assignments"], labels, config["validation"]["n_splits"]
    )
    write_json(output_dir / "config.json", config)
    write_json(output_dir / "resolved_pipeline_parameters.json", resolved_parameters(config))
    write_json(output_dir / "class_labels.json", labels)
    provenance = {
        "data_manifest": data_manifest,
        "training_file_sha256": sha256(raw_dir / "train.csv"),
        "configuration_sha256": sha256(config_path),
        "source_sha256": {name: sha256(PROJECT_ROOT / name) for name in (
            "src/baseline.py", "src/folds.py", "src/data.py", "src/validation.py"
        )},
        "folds": fold_metadata,
    }
    write_json(output_dir / "provenance.json", provenance)
    folds.to_csv(output_dir / "fold_assignments.csv", index=False)
    versions = {
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": {name: importlib.metadata.version(name) for name in (
            "numpy", "pandas", "scipy", "scikit-learn", "pyarrow", "joblib", "matplotlib", "threadpoolctl"
        )},
        "all_installed_distributions": dict(sorted((item.metadata["Name"], item.version) for item in importlib.metadata.distributions())),
    }
    with threadpool_limits(limits=config["threads"]):
        versions["threadpools_during_run"] = threadpool_info()
        predictions, scores, prediction_counts, fold_metrics = evaluate_oof(train, folds, config)
    write_json(output_dir / "package_versions.json", versions)
    truths = train["model"]
    fold_scores = np.array([item["balanced_accuracy"] for item in fold_metrics])
    pooled_score = score_predictions(truths, predictions)
    matrix = confusion_matrix(truths, predictions, labels=labels)
    recalls = recall_score(truths, predictions, labels=labels, average=None, zero_division=0)
    if matrix.sum() != len(train) or not np.isclose(recalls.mean(), pooled_score):
        raise RuntimeError("Confusion counts, per-class recalls, and pooled balanced accuracy disagree.")
    per_class = [
        {"model": label, "support": int(matrix[index].sum()), "predicted_support": int(matrix[:, index].sum()), "recall": float(recalls[index])}
        for index, label in enumerate(labels)
    ]
    reference = config["evaluation"]["reference_pooled_balanced_accuracy"]
    difference = (pooled_score - reference) * 100
    material = abs(difference) >= config["evaluation"]["material_difference_percentage_points"]
    threshold = config["evaluation"]["material_difference_percentage_points"]
    interpretation = (
        f"This is a material difference under the configured {threshold:g}-percentage-point threshold. "
        "The prior run's fold assignment and package versions were not supplied, so its exact cause cannot be established. "
        "GroupKFold tie ordering across versions is a concrete candidate; saved folds make subsequent comparisons stable."
        if material else
        f"There is no material discrepancy under the configured {threshold:g}-percentage-point threshold. "
        "The prior run's folds, solver seed and package versions were not supplied, so the exact source "
        "of the small difference cannot be determined."
    )
    metrics = {
        "metric": "balanced_accuracy", "class_labels": labels,
        "folds": fold_metrics,
        "fold_mean_balanced_accuracy": float(fold_scores.mean()),
        "fold_std_balanced_accuracy": float(fold_scores.std(ddof=config["evaluation"]["fold_standard_deviation_ddof"])),
        "fold_standard_deviation_ddof": config["evaluation"]["fold_standard_deviation_ddof"],
        "pooled_oof_balanced_accuracy": pooled_score,
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_axis_order": "Rows=true model; columns=predicted model; both follow class_labels.",
        "fold_assignment_sha256": fold_metadata["assignment_sha256"],
        "checks": {
            "training_rows": len(train), "oof_rows": len(predictions),
            "min_predictions_per_row": int(prediction_counts.min()),
            "max_predictions_per_row": int(prediction_counts.max()),
            "all_rows_predicted_exactly_once": bool(np.all(prediction_counts == 1)),
            "max_overlapping_prompts": max(item["overlapping_prompts"] for item in fold_metrics),
            "all_score_values_finite": bool(np.isfinite(scores).all()),
            "score_argmax_matches_prediction": bool(np.array_equal(np.asarray(labels)[scores.argmax(axis=1)], predictions)),
        },
        "reference_comparison": {
            "reference": reference, "difference_percentage_points": difference,
            "material_threshold_percentage_points": config["evaluation"]["material_difference_percentage_points"],
            "material_difference": material, "interpretation": interpretation,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    oof = folds.rename(columns={"model": "true_model"}).copy()
    oof["predicted_model"] = predictions
    oof["held_out_prediction_count"] = prediction_counts
    oof["correct"] = oof["true_model"].eq(oof["predicted_model"])
    oof.to_csv(output_dir / "oof_predictions.csv", index=False)
    oof.to_parquet(output_dir / "oof_predictions.parquet", engine="pyarrow", index=False)
    score_table = pd.DataFrame(scores, columns=labels)
    for column in reversed(["row_index", "id", "fold"]):
        score_table.insert(0, column, folds[column].to_numpy())
    score_table.to_parquet(output_dir / "oof_decision_scores.parquet", engine="pyarrow", index=False)
    pd.DataFrame(per_class).to_csv(output_dir / "per_class_recall.csv", index=False)
    pd.DataFrame(matrix, index=pd.Index(labels, name="true_model"), columns=labels).to_csv(output_dir / "confusion_matrix.csv")
    pd.DataFrame(matrix / matrix.sum(axis=1, keepdims=True), index=pd.Index(labels, name="true_model"), columns=labels).to_csv(output_dir / "confusion_matrix_normalized.csv")
    write_json(output_dir / "metrics.json", metrics)
    plot_confusion(matrix, labels, report_dir / "confusion_matrix.png")
    make_report(metrics, report_dir)
    artifacts = {
        path.name: sha256(path) for path in sorted(output_dir.iterdir())
        if path.is_file() and path.name not in {"output_manifest.json", "run_status.json"}
    }
    write_json(output_dir / "output_manifest.json", artifacts)
    write_json(output_dir / "run_status.json", {"status": "completed", "finished_utc": datetime.now(timezone.utc).isoformat(), "output_manifest_sha256": sha256(output_dir / "output_manifest.json")})
    print(f"Pooled OOF balanced accuracy: {pooled_score:.6%}", flush=True)
    print(f"Fold mean +/- std (ddof={metrics['fold_standard_deviation_ddof']}): "
          f"{metrics['fold_mean_balanced_accuracy']:.6%} +/- {metrics['fold_std_balanced_accuracy']:.6%}", flush=True)
    print(f"Difference from {reference:.2%} reference: {difference:+.4f} percentage points.", flush=True)
    print(f"Report: {report_dir / 'baseline_report.md'}", flush=True)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None, help="Baseline JSON config; paths resolve against the project root.")
    args = parser.parse_args()
    run_baseline(args.config)


if __name__ == "__main__":
    main()
