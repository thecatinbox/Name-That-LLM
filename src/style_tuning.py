"""Optional LinearSVC C and style-weight comparison on the saved prompt folds."""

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
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from .baseline import build_pipeline, write_json
from .data import PROJECT_ROOT, sha256, training_inputs
from .folds import load_or_create_folds
from .style_experiments import combine_blocks, paired_prompt_bootstrap, retention_reasons
from .style_features import make_style_block
from .validation import score_predictions


def variants(weights: list[float], c_values: list[float]) -> list[dict]:
    """Make a fixed, deterministic grid including a reference reproduction."""
    if not weights or not c_values or any(not np.isfinite(value) or value <= 0 for value in weights + c_values):
        raise ValueError("Style weights and C values must be nonempty, positive and finite.")
    choices = []
    for weight in weights:
        for c_value in c_values:
            choices.append({
                "name": f"style_no_length_w{weight:g}_C{c_value:g}",
                "style_weight": float(weight),
                "C": float(c_value),
                "reference": float(weight) == 1.0 and float(c_value) == 1.0,
            })
    if sum(choice["reference"] for choice in choices) != 1:
        raise ValueError("The tuning grid must contain exactly one style-weight=1, C=1 reference.")
    return choices


def _verify_reference(baseline_dir: Path, style_dir: Path, train: pd.DataFrame,
                      labels: list[str], baseline_hashes: dict[str, str]) -> tuple[dict, np.ndarray]:
    baseline_status = json.loads((baseline_dir / "run_status.json").read_text(encoding="utf-8"))
    if baseline_status["status"] != "completed":
        raise ValueError("Reference TF-IDF baseline is not completed.")
    for name, digest in json.loads((baseline_dir / "output_manifest.json").read_text(encoding="utf-8")).items():
        if baseline_hashes.get(name) != digest:
            raise ValueError(f"Reference baseline artifact changed: {name}")

    style_status = json.loads((style_dir / "run_status.json").read_text(encoding="utf-8"))
    selection = json.loads((style_dir / "selected_model.json").read_text(encoding="utf-8"))
    if style_status["status"] != "completed" or style_status["selected_variant"] != selection["selected_variant"]:
        raise ValueError("The saved optional style model is not a completed selection.")
    options = selection["selected_pipeline_options"]
    if (selection["selected_variant"] != "tfidf_style_no_length_w1" or not selection["retain_style"] or
            not options["tfidf"] or not options["style"] or options["include_raw_lengths"] or
            options["style_weight"] != 1.0):
        raise ValueError("The tuning reference must be the retained length-ablated weight-1 style model.")

    reference_dir = style_dir / selection["selected_variant"]
    reference_metrics = json.loads((reference_dir / "metrics.json").read_text(encoding="utf-8"))
    if reference_metrics["status"] != "completed":
        raise ValueError("The saved best-model OOF metrics are incomplete.")
    oof = pd.read_parquet(reference_dir / "oof_predictions.parquet")
    if oof["id"].tolist() != train["id"].tolist() or oof["true_model"].tolist() != train["model"].tolist():
        raise ValueError("Saved best-model predictions are not aligned with current training data.")
    if not np.array_equal(oof["held_out_prediction_count"].to_numpy(), np.ones(len(train), dtype=int)):
        raise ValueError("Saved best-model predictions do not cover each row exactly once.")
    predictions = oof["predicted_model"].to_numpy()
    measured = score_predictions(train["model"], predictions)
    if not np.isclose(measured, reference_metrics["pooled_balanced_accuracy"], atol=0, rtol=0):
        raise ValueError("Saved best-model metric does not match its OOF predictions.")
    return reference_metrics, predictions


def _run(config_path: Path, config: dict, output: Path, report_dir: Path) -> dict:
    baseline_dir = PROJECT_ROOT / config["baseline_artifacts"]
    style_dir = PROJECT_ROOT / config["style_artifacts"]
    baseline_hashes = {path.name: sha256(path) for path in baseline_dir.iterdir() if path.is_file()}
    style_hashes = {
        str(path.relative_to(style_dir)): sha256(path)
        for path in style_dir.rglob("*") if path.is_file()
    }
    baseline_provenance = json.loads((baseline_dir / "provenance.json").read_text(encoding="utf-8"))
    baseline_metrics = json.loads((baseline_dir / "metrics.json").read_text(encoding="utf-8"))
    base_config = json.loads((baseline_dir / "config.json").read_text(encoding="utf-8"))
    labels = base_config["class_labels"]
    raw = PROJECT_ROOT / "data" / "raw" / "train.csv"
    if sha256(raw) != baseline_provenance["training_file_sha256"]:
        raise ValueError("Source training data changed.")
    train = pd.read_csv(raw, dtype="string", keep_default_na=False)
    inputs = training_inputs(train)
    folds, fold_metadata, fold_summaries = load_or_create_folds(
        train, PROJECT_ROOT / base_config["fold_assignments"], labels, 3
    )
    if fold_metadata["assignment_sha256"] != baseline_provenance["folds"]["assignment_sha256"]:
        raise ValueError("The saved prompt-grouped fold assignment changed.")
    reference_metrics, reference_predictions = _verify_reference(
        baseline_dir, style_dir, train, labels, baseline_hashes
    )

    choices = variants(config["style_weights"], config["classifier_C_values"])
    reference = next(choice for choice in choices if choice["reference"])
    states = {
        choice["name"]: {
            "predictions": np.full(len(train), None, dtype=object),
            "counts": np.zeros(len(train), dtype=int),
            "folds": [],
            "failures": [],
        }
        for choice in choices
    }
    output.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    write_json(output / "config.json", config)
    write_json(output / "planned_variants.json", choices)
    folds.to_csv(output / "fold_assignments.csv", index=False)

    with threadpool_limits(limits=base_config["threads"]):
        for fold_summary in fold_summaries:
            fold = fold_summary["fold"]
            fit = np.flatnonzero(folds["fold"].to_numpy() != fold)
            valid = np.flatnonzero(folds["fold"].to_numpy() == fold)
            print(f"Fold {fold + 1}/3: fitting shared text/style transforms on training rows only.", flush=True)
            template = build_pipeline(base_config)
            text_union = clone(template.named_steps["features"])
            text_fit = text_union.fit_transform(inputs.X.iloc[fit], inputs.y.iloc[fit]).tocsr()
            text_valid = text_union.transform(inputs.X.iloc[valid]).tocsr()
            style_block = make_style_block(include_raw_lengths=False)
            style_fit = style_block.fit_transform(inputs.X.iloc[fit], inputs.y.iloc[fit])
            style_valid = style_block.transform(inputs.X.iloc[valid])
            for choice in choices:
                state = states[choice["name"]]
                started = time.perf_counter()
                try:
                    parameters = {"tfidf": True, "style": True, "style_weight": choice["style_weight"]}
                    X_fit = combine_blocks(text_fit, style_fit, parameters)
                    X_valid = combine_blocks(text_valid, style_valid, parameters)
                    classifier = clone(template.named_steps["classifier"]).set_params(C=choice["C"])
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always", ConvergenceWarning)
                        classifier.fit(X_fit, inputs.y.iloc[fit])
                    predicted = classifier.predict(X_valid)
                    if state["counts"][valid].any():
                        raise ValueError("Held-out predictions would be overwritten.")
                    state["predictions"][valid] = predicted
                    state["counts"][valid] += 1
                    score = score_predictions(inputs.y.iloc[valid], predicted)
                    state["folds"].append({
                        **fold_summary,
                        "balanced_accuracy": score,
                        "fit_seconds": time.perf_counter() - started,
                        "classifier_n_iter": int(classifier.n_iter_),
                        "feature_count": int(X_fit.shape[1]),
                        "warnings": [str(item.message) for item in caught],
                    })
                    print(f"  {choice['name']}: {score:.4%}", flush=True)
                except Exception as error:
                    failure = {"variant": choice["name"], "fold": fold, "error": str(error)}
                    state["failures"].append(failure)
                    print(f"  FAILED {choice['name']}: {error}", flush=True)
                    if choice["reference"]:
                        raise

    if not np.array_equal(states[reference["name"]]["predictions"], reference_predictions):
        raise ValueError("C=1, weight=1 tuning reference did not reproduce the current best OOF predictions.")
    prediction_sets = {"best_reference": reference_predictions}
    results = {}
    for choice in choices:
        state = states[choice["name"]]
        if state["failures"] or not np.all(state["counts"] == 1):
            results[choice["name"]] = {
                "status": "failed",
                "failures": state["failures"],
                "prediction_count_min": int(state["counts"].min()),
            }
            continue
        predictions = state["predictions"]
        results[choice["name"]] = {
            "status": "completed",
            "pooled_balanced_accuracy": score_predictions(train["model"], predictions),
            "folds": state["folds"],
        }
        if choice["reference"]:
            continue
        prediction_sets[choice["name"]] = predictions
    candidate_count = len(choices) - 1
    comparisons = paired_prompt_bootstrap(
        train,
        folds,
        prediction_sets,
        labels,
        config["bootstrap"],
        reference_name="best_reference",
        number_of_comparisons=candidate_count,
    )

    reference_fold_scores = {item["fold"]: item["balanced_accuracy"] for item in states[reference["name"]]["folds"]}
    reference_result = results[reference["name"]]
    reference_result["pooled_balanced_accuracy"] = reference_metrics["pooled_balanced_accuracy"]
    reference_result["per_class_recall"] = reference_metrics["per_class_recall"]
    rows, candidates = [], []
    for choice in choices:
        result = results[choice["name"]]
        row = {
            "variant": choice["name"],
            "status": result["status"],
            "C": choice["C"],
            "style_weight": choice["style_weight"],
        }
        if result["status"] == "completed":
            pooled = score_predictions(train["model"], states[choice["name"]]["predictions"])
            fold_scores = {item["fold"]: item["balanced_accuracy"] for item in result["folds"]}
            gain = (pooled - reference_result["pooled_balanced_accuracy"]) * 100
            row.update({
                "pooled_ba": pooled,
                "mean_ba": float(np.mean(list(fold_scores.values()))),
                "std_ba": float(np.std(list(fold_scores.values()), ddof=0)),
                "gain_pp": gain,
                **{f"fold_{fold}_ba": fold_scores[fold] for fold in sorted(fold_scores)},
            })
            if not choice["reference"]:
                row.update({
                    "simultaneous_ci_lower_pp": comparisons[choice["name"]]["simultaneous_ci95_pp"][0],
                    "simultaneous_ci_upper_pp": comparisons[choice["name"]]["simultaneous_ci95_pp"][1],
                })
                reasons = retention_reasons(
                    {"include_raw_lengths": False},
                    result,
                    comparisons[choice["name"]],
                    reference_result,
                    config["retention_rule"],
                )
                candidates.append({"variant": choice["name"], "eligible": not reasons, "reasons": reasons})
                oof = folds.rename(columns={"model": "true_model"}).copy()
                oof["predicted_model"] = states[choice["name"]]["predictions"]
                oof["held_out_prediction_count"] = states[choice["name"]]["counts"]
                oof.to_parquet(output / f"{choice['name']}.parquet", index=False)
        else:
            candidates.append({"variant": choice["name"], "eligible": False, "reasons": ["Fit failed or OOF predictions incomplete."]})
        rows.append(row)

    eligible = [candidate["variant"] for candidate in candidates if candidate["eligible"]]
    successor = max(eligible, key=lambda name: results[name]["pooled_balanced_accuracy"]) if eligible else None
    completed_candidates = [
        choice for choice in choices
        if not choice["reference"] and results[choice["name"]]["status"] == "completed"
    ]
    highest_scoring = max(
        completed_candidates,
        key=lambda choice: results[choice["name"]]["pooled_balanced_accuracy"],
        default=None,
    )
    highest_scoring_ba = (
        results[highest_scoring["name"]]["pooled_balanced_accuracy"] if highest_scoring else None
    )
    decision = {
        "reference_variant": "tfidf_style_no_length_w1",
        "reference_pooled_balanced_accuracy": reference_result["pooled_balanced_accuracy"],
        "reference_fold_balanced_accuracy": [reference_fold_scores[index] for index in sorted(reference_fold_scores)],
        "baseline_pooled_balanced_accuracy": baseline_metrics["pooled_oof_balanced_accuracy"],
        "reference_gain_over_tfidf_percentage_points": (
            reference_result["pooled_balanced_accuracy"] - baseline_metrics["pooled_oof_balanced_accuracy"]
        ) * 100,
        "highest_scoring_candidate": highest_scoring["name"] if highest_scoring else None,
        "highest_scoring_candidate_pooled_balanced_accuracy": highest_scoring_ba,
        "highest_scoring_candidate_gain_percentage_points": (
            (highest_scoring_ba - reference_result["pooled_balanced_accuracy"]) * 100
            if highest_scoring_ba is not None else None
        ),
        "best_exploratory_candidate": successor,
        "current_best_preserved": True,
        "candidates": candidates,
        "retention_rule": config["retention_rule"],
        "explanation": (
            "A grid candidate passed the prespecified comparison checks, but this exploratory run does not replace the saved model selection."
            if successor else "No grid candidate passed every prespecified comparison check; the saved best model remains unchanged."
        ),
    }
    summary = pd.DataFrame(rows)
    summary.to_csv(report_dir / "comparison.csv", index=False)
    write_json(output / "comparisons.json", comparisons)
    write_json(output / "decision.json", decision)
    write_json(report_dir / "decision.json", decision)
    write_json(output / "failures.json", [failure for state in states.values() for failure in state["failures"]])
    source_files = ("src/style_tuning.py", "src/style_experiments.py", "src/style_features.py", "src/baseline.py", "src/folds.py")
    write_json(output / "provenance.json", {
        "baseline_artifacts_unchanged": True,
        "baseline_file_sha256": baseline_hashes,
        "style_artifacts_unchanged": True,
        "style_file_sha256": style_hashes,
        "training_file_sha256": sha256(raw),
        "fold_assignment_sha256": fold_metadata["assignment_sha256"],
        "config_sha256": sha256(config_path),
        "source_sha256": {name: sha256(PROJECT_ROOT / name) for name in source_files},
        "package_versions": {name: importlib.metadata.version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn", "pyarrow")},
    })
    _write_report(report_dir / "style_tuning.md", summary, decision, candidate_count)
    if baseline_hashes != {path.name: sha256(path) for path in baseline_dir.iterdir() if path.is_file()}:
        raise RuntimeError("Original baseline artifacts changed during tuning.")
    current_style_hashes = {
        str(path.relative_to(style_dir)): sha256(path)
        for path in style_dir.rglob("*") if path.is_file()
    }
    if style_hashes != current_style_hashes:
        raise RuntimeError("Existing style experiment artifacts or selected model changed during tuning.")
    return decision


def _write_report(path: Path, summary: pd.DataFrame, decision: dict, candidate_count: int) -> None:
    top_score_line = (
        f"The highest-scoring tuning candidate was `{decision['highest_scoring_candidate']}` at "
        f"{decision['highest_scoring_candidate_pooled_balanced_accuracy'] * 100:.4f}% "
        f"({decision['highest_scoring_candidate_gain_percentage_points']:+.4f} pp versus the retained model)."
        if decision["highest_scoring_candidate"] else "No tuning candidate completed successfully."
    )
    lines = [
        "# Optional LinearSVC and style-weight tuning",
        "",
        "This is an exploratory extension of the existing selected length-ablated style model. It reuses the saved three prompt-grouped folds, fits text/style transformations on each fold's training rows only, and leaves the saved model selection and baseline artifacts unchanged.",
        "",
        f"Reference pooled balanced accuracy: **{decision['reference_pooled_balanced_accuracy'] * 100:.4f}%**. Fold scores: "
        + ", ".join(f"{value * 100:.4f}%" for value in decision["reference_fold_balanced_accuracy"]) + ".",
        f"The retained model is **{decision['reference_gain_over_tfidf_percentage_points']:+.4f} pp** versus the original TF-IDF baseline ({decision['baseline_pooled_balanced_accuracy'] * 100:.4f}%). "
        + top_score_line,
        "",
        "## Results",
        "",
        f"Gains and simultaneous 95% intervals are percentage points versus the selected model. Intervals use paired whole-prompt bootstrap draws within the original folds and Bonferroni adjustment across all {candidate_count} planned non-reference candidates.",
        "",
        "| Variant | C | Style weight | Fold 0 BA | Fold 1 BA | Fold 2 BA | Pooled BA | Gain (pp) | Simultaneous 95% gain CI (pp) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in summary.to_dict(orient="records"):
        if row["status"] != "completed":
            lines.append(f"| {row['variant']} | {row['C']:g} | {row['style_weight']:g} | failed | | | | | |")
            continue
        interval = "reference reproduction" if row["variant"].endswith("_C1") and row["style_weight"] == 1.0 else (
            f"[{row['simultaneous_ci_lower_pp']:+.2f}, {row['simultaneous_ci_upper_pp']:+.2f}]"
        )
        folds = " | ".join(f"{row[f'fold_{index}_ba'] * 100:.2f}" for index in range(3))
        lines.append(
            f"| {row['variant']} | {row['C']:g} | {row['style_weight']:g} | {folds} | "
            f"{row['pooled_ba'] * 100:.2f} | {row['gain_pp']:+.2f} | {interval} |"
        )
    lines.extend([
        "",
        "## Interpretation",
        "",
        f"**Best exploratory candidate:** `{decision['best_exploratory_candidate']}`."
        if decision["best_exploratory_candidate"] else "**No candidate passed the retention checks.**",
        "",
        decision["explanation"],
        "",
        f"The predeclared retention rule requires at least {decision['retention_rule']['minimum_gain_percentage_points']:.2f} pp pooled gain, improvement in at least {decision['retention_rule']['minimum_positive_folds']} folds, a positive multiplicity-adjusted interval lower bound, and no solver warnings. All scores remain OOF estimates on the same folds used to compare hyperparameters; these intervals do not constitute independent confirmation.",
        "",
        "The saved `selected_model.json`, existing style comparison, baseline outputs, and Kaggle notebook were not changed. No submission was made.",
        "",
        "See `comparison.csv` for exact values and per-variant fold details. OOF predictions for successful non-reference candidates are in `artifacts/style_tuning/`.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(config_path: Path | None = None) -> dict:
    config_path = config_path or PROJECT_ROOT / "configs" / "style_tuning.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    output = PROJECT_ROOT / config["output_dir"]
    report_dir = PROJECT_ROOT / config["report_dir"]
    output.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    write_json(output / "run_status.json", {"status": "running", "started_utc": datetime.now(timezone.utc).isoformat()})
    try:
        decision = _run(config_path, config, output, report_dir)
        write_json(output / "run_status.json", {
            "status": "completed",
            "best_exploratory_candidate": decision["best_exploratory_candidate"],
            "current_best_preserved": True,
            "finished_utc": datetime.now(timezone.utc).isoformat(),
        })
        return decision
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
