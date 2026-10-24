"""Compare optional writing-style blocks on the immutable three baseline folds."""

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
from sklearn.metrics import accuracy_score, confusion_matrix, recall_score
from threadpoolctl import threadpool_limits

from .baseline import build_pipeline, write_json
from .data import PROJECT_ROOT, sha256, training_inputs
from .folds import load_or_create_folds
from .style_features import make_style_block
from .validation import score_predictions


def variants(weights: list[float]) -> list[dict]:
    choices = [{"name": "tfidf", "tfidf": True, "style": False, "include_raw_lengths": False, "style_weight": None}]
    for raw in (True, False):
        suffix = "full" if raw else "no_length"
        choices.append({"name": f"style_{suffix}", "tfidf": False, "style": True,
                        "include_raw_lengths": raw, "style_weight": 1.0})
        for weight in weights:
            choices.append({"name": f"tfidf_style_{suffix}_w{weight:g}", "tfidf": True, "style": True,
                            "include_raw_lengths": raw, "style_weight": weight})
    return choices


def combine_blocks(text, style, variant: dict):
    blocks = []
    if variant["tfidf"]:
        blocks.append(text)
    if variant["style"]:
        blocks.append(style * variant["style_weight"])
    if not all(sparse.issparse(block) for block in blocks):
        raise ValueError("Text and style blocks must remain sparse.")
    return sparse.hstack(blocks, format="csr") if len(blocks) > 1 else blocks[0].tocsr()


def paired_prompt_bootstrap(train: pd.DataFrame, folds: pd.DataFrame, predictions: dict[str, np.ndarray],
                            labels: list[str], config: dict, *, reference_name: str = "tfidf",
                            number_of_comparisons: int | None = None) -> dict:
    """Resample whole prompts within each original fold; keep all class labels.

    Intervals condition on already fitted models and this set of held-out prompts;
    they do not capture retraining uncertainty or prove performance on unseen data.
    """
    prompt_names = sorted(train["prompt_id"].unique())
    prompt_index = {name: index for index, name in enumerate(prompt_names)}
    label_index = {name: index for index, name in enumerate(labels)}
    groups = np.asarray([prompt_index[name] for name in train["prompt_id"]])
    classes = np.asarray([label_index[name] for name in train["model"]])
    presence = np.zeros((len(prompt_names), len(labels)), dtype=np.float64)
    np.add.at(presence, (groups, classes), 1)
    bootstrap_weights = np.zeros((config["resamples"], len(prompt_names)), dtype=np.float64)
    random = np.random.default_rng(config["random_state"])
    for fold in sorted(folds["fold"].unique()):
        selected = sorted(train.loc[folds["fold"].eq(fold), "prompt_id"].unique())
        indices = [prompt_index[name] for name in selected]
        bootstrap_weights[:, indices] = random.multinomial(len(indices), np.full(len(indices), 1 / len(indices)), size=config["resamples"])
    support = bootstrap_weights @ presence
    if not (support > 0).all():
        raise ValueError("A bootstrap draw has an absent true class.")
    if reference_name not in predictions:
        raise ValueError(f"Missing bootstrap reference predictions: {reference_name}")
    reference_correct = predictions[reference_name] == train["model"].to_numpy()
    if number_of_comparisons is None:
        number_of_comparisons = len(predictions) - 1
    if number_of_comparisons < 1:
        raise ValueError("At least one non-reference comparison is required.")
    alpha = 1 - config["confidence"]
    output = {}
    for name, values in predictions.items():
        if name == reference_name:
            continue
        differences = (values == train["model"].to_numpy()).astype(float) - reference_correct.astype(float)
        correct_difference = np.zeros_like(presence)
        np.add.at(correct_difference, (groups, classes), differences)
        draws = ((bootstrap_weights @ correct_difference) / support).mean(axis=1) * 100
        pointwise = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
        simultaneous = np.quantile(draws, [alpha / (2 * number_of_comparisons), 1 - alpha / (2 * number_of_comparisons)])
        output[name] = {"paired_prompt_ci95_pp": pointwise.tolist(),
                        "simultaneous_ci95_pp": simultaneous.tolist(),
                        "comparison_count": number_of_comparisons}
    return output


def retention_reasons(variant: dict, metrics: dict, comparison: dict, reference: dict, rule: dict) -> list[str]:
    reasons = []
    if variant["include_raw_lengths"] and rule["require_length_ablated_candidate"]:
        reasons.append("Raw length block included; diagnostic only under the conservative retention rule.")
    if (metrics["pooled_balanced_accuracy"] - reference["pooled_balanced_accuracy"]) * 100 < rule["minimum_gain_percentage_points"]:
        reasons.append("Gain below the minimum percentage-point improvement.")
    if sum(a["balanced_accuracy"] > b["balanced_accuracy"] for a, b in zip(metrics["folds"], reference["folds"])) < rule["minimum_positive_folds"]:
        reasons.append("Too few folds improve over the reference.")
    if rule["require_simultaneous_ci_lower_above_zero"] and comparison["simultaneous_ci95_pp"][0] <= 0:
        reasons.append("Multiplicity-adjusted prompt interval does not exclude zero improvement.")
    if rule["require_no_solver_warnings"] and any(item["warnings"] for item in metrics["folds"]):
        reasons.append("Solver emitted warnings.")
    return reasons


def save_variant(directory: Path, variant: dict, train: pd.DataFrame, folds: pd.DataFrame,
                 labels: list[str], state: dict) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "variant.json", variant)
    if state["failures"] or not np.all(state["counts"] == 1):
        result = {"status": "failed", "failures": state["failures"], "prediction_count_min": int(state["counts"].min())}
        write_json(directory / "metrics.json", result)
        return result
    predictions, scores = state["predictions"], state["scores"]
    if not np.isfinite(scores).all() or not np.array_equal(np.asarray(labels)[scores.argmax(axis=1)], predictions):
        raise ValueError(f"Incomplete or incorrectly aligned OOF scores: {variant['name']}")
    matrix = confusion_matrix(train["model"], predictions, labels=labels)
    recalls = recall_score(train["model"], predictions, labels=labels, average=None, zero_division=0)
    fold_values = np.array([item["balanced_accuracy"] for item in state["folds"]])
    metrics = {
        "status": "completed", "variant": variant, "class_labels": labels,
        "pooled_balanced_accuracy": score_predictions(train["model"], predictions),
        "ordinary_accuracy": float(accuracy_score(train["model"], predictions)),
        "fold_mean_balanced_accuracy": float(fold_values.mean()),
        "fold_std_balanced_accuracy_ddof0": float(fold_values.std(ddof=0)),
        "folds": state["folds"], "confusion_matrix": matrix.tolist(),
        "per_class_recall": dict(zip(labels, recalls.tolist())),
        "checks": {"all_rows_predicted_once": bool(np.all(state["counts"] == 1)),
                   "all_scores_finite": True, "score_argmax_matches_predictions": True,
                   "features_remained_sparse": True, "max_overlapping_prompts": 0},
    }
    oof = folds.rename(columns={"model": "true_model"}).copy()
    oof["predicted_model"] = predictions
    oof["held_out_prediction_count"] = state["counts"]
    oof.to_parquet(directory / "oof_predictions.parquet", index=False)
    score_table = pd.DataFrame(scores, columns=labels)
    score_table.insert(0, "id", train["id"].to_numpy())
    score_table.to_parquet(directory / "oof_decision_scores.parquet", index=False)
    pd.DataFrame({"model": labels, "rows": matrix.sum(axis=1), "recall": recalls}).to_csv(directory / "per_class_recall.csv", index=False)
    write_json(directory / "metrics.json", metrics)
    return metrics


def make_report(summary: pd.DataFrame, decision: dict, failures: list[dict], report_dir: Path,
                results: dict, baseline: dict, style_details: list[dict]) -> None:
    lines = [
        "# Writing-style feature comparison", "",
        "Reference: the best available validated TF-IDF configuration in this project, the saved "
        "character+word TF-IDF / LinearSVC(C=1) baseline. It was reproduced exactly on the existing "
        "three prompt-grouped folds; no other TF-IDF tuning result was substituted.", "",
        "All models use text only, the same 18 labels, C=1 and seed 42. TF-IDF vocabularies/IDF "
        "and style MaxAbsScaler maxima are fitted only on each fold's training data. Reusing a "
        "fold's training-fitted text matrix across its candidates changes no preprocessing. "
        "Text, style and combined matrices remain CSR sparse.", "",
        "## All results", "",
        "BA=balanced accuracy. SD is across three folds with ddof=0; CI is paired whole-prompt "
        "bootstrap gain versus TF-IDF, adjusted for all eight candidates. Rates are percentages; gains are percentage points.", "",
        "| Variant | Fold 0 BA | Fold 1 BA | Fold 2 BA | Pooled BA | Mean ± SD | Gain | Simultaneous 95% gain CI |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in summary.to_dict(orient="records"):
        if row["status"] != "completed":
            lines.append(f"| {row['variant']} | failed | | | | | | |")
            continue
        bounds = "reference" if row["variant"] == "tfidf" else f"[{row['simultaneous_ci_lower_pp']:+.2f}, {row['simultaneous_ci_upper_pp']:+.2f}]"
        lines.append(f"| {row['variant']} | {row['fold_0_ba'] * 100:.2f} | {row['fold_1_ba'] * 100:.2f} | {row['fold_2_ba'] * 100:.2f} | "
                     f"{row['pooled_ba'] * 100:.2f} | {row['mean_ba'] * 100:.2f} ± {row['std_ba'] * 100:.2f} | {row['gain_pp']:+.2f} | {bounds} |")
    lines.extend([
        "", "`full` includes log-transformed counts plus sentence-length mean/std. `no_length` "
        "removes all seven absolute/sentence-length features plus three inverse-layout rates. Style-only uses weight 1; "
        "the three combined weights were fixed in advance at 0.1, 0.5 and 1.0. No C or text-vectorizer tuning was done.",
        "", "## Decision", "",
        f"**Selected: `{decision['selected_variant']}`. Retain style: {decision['retain_style']}.** " + decision["explanation"],
        "",
        "The rule was configured before running: gain ≥0.5 points, positive change in at least "
        "two folds, a strictly positive multiplicity-adjusted interval lower bound, no solver "
        "warnings, and a length-ablated candidate. Among eligible candidates, select the highest pooled BA.",
        "",
        "The 10,000 bootstrap draws sample whole prompts with replacement within each original "
        "fold. Both models use the identical draw; recalls are pooled over all 18 classes. "
        "Bonferroni intervals cover the eight planned non-reference candidates. This is cautious "
        "OOF evidence conditional on fitted models, not independent confirmation or a retraining-uncertainty estimate.",
        "", "## Failures, losses and trade-offs", "",
        f"Fit failures: {len(failures)}. Solver warning messages: "
        f"{sum(len(fold['warnings']) for value in results.values() if value['status'] == 'completed' for fold in value['folds'])}.",
    ])
    lines.append("An initial incomplete run was stopped after finding a design failure: paragraph/word "
                 "is exact inverse word count when every passage has one paragraph. The final ablation "
                 "also removes sentence/word and newline/character rates. No interim result from that run "
                 "was used for selection; the revision was motivated by this deterministic shortcut.")
    lower = summary.loc[summary["status"].eq("completed") & summary["gain_pp"].lt(0), "variant"].tolist()
    lines.append("Models below TF-IDF: " + (", ".join(f"`{name}`" for name in lower) if lower else "none") + ".")
    for candidate in decision["candidates"]:
        if not candidate["eligible"]:
            lines.append(f"- `{candidate['variant']}`: " + " ".join(candidate["reasons"]))
    for failure in failures:
        lines.append(f"- Fit failure: {failure}")
    selected = results[decision["selected_variant"]]
    if decision["retain_style"]:
        changes = sorted(((label, (selected["per_class_recall"][label] - baseline["per_class_recall"][label]) * 100)
                          for label in selected["class_labels"]), key=lambda item: item[1])
        losses = [(name, change) for name, change in changes if change < 0]
        lines.append("Selected-model recall losses versus TF-IDF: " +
                     ("; ".join(f"{name} {change:+.2f} points" for name, change in losses) if losses else "none") + ".")
        lines.append("Largest gains: " + "; ".join(f"{name} {change:+.2f} points" for name, change in changes[-3:][::-1]) + ".")
    zero_names = sorted(set.intersection(*(set(item["constant_feature_names"]) for item in style_details if item["include_raw_lengths"])))
    lines.extend([
        "", "Features constant in all training folds (full block): " + (", ".join(f"`{name}`" for name in zero_names) or "none") + ". "
        "Constant layout/Markdown indicators cannot distinguish these examples.",
        "", "## Feature definitions and limitations", "",
        "33 full / 23 ablated features: log1p character, regex-word, approximate sentence, paragraph "
        "and newline counts; sentence word-length mean/std; normalized sentence/paragraph/newline "
        "rates; mean token length; punctuation/quote/dash/apostrophe rates; uppercase/digit ratios; "
        "Markdown heading/list/quote/fence, backtick/emphasis/link indicators; casefolded type-token ratio.",
        "",
        "Sentence segmentation is approximate: terminal punctuation followed by whitespace and "
        "newlines split segments; abbreviations, dialogue and markup can be mis-segmented. Punctuation "
        "rates divide by characters, uppercase by alphabetic characters, layout indicators by nonempty "
        "lines, and lexical ratios by regex-token count. Empty/missing strings and zero denominators "
        "are safe. Apostrophe rates overlap quotation counts intentionally.",
        "",
        "Count totals are log-transformed; MaxAbsScaler learns column maxima on training rows only "
        "and preserves sparsity. Held-out values can exceed 1. The length ablation is conservative, "
        "also removing sentence-length summaries and the inverse-layout ratios. Retained rates/type-token ratio may still correlate "
        "with length; it does not prove immunity to length or topic shortcuts.",
        "", "## Reproduce and inspect", "",
        "```powershell\n.\\.venv\\Scripts\\python.exe -m src.style_experiments\n```", "",
        "Configuration: `configs/style_experiments.json`. Each variant saves OOF labels, 18 class-aligned "
        "score columns, metrics, per-class recall and fit warnings in `artifacts/style_experiments/`. "
        "The shared fold file, package/source hashes, fitted fold-scaler details, comparison intervals "
        "and `selected_model.json` are also saved. The original baseline artifacts are unchanged. "
        "No test IDs, ordering or placeholder labels are used.",
    ])
    (report_dir / "style_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(config_path: Path | None = None) -> dict:
    config_path = config_path or PROJECT_ROOT / "configs" / "style_experiments.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config["style_weights"] != [0.1, 0.5, 1.0]:
        raise ValueError("This small predeclared comparison uses only weights 0.1, 0.5 and 1.0.")
    output = PROJECT_ROOT / config["output_dir"]
    report_dir = PROJECT_ROOT / config["report_dir"]
    baseline_dir = PROJECT_ROOT / config["baseline_artifacts"]
    output.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    write_json(output / "run_status.json", {"status": "running", "started_utc": datetime.now(timezone.utc).isoformat()})
    try:
        return _run(config_path, config, output, report_dir, baseline_dir)
    except Exception as error:
        write_json(output / "run_status.json", {"status": "failed", "error": str(error)})
        raise


def _run(config_path: Path, config: dict, output: Path, report_dir: Path, baseline_dir: Path) -> dict:
    source_hashes = {path.name: sha256(path) for path in baseline_dir.iterdir() if path.is_file()}
    status = json.loads((baseline_dir / "run_status.json").read_text())
    if status["status"] != "completed":
        raise ValueError("Reference baseline is not completed.")
    for name, digest in json.loads((baseline_dir / "output_manifest.json").read_text()).items():
        if source_hashes[name] != digest:
            raise ValueError(f"Reference artifact changed: {name}")
    base_config = json.loads((baseline_dir / "config.json").read_text())
    labels = base_config["class_labels"]
    provenance = json.loads((baseline_dir / "provenance.json").read_text())
    raw = PROJECT_ROOT / "data" / "raw" / "train.csv"
    if sha256(raw) != provenance["training_file_sha256"]:
        raise ValueError("Source training data changed.")
    train = pd.read_csv(raw, dtype="string", keep_default_na=False)
    inputs = training_inputs(train)
    folds, fold_metadata, fold_summaries = load_or_create_folds(train, PROJECT_ROOT / base_config["fold_assignments"], labels, 3)
    if fold_metadata["assignment_sha256"] != provenance["folds"]["assignment_sha256"]:
        raise ValueError("The reference fold assignment changed.")
    saved_scores = pd.read_parquet(baseline_dir / "oof_decision_scores.parquet")
    saved_predictions = pd.read_parquet(baseline_dir / "oof_predictions.parquet")
    if saved_scores["id"].tolist() != train["id"].tolist() or saved_predictions["id"].tolist() != train["id"].tolist():
        raise ValueError("Reference rows are not aligned with training data.")
    choices = variants(config["style_weights"])
    states = {choice["name"]: {"predictions": np.full(len(train), None, dtype=object),
                                "scores": np.full((len(train), len(labels)), np.nan),
                                "counts": np.zeros(len(train), dtype=int), "folds": [], "failures": []} for choice in choices}
    all_failures, style_details = [], []
    np.random.seed(base_config["random_state"])
    write_json(output / "config.json", config)
    write_json(output / "base_model_config.json", base_config)
    write_json(output / "planned_variants.json", choices)
    folds.to_csv(output / "fold_assignments.csv", index=False)
    with threadpool_limits(limits=base_config["threads"]):
        for fold_summary in fold_summaries:
            fold = fold_summary["fold"]
            fit = np.flatnonzero(folds["fold"].to_numpy() != fold)
            valid = np.flatnonzero(folds["fold"].to_numpy() == fold)
            print(f"Fold {fold + 1}/3: fitting text and style transformations on {len(fit)} training passages only.", flush=True)
            template = build_pipeline(base_config)
            text_union = clone(template.named_steps["features"])
            text_fit = text_union.fit_transform(inputs.X.iloc[fit], inputs.y.iloc[fit]).tocsr()
            text_valid = text_union.transform(inputs.X.iloc[valid]).tocsr()
            style = {}
            for raw_lengths in (True, False):
                block = make_style_block(raw_lengths)
                style_fit = block.fit_transform(inputs.X.iloc[fit], inputs.y.iloc[fit])
                style_valid = block.transform(inputs.X.iloc[valid])
                style[raw_lengths] = (style_fit, style_valid)
                names = block.get_feature_names_out().tolist()
                details = {"fold": fold, "include_raw_lengths": raw_lengths, "feature_names": names,
                           "scaler_max_abs": block.named_steps["scale"].max_abs_.tolist(),
                           "scaler_scale": block.named_steps["scale"].scale_.tolist(),
                           "constant_feature_names": [names[index] for index in range(len(names))
                                                      if np.isclose(float(style_fit[:, index].max()), float(style_fit[:, index].min()))]}
                style_details.append(details)
            for choice in choices:
                name = choice["name"]
                state = states[name]
                started = time.perf_counter()
                try:
                    style_fit, style_valid = style[choice["include_raw_lengths"]]
                    X_fit = combine_blocks(text_fit, style_fit, choice)
                    X_valid = combine_blocks(text_valid, style_valid, choice)
                    classifier = clone(template.named_steps["classifier"])
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always", ConvergenceWarning)
                        classifier.fit(X_fit, inputs.y.iloc[fit])
                    predicted = classifier.predict(X_valid)
                    scores = classifier.decision_function(X_valid)[:, [classifier.classes_.tolist().index(label) for label in labels]]
                    if not np.array_equal(predicted, np.asarray(labels)[scores.argmax(axis=1)]):
                        raise ValueError("Class-aligned score argmax differs from predictions.")
                    if name == "tfidf" and (not np.array_equal(scores, saved_scores[labels].iloc[valid].to_numpy()) or
                                             not np.array_equal(predicted, saved_predictions["predicted_model"].iloc[valid].to_numpy())):
                        raise ValueError("TF-IDF reproduction differs from the saved baseline.")
                    if state["counts"][valid].any():
                        raise ValueError("Held-out predictions would be overwritten.")
                    state["predictions"][valid], state["scores"][valid] = predicted, scores
                    state["counts"][valid] += 1
                    score = score_predictions(inputs.y.iloc[valid], predicted)
                    state["folds"].append({**fold_summary, "balanced_accuracy": score,
                                            "fit_seconds": time.perf_counter() - started,
                                            "classifier_n_iter": int(classifier.n_iter_),
                                            "feature_count": int(X_fit.shape[1]),
                                            "warnings": [str(item.message) for item in caught]})
                    print(f"  {name}: {score:.4%}" + (f"; {len(caught)} warning(s)" if caught else ""), flush=True)
                except Exception as error:
                    failure = {"variant": name, "fold": fold, "error": str(error)}
                    state["failures"].append(failure)
                    all_failures.append(failure)
                    print(f"  FAILED {name}: {error}", flush=True)
                    if name == "tfidf":
                        raise  # A changed reference invalidates every comparison.
        results = {choice["name"]: save_variant(output / choice["name"], choice, train, folds, labels, states[choice["name"]]) for choice in choices}
        complete_predictions = {name: state["predictions"] for name, state in states.items() if results[name]["status"] == "completed"}
        comparisons = paired_prompt_bootstrap(
            train, folds, complete_predictions, labels, config["bootstrap"], number_of_comparisons=8
        )
    baseline = results["tfidf"]
    summary_rows, candidates = [], []
    for choice in choices:
        name = choice["name"]
        result = results[name]
        row = {"variant": name, "status": result["status"], "tfidf": choice["tfidf"],
               "include_raw_lengths": choice["include_raw_lengths"], "style_weight": choice["style_weight"]}
        if result["status"] == "completed":
            row.update({"pooled_ba": result["pooled_balanced_accuracy"], "mean_ba": result["fold_mean_balanced_accuracy"],
                        "std_ba": result["fold_std_balanced_accuracy_ddof0"],
                        "gain_pp": (result["pooled_balanced_accuracy"] - baseline["pooled_balanced_accuracy"]) * 100,
                        **{f"fold_{item['fold']}_ba": item["balanced_accuracy"] for item in result["folds"]}})
            if name != "tfidf":
                comparison = comparisons[name]
                row.update({"simultaneous_ci_lower_pp": comparison["simultaneous_ci95_pp"][0],
                            "simultaneous_ci_upper_pp": comparison["simultaneous_ci95_pp"][1],
                            "pointwise_ci_lower_pp": comparison["paired_prompt_ci95_pp"][0],
                            "pointwise_ci_upper_pp": comparison["paired_prompt_ci95_pp"][1]})
                reasons = retention_reasons(choice, result, comparison, baseline, config["retention_rule"])
                candidates.append({"variant": name, "eligible": not reasons, "reasons": reasons})
        else:
            candidates.append({"variant": name, "eligible": False, "reasons": ["Fit failed or OOF predictions incomplete."]})
        summary_rows.append(row)
    eligible = [candidate["variant"] for candidate in candidates if candidate["eligible"]]
    selected = max(eligible, key=lambda name: results[name]["pooled_balanced_accuracy"]) if eligible else "tfidf"
    chosen = next(choice for choice in choices if choice["name"] == selected)
    decision = {"selected_variant": selected, "retain_style": selected != "tfidf", "selected_pipeline_options": chosen,
                "candidates": candidates, "retention_rule": config["retention_rule"],
                "explanation": "A length-ablated candidate passed every prespecified check; use it as the optional selected pipeline."
                if eligible else "No length-ablated candidate passed every prespecified credibility check; keep TF-IDF as the selected model and style disabled."}
    write_json(output / "selected_model.json", {"base_model_config": base_config, **decision})
    write_json(output / "comparisons.json", comparisons)
    write_json(output / "fold_style_scaling.json", style_details)
    write_json(output / "failures.json", all_failures)
    package_versions = {name: importlib.metadata.version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn", "pyarrow", "joblib", "matplotlib")}
    write_json(output / "provenance.json", {"baseline_file_sha256": source_hashes, "baseline_artifacts_unchanged": True,
               "fold_assignment_sha256": fold_metadata["assignment_sha256"], "config_sha256": sha256(config_path),
               "package_versions": package_versions, "source_sha256": {name: sha256(PROJECT_ROOT / name) for name in
               ("src/style_features.py", "src/style_experiments.py", "src/baseline.py", "src/folds.py")}})
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(report_dir / "comparison.csv", index=False)
    write_json(report_dir / "selection.json", decision)
    make_report(summary, decision, all_failures, report_dir, results, baseline, style_details)
    if source_hashes != {path.name: sha256(path) for path in baseline_dir.iterdir() if path.is_file()}:
        raise RuntimeError("Original baseline artifacts changed during the comparison.")
    write_json(output / "run_status.json", {"status": "completed", "selected_variant": selected, "retain_style": decision["retain_style"],
                                           "finished_utc": datetime.now(timezone.utc).isoformat()})
    print(summary[["variant", "status", "pooled_ba", "gain_pp"]].to_string(index=False), flush=True)
    print(f"Selected: {selected}; retain style: {decision['retain_style']}", flush=True)
    return decision


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
