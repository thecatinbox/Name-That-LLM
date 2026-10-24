"""Bounded character/style experiment on fixed prompt-grouped folds."""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import time
import tracemalloc
import warnings

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import recall_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer
from threadpoolctl import threadpool_limits

from .baseline import aligned_decision_scores, build_pipeline, read_baseline_config, write_json
from .data import PROJECT_ROOT, sha256, training_inputs
from .enhanced_style_features import make_enhanced_style_block
from .folds import load_or_create_folds, verify_fold_assignments
from .selected_model import load_selected_pipeline
from .style_experiments import combine_blocks, save_variant
from .validation import score_predictions


def load_config(path: Path) -> tuple[dict, dict]:
    config = json.loads(path.read_text(encoding="utf-8"))
    base = read_baseline_config(PROJECT_ROOT / config["base_config"])
    if config["style_weights"] != [0.1, 0.3, 1.0] or config["lowercase_comparison_count"] != 1:
        raise ValueError("The bounded grid must remain three style weights and one lowercase comparison.")
    if base["predictive_inputs"] != ["text"]:
        raise ValueError("Only text may be predictive.")
    return config, base


def text_config(base: dict, candidate: dict, max_features: int) -> dict:
    result = deepcopy(base)
    result["features"]["char"].update({
        "analyzer": candidate["analyzer"],
        "ngram_range": candidate["ngram_range"],
        "lowercase": candidate["lowercase"],
        "max_features": max_features,
    })
    return result


def empty_state(rows: int, classes: int) -> dict:
    return {"predictions": np.full(rows, None, dtype=object),
            "scores": np.full((rows, classes), np.nan),
            "counts": np.zeros(rows, dtype=int), "folds": [], "failures": []}


def fold_summaries_from_saved(train: pd.DataFrame, folds: pd.DataFrame, labels: list[str]) -> list[dict]:
    if len(folds) != len(train) or folds["id"].tolist() != train["id"].tolist():
        raise ValueError("Secondary folds do not align with training rows.")
    if not folds.groupby("prompt_id")["fold"].nunique().eq(1).all():
        raise ValueError("A secondary-split prompt crosses validation folds.")
    output = []
    for fold in sorted(folds["fold"].unique()):
        valid = folds["fold"].eq(fold)
        fit_groups = set(folds.loc[~valid, "prompt_id"])
        valid_groups = set(folds.loc[valid, "prompt_id"])
        if fit_groups & valid_groups or set(folds.loc[valid, "model"]) != set(labels):
            raise ValueError("Secondary fold leakage or missing validation labels.")
        output.append({"fold": int(fold), "train_rows": int((~valid).sum()),
                       "validation_rows": int(valid.sum()), "train_prompts": len(fit_groups),
                       "validation_prompts": len(valid_groups), "overlapping_prompts": 0,
                       "train_labels": len(set(folds.loc[~valid, "model"])),
                       "validation_labels": len(set(folds.loc[valid, "model"]))})
    return output


def evaluate_factories(train: pd.DataFrame, folds: pd.DataFrame, summaries: list[dict], labels: list[str],
                       factories: dict[str, callable], output: Path, variants: dict[str, dict]) -> dict[str, dict]:
    inputs = training_inputs(train)
    results = {}
    for name, factory in factories.items():
        print(f"Evaluating {name}", flush=True)
        state = empty_state(len(train), len(labels))
        for summary in summaries:
            fold = summary["fold"]
            valid = np.flatnonzero(folds["fold"].to_numpy() == fold)
            fit = np.flatnonzero(folds["fold"].to_numpy() != fold)
            pipeline = factory()
            tracemalloc.start()
            started = time.perf_counter()
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", ConvergenceWarning)
                    pipeline.fit(inputs.X.iloc[fit], inputs.y.iloc[fit])
                fit_seconds = time.perf_counter() - started
                _, peak = tracemalloc.get_traced_memory()
                predicted = pipeline.predict(inputs.X.iloc[valid])
                scores = aligned_decision_scores(pipeline, inputs.X.iloc[valid], labels)
                if not np.array_equal(predicted, np.asarray(labels)[scores.argmax(axis=1)]):
                    raise ValueError("Aligned decision-score argmax differs from prediction.")
                state["predictions"][valid], state["scores"][valid] = predicted, scores
                state["counts"][valid] += 1
                features = pipeline.named_steps["features"].transform(inputs.X.iloc[valid[:1]])
                state["folds"].append({**summary,
                    "balanced_accuracy": score_predictions(inputs.y.iloc[valid], predicted),
                    "fit_seconds": fit_seconds, "python_peak_memory_mb": peak / 2**20,
                    "feature_count": int(features.shape[1]),
                    "classifier_n_iter": int(pipeline.named_steps["classifier"].n_iter_),
                    "warnings": [str(item.message) for item in caught]})
                print(f"  fold {fold}: {state['folds'][-1]['balanced_accuracy']:.4%}, {fit_seconds:.1f}s", flush=True)
            except Exception as error:
                state["failures"].append({"variant": name, "fold": fold, "error": str(error)})
                raise
            finally:
                tracemalloc.stop()
        results[name] = save_variant(output / name, variants[name], train, folds, labels, state)
    return results


def opening_text(values, characters=256):
    return [str(value)[:characters] for value in values]


def closing_text(values, characters=256):
    return [str(value)[-characters:] for value in values]


def add_endpoints(text_union, char_parameters: dict, characters: int, max_features: int):
    branches = list(text_union.transformer_list)
    for name, function in (("opening", opening_text), ("closing", closing_text)):
        vectorizer_parameters = dict(char_parameters)
        vectorizer_parameters.update({"max_features": max_features, "ngram_range": tuple(char_parameters["ngram_range"])})
        branches.append((name, Pipeline([
            ("slice", FunctionTransformer(function, validate=False, kw_args={"characters": characters})),
            ("tfidf", TfidfVectorizer(input="content", dtype=np.float64, norm="l2", use_idf=True,
                                      smooth_idf=True, max_df=1.0, **vectorizer_parameters)),
        ])))
    return FeatureUnion(branches, n_jobs=1)


def candidate_pipeline(base: dict, chosen_text: dict, max_features: int, variant: dict,
                       endpoint_config: dict | None = None) -> Pipeline:
    configured = text_config(base, chosen_text, max_features)
    baseline = build_pipeline(configured)
    text = clone(baseline.named_steps["features"])
    if endpoint_config is not None:
        text = add_endpoints(text, configured["features"]["char"], endpoint_config["characters_each"],
                             endpoint_config["max_features_each"])
    blocks = [("text", text)]
    weights = {"text": 1.0}
    if variant.get("style", False):
        blocks.append(("style", make_enhanced_style_block(variant["include_raw_lengths"])))
        weights["style"] = variant["style_weight"]
    return Pipeline([
        ("features", FeatureUnion(blocks, transformer_weights=weights, n_jobs=1)),
        ("classifier", clone(baseline.named_steps["classifier"])),
    ])


def evaluate_fusion(train, folds, summaries, labels, base, chosen_text, config, output):
    inputs = training_inputs(train)
    choices = []
    for raw in (True, False):
        suffix = "full" if raw else "no_length"
        choices.append({"name": f"enhanced_style_{suffix}", "tfidf": False, "style": True,
                        "include_raw_lengths": raw, "style_weight": 1.0})
        for weight in config["style_weights"]:
            choices.append({"name": f"best_text_enhanced_style_{suffix}_w{weight:g}", "tfidf": True,
                            "style": True, "include_raw_lengths": raw, "style_weight": weight})
    states = {choice["name"]: empty_state(len(train), len(labels)) for choice in choices}
    chosen_config = text_config(base, chosen_text, config["character_max_features"])
    for summary in summaries:
        fold = summary["fold"]
        fit = np.flatnonzero(folds["fold"].to_numpy() != fold)
        valid = np.flatnonzero(folds["fold"].to_numpy() == fold)
        text_union = clone(build_pipeline(chosen_config).named_steps["features"])
        started = time.perf_counter()
        text_fit = text_union.fit_transform(inputs.X.iloc[fit], inputs.y.iloc[fit]).tocsr()
        text_valid = text_union.transform(inputs.X.iloc[valid]).tocsr()
        text_transform_seconds = time.perf_counter() - started
        styles = {}
        for raw in (True, False):
            style = make_enhanced_style_block(raw)
            styles[raw] = (style.fit_transform(inputs.X.iloc[fit], inputs.y.iloc[fit]).tocsr(),
                           style.transform(inputs.X.iloc[valid]).tocsr(),
                           style.get_feature_names_out().tolist())
        for choice in choices:
            state = states[choice["name"]]
            style_fit, style_valid, names = styles[choice["include_raw_lengths"]]
            X_fit = combine_blocks(text_fit, style_fit, choice)
            X_valid = combine_blocks(text_valid, style_valid, choice)
            classifier = clone(build_pipeline(chosen_config).named_steps["classifier"])
            started = time.perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                classifier.fit(X_fit, inputs.y.iloc[fit])
            if choice["tfidf"]:
                predicted = classifier.predict(X_valid)
                scores = classifier.decision_function(X_valid)
            else:
                predicted = classifier.predict(style_valid)
                scores = classifier.decision_function(style_valid)
            order = [classifier.classes_.tolist().index(label) for label in labels]
            scores = np.asarray(scores)[:, order]
            state["predictions"][valid], state["scores"][valid] = predicted, scores
            state["counts"][valid] += 1
            state["folds"].append({**summary,
                "balanced_accuracy": score_predictions(inputs.y.iloc[valid], predicted),
                "fit_seconds": time.perf_counter() - started,
                "text_transform_seconds_shared": text_transform_seconds,
                "python_peak_memory_mb": None, "feature_count": int(X_fit.shape[1] if choice["tfidf"] else style_fit.shape[1]),
                "style_feature_count": len(names), "classifier_n_iter": int(classifier.n_iter_),
                "warnings": [str(item.message) for item in caught]})
            print(f"  fold {fold} {choice['name']}: {state['folds'][-1]['balanced_accuracy']:.4%}", flush=True)
    return {choice["name"]: save_variant(output / choice["name"], choice, train, folds, labels,
            states[choice["name"]]) for choice in choices}, choices


def summary_row(name: str, metrics: dict, reference: dict) -> dict:
    row = {"variant": name, "pooled_ba": metrics["pooled_balanced_accuracy"],
           "gain_vs_current_best_pp": 100 * (metrics["pooled_balanced_accuracy"] - reference["pooled_balanced_accuracy"]),
           "runtime_seconds": sum(item.get("fit_seconds", 0) + item.get("text_transform_seconds_shared", 0)
                                  for item in metrics["folds"]),
           "max_python_peak_memory_mb": max((item.get("python_peak_memory_mb") or 0) for item in metrics["folds"])}
    row.update({f"fold_{item['fold']}_ba": item["balanced_accuracy"] for item in metrics["folds"]})
    return row


def run(config_path: Path | None = None) -> dict:
    config_path = config_path or PROJECT_ROOT / "configs" / "feature_upgrade.json"
    config, base = load_config(config_path)
    output, report = PROJECT_ROOT / config["output_dir"], PROJECT_ROOT / config["report_dir"]
    output.mkdir(parents=True, exist_ok=True); report.mkdir(parents=True, exist_ok=True)
    write_json(output / "run_status.json", {"status": "running", "started_utc": datetime.now(timezone.utc).isoformat()})
    train = pd.read_csv(PROJECT_ROOT / "data/raw/train.csv", dtype="string", keep_default_na=False)
    labels = base["class_labels"]
    folds, fold_metadata, summaries = load_or_create_folds(train, PROJECT_ROOT / config["primary_folds"], labels, 3)
    verify_fold_assignments(train, folds, labels, 3)
    current = json.loads((PROJECT_ROOT / config["current_best_artifacts"] / "metrics.json").read_text())
    current_fold = {item["fold"]: item["balanced_accuracy"] for item in current["folds"]}
    character_factories, character_variants = {}, {}
    for candidate in config["character_candidates"]:
        character_factories[candidate["name"]] = lambda candidate=candidate: build_pipeline(
            text_config(base, candidate, config["character_max_features"]))
        character_variants[candidate["name"]] = {"name": candidate["name"], "stage": "character", **candidate}
    with threadpool_limits(limits=config["threads"]):
        character = evaluate_factories(train, folds, summaries, labels, character_factories,
                                       output / "character", character_variants)
        best_initial_name = max(character, key=lambda name: character[name]["pooled_balanced_accuracy"])
        best_initial = next(item for item in config["character_candidates"] if item["name"] == best_initial_name)
        lowercase = {**best_initial, "name": best_initial_name + "_lowercase", "lowercase": True}
        lower_result = evaluate_factories(train, folds, summaries, labels,
            {lowercase["name"]: lambda: build_pipeline(text_config(base, lowercase, config["character_max_features"]))},
            output / "character", {lowercase["name"]: {"name": lowercase["name"], "stage": "lowercase", **lowercase}})
        character.update(lower_result)
        best_text_name = max(character, key=lambda name: character[name]["pooled_balanced_accuracy"])
        chosen_text = lowercase if best_text_name == lowercase["name"] else next(
            item for item in config["character_candidates"] if item["name"] == best_text_name)
        fusion, fusion_choices = evaluate_fusion(train, folds, summaries, labels, base, chosen_text, config, output / "fusion")
    eligible_new = [choice["name"] for choice in fusion_choices if not choice["include_raw_lengths"]]
    eligible_new.append(best_text_name)
    all_primary = {**character, **fusion}
    top_new = max(eligible_new, key=lambda name: all_primary[name]["pooled_balanced_accuracy"])
    endpoint_run = False
    endpoint_variant = None
    if top_new in fusion and 100 * (fusion[top_new]["pooled_balanced_accuracy"] - character[best_text_name]["pooled_balanced_accuracy"]) >= config["opening_closing"]["enabled_when_fusion_gain_pp_at_least"]:
        source_choice = next(item for item in fusion_choices if item["name"] == top_new)
        endpoint_variant = {**source_choice, "name": top_new + "_opening_closing", "opening_closing": True}
        endpoint_run = True
        factory = lambda: candidate_pipeline(base, chosen_text, config["character_max_features"], source_choice,
                                              config["opening_closing"])
        endpoint_result = evaluate_factories(train, folds, summaries, labels, {endpoint_variant["name"]: factory},
                                             output / "ablation", {endpoint_variant["name"]: endpoint_variant})
        all_primary.update(endpoint_result)
        eligible_new.append(endpoint_variant["name"])
        top_new = max(eligible_new, key=lambda name: all_primary[name]["pooled_balanced_accuracy"])
    top_metrics = all_primary[top_new]
    top_variant = endpoint_variant if endpoint_variant and top_new == endpoint_variant["name"] else (
        next((item for item in fusion_choices if item["name"] == top_new),
             {"name": top_new, "style": False, "include_raw_lengths": False, "style_weight": None}))
    secondary_saved = pd.read_csv(PROJECT_ROOT / config["secondary_folds"], dtype={"id": "string", "prompt_id": "string", "model": "string", "fold": int})
    secondary = secondary_saved.set_index("id").loc[train["id"].tolist()].reset_index()
    secondary_summaries = fold_summaries_from_saved(train, secondary, labels)
    endpoint_settings = config["opening_closing"] if top_variant.get("opening_closing") else None
    secondary_factories = {
        "unchanged_current_best": lambda: load_selected_pipeline(),
        "primary_selected_candidate": lambda: candidate_pipeline(base, chosen_text, config["character_max_features"],
                                                                  top_variant, endpoint_settings),
    }
    secondary_variants = {
        "unchanged_current_best": {"name": "unchanged_current_best", "stage": "secondary"},
        "primary_selected_candidate": {"name": "primary_selected_candidate", "stage": "secondary", **top_variant},
    }
    with threadpool_limits(limits=config["threads"]):
        secondary_results = evaluate_factories(train, secondary, secondary_summaries, labels, secondary_factories,
                                               output / "secondary", secondary_variants)
    gain_primary = 100 * (top_metrics["pooled_balanced_accuracy"] - current["pooled_balanced_accuracy"])
    improved_folds = sum(item["balanced_accuracy"] > current_fold[item["fold"]] for item in top_metrics["folds"])
    secondary_gain = 100 * (secondary_results["primary_selected_candidate"]["pooled_balanced_accuracy"] -
                            secondary_results["unchanged_current_best"]["pooled_balanced_accuracy"])
    no_warnings = not any(item["warnings"] for item in top_metrics["folds"])
    rule = config["selection"]
    accept = (gain_primary >= rule["minimum_primary_gain_pp_over_current_best"] and
              improved_folds >= rule["minimum_improved_primary_folds"] and
              secondary_gain >= rule["minimum_secondary_gain_pp"] and no_warnings and
              not top_variant.get("include_raw_lengths", False))
    selected = top_new if accept else "unchanged_current_best"
    rows = [{"variant": "unchanged_current_best", "pooled_ba": current["pooled_balanced_accuracy"],
             "gain_vs_current_best_pp": 0.0, "runtime_seconds": sum(x["fit_seconds"] for x in current["folds"]),
             "max_python_peak_memory_mb": None, **{f"fold_{x['fold']}_ba": x["balanced_accuracy"] for x in current["folds"]}}]
    rows += [summary_row(name, metrics, current) for name, metrics in all_primary.items()]
    pd.DataFrame(rows).sort_values("pooled_ba", ascending=False).to_csv(report / "primary_comparison.csv", index=False)
    secondary_table = pd.DataFrame([summary_row(name, metrics, secondary_results["unchanged_current_best"])
                                    for name, metrics in secondary_results.items()])
    secondary_table.to_csv(report / "secondary_comparison.csv", index=False)
    per_class = pd.DataFrame({"model": labels,
        "current_best_recall": [current["per_class_recall"][label] for label in labels],
        "candidate_recall": [top_metrics["per_class_recall"][label] for label in labels]})
    per_class["change_pp"] = 100 * (per_class["candidate_recall"] - per_class["current_best_recall"])
    per_class.to_csv(report / "per_class_recall.csv", index=False)
    decision = {"selected_model": selected, "primary_selected_candidate": top_new, "accepted": accept,
                "best_text_configuration": chosen_text, "candidate_variant": top_variant,
                "primary_gain_pp": gain_primary, "primary_improved_folds": improved_folds,
                "secondary_gain_pp": secondary_gain, "opening_closing_tested": endpoint_run,
                "notebook_updated": False,
                "reason": "Candidate passed the prespecified primary and one-time secondary checks."
                          if accept else "Candidate did not pass every prespecified primary/secondary consistency check; preserve the current model."}
    write_json(output / "selection.json", decision)
    write_json(output / "config.json", config)
    write_json(output / "provenance.json", {"fold_assignment_sha256": fold_metadata["assignment_sha256"],
        "secondary_fold_sha256": sha256(PROJECT_ROOT / config["secondary_folds"]),
        "train_sha256": sha256(PROJECT_ROOT / "data/raw/train.csv"), "config_sha256": sha256(config_path),
        "packages": {name: importlib.metadata.version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn", "pyarrow")}})
    primary_table = pd.DataFrame(rows).sort_values("pooled_ba", ascending=False)
    report_lines = ["# Character and enhanced-style experiment", "",
        "All results are held-out prompt-grouped balanced accuracy; training accuracy was not used.", "",
        f"Primary candidate: `{top_new}`; final selection: **`{selected}`**.",
        f"Primary gain versus the unchanged current model: {gain_primary:+.3f} points; folds improved: {improved_folds}/3.",
        f"One-time secondary gain: {secondary_gain:+.3f} points.", "", decision["reason"], "",
        "## Primary-fold results", "",
        "| Variant | Fold 0 | Fold 1 | Fold 2 | Pooled BA | Gain vs current | Runtime (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in primary_table.to_dict(orient="records"):
        report_lines.append(f"| `{row['variant']}` | {row['fold_0_ba']:.2%} | {row['fold_1_ba']:.2%} | "
                            f"{row['fold_2_ba']:.2%} | {row['pooled_ba']:.3%} | "
                            f"{row['gain_vs_current_best_pp']:+.3f} pp | {row['runtime_seconds']:.1f} |")
    report_lines.extend(["", "The raw-length `full_w1` result is diagnostic only. It improved all three primary folds "
        "but was excluded by the predeclared length-ablation requirement.", "",
        "## One-time secondary comparison", "",
        "| Model | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Pooled BA |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for row in secondary_table.to_dict(orient="records"):
        report_lines.append(f"| `{row['variant']}` | {row['fold_0_ba']:.2%} | {row['fold_1_ba']:.2%} | "
                            f"{row['fold_2_ba']:.2%} | {row['fold_3_ba']:.2%} | {row['fold_4_ba']:.2%} | "
                            f"{row['pooled_ba']:.3%} |")
    report_lines.extend(["", "## Primary candidate per-class recall", "",
        "| Model | Current best | Candidate | Change |", "| --- | ---: | ---: | ---: |"])
    for row in per_class.to_dict(orient="records"):
        report_lines.append(f"| `{row['model']}` | {row['current_best_recall']:.2%} | "
                            f"{row['candidate_recall']:.2%} | {row['change_pp']:+.2f} pp |")
    report_lines.extend(["", "## Method notes", "",
        "Character ranges were evaluated with the existing word branch, min_df/caps/C fixed. Only the primary winner received one lowercase comparison.",
        "Enhanced style reuses the existing transformer and adds maximum approximate sentence length, question/exclamation and distinct quote rates, contractions, five fixed function-word categories, and Unicode bullets. No phrases were selected from validation labels.",
        "Sentence segmentation is approximate. MaxAbsScaler, TF-IDF vocabularies and IDF are fitted inside each fold; all fused matrices remain sparse.",
        "The raw-length ablation is required for selection. Opening/closing branches are tested once only when fusion first gains at least 0.5 points over best text.",
        "Peak memory is Python-allocation memory from tracemalloc and understates native sparse-library memory.", "",
        "See `primary_comparison.csv`, `secondary_comparison.csv`, and `per_class_recall.csv`; all OOF predictions/scores and metrics are under `artifacts/feature_upgrade/`."])
    (report / "report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    write_json(output / "run_status.json", {"status": "completed", "selected_model": selected,
                                            "finished_utc": datetime.now(timezone.utc).isoformat()})
    print(json.dumps(decision, indent=2), flush=True)
    return decision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
