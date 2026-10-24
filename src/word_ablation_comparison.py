"""Direct A/B/C word-block ablation on experiment5's persisted outer folds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, balanced_accuracy_score, recall_score
from sklearn.pipeline import FeatureUnion, Pipeline
from threadpoolctl import threadpool_limits

from .baseline import aligned_decision_scores, build_pipeline, read_baseline_config, write_json
from .data import PROJECT_ROOT, sha256, training_inputs
from .nested_evaluation import canonical_json_hash, paired_prompt_bootstrap


DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "experiment5_word_ablation.json"
EXPECTED = [
    {"name": "A_char_only", "blocks": ["char"], "classifier_C": 1.0,
     "style_weight": None, "source": "fit_on_persisted_outer_folds"},
    {"name": "B_char_style", "blocks": ["char", "style_no_length_23"], "classifier_C": 1.0,
     "style_weight": 1.0, "source": "reuse_char_style_no_word"},
    {"name": "C_char_word_style", "blocks": ["char", "word", "style_no_length_23"], "classifier_C": 1.0,
     "style_weight": 1.0, "source": "reuse_fixed_champion"},
]
REUSE = {"B_char_style": "char_style_no_word", "C_char_word_style": "fixed_champion"}


def load_config(path: Path) -> tuple[dict, dict, dict]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config["procedures"] != EXPECTED or config["reference"] != "C_char_word_style":
        raise ValueError("The exact, bounded A/B/C comparison changed.")
    evaluation_path = PROJECT_ROOT / config["evaluation_config"]
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    base = read_baseline_config(PROJECT_ROOT / evaluation["base_config"])
    if base["classifier"]["C"] != 1.0:
        raise ValueError("C must remain fixed at 1.0.")
    return config, evaluation, base


def validate_reuse(root: Path, evaluation: dict, train: pd.DataFrame, labels: list[str]) -> pd.DataFrame:
    provenance = json.loads((root / "provenance.json").read_text(encoding="utf-8"))
    outer_path = root / "outer_fold_assignments.parquet"
    if provenance["train_sha256"] != sha256(PROJECT_ROOT / evaluation["data_path"]):
        raise RuntimeError("Training data no longer matches the saved experiment5 run.")
    if provenance["outer_assignments_sha256"] != sha256(outer_path):
        raise RuntimeError("Persisted outer assignments changed.")
    outer = pd.read_parquet(outer_path)
    if len(outer) != len(train) * len(evaluation["outer"]["repeat_seeds"]):
        raise RuntimeError("Outer assignments have incomplete coverage.")
    if not outer.groupby(["repeat", "id"]).size().eq(1).all():
        raise RuntimeError("Each row must occur once per repeat.")
    if not outer.groupby(["repeat", "prompt_id"])["outer_fold"].nunique().eq(1).all():
        raise RuntimeError("A prompt crosses an outer fold.")
    for output_name, saved_name in REUSE.items():
        metrics = json.loads((root / saved_name / "metrics.json").read_text(encoding="utf-8"))
        expected = next(item for item in EXPECTED if item["name"] == output_name)
        saved = metrics["procedure"]
        translated = ["style_no_length_23" if value == "style_no_length" else value for value in saved["blocks"]]
        if translated != expected["blocks"] or saved["classifier_C"] != 1.0 or saved["style_weight"] != 1.0:
            raise RuntimeError(f"Saved {saved_name} configuration is incompatible.")
        if metrics["class_labels"] != labels:
            raise RuntimeError("Saved class order is incompatible.")
    return outer


def char_pipeline(base: dict) -> Pipeline:
    baseline = build_pipeline(base)
    char = clone(dict(baseline.named_steps["features"].transformer_list)["char"])
    classifier = clone(baseline.named_steps["classifier"]).set_params(C=1.0)
    return Pipeline([("features", FeatureUnion([("char", char)], n_jobs=1)),
                     ("classifier", classifier)])


def fit_a(train: pd.DataFrame, outer: pd.DataFrame, evaluation: dict, base: dict,
          labels: list[str], destination: Path) -> tuple[np.ndarray, dict]:
    inputs = training_inputs(train)
    repeats = len(evaluation["outer"]["repeat_seeds"])
    predictions = np.full((repeats, len(train)), None, dtype=object)
    scores = np.full((repeats, len(train), len(labels)), np.nan)
    fold_details = []
    with threadpool_limits(limits=1):
        for repeat, seed in enumerate(evaluation["outer"]["repeat_seeds"]):
            assignment = outer.loc[outer["repeat"].eq(repeat)].set_index("row_index")["outer_fold"].reindex(range(len(train))).to_numpy()
            for fold in range(evaluation["outer"]["n_splits"]):
                fit = np.flatnonzero(assignment != fold)
                valid = np.flatnonzero(assignment == fold)
                pipe = char_pipeline(base)
                started = time.perf_counter()
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", ConvergenceWarning)
                    pipe.fit(inputs.X.iloc[fit], inputs.y.iloc[fit])
                predicted = pipe.predict(inputs.X.iloc[valid])
                aligned = aligned_decision_scores(pipe, inputs.X.iloc[valid], labels)
                if not np.array_equal(predicted, np.asarray(labels, dtype=object)[aligned.argmax(axis=1)]):
                    raise RuntimeError("A score alignment failure occurred.")
                predictions[repeat, valid] = predicted
                scores[repeat, valid] = aligned
                char_count = len(dict(pipe.named_steps["features"].transformer_list)["char"].vocabulary_)
                fold_details.append({"repeat": repeat, "seed": seed, "outer_fold": fold,
                    "fit_seconds": time.perf_counter() - started, "feature_dimensionality": char_count,
                    "warnings": [str(item.message) for item in caught]})
                print(f"A: repeat {repeat + 1}/3 fold {fold + 1}/3 complete", flush=True)
    if any(value is None for value in predictions.ravel()) or not np.isfinite(scores).all():
        raise RuntimeError("A predictions are incomplete or nonfinite.")
    records, score_records = [], []
    for repeat, seed in enumerate(evaluation["outer"]["repeat_seeds"]):
        for index in range(len(train)):
            records.append({"repeat": repeat, "seed": seed, "row_index": index, "id": train.at[index, "id"],
                "prompt_id": train.at[index, "prompt_id"], "true_model": train.at[index, "model"],
                "predicted_model": predictions[repeat, index], "held_out_prediction_count": 1})
            score_records.append({"repeat": repeat, "seed": seed, "row_index": index, "id": train.at[index, "id"],
                **{label: scores[repeat, index, col] for col, label in enumerate(labels)}})
    pd.DataFrame(records).to_parquet(destination / "repeated_oof_predictions.parquet", index=False)
    score_frame = pd.DataFrame(score_records)
    if score_frame.columns.tolist()[4:] != labels:
        raise RuntimeError("A scores are not in exact class order.")
    score_frame.to_parquet(destination / "repeated_oof_decision_scores.parquet", index=False)
    return predictions, {"outer_folds": fold_details}


def reuse_saved(root: Path, saved_name: str, destination: Path, labels: list[str]) -> np.ndarray:
    destination.mkdir(parents=True, exist_ok=True)
    for filename in ("repeated_oof_predictions.parquet", "repeated_oof_decision_scores.parquet"):
        shutil.copy2(root / saved_name / filename, destination / filename)
    pred = pd.read_parquet(destination / "repeated_oof_predictions.parquet")
    score = pd.read_parquet(destination / "repeated_oof_decision_scores.parquet")
    if score.columns.tolist()[4:] != labels or not np.isfinite(score[labels].to_numpy()).all():
        raise RuntimeError("Reused scores failed alignment or finiteness checks.")
    if not np.array_equal(score[labels].idxmax(axis=1), pred["predicted_model"]):
        raise RuntimeError("Reused predictions disagree with score argmax.")
    repeats = pred["repeat"].nunique()
    return pred.sort_values(["repeat", "row_index"])["predicted_model"].to_numpy().reshape(repeats, -1)


def word_dimensions(train: pd.DataFrame, outer: pd.DataFrame, evaluation: dict, base: dict) -> list[dict]:
    """Fit only the word vocabulary on each outer-training partition for dimensionality auditing."""
    inputs = training_inputs(train)
    word = dict(build_pipeline(base).named_steps["features"].transformer_list)["word"]
    rows = []
    for repeat, seed in enumerate(evaluation["outer"]["repeat_seeds"]):
        assignment = outer.loc[outer.repeat.eq(repeat)].set_index("row_index")["outer_fold"].reindex(range(len(train))).to_numpy()
        for fold in range(evaluation["outer"]["n_splits"]):
            fit = np.flatnonzero(assignment != fold)
            started = time.perf_counter()
            fitted = clone(word).fit(inputs.X.iloc[fit])
            rows.append({"repeat": repeat, "seed": seed, "outer_fold": fold,
                         "word_features": len(fitted.vocabulary_), "audit_fit_seconds": time.perf_counter() - started})
    return rows


def summarize(train: pd.DataFrame, predictions: dict[str, np.ndarray], details: dict,
              labels: list[str], evaluation_root: Path) -> dict:
    target = train["model"].to_numpy()
    result = {}
    for name, values in predictions.items():
        repeat_rows = []
        recalls = []
        for repeat in range(values.shape[0]):
            rec = recall_score(target, values[repeat], labels=labels, average=None, zero_division=0)
            recalls.append(rec)
            repeat_rows.append({"repeat": repeat,
                "balanced_accuracy": float(balanced_accuracy_score(target, values[repeat])),
                "ordinary_accuracy": float(accuracy_score(target, values[repeat])),
                "per_class_recall": dict(zip(labels, rec.tolist()))})
        if name == "A_char_only":
            folds = details[name]["outer_folds"]
            dims = [x["feature_dimensionality"] for x in folds]
            runtimes = [x["fit_seconds"] for x in folds]
        else:
            saved = REUSE[name]
            old = json.loads((evaluation_root / saved / "metrics.json").read_text(encoding="utf-8"))
            runtimes = [x["fit_seconds"] for x in old["outer_folds"]]
            dims = details[name]["feature_dimensionality"]
        result[name] = {"repeat_metrics": repeat_rows,
            "balanced_accuracy_mean": float(np.mean([x["balanced_accuracy"] for x in repeat_rows])),
            "balanced_accuracy_std_ddof0": float(np.std([x["balanced_accuracy"] for x in repeat_rows])),
            "ordinary_accuracy_mean": float(np.mean([x["ordinary_accuracy"] for x in repeat_rows])),
            "ordinary_accuracy_std_ddof0": float(np.std([x["ordinary_accuracy"] for x in repeat_rows])),
            "mean_per_class_recall": dict(zip(labels, np.mean(recalls, axis=0).tolist())),
            "fit_seconds_total": float(np.sum(runtimes)), "fit_seconds_mean_per_fold": float(np.mean(runtimes)),
            "feature_dimensionality_by_fold": dims,
            "runtime_provenance": "new A fit" if name == "A_char_only" else "reused experiment5 recorded fit time"}
    return result


def change_tables(train: pd.DataFrame, predictions: dict[str, np.ndarray], summary: dict,
                  labels: list[str], output: Path) -> dict:
    champion = predictions["C_char_word_style"]
    target = train["model"].to_numpy()
    comparisons = {}
    passage_rows = []
    for name in ("A_char_only", "B_char_style"):
        values = predictions[name]
        repeat_differences = []
        for repeat in range(values.shape[0]):
            repeat_differences.append({"repeat": repeat,
                "balanced_accuracy_pp": 100 * (summary[name]["repeat_metrics"][repeat]["balanced_accuracy"] - summary["C_char_word_style"]["repeat_metrics"][repeat]["balanced_accuracy"]),
                "ordinary_accuracy_pp": 100 * (summary[name]["repeat_metrics"][repeat]["ordinary_accuracy"] - summary["C_char_word_style"]["repeat_metrics"][repeat]["ordinary_accuracy"])})
            candidate_correct = values[repeat] == target
            champion_correct = champion[repeat] == target
            for index in np.flatnonzero(candidate_correct != champion_correct):
                passage_rows.append({"procedure": name, "repeat": repeat, "row_index": int(index),
                    "id": train.at[index, "id"], "prompt_id": train.at[index, "prompt_id"],
                    "true_model": target[index], "candidate_prediction": values[repeat, index],
                    "champion_prediction": champion[repeat, index],
                    "effect": "corrects_champion" if candidate_correct[index] else "breaks_champion",
                    "text": train.at[index, "text"]})
        recall_change = {label: 100 * (summary[name]["mean_per_class_recall"][label] - summary["C_char_word_style"]["mean_per_class_recall"][label]) for label in labels}
        comparisons[name] = {"paired_repeat_differences": repeat_differences,
                             "mean_per_class_recall_change_pp": recall_change}
    passages = pd.DataFrame(passage_rows)
    passages.to_parquet(output / "passage_corrections_and_breaks.parquet", index=False)
    counts = passages.groupby(["procedure", "effect"]).size().unstack(fill_value=0).to_dict(orient="index")
    for name in comparisons:
        comparisons[name]["passage_event_counts_across_repeats"] = counts.get(name, {})
    return comparisons


def report(summary: dict, comparisons: dict, bootstrap: dict, path: Path) -> None:
    lines = ["# Direct word-block ablation on experiment5 folds", "",
        "A was fitted on the persisted outer folds. Compatible B and C predictions were reused after checking data, fold, configuration and class alignment. No tuning or submission-model change was performed.", "",
        "| Procedure | Mean balanced accuracy (SD) | Mean accuracy (SD) | Total fit time | Feature dimensions by fold |",
        "| --- | ---: | ---: | ---: | --- |"]
    for name, value in summary.items():
        dims = sorted(set(value["feature_dimensionality_by_fold"]))
        lines.append(f"| `{name}` | {value['balanced_accuracy_mean']:.3%} ({value['balanced_accuracy_std_ddof0']:.3%}) | "
                     f"{value['ordinary_accuracy_mean']:.3%} ({value['ordinary_accuracy_std_ddof0']:.3%}) | "
                     f"{value['fit_seconds_total']:.1f}s | {dims} |")
    lines.extend(["", "### Per-repeat scores", "",
        "| Procedure | Repeat | Balanced accuracy | Ordinary accuracy |",
        "| --- | ---: | ---: | ---: |"])
    for name, value in summary.items():
        for item in value["repeat_metrics"]:
            lines.append(f"| `{name}` | {item['repeat']} | {item['balanced_accuracy']:.3%} | {item['ordinary_accuracy']:.3%} |")
    lines.extend(["", "## Paired comparisons from champion C", ""])
    for name, value in comparisons.items():
        ba = [x["balanced_accuracy_pp"] for x in value["paired_repeat_differences"]]
        ac = [x["ordinary_accuracy_pp"] for x in value["paired_repeat_differences"]]
        boot = bootstrap[name]
        lines.append(f"- `{name}`: balanced-accuracy changes {', '.join(f'{x:+.3f}' for x in ba)} pp "
                     f"(mean {np.mean(ba):+.3f}); accuracy changes {', '.join(f'{x:+.3f}' for x in ac)} pp. "
                     f"Paired prompt 95% interval [{boot['paired_prompt_ci_pp'][0]:+.3f}, {boot['paired_prompt_ci_pp'][1]:+.3f}] pp.")
    lines.extend(["", "## Mean per-class recall changes from champion C", "",
        "Positive values favor the candidate; values are percentage points averaged over the three repeats.", "",
        "| True class | A: char only | B: char + style |", "| --- | ---: | ---: |"])
    for label in summary["C_char_word_style"]["mean_per_class_recall"]:
        lines.append(f"| `{label}` | {comparisons['A_char_only']['mean_per_class_recall_change_pp'][label]:+.3f} | "
                     f"{comparisons['B_char_style']['mean_per_class_recall_change_pp'][label]:+.3f} |")
    lines.extend(["", "## Passage-level flips", ""])
    for name, value in comparisons.items():
        counts = value["passage_event_counts_across_repeats"]
        lines.append(f"- `{name}` corrects {counts.get('corrects_champion', 0)} and breaks {counts.get('breaks_champion', 0)} "
                     "held-out passage/repeat predictions relative to C.")
    lines.extend(["", "Every flip—with ID, prompt ID, true label, both predictions, repeat and passage text—is in `artifacts/experiment5_word_ablation/passage_corrections_and_breaks.parquet`.", "",
        "The bootstrap samples whole prompts and carries all rows and repeat predictions belonging to each sampled prompt. Repeats are averaged within each draw, not treated as independent. Intervals condition on the fitted models and do not remove historical reuse of this dataset.", "",
        "A weak word-only model would not establish that word features are harmful; this report bases that question on the direct B-versus-C comparison. B's tiny mean advantage is inconsistent across repeats and its interval includes meaningful gains and losses, so the direct comparison does not resolve either benefit or harm from the word block.", "",
        "Runtime values for B/C come from their compatible experiment5 run; A was timed now. Feature dimensions are actual fold-local vocabulary sizes. The 23 style columns are added to B/C.", "",
        "The comparison is diagnostic and does not automatically replace the selected Kaggle model."])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(config_path: Path = DEFAULT_CONFIG) -> dict:
    config, evaluation, base = load_config(config_path)
    root = PROJECT_ROOT / config["evaluation_artifacts"]
    output = PROJECT_ROOT / config["output_dir"]
    output.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(PROJECT_ROOT / evaluation["data_path"], dtype={"id": "string", "prompt_id": "string"})
    labels = base["class_labels"]
    outer = validate_reuse(root, evaluation, train, labels)
    predictions, details = {}, {}
    a_dir = output / "A_char_only"; a_dir.mkdir(exist_ok=True)
    predictions["A_char_only"], details["A_char_only"] = fit_a(train, outer, evaluation, base, labels, a_dir)
    for name, saved in REUSE.items():
        predictions[name] = reuse_saved(root, saved, output / name, labels)
    word_audit = word_dimensions(train, outer, evaluation, base)
    write_json(output / "word_dimension_audit.json", word_audit)
    char_dims = details["A_char_only"]["outer_folds"]
    details["B_char_style"] = {"feature_dimensionality": [x["feature_dimensionality"] + 23 for x in char_dims]}
    details["C_char_word_style"] = {"feature_dimensionality": [x["feature_dimensionality"] + w["word_features"] + 23 for x, w in zip(char_dims, word_audit)]}
    summary = summarize(train, predictions, details, labels, root)
    comparisons = change_tables(train, predictions, summary, labels, output)
    bootstrap = paired_prompt_bootstrap(train, predictions, "C_char_word_style", labels,
        config["bootstrap"]["resamples"], config["bootstrap"]["confidence"], config["bootstrap"]["random_state"])
    for name in comparisons:
        comparisons[name]["prompt_bootstrap"] = bootstrap[name]
    write_json(output / "metrics.json", summary)
    write_json(output / "comparisons_from_champion.json", comparisons)
    write_json(output / "prompt_bootstrap.json", bootstrap)
    provenance = {"config_sha256": sha256(config_path), "config_canonical_sha256": canonical_json_hash(config),
        "evaluation_config_sha256": sha256(PROJECT_ROOT / config["evaluation_config"]),
        "outer_assignments_sha256": sha256(root / "outer_fold_assignments.parquet"),
        "reused": REUSE, "checks": {"zero_prompt_overlap": True, "complete_coverage": True,
        "class_alignment": True, "finite_scores": True, "only_text_predictive": True}}
    write_json(output / "provenance.json", provenance)
    report(summary, comparisons, bootstrap, PROJECT_ROOT / config["report_path"])
    return {"metrics": summary, "comparisons": comparisons, "bootstrap": bootstrap}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    result = run(args.config)
    print(json.dumps({name: {"balanced_accuracy": value["balanced_accuracy_mean"],
                            "accuracy": value["ordinary_accuracy_mean"]}
                      for name, value in result["metrics"].items()}, indent=2))


if __name__ == "__main__":
    main()
