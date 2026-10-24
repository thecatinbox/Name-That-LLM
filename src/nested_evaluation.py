"""Leakage-controlled repeated prompt-grouped evaluation for experiment 5."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, balanced_accuracy_score, recall_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from threadpoolctl import threadpool_limits

from .baseline import aligned_decision_scores, build_pipeline, read_baseline_config, write_json
from .data import PROJECT_ROOT, sha256, training_inputs
from .selected_model import load_selected_pipeline
from .style_features import make_style_block


DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "experiment5_evaluation.json"


def canonical_json_hash(value) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_protocol(path: Path = DEFAULT_CONFIG) -> tuple[dict, dict]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config["predictive_inputs"] != ["text"]:
        raise ValueError("Only passage text may be predictive.")
    if (config["identifier"], config["group"], config["target"]) != ("id", "prompt_id", "model"):
        raise ValueError("ID, prompt group and target roles changed.")
    outer = config["outer"]
    inner = config["inner"]
    if outer["splitter"] != "GroupKFold" or outer["n_splits"] != 3 or outer["shuffle"] is not True:
        raise ValueError("Outer protocol is three shuffled GroupKFold splits per repeat.")
    if len(outer["repeat_seeds"]) != 3 or len(set(outer["repeat_seeds"])) != 3:
        raise ValueError("Exactly three deterministic repeat seeds are required.")
    if inner["splitter"] != "GroupKFold" or inner["n_splits"] != 2 or inner["shuffle"] is not True:
        raise ValueError("Inner protocol is deterministic two-fold GroupKFold.")
    expected = [
        {"name": "fixed_champion", "role": "reference", "blocks": ["char", "word", "style_no_length"],
         "style_weight": 1.0, "classifier_C": 1.0, "tunable": False},
        {"name": "char_style_no_word", "role": "candidate", "blocks": ["char", "style_no_length"],
         "style_weight": 1.0, "classifier_C": 1.0, "tunable": False},
    ]
    if config["procedures"] != expected:
        raise ValueError("The bounded experiment-5 procedure list changed.")
    if not all(config["future_choice_contract"].values()):
        raise ValueError("Every leakage-control choice contract must be enabled.")
    base = read_baseline_config(PROJECT_ROOT / config["base_config"])
    return config, base


def make_group_splits(train: pd.DataFrame, indices: np.ndarray, n_splits: int,
                      seed: int, labels: list[str]) -> list[tuple[np.ndarray, np.ndarray]]:
    local_groups = train["prompt_id"].iloc[indices].to_numpy()
    splitter = GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = []
    assignment = np.full(len(indices), -1, dtype=int)
    for fold, (local_fit, local_valid) in enumerate(splitter.split(np.zeros(len(indices)), groups=local_groups)):
        fit, valid = indices[local_fit], indices[local_valid]
        fit_prompts = set(train["prompt_id"].iloc[fit])
        valid_prompts = set(train["prompt_id"].iloc[valid])
        if fit_prompts & valid_prompts:
            raise RuntimeError("A prompt crosses a grouped split.")
        if set(train["model"].iloc[fit]) != set(labels) or set(train["model"].iloc[valid]) != set(labels):
            raise ValueError("Every grouped partition must contain all exact labels.")
        if (assignment[local_valid] >= 0).any():
            raise RuntimeError("A row was assigned to multiple held-out folds.")
        assignment[local_valid] = fold
        splits.append((fit, valid))
    if (assignment < 0).any() or len(splits) != n_splits:
        raise RuntimeError("Grouped fold assignment is incomplete.")
    return splits


def persist_splits(train: pd.DataFrame, config: dict, labels: list[str], output: Path):
    rows = np.arange(len(train))
    outer_records, inner_records, split_map = [], [], {}
    for repeat, seed in enumerate(config["outer"]["repeat_seeds"]):
        outer_splits = make_group_splits(train, rows, config["outer"]["n_splits"], seed, labels)
        split_map[repeat] = outer_splits
        for outer_fold, (outer_fit, outer_valid) in enumerate(outer_splits):
            for index in outer_valid:
                outer_records.append({"repeat": repeat, "seed": seed, "outer_fold": outer_fold,
                    "row_index": int(index), "id": train.at[index, "id"],
                    "prompt_id": train.at[index, "prompt_id"], "model": train.at[index, "model"]})
            inner_seed = seed + config["inner"]["seed_offset"] + outer_fold
            inner_splits = make_group_splits(train, outer_fit, config["inner"]["n_splits"], inner_seed, labels)
            for inner_fold, (_, inner_valid) in enumerate(inner_splits):
                for index in inner_valid:
                    inner_records.append({"repeat": repeat, "outer_fold": outer_fold,
                        "inner_seed": inner_seed, "inner_fold": inner_fold, "row_index": int(index),
                        "id": train.at[index, "id"], "prompt_id": train.at[index, "prompt_id"],
                        "model": train.at[index, "model"]})
    outer = pd.DataFrame(outer_records).sort_values(["repeat", "row_index"]).reset_index(drop=True)
    inner = pd.DataFrame(inner_records).sort_values(["repeat", "outer_fold", "row_index"]).reset_index(drop=True)
    if len(outer) != len(train) * len(config["outer"]["repeat_seeds"]):
        raise RuntimeError("Outer assignments do not cover every row exactly once per repeat.")
    if not outer.groupby(["repeat", "prompt_id"])["outer_fold"].nunique().eq(1).all():
        raise RuntimeError("A prompt crosses outer folds.")
    if not inner.groupby(["repeat", "outer_fold", "prompt_id"])["inner_fold"].nunique().eq(1).all():
        raise RuntimeError("A prompt crosses inner folds.")
    outer.to_parquet(output / "outer_fold_assignments.parquet", index=False)
    inner.to_parquet(output / "inner_fold_assignments.parquet", index=False)
    return outer, inner, split_map


def build_procedure(base: dict, procedure: dict) -> Pipeline:
    if procedure["name"] == "fixed_champion":
        pipeline = load_selected_pipeline()
        if pipeline.named_steps["classifier"].C != 1.0:
            raise ValueError("Champion classifier changed.")
        return pipeline
    if procedure["name"] == "char_style_no_word":
        baseline = build_pipeline(base)
        char = clone(dict(baseline.named_steps["features"].transformer_list)["char"])
        features = FeatureUnion(
            [("char", char), ("style", make_style_block(include_raw_lengths=False))],
            transformer_weights={"char": 1.0, "style": procedure["style_weight"]}, n_jobs=1,
        )
        classifier = clone(baseline.named_steps["classifier"]).set_params(C=procedure["classifier_C"])
        return Pipeline([("features", features), ("classifier", classifier)])
    raise ValueError(f"Unknown procedure: {procedure['name']}")


def evaluate_procedures(train: pd.DataFrame, config: dict, base: dict, labels: list[str],
                        split_map: dict, output: Path) -> tuple[dict, dict[str, np.ndarray]]:
    inputs = training_inputs(train)
    n_repeats = len(config["outer"]["repeat_seeds"])
    states = {item["name"]: {
        "predictions": np.full((n_repeats, len(train)), None, dtype=object),
        "scores": np.full((n_repeats, len(train), len(labels)), np.nan),
        "counts": np.zeros((n_repeats, len(train)), dtype=int), "folds": [], "warnings": []
    } for item in config["procedures"]}
    with threadpool_limits(limits=config["threads"]):
        for repeat, splits in split_map.items():
            for outer_fold, (fit, valid) in enumerate(splits):
                fit_prompts = set(train["prompt_id"].iloc[fit])
                valid_prompts = set(train["prompt_id"].iloc[valid])
                for procedure in config["procedures"]:
                    name = procedure["name"]
                    pipeline = build_procedure(base, procedure)
                    started = time.perf_counter()
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always", ConvergenceWarning)
                        pipeline.fit(inputs.X.iloc[fit], inputs.y.iloc[fit])
                    predicted = pipeline.predict(inputs.X.iloc[valid])
                    scores = aligned_decision_scores(pipeline, inputs.X.iloc[valid], labels)
                    if not np.array_equal(predicted, np.asarray(labels, dtype=object)[scores.argmax(axis=1)]):
                        raise RuntimeError("Class-aligned score argmax differs from prediction.")
                    state = states[name]
                    state["predictions"][repeat, valid] = predicted
                    state["scores"][repeat, valid] = scores
                    state["counts"][repeat, valid] += 1
                    messages = [str(item.message) for item in caught]
                    state["warnings"].extend(messages)
                    state["folds"].append({"repeat": repeat, "seed": config["outer"]["repeat_seeds"][repeat],
                        "outer_fold": outer_fold, "train_rows": len(fit), "validation_rows": len(valid),
                        "train_prompts": len(fit_prompts), "validation_prompts": len(valid_prompts),
                        "overlapping_prompts": len(fit_prompts & valid_prompts),
                        "balanced_accuracy": float(balanced_accuracy_score(inputs.y.iloc[valid], predicted)),
                        "ordinary_accuracy": float(accuracy_score(inputs.y.iloc[valid], predicted)),
                        "fit_seconds": time.perf_counter() - started, "warnings": messages})
                print(f"Repeat {repeat + 1}/{n_repeats}, outer fold {outer_fold + 1}/3 complete.", flush=True)
    metrics = {}
    for procedure in config["procedures"]:
        name, state = procedure["name"], states[procedure["name"]]
        if not np.all(state["counts"] == 1) or not np.isfinite(state["scores"]).all():
            raise RuntimeError(f"Incomplete or nonfinite repeated OOF results for {name}.")
        repeat_metrics = []
        records = []
        score_records = []
        for repeat, seed in enumerate(config["outer"]["repeat_seeds"]):
            predicted = state["predictions"][repeat]
            if not set(predicted).issubset(labels):
                raise RuntimeError("Prediction outside the exact label list.")
            recalls = recall_score(train["model"], predicted, labels=labels, average=None, zero_division=0)
            repeat_metrics.append({"repeat": repeat, "seed": seed,
                "pooled_outer_balanced_accuracy": float(balanced_accuracy_score(train["model"], predicted)),
                "pooled_outer_ordinary_accuracy": float(accuracy_score(train["model"], predicted)),
                "per_class_recall": dict(zip(labels, recalls.tolist()))})
            for index in range(len(train)):
                records.append({"repeat": repeat, "seed": seed, "row_index": index,
                    "id": train.at[index, "id"], "prompt_id": train.at[index, "prompt_id"],
                    "true_model": train.at[index, "model"], "predicted_model": predicted[index],
                    "held_out_prediction_count": int(state["counts"][repeat, index])})
                score_records.append({"repeat": repeat, "seed": seed, "row_index": index,
                    "id": train.at[index, "id"], **{label: state["scores"][repeat, index, column]
                                                      for column, label in enumerate(labels)}})
        balanced = np.asarray([item["pooled_outer_balanced_accuracy"] for item in repeat_metrics])
        ordinary = np.asarray([item["pooled_outer_ordinary_accuracy"] for item in repeat_metrics])
        result = {"procedure": procedure, "class_labels": labels, "repeat_metrics": repeat_metrics,
            "repeat_variation": {
                "balanced_accuracy_mean": float(balanced.mean()), "balanced_accuracy_std_ddof0": float(balanced.std(ddof=0)),
                "balanced_accuracy_min": float(balanced.min()), "balanced_accuracy_max": float(balanced.max()),
                "ordinary_accuracy_mean": float(ordinary.mean()), "ordinary_accuracy_std_ddof0": float(ordinary.std(ddof=0)),
                "ordinary_accuracy_min": float(ordinary.min()), "ordinary_accuracy_max": float(ordinary.max())},
            "outer_folds": state["folds"], "warnings": state["warnings"],
            "checks": {"all_rows_once_per_repeat": True, "finite_scores": True,
                       "score_argmax_matches_prediction": True, "max_prompt_overlap": 0}}
        procedure_dir = output / name
        procedure_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(records).to_parquet(procedure_dir / "repeated_oof_predictions.parquet", index=False)
        score_frame = pd.DataFrame(score_records)
        if score_frame.columns.tolist()[4:] != labels:
            raise RuntimeError("Saved decision-score columns are not in exact label order.")
        score_frame.to_parquet(procedure_dir / "repeated_oof_decision_scores.parquet", index=False)
        write_json(procedure_dir / "metrics.json", result)
        metrics[name] = result
    return metrics, {name: state["predictions"] for name, state in states.items()}


def paired_prompt_bootstrap(train: pd.DataFrame, predictions: dict[str, np.ndarray], reference: str,
                            labels: list[str], resamples: int, confidence: float, seed: int) -> dict:
    """Sample prompts once per draw and keep all rows/repeat predictions for each prompt."""
    prompts = sorted(train["prompt_id"].unique())
    prompt_index = {value: index for index, value in enumerate(prompts)}
    label_index = {value: index for index, value in enumerate(labels)}
    groups = np.asarray([prompt_index[value] for value in train["prompt_id"]])
    classes = np.asarray([label_index[value] for value in train["model"]])
    presence = np.zeros((len(prompts), len(labels)), dtype=float)
    np.add.at(presence, (groups, classes), 1)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(prompts), np.full(len(prompts), 1 / len(prompts)), size=resamples).astype(float)
    support = weights @ presence
    if not (support > 0).all():
        raise RuntimeError("A prompt bootstrap draw omitted a true class.")
    target = train["model"].to_numpy()
    reference_values = predictions[reference]
    output = {}
    alpha = 1 - confidence
    for name, values in predictions.items():
        if name == reference:
            continue
        if values.shape != reference_values.shape or values.ndim != 2:
            raise ValueError("Repeated prediction arrays must align by repeat and row.")
        repeat_draws = []
        for repeat in range(values.shape[0]):
            row_delta = (values[repeat] == target).astype(float) - (reference_values[repeat] == target).astype(float)
            prompt_class_delta = np.zeros_like(presence)
            np.add.at(prompt_class_delta, (groups, classes), row_delta)
            repeat_draws.append((weights @ prompt_class_delta) / support)
        draws = np.mean(repeat_draws, axis=0).mean(axis=1) * 100
        output[name] = {"mean_gain_pp": float(draws.mean()),
            "paired_prompt_ci_pp": np.quantile(draws, [alpha / 2, 1 - alpha / 2]).tolist(),
            "resampling_unit": "prompt_id", "repeats_averaged_within_draw": values.shape[0],
            "interpretation": "Conditional on fitted models and these prompts; historical dataset reuse is not removed."}
    return output


def make_report(metrics: dict, comparisons: dict, decision: dict, config: dict, path: Path) -> None:
    lines = ["# Experiment 5 evaluation framework", "",
        "Three deterministic repeats of three-fold shuffled GroupKFold are used. Every prompt is wholly within one partition. "
        "Two deterministic inner GroupKFold assignments are persisted within each outer-training partition for future tuning. "
        "The current procedures are fixed and require no inner selection.", "",
        "Only passage text is predictive. IDs, prompt IDs, fold numbers and labels are metadata.", "",
        "## Repeated outer results", "",
        "| Procedure | Repeat | Seed | Balanced accuracy | Ordinary accuracy |", "| --- | ---: | ---: | ---: | ---: |"]
    for name, value in metrics.items():
        for repeat in value["repeat_metrics"]:
            lines.append(f"| `{name}` | {repeat['repeat']} | {repeat['seed']} | "
                         f"{repeat['pooled_outer_balanced_accuracy']:.3%} | {repeat['pooled_outer_ordinary_accuracy']:.3%} |")
        variation = value["repeat_variation"]
        lines.append(f"| `{name}` mean ± population SD | — | — | "
                     f"{variation['balanced_accuracy_mean']:.3%} ± {variation['balanced_accuracy_std_ddof0']:.3%} | "
                     f"{variation['ordinary_accuracy_mean']:.3%} ± {variation['ordinary_accuracy_std_ddof0']:.3%} |")
    comparison = comparisons["char_style_no_word"]
    lines.extend(["", "## Paired prompt comparison", "",
        f"`char_style_no_word` mean gain versus the fixed champion: **{comparison['mean_gain_pp']:+.3f} pp**; "
        f"95% paired prompt interval **[{comparison['paired_prompt_ci_pp'][0]:+.3f}, "
        f"{comparison['paired_prompt_ci_pp'][1]:+.3f}] pp**.", "",
        f"Promotion decision: **{decision['selected']}**. {decision['reason']}", "",
        "A bootstrap draw samples prompt IDs and carries every class row and all repeated predictions for each sampled prompt. "
        "Repeated folds and predictions are averaged within a draw, not treated as independent observations. The interval "
        "conditions on the fitted models and does not erase historical reuse of this dataset.", "",
        "## Leakage and persistence checks", "",
        "- All vectorizers, IDF values, style scaling and classifiers are fitted on outer-training passages only.",
        "- Future hyperparameters, feature selection, calibration, checkpoints and ensemble weights must use only the persisted inner folds.",
        "- Outer labels are used only after prediction for scoring and the predeclared promotion rule.",
        "- Every row has one outer prediction per repeat; score columns use the exact fixed 18-label order and are finite.",
        "- `outer_fold_assignments.parquet` and `inner_fold_assignments.parquet` persist IDs, prompts, labels, folds and seeds.", "",
        "## Reproduce", "", "```powershell\n.\\.venv\\Scripts\\python.exe -m src.nested_evaluation\n```", "",
        "The bounded candidate list and promotion rule are in `configs/experiment5_evaluation.json`. Editing that file changes "
        "its hash and defines a new protocol version; it must be frozen before another candidate run."])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(config_path: Path = DEFAULT_CONFIG) -> dict:
    config, base = load_protocol(config_path)
    output = PROJECT_ROOT / config["output_dir"]
    report_dir = PROJECT_ROOT / config["report_dir"]
    output.mkdir(parents=True, exist_ok=True); report_dir.mkdir(parents=True, exist_ok=True)
    write_json(output / "run_status.json", {"status": "running", "started_utc": datetime.now(timezone.utc).isoformat()})
    train = pd.read_csv(PROJECT_ROOT / config["data_path"], dtype="string", keep_default_na=False, na_values=[""])
    inputs = training_inputs(train)
    labels = base["class_labels"]
    if set(inputs.y) != set(labels):
        raise ValueError("Training labels do not match the exact champion label order.")
    champion = json.loads((PROJECT_ROOT / config["champion_selection"]).read_text(encoding="utf-8"))
    if champion["selected_variant"] != "tfidf_style_no_length_w1" or champion["selected_pipeline_options"] != {
        "name": "tfidf_style_no_length_w1", "tfidf": True, "style": True,
        "include_raw_lengths": False, "style_weight": 1.0}:
        raise ValueError("The original champion configuration changed.")
    write_json(output / "frozen_config.json", config)
    write_json(output / "class_labels.json", labels)
    write_json(output / "champion_configuration.json", champion)
    outer, inner, split_map = persist_splits(train, config, labels, output)
    metrics, predictions = evaluate_procedures(train, config, base, labels, split_map, output)
    comparisons = paired_prompt_bootstrap(train, predictions, "fixed_champion", labels,
        config["bootstrap"]["resamples"], config["bootstrap"]["confidence"], config["bootstrap"]["random_state"])
    write_json(output / "paired_prompt_bootstrap.json", comparisons)
    candidate = metrics["char_style_no_word"]
    reference = metrics["fixed_champion"]
    gains = [100 * (a["pooled_outer_balanced_accuracy"] - b["pooled_outer_balanced_accuracy"])
             for a, b in zip(candidate["repeat_metrics"], reference["repeat_metrics"])]
    rule = config["promotion_rule"]
    interval = comparisons["char_style_no_word"]["paired_prompt_ci_pp"]
    accepted = (float(np.mean(gains)) >= rule["minimum_mean_repeat_gain_pp"] and
                sum(value > 0 for value in gains) >= rule["minimum_positive_repeats"] and
                (not rule["require_prompt_bootstrap_lower_above_zero"] or interval[0] > 0) and
                (not rule["require_no_solver_warnings"] or not candidate["warnings"]))
    decision = {"selected": "char_style_no_word" if accepted else "fixed_champion",
        "candidate_accepted": accepted, "repeat_gain_pp": gains,
        "reason": "Candidate passed every frozen promotion rule." if accepted else
                  "Candidate failed at least one frozen promotion rule; retain the fixed champion."}
    write_json(output / "selection.json", decision)
    versions = {name: importlib.metadata.version(name) for name in
                ("numpy", "pandas", "scipy", "scikit-learn", "pyarrow", "joblib", "matplotlib", "threadpoolctl")}
    provenance = {"branch": "experiment5", "config_sha256": sha256(config_path),
        "config_canonical_sha256": canonical_json_hash(config),
        "train_sha256": sha256(PROJECT_ROOT / config["data_path"]),
        "champion_selection_sha256": sha256(PROJECT_ROOT / config["champion_selection"]),
        "outer_assignments_sha256": sha256(output / "outer_fold_assignments.parquet"),
        "inner_assignments_sha256": sha256(output / "inner_fold_assignments.parquet"),
        "source_sha256": {name: sha256(PROJECT_ROOT / name) for name in
                          ("src/nested_evaluation.py", "src/baseline.py", "src/style_features.py", "src/selected_model.py")},
        "python": platform.python_version(), "platform": platform.platform(), "packages": versions,
        "checks": {"outer_rows": len(outer), "inner_rows": len(inner), "zero_prompt_overlap": True,
                   "complete_row_coverage": True, "exact_class_alignment": True, "finite_scores": True}}
    write_json(output / "provenance.json", provenance)
    make_report(metrics, comparisons, decision, config, report_dir / "report.md")
    write_json(output / "run_status.json", {"status": "completed", "selected": decision["selected"],
                                            "finished_utc": datetime.now(timezone.utc).isoformat()})
    return {"metrics": metrics, "comparisons": comparisons, "decision": decision}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    result = run(args.config)
    print(json.dumps(result["decision"], indent=2))


if __name__ == "__main__":
    main()
