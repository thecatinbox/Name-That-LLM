"""Run the bounded nested class-specific character-LM experiment."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, recall_score

from .baseline import write_json
from .char_language_model import CharacterVocabulary, WittenBellCharacterLM
from .data import PROJECT_ROOT, sha256
from .nested_evaluation import canonical_json_hash, paired_prompt_bootstrap


DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "experiment6_char_lm.json"


def load_config(path: Path = DEFAULT_CONFIG) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config["predictive_inputs"] != ["text"] or (config["identifier"], config["group"], config["target"]) != ("id", "prompt_id", "model"):
        raise ValueError("Only original passage text may be predictive.")
    expected = {"name": "interpolated_witten_bell_backoff", "maximum_context_lengths": [3, 5],
        "unigram_additive_alpha": 0.5, "boundary_prefix_length": 5, "include_end_marker_in_mean": True,
        "unseen_character": "explicit_UNK", "class_prior": "none"}
    if config["estimator"] != expected: raise ValueError("The frozen estimator or two-candidate list changed.")
    if config["selection"] != {"metric": "balanced_accuracy", "inner_folds": [0, 1], "tie_breaker": "shorter_context"}:
        raise ValueError("The inner-only selection rule changed.")
    if config["automatic_champion_replacement"]: raise ValueError("This experiment cannot replace the champion automatically.")
    return config


def load_inputs(config: dict):
    train = pd.read_csv(PROJECT_ROOT / config["data_path"], dtype={"id": "string", "prompt_id": "string"})
    root = PROJECT_ROOT / config["evaluation_artifacts"]
    outer = pd.read_parquet(root / "outer_fold_assignments.parquet"); inner = pd.read_parquet(root / "inner_fold_assignments.parquet")
    labels = json.loads((root / "class_labels.json").read_text(encoding="utf-8"))
    if sorted(train.model.unique()) != labels or len(labels) != 18: raise ValueError("Exact label mapping changed.")
    if not outer.groupby(["repeat", "prompt_id"]).outer_fold.nunique().eq(1).all(): raise RuntimeError("Outer prompt leakage.")
    if not inner.groupby(["repeat", "outer_fold", "prompt_id"]).inner_fold.nunique().eq(1).all(): raise RuntimeError("Inner prompt leakage.")
    return train, labels, outer, inner


def evaluate_partition(train: pd.DataFrame, labels: list[str], fit: np.ndarray, valid: np.ndarray,
                       depths=(3, 5), progress="") -> tuple[dict[int, np.ndarray], dict]:
    started = time.perf_counter(); fit_text = train.text.iloc[fit].tolist(); valid_text = train.text.iloc[valid].tolist()
    vocabulary = CharacterVocabulary.fit(fit_text); encoded_fit = [vocabulary.encode(text) for text in fit_text]; encoded_valid = [vocabulary.encode(text) for text in valid_text]
    scores = {depth: np.empty((len(valid), len(labels)), dtype=np.float64) for depth in depths}; model_stats = []
    fit_labels = train.model.iloc[fit].to_numpy()
    for column, label in enumerate(labels):
        class_texts = [encoded_fit[index] for index in np.flatnonzero(fit_labels == label)]
        model = WittenBellCharacterLM(max(depths), vocabulary).fit(class_texts)
        values = model.score_many(encoded_valid, depths)
        for depth in depths: scores[depth][:, column] = values[depth]
        model_stats.append({"label": label, "training_passages": len(class_texts),
            "events_by_order": [len(model.events_[order]) for order in range(1, max(depths) + 1)]})
        if progress: print(f"{progress}: class {column + 1}/18", flush=True)
    if any(not np.isfinite(value).all() for value in scores.values()): raise RuntimeError("Nonfinite language-model score.")
    return scores, {"seconds": time.perf_counter() - started, "fit_rows": len(fit), "score_rows": len(valid),
        "training_character_vocabulary": len(vocabulary.character_to_id), "unseen_validation_characters": len(set().union(*(set(text) for text in valid_text)) - set(vocabulary.character_to_id)),
        "model_stats": model_stats}


def run_benchmark(config: dict, train: pd.DataFrame, labels: list[str], outer: pd.DataFrame) -> dict:
    spec = config["benchmark"]; repeat, fold = spec["repeat"], spec["outer_fold"]
    assignment = outer.loc[outer.repeat.eq(repeat)].set_index("row_index").outer_fold.reindex(range(len(train))).to_numpy()
    fit = np.flatnonzero(assignment != fold); full_valid = np.flatnonzero(assignment == fold); valid = full_valid[:spec["validation_rows"]]
    _, details = evaluate_partition(train, labels, fit, valid, (3, 5), "benchmark")
    estimated = details["seconds"] * (len(full_valid) / len(valid))
    result = {**details, "benchmark_validation_rows": len(valid), "measured_passage_characters": int(train.text.iloc[valid].str.len().sum()),
        "passages_scored_per_second": len(valid) / details["seconds"],
        "characters_scored_per_second": float(train.text.iloc[valid].str.len().sum() / details["seconds"]),
        "estimated_one_full_validation_partition_seconds": estimated,
        "estimate_note": "Linear projection from 100 real validation passages; fitting cost is included and therefore this is conservative."}
    return result


def main_run(config_path: Path = DEFAULT_CONFIG) -> dict:
    config = load_config(config_path); train, labels, outer, inner = load_inputs(config)
    output = PROJECT_ROOT / config["output_dir"]; output.mkdir(parents=True, exist_ok=True)
    write_json(output / "frozen_config.json", config); write_json(output / "class_labels.json", labels)
    benchmark = run_benchmark(config, train, labels, outer); write_json(output / "benchmark.json", benchmark)
    print(f"Benchmark complete: {benchmark['seconds']:.2f}s for {benchmark['score_rows']} passages.", flush=True)
    repeats = sorted(outer.repeat.unique()); prediction = np.full((len(repeats), len(train)), None, dtype=object)
    scores = np.full((len(repeats), len(train), len(labels)), np.nan); selection_records, fold_records = [], []
    for repeat in repeats:
        assignment = outer.loc[outer.repeat.eq(repeat)].set_index("row_index").outer_fold.reindex(range(len(train))).to_numpy()
        for outer_fold in sorted(outer.outer_fold.unique()):
            outer_fit, outer_valid = np.flatnonzero(assignment != outer_fold), np.flatnonzero(assignment == outer_fold)
            inner_rows = inner.loc[(inner.repeat == repeat) & (inner.outer_fold == outer_fold)].set_index("row_index").inner_fold
            inner_metrics = {3: [], 5: []}; inner_details = []
            for inner_fold in config["selection"]["inner_folds"]:
                inner_fit = inner_rows.index[~inner_rows.eq(inner_fold)].to_numpy(dtype=int); inner_valid = inner_rows.index[inner_rows.eq(inner_fold)].to_numpy(dtype=int)
                inner_scores, details = evaluate_partition(train, labels, inner_fit, inner_valid, (3, 5), f"r{repeat} o{outer_fold} i{inner_fold}")
                for depth in (3, 5):
                    predicted = np.asarray(labels, dtype=object)[inner_scores[depth].argmax(1)]
                    inner_metrics[depth].append(float(balanced_accuracy_score(train.model.iloc[inner_valid], predicted)))
                inner_details.append({"inner_fold": inner_fold, **details})
            choices = [{"maximum_context": depth, "fold_balanced_accuracy": inner_metrics[depth],
                        "mean_inner_balanced_accuracy": float(np.mean(inner_metrics[depth]))} for depth in (3, 5)]
            selected = sorted(choices, key=lambda value: (-value["mean_inner_balanced_accuracy"], value["maximum_context"]))[0]
            selection_records.append({"repeat": int(repeat), "outer_fold": int(outer_fold), "choices": choices,
                "selected_maximum_context": selected["maximum_context"], "inner_details": inner_details})
            outer_scores, details = evaluate_partition(train, labels, outer_fit, outer_valid, (selected["maximum_context"],), f"r{repeat} o{outer_fold} outer")
            matrix = outer_scores[selected["maximum_context"]]; pred = np.asarray(labels, dtype=object)[matrix.argmax(1)]
            prediction[repeat, outer_valid] = pred; scores[repeat, outer_valid] = matrix
            fold_records.append({"repeat": int(repeat), "outer_fold": int(outer_fold), "selected_maximum_context": selected["maximum_context"],
                "balanced_accuracy": float(balanced_accuracy_score(train.model.iloc[outer_valid], pred)),
                "ordinary_accuracy": float(accuracy_score(train.model.iloc[outer_valid], pred)), **details})
            write_json(output / "inner_selection_partial.json", selection_records); write_json(output / "outer_folds_partial.json", fold_records)
    if any(value is None for value in prediction.ravel()) or not np.isfinite(scores).all(): raise RuntimeError("Incomplete outer predictions or scores.")
    pred_rows, score_rows = [], []
    for repeat in repeats:
        for index in range(len(train)):
            pred_rows.append({"repeat": int(repeat), "row_index": index, "id": train.at[index, "id"], "prompt_id": train.at[index, "prompt_id"],
                "true_model": train.at[index, "model"], "predicted_model": prediction[repeat, index], "held_out_prediction_count": 1})
            score_rows.append({"repeat": int(repeat), "row_index": index, "id": train.at[index, "id"], **{label: scores[repeat, index, column] for column, label in enumerate(labels)}})
    pred_frame, score_frame = pd.DataFrame(pred_rows), pd.DataFrame(score_rows)
    if score_frame.columns.tolist()[3:] != labels: raise RuntimeError("Class score order is not exact.")
    pred_frame.to_parquet(output / "repeated_oof_predictions.parquet", index=False); score_frame.to_parquet(output / "repeated_oof_log_likelihoods.parquet", index=False)
    champion_frame = pd.read_parquet(PROJECT_ROOT / config["champion_artifacts"] / "repeated_oof_predictions.parquet").sort_values(["repeat", "row_index"])
    champion = champion_frame.predicted_model.to_numpy().reshape(len(repeats), len(train)); repeat_metrics = []
    for repeat in repeats:
        recalls = recall_score(train.model, prediction[repeat], labels=labels, average=None, zero_division=0)
        champion_recalls = recall_score(train.model, champion[repeat], labels=labels, average=None, zero_division=0)
        repeat_metrics.append({"repeat": int(repeat), "balanced_accuracy": float(balanced_accuracy_score(train.model, prediction[repeat])),
            "ordinary_accuracy": float(accuracy_score(train.model, prediction[repeat])), "per_class_recall": dict(zip(labels, recalls.tolist())),
            "recall_change_from_champion_pp": dict(zip(labels, ((recalls - champion_recalls) * 100).tolist()))})
    bootstrap = paired_prompt_bootstrap(train, {"fixed_champion": champion, "char_lm": prediction}, "fixed_champion", labels,
        config["bootstrap"]["resamples"], config["bootstrap"]["confidence"], config["bootstrap"]["random_state"])["char_lm"]
    target = train.model.to_numpy(); flip_rows = []
    for repeat in repeats:
        candidate_correct, champion_correct = prediction[repeat] == target, champion[repeat] == target
        for index in np.flatnonzero(candidate_correct != champion_correct):
            flip_rows.append({"repeat": int(repeat), "row_index": int(index), "id": train.at[index, "id"], "prompt_id": train.at[index, "prompt_id"],
                "true_model": target[index], "char_lm_prediction": prediction[repeat, index], "champion_prediction": champion[repeat, index],
                "effect": "corrects_champion" if candidate_correct[index] else "breaks_champion", "text": train.at[index, "text"]})
    flips = pd.DataFrame(flip_rows); flips.to_parquet(output / "complementary_errors.parquet", index=False)
    metrics = {"repeat_metrics": repeat_metrics, "balanced_accuracy_mean": float(np.mean([x["balanced_accuracy"] for x in repeat_metrics])),
        "balanced_accuracy_std_ddof0": float(np.std([x["balanced_accuracy"] for x in repeat_metrics])),
        "ordinary_accuracy_mean": float(np.mean([x["ordinary_accuracy"] for x in repeat_metrics])),
        "ordinary_accuracy_std_ddof0": float(np.std([x["ordinary_accuracy"] for x in repeat_metrics])),
        "champion_balanced_accuracy_mean": 0.33695169442373024, "paired_prompt_comparison": bootstrap,
        "complementary_error_counts": flips.effect.value_counts().to_dict(), "outer_folds": fold_records,
        "total_nested_runtime_seconds": float(sum(x["seconds"] for x in fold_records) + sum(d["seconds"] for x in selection_records for d in x["inner_details"])),
        "selected_context_counts": pd.Series([x["selected_maximum_context"] for x in selection_records]).value_counts().sort_index().to_dict()}
    per_class = pd.DataFrame({"model": labels,
        "char_lm_mean_recall": [float(np.mean([row["per_class_recall"][label] for row in repeat_metrics])) for label in labels],
        "mean_recall_change_from_champion_pp": [float(np.mean([row["recall_change_from_champion_pp"][label] for row in repeat_metrics])) for label in labels]})
    per_class.to_csv(output / "per_class_comparison.csv", index=False)
    write_json(output / "metrics.json", metrics); write_json(output / "inner_selection.json", selection_records)
    provenance = {"completed_utc": datetime.now(timezone.utc).isoformat(), "config_sha256": sha256(config_path), "config_canonical_sha256": canonical_json_hash(config),
        "train_sha256": sha256(PROJECT_ROOT / config["data_path"]), "outer_assignments_sha256": sha256(PROJECT_ROOT / config["evaluation_artifacts"] / "outer_fold_assignments.parquet"),
        "inner_assignments_sha256": sha256(PROJECT_ROOT / config["evaluation_artifacts"] / "inner_fold_assignments.parquet"),
        "source_sha256": {name: sha256(PROJECT_ROOT / name) for name in ("src/char_language_model.py", "src/char_lm_experiment.py")},
        "python": platform.python_version(), "packages": {name: importlib.metadata.version(name) for name in ("numpy", "pandas", "scikit-learn", "pyarrow")},
        "checks": {"only_text_predictive": True, "finite_scores": True, "exact_class_alignment": True, "complete_outer_coverage": True, "automatic_champion_replacement": False}}
    write_json(output / "provenance.json", provenance); make_report(metrics, benchmark, config, PROJECT_ROOT / config["report_path"])
    return metrics


def make_report(metrics: dict, benchmark: dict, config: dict, path: Path) -> None:
    lines = ["# Experiment 6: class-specific character language models", "",
        "Each exact source label has its own recursive interpolated Witten-Bell character model. The unigram base uses fixed add-1/2 smoothing. Unknown characters, five start markers, and one end marker are explicit; the end marker is included in mean character log-likelihood. Original case, punctuation, spaces and Unicode are preserved.", "",
        "Only maximum contexts 3 and 5 were compared. Each outer partition selected between them using its two prompt-grouped inner folds; outer labels were scored once after selection.", "",
        "## Results", "",
        "| Repeat | Balanced accuracy | Ordinary accuracy |", "| ---: | ---: | ---: |"]
    for row in metrics["repeat_metrics"]: lines.append(f"| {row['repeat']} | {row['balanced_accuracy']:.3%} | {row['ordinary_accuracy']:.3%} |")
    lines.extend([f"| **Mean (population SD)** | **{metrics['balanced_accuracy_mean']:.3%} ({metrics['balanced_accuracy_std_ddof0']:.3%})** | **{metrics['ordinary_accuracy_mean']:.3%} ({metrics['ordinary_accuracy_std_ddof0']:.3%})** |", "",
        f"Fixed champion mean balanced accuracy: **{metrics['champion_balanced_accuracy_mean']:.3%}**. Paired mean difference: **{metrics['paired_prompt_comparison']['mean_gain_pp']:+.3f} pp**, prompt-bootstrap 95% interval **[{metrics['paired_prompt_comparison']['paired_prompt_ci_pp'][0]:+.3f}, {metrics['paired_prompt_comparison']['paired_prompt_ci_pp'][1]:+.3f}] pp**.", "",
        f"Selected context counts: `{metrics['selected_context_counts']}`. Complementary events across repeats: `{metrics['complementary_error_counts']}`.", "",
        "## Per-class recall", "", "| Class | Character LM | Change from champion |", "| --- | ---: | ---: |"])
    for label in metrics["repeat_metrics"][0]["per_class_recall"]:
        recall = np.mean([row["per_class_recall"][label] for row in metrics["repeat_metrics"]])
        change = np.mean([row["recall_change_from_champion_pp"][label] for row in metrics["repeat_metrics"]])
        lines.append(f"| `{label}` | {recall:.3%} | {change:+.3f} pp |")
    lines.extend(["",
        "The interval samples prompts and carries every class row and repeated prediction for each prompt. It conditions on fitted models and does not remove historical reuse of this dataset. Repeated measurements are not independent.", "",
        "## CPU benchmark and runtime", "",
        f"The pre-run benchmark scored {benchmark['score_rows']} real passages against all 18 models in {benchmark['seconds']:.2f}s ({benchmark['characters_scored_per_second']:.0f} passage characters/s). The complete nested evaluation took {metrics['total_nested_runtime_seconds']:.1f}s in measured fit+score time.", "",
        "## Decision", "",
        "This was a bounded diagnostic. The existing champion and Kaggle workflow were not modified automatically. Per-class recall changes, all 18 aligned log-likelihood columns, and every corrected/broken passage are saved in the artifact directory."])
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--benchmark-only", action="store_true"); args = parser.parse_args()
    if args.benchmark_only:
        config = load_config(args.config); train, labels, outer, _ = load_inputs(config); result = run_benchmark(config, train, labels, outer)
        output = PROJECT_ROOT / config["output_dir"]; output.mkdir(parents=True, exist_ok=True); write_json(output / "benchmark.json", result)
        print(json.dumps(result, indent=2)); return
    result = main_run(args.config); print(json.dumps({key: result[key] for key in ("balanced_accuracy_mean", "ordinary_accuracy_mean", "champion_balanced_accuracy_mean", "selected_context_counts")}, indent=2))


if __name__ == "__main__": main()
