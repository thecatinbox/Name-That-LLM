"""Reuse the exact saved full-style and champion OOF artifacts for a direct comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, recall_score

from .baseline import write_json
from .data import PROJECT_ROOT, sha256


DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "full_style_comparison.json"


def paired_prompt_bootstrap(train: pd.DataFrame, folds: pd.DataFrame, candidate: np.ndarray,
                            champion: np.ndarray, labels: list[str], resamples: int,
                            confidence: float, seed: int) -> dict:
    prompts = sorted(train.prompt_id.unique()); prompt_index = {value: i for i, value in enumerate(prompts)}
    label_index = {value: i for i, value in enumerate(labels)}
    groups = np.asarray([prompt_index[value] for value in train.prompt_id]); classes = np.asarray([label_index[value] for value in train.model])
    presence = np.zeros((len(prompts), len(labels))); np.add.at(presence, (groups, classes), 1)
    weights = np.zeros((resamples, len(prompts))); random = np.random.default_rng(seed)
    for fold in sorted(folds.fold.unique()):
        selected = sorted(train.loc[folds.fold.eq(fold), "prompt_id"].unique()); positions = [prompt_index[value] for value in selected]
        weights[:, positions] = random.multinomial(len(positions), np.full(len(positions), 1 / len(positions)), size=resamples)
    support = weights @ presence
    if not (support > 0).all(): raise RuntimeError("A bootstrap draw omitted a class.")
    difference = (candidate == train.model.to_numpy()).astype(float) - (champion == train.model.to_numpy()).astype(float)
    prompt_class = np.zeros_like(presence); np.add.at(prompt_class, (groups, classes), difference)
    draws = ((weights @ prompt_class) / support).mean(axis=1) * 100; alpha = 1 - confidence
    return {"mean_gain_pp": float(draws.mean()), "paired_prompt_ci_pp": np.quantile(draws, [alpha / 2, 1 - alpha / 2]).tolist(),
            "resampling_unit": "prompt_id within saved fold", "comparisons": 1,
            "interpretation": "Development-fold comparison conditional on fitted models; not an independent estimate."}


def run(config_path: Path = DEFAULT_CONFIG) -> dict:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    expected = {"candidate_variant": "tfidf_style_full_w1", "champion_variant": "tfidf_style_no_length_w1",
                "style_weight": 1.0, "candidate_include_raw_lengths": True, "champion_include_raw_lengths": False}
    if any(config[key] != value for key, value in expected.items()) or config["automatic_champion_replacement"]:
        raise ValueError("The bounded full-style comparison changed.")
    root = PROJECT_ROOT / config["style_artifacts"]; candidate_dir = root / config["candidate_variant"]; champion_dir = root / config["champion_variant"]
    candidate_metrics = json.loads((candidate_dir / "metrics.json").read_text()); champion_metrics = json.loads((champion_dir / "metrics.json").read_text())
    labels = candidate_metrics["class_labels"]
    if candidate_metrics["variant"] != {"name": "tfidf_style_full_w1", "tfidf": True, "style": True, "include_raw_lengths": True, "style_weight": 1.0}:
        raise RuntimeError("Saved candidate configuration is not exact.")
    if champion_metrics["variant"] != {"name": "tfidf_style_no_length_w1", "tfidf": True, "style": True, "include_raw_lengths": False, "style_weight": 1.0}:
        raise RuntimeError("Saved champion configuration is not exact.")
    candidate = pd.read_parquet(candidate_dir / "oof_predictions.parquet"); champion = pd.read_parquet(champion_dir / "oof_predictions.parquet")
    candidate_scores = pd.read_parquet(candidate_dir / "oof_decision_scores.parquet"); champion_scores = pd.read_parquet(champion_dir / "oof_decision_scores.parquet")
    folds = pd.read_csv(PROJECT_ROOT / config["fold_assignments"], dtype={"id": "string", "prompt_id": "string"}).sort_values("row_index").reset_index(drop=True)
    keys = ["row_index", "id", "prompt_id", "true_model", "fold"]
    aligned_folds = folds.rename(columns={"model": "true_model"})
    if not all(np.array_equal(candidate[key].astype(str), champion[key].astype(str)) for key in keys) or not all(np.array_equal(candidate[key].astype(str), aligned_folds[key].astype(str)) for key in keys):
        raise RuntimeError("Prediction rows or folds are not aligned.")
    if candidate_scores.columns[1:].tolist() != labels or champion_scores.columns[1:].tolist() != labels: raise RuntimeError("Class-score order is not aligned.")
    if candidate_scores.id.tolist() != candidate.id.tolist() or champion_scores.id.tolist() != champion.id.tolist(): raise RuntimeError("Score rows are not aligned.")
    if not np.isfinite(candidate_scores[labels]).all().all() or not np.isfinite(champion_scores[labels]).all().all(): raise RuntimeError("Nonfinite score found.")
    if not np.array_equal(candidate_scores[labels].idxmax(axis=1), candidate.predicted_model) or not np.array_equal(champion_scores[labels].idxmax(axis=1), champion.predicted_model): raise RuntimeError("Score argmax mismatch.")
    train = folds; cand = candidate.predicted_model.to_numpy(); champ = champion.predicted_model.to_numpy(); target = train.model.to_numpy()
    candidate_recall = recall_score(target, cand, labels=labels, average=None, zero_division=0); champion_recall = recall_score(target, champ, labels=labels, average=None, zero_division=0)
    fold_metrics = []
    for fold in sorted(folds.fold.unique()):
        mask = folds.fold.eq(fold)
        fold_metrics.append({"fold": int(fold), "candidate_balanced_accuracy": float(balanced_accuracy_score(target[mask], cand[mask])),
            "champion_balanced_accuracy": float(balanced_accuracy_score(target[mask], champ[mask])),
            "difference_pp": float(100 * (balanced_accuracy_score(target[mask], cand[mask]) - balanced_accuracy_score(target[mask], champ[mask])))})
    bootstrap = paired_prompt_bootstrap(train, folds, cand, champ, labels, config["bootstrap_resamples"], config["bootstrap_confidence"], config["bootstrap_seed"])
    flip = []
    for index in np.flatnonzero((cand == target) != (champ == target)):
        flip.append({"row_index": int(index), "id": train.at[index, "id"], "prompt_id": train.at[index, "prompt_id"], "fold": int(train.at[index, "fold"]),
            "true_model": target[index], "full_style_prediction": cand[index], "champion_prediction": champ[index],
            "effect": "corrects_champion" if cand[index] == target[index] else "breaks_champion"})
    output = PROJECT_ROOT / config["output_dir"]; output.mkdir(parents=True, exist_ok=True); flips = pd.DataFrame(flip); flips.to_parquet(output / "complementary_errors.parquet", index=False)
    per_class = pd.DataFrame({"model": labels, "full_style_recall": candidate_recall, "champion_recall": champion_recall,
                              "difference_pp": (candidate_recall - champion_recall) * 100}); per_class.to_csv(output / "per_class_recall.csv", index=False)
    result = {"candidate": config["candidate_variant"], "champion": config["champion_variant"],
        "candidate_balanced_accuracy": float(balanced_accuracy_score(target, cand)), "champion_balanced_accuracy": float(balanced_accuracy_score(target, champ)),
        "balanced_accuracy_difference_pp": float(100 * (balanced_accuracy_score(target, cand) - balanced_accuracy_score(target, champ))),
        "candidate_ordinary_accuracy": float(accuracy_score(target, cand)), "champion_ordinary_accuracy": float(accuracy_score(target, champ)),
        "ordinary_accuracy_difference_pp": float(100 * (accuracy_score(target, cand) - accuracy_score(target, champ))),
        "fold_metrics": fold_metrics, "paired_prompt_bootstrap": bootstrap, "complementary_error_counts": flips.effect.value_counts().to_dict(),
        "checks": {"same_rows": True, "same_folds": True, "exact_class_alignment": True, "finite_scores": True,
                   "score_argmax_matches_prediction": True, "candidate_not_excluded_for_lengths": True, "automatic_replacement": False}}
    write_json(output / "comparison.json", result)
    write_json(output / "provenance.json", {"config_sha256": sha256(config_path), "candidate_metrics_sha256": sha256(candidate_dir / "metrics.json"),
        "champion_metrics_sha256": sha256(champion_dir / "metrics.json"), "folds_sha256": sha256(PROJECT_ROOT / config["fold_assignments"]),
        "candidate_predictions_sha256": sha256(candidate_dir / "oof_predictions.parquet"), "champion_predictions_sha256": sha256(champion_dir / "oof_predictions.parquet")})
    report(result, per_class, PROJECT_ROOT / config["report_path"]); return result


def report(result: dict, per_class: pd.DataFrame, path: Path) -> None:
    lines = ["# Full-style comparison", "", "This comparison reuses exact saved OOF artifacts on the same three prompt-grouped folds; no model was retrained. The full-style candidate is evaluated directly and is not disqualified for containing raw length features.", "",
        "| Model | Balanced accuracy | Ordinary accuracy |", "| --- | ---: | ---: |",
        f"| Full style | {result['candidate_balanced_accuracy']:.3%} | {result['candidate_ordinary_accuracy']:.3%} |",
        f"| Current champion | {result['champion_balanced_accuracy']:.3%} | {result['champion_ordinary_accuracy']:.3%} |", "",
        f"Full style changes balanced accuracy by **{result['balanced_accuracy_difference_pp']:+.3f} pp**. Paired prompt 95% interval: **[{result['paired_prompt_bootstrap']['paired_prompt_ci_pp'][0]:+.3f}, {result['paired_prompt_bootstrap']['paired_prompt_ci_pp'][1]:+.3f}] pp**.", "",
        "Fold changes: " + ", ".join(f"fold {x['fold']} {x['difference_pp']:+.3f} pp" for x in result["fold_metrics"]) + ".", "",
        f"Complementary errors: {result['complementary_error_counts']}.", "", "## Per-class recall", "", "| Class | Full style | Champion | Change |", "| --- | ---: | ---: |"]
    for row in per_class.to_dict(orient="records"): lines.append(f"| `{row['model']}` | {row['full_style_recall']:.3%} | {row['champion_recall']:.3%} | {row['difference_pp']:+.3f} pp |")
    lines.extend(["", "These folds were previously used during style development, so the result is development evidence rather than an independent estimate. The current champion and its notebook remain unchanged; no automatic replacement or submission occurred."])
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG); args = parser.parse_args()
    print(json.dumps(run(args.config), indent=2))


if __name__ == "__main__": main()
