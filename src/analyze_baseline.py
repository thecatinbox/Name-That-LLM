"""Analyze saved held-out predictions without changing the baseline configuration."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".cache" / "matplotlib"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, recall_score
from threadpoolctl import threadpool_limits

from .baseline import aligned_decision_scores, build_pipeline, resolved_parameters, write_json
from .data import PROJECT_ROOT, sha256
from .folds import verify_fold_assignments


def family(label: str) -> str:
    """Names are grouping proxies, not evidence about actual training lineage."""
    return "qwen" if label.startswith("qwen") else label.split("-", 1)[0]


def subgroup(label: str) -> str:
    for prefix in ("gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"):
        if label == prefix:
            return "gemini-flash"
    if label.startswith("gpt-5.6-"):
        return "gpt-5.6"
    if label.startswith("claude-opus-"):
        return "claude-opus"
    if label.startswith("glm-5.3"):
        return "glm-5.3"
    return label


def table(frame: pd.DataFrame) -> str:
    def cell(value):
        if isinstance(value, float):
            return f"{value:.2f}"
        return str(value).replace("|", "\\|").replace("\n", " ")
    rows = ["| " + " | ".join(map(str, frame.columns)) + " |", "| " + " | ".join("---" for _ in frame.columns) + " |"]
    rows.extend("| " + " | ".join(cell(value) for value in row) + " |" for row in frame.itertuples(index=False, name=None))
    return "\n".join(rows)


def bucket_metrics(rows: pd.DataFrame, labels: list[str]) -> pd.DataFrame:
    """BA averages only recalls of classes present; absent classes are explicit."""
    buckets = pd.cut(rows["words"], bins=[0, 50, 100, 150, 200, np.inf], right=False,
                     labels=["<50", "50-99", "100-149", "150-199", ">=200"])
    records = []
    for bucket in buckets.cat.categories:
        selected = rows.loc[buckets.eq(bucket)]
        present = [label for label in labels if selected["true_model"].eq(label).any()]
        absent = [label for label in labels if label not in present]
        if len(selected):
            recall = recall_score(selected["true_model"], selected["predicted_model"], labels=present, average=None, zero_division=0)
            accuracy = accuracy_score(selected["true_model"], selected["predicted_model"])
            balanced = float(recall.mean())
        else:
            accuracy, balanced = None, None
        records.append({"word_bucket": bucket, "rows": len(selected), "correct": int(selected["correct"].sum()),
                        "accuracy": accuracy, "balanced_accuracy_present_classes": balanced,
                        "classes_present": len(present),
                        "minimum_present_class_count": int(selected["true_model"].value_counts().min()) if present else 0,
                        "absent_classes": ", ".join(absent) or "none"})
    return pd.DataFrame(records)


def confusion_pairs(matrix: np.ndarray, labels: list[str]) -> pd.DataFrame:
    records = []
    for first in range(len(labels)):
        for second in range(first + 1, len(labels)):
            ab, ba = int(matrix[first, second]), int(matrix[second, first])
            records.append({"model_a": labels[first], "model_b": labels[second], "a_to_b": ab, "b_to_a": ba,
                            "total_errors": ab + ba,
                            "a_to_b_fraction": ab / int(matrix[first].sum()),
                            "b_to_a_fraction": ba / int(matrix[second].sum()),
                            "same_name_family": family(labels[first]) == family(labels[second]),
                            "same_name_subgroup": subgroup(labels[first]) == subgroup(labels[second])})
    return pd.DataFrame(records).sort_values(["total_errors", "model_a", "model_b"], ascending=[False, True, True]).reset_index(drop=True)


def related_model_summary(rows: pd.DataFrame, labels: list[str]) -> tuple[dict, pd.DataFrame]:
    errors = rows.loc[~rows["correct"]]
    same_family = errors["true_model"].map(family).eq(errors["predicted_model"].map(family))
    same_subgroup = errors["true_model"].map(subgroup).eq(errors["predicted_model"].map(subgroup))
    family_sizes = {name: sum(family(label) == name for label in labels) for name in {family(label) for label in labels}}
    naive_reference = float(errors["true_model"].map(lambda label: (family_sizes[family(label)] - 1) / (len(labels) - 1)).mean())
    records = []
    for name in sorted(family_sizes):
        subset = rows.loc[rows["true_model"].map(family).eq(name)]
        bad = subset.loc[~subset["correct"]]
        inside = int(bad["predicted_model"].map(family).eq(name).sum())
        records.append({"name_family": name, "rows": len(subset), "errors": len(bad),
                        "exact_model_accuracy": float(subset["correct"].mean()),
                        "same_family_errors": inside, "cross_family_errors": len(bad) - inside,
                        "same_family_fraction_of_errors": inside / len(bad) if len(bad) else 0})
    summary = {"total_errors": len(errors), "same_family_errors": int(same_family.sum()),
               "cross_family_errors": int((~same_family).sum()), "same_family_fraction_of_errors": float(same_family.mean()),
               "same_subgroup_errors": int(same_subgroup.sum()), "same_subgroup_fraction_of_errors": float(same_subgroup.mean()),
               "uniform_wrong_label_same_family_reference": naive_reference,
               "family_level_accuracy": float(rows["true_model"].map(family).eq(rows["predicted_model"].map(family)).mean())}
    return summary, pd.DataFrame(records)


def draw_confusion(matrix: np.ndarray, labels: list[str], path: Path) -> None:
    proportions = matrix / matrix.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(12, 10))
    color = ax.imshow(proportions, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels=labels, rotation=70, ha="right")
    ax.set_yticks(range(len(labels)), labels=labels)
    for row in range(len(labels)):
        for column in range(len(labels)):
            if proportions[row, column] >= 0.05:
                ax.text(column, row, f"{100 * proportions[row, column]:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if proportions[row, column] > 0.5 else "black")
    ax.set(xlabel="Predicted model", ylabel="True model", title="Held-out confusion: row percentages (annotations >=5%)")
    fig.colorbar(color, ax=ax, label="Fraction of true class", shrink=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def inspect_classifier(train: pd.DataFrame, rows: pd.DataFrame, score_table: pd.DataFrame,
                       config: dict, labels: list[str], artifact_dir: Path, fold: int) -> tuple[Pipeline, pd.DataFrame, dict]:
    """Reconstruct exactly one original fold; verify against immutable saved OOF."""
    fit_index = np.flatnonzero(rows["fold"].to_numpy() != fold)
    valid_index = np.flatnonzero(rows["fold"].to_numpy() == fold)
    np.random.seed(config["random_state"])
    pipeline = build_pipeline(config)
    with threadpool_limits(limits=config["threads"]):
        pipeline.fit(train["text"].iloc[fit_index], train["model"].iloc[fit_index])
        recovered = aligned_decision_scores(pipeline, train["text"].iloc[valid_index], labels)
    saved = score_table[labels].iloc[valid_index].to_numpy()
    exact = bool(np.array_equal(recovered, saved))
    maximum_difference = float(np.max(np.abs(recovered - saved)))
    if not exact:
        raise ValueError(f"Recovered classifier does not exactly reproduce saved fold scores (max difference={maximum_difference}).")
    model_path = artifact_dir / f"fold_{fold}_classifier.joblib"
    joblib.dump(pipeline, model_path, compress=3)
    classifier = pipeline.named_steps["classifier"]
    records = []
    offset = 0
    for branch, vectorizer in pipeline.named_steps["features"].transformer_list:
        features = vectorizer.get_feature_names_out()
        coefficients = classifier.coef_[:, offset:offset + len(features)]
        for class_index, label in enumerate(classifier.classes_):
            weights = coefficients[class_index]
            for direction, indices in (("positive", np.argsort(-weights, kind="stable")[:15]),
                                       ("negative", np.argsort(weights, kind="stable")[:15])):
                for rank, index in enumerate(indices, 1):
                    records.append({"model": label, "branch": branch, "direction": direction, "rank": rank,
                                    "feature": str(features[index]), "feature_repr": repr(str(features[index])),
                                    "coefficient": float(weights[index])})
        offset += len(features)
    features_table = pd.DataFrame(records)
    features_table.to_csv(artifact_dir / "influential_features.csv", index=False)
    details = {"fold": fold, "training_rows": len(fit_index), "validation_rows": len(valid_index),
               "same_saved_configuration": True, "saved_oof_scores_bitwise_identical": exact,
               "maximum_absolute_score_difference": maximum_difference, "recovered_classifier_sha256": sha256(model_path),
               "note": "No baseline model was stored; recreated only this original fold, using original training rows and configuration."}
    return pipeline, features_table, details


def select_examples(rows: pd.DataFrame, pairs: pd.DataFrame, inspected_fold: int) -> pd.DataFrame:
    """Transparent qualitative cases, not a representative random performance sample."""
    available = rows.loc[rows["fold"].eq(inspected_fold)]
    candidates = []
    correct = available.loc[available["correct"]]
    wrong = available.loc[~available["correct"]]
    if len(correct):
        candidates.append(("correct, largest top-two margin", correct.sort_values(["top_two_margin", "id"], ascending=[False, True]).iloc[0]))
        candidates.append(("correct, shortest passage", correct.sort_values(["words", "id"]).iloc[0]))
    if len(wrong):
        candidates.append(("incorrect, largest top-two margin", wrong.sort_values(["top_two_margin", "id"], ascending=[False, True]).iloc[0]))
        candidates.append(("incorrect, smallest top-two margin", wrong.sort_values(["top_two_margin", "id"]).iloc[0]))
    for pair in pairs.head(2).itertuples(index=False):
        pair_rows = wrong.loc[(wrong["true_model"].eq(pair.model_a) & wrong["predicted_model"].eq(pair.model_b)) |
                              (wrong["true_model"].eq(pair.model_b) & wrong["predicted_model"].eq(pair.model_a))]
        if len(pair_rows):
            candidates.append(("incorrect, frequent confused pair", pair_rows.sort_values(["top_two_margin", "id"], ascending=[False, True]).iloc[0]))
    records, seen = [], set()
    for reason, row in candidates:
        if row["id"] not in seen:
            records.append({"selection": reason, **row.to_dict()})
            seen.add(row["id"])
    return pd.DataFrame(records)


def example_contributions(pipeline, examples: pd.DataFrame, labels: list[str]) -> pd.DataFrame:
    """Feature contributions to predicted-versus-true (or runner-up) score gaps."""
    names = pipeline.named_steps["features"].get_feature_names_out()
    transformed = pipeline.named_steps["features"].transform(examples["text"])
    classifier = pipeline.named_steps["classifier"]
    classes = classifier.classes_.tolist()
    records = []
    for position, example in enumerate(examples.to_dict(orient="records")):
        predicted = example["predicted_model"]
        comparison = example["runner_up_model"] if example["correct"] else example["true_model"]
        difference = classifier.coef_[classes.index(predicted)] - classifier.coef_[classes.index(comparison)]
        sparse_row = transformed.getrow(position)
        contributions = sparse_row.data * difference[sparse_row.indices]
        gap = float(contributions.sum() + classifier.intercept_[classes.index(predicted)] - classifier.intercept_[classes.index(comparison)])
        expected_gap = example["predicted_score"] - (example["runner_up_score"] if example["correct"] else example["true_score"])
        if not np.isclose(gap, expected_gap):
            raise ValueError("Local feature contributions do not reconstruct the saved decision-score gap.")
        for direction, order in (("toward_prediction", np.argsort(-contributions)[:6]),
                                 ("toward_comparison", np.argsort(contributions)[:6])):
            for index in order:
                records.append({"id": example["id"], "predicted_model": predicted, "comparison_model": comparison,
                                "direction": direction, "feature": str(names[sparse_row.indices[index]]),
                                "contribution_to_score_gap": float(contributions[index])})
    return pd.DataFrame(records)


def feature_context(pipeline, train: pd.DataFrame, rows: pd.DataFrame, fold: int) -> pd.DataFrame:
    """Curated examples of large weights, with measured training-document support."""
    selections = [
        ("claude-opus-4-6", "char", " — ", "Punctuation spacing: plausible style/output-format cue"),
        ("claude-sonnet-5", "char", "'s ", "ASCII apostrophe/possessive: plausible style cue"),
        ("gpt-5.6-sol", "char", "’s ", "Unicode apostrophe/possessive: style or formatting"),
        ("gpt-5.6-luna", "char", " \\(", "LaTeX delimiter: formatting with possible topic dependence"),
        ("gemini-3.7-flash", "word", "an", "Function word: shared with 3.8, weak sibling discriminator"),
        ("gemini-3.8-flash", "word", "an", "Function word: shared with 3.7, weak sibling discriminator"),
        ("gpt-5.6-luna", "word", "therefore", "Discourse connective: plausible style, also task dependent"),
        ("claude-opus-4-8", "word", "quietly", "Lexical preference: style/content mixture"),
        ("gemini-3.1-pro-preview", "word", "biological", "Subject matter: topic-dependent candidate"),
        ("gpt-5.5", "word", "heat", "Sensory/scientific content: topic-dependent candidate"),
        ("gpt-5.6-terra", "word", "like stars", "Metaphor/content: topic-dependent candidate"),
    ]
    fit = train.iloc[np.flatnonzero(rows["fold"].to_numpy() != fold)].reset_index(drop=True)
    union = pipeline.named_steps["features"]
    transformed = union.transform(fit["text"]).tocsc()
    positions = {name: index for index, name in enumerate(union.get_feature_names_out())}
    classifier = pipeline.named_steps["classifier"]
    classes = classifier.classes_.tolist()
    records = []
    for label, branch, feature, interpretation in selections:
        index = positions[f"{branch}__{feature}"]
        present = np.asarray(transformed[:, index].toarray()).ravel() > 0
        records.append({"model": label, "branch": branch, "feature": feature, "feature_repr": repr(feature),
                        "coefficient": float(classifier.coef_[classes.index(label), index]),
                        "class_training_documents": int((present & fit["model"].eq(label).to_numpy()).sum()),
                        "all_training_documents": int(present.sum()),
                        "all_training_prompts": int(fit.loc[present, "prompt_id"].nunique()),
                        "interpretation": interpretation})
    return pd.DataFrame(records)


def render_report(analysis: dict, per_class: pd.DataFrame, pairs: pd.DataFrame, buckets: pd.DataFrame,
                  prompts: pd.DataFrame, families: pd.DataFrame, examples: pd.DataFrame,
                  context: pd.DataFrame, contributions: pd.DataFrame, report_dir: Path) -> None:
    def percent(value):
        return "n/a" if pd.isna(value) else f"{100 * value:.2f}%"

    class_display = per_class[["model", "rows", "recall"]].copy()
    class_display["recall"] = class_display["recall"].map(percent)
    pair_display = pairs.head(8)[["model_a", "model_b", "a_to_b", "b_to_a", "total_errors"]]
    bucket_display = buckets[["word_bucket", "rows", "accuracy", "balanced_accuracy_present_classes", "classes_present", "minimum_present_class_count"]].copy()
    for column in ("accuracy", "balanced_accuracy_present_classes"):
        bucket_display[column] = bucket_display[column].map(percent)
    bucket_display.columns = ["Words", "n", "Accuracy", "Balanced accuracy", "Classes", "Min class n"]
    family_display = families[["name_family", "rows", "exact_model_accuracy", "same_family_errors", "cross_family_errors"]].copy()
    family_display["exact_model_accuracy"] = family_display["exact_model_accuracy"].map(percent)
    related = analysis["related_models"]
    variability = analysis["prompt_variability"]
    extremes = pd.concat([
        prompts.sort_values(["accuracy", "prompt_id"]).head(3),
        prompts.sort_values(["accuracy", "prompt_id"], ascending=[False, True]).head(3),
    ])[["prompt_id", "fold", "rows", "correct", "accuracy"]].copy()
    extremes["accuracy"] = extremes["accuracy"].map(percent)
    context_display = context[["model", "branch", "feature_repr", "coefficient", "class_training_documents"]].copy()
    context_display["coefficient"] = context_display["coefficient"].map(lambda value: f"{value:+.3f}")
    context_display.columns = ["Model", "Branch", "Feature (repr)", "Weight", "Class train n"]
    lines = [
        "# Held-out baseline error analysis",
        "",
        f"**{len(per_class)} exact labels; 2,699 held-out passages.** Pooled balanced accuracy "
        f"is **{percent(analysis['pooled_balanced_accuracy'])}**; ordinary accuracy is "
        f"{percent(analysis['pooled_accuracy'])}. All original baseline artifacts are unchanged. "
        "Each row has one held-out prediction. No test IDs, order or placeholder labels were used.",
        "",
        "## Per-class recall and support", "", table(class_display),
        "",
        "## Most confused pairs", "",
        "Ranked by combined error counts, with both directions shown; class supports are nearly equal.",
        "", table(pair_display),
        "",
        "### Are closely related models the main problem?", "",
        f"**{related['same_family_errors']}/{related['total_errors']} errors "
        f"({percent(related['same_family_fraction_of_errors'])}) stay within the same name family**; "
        f"{related['cross_family_errors']} cross families. The narrower Gemini-Flash, GPT-5.6, "
        f"Claude-Opus and GLM-5.3 subgroups account for {related['same_subgroup_errors']} errors "
        f"({percent(related['same_subgroup_fraction_of_errors'])}). Same-family errors are enriched "
        f"versus {percent(related['uniform_wrong_label_same_family_reference'])} under uniform assignment "
        "to the other 17 labels. This comparator ignores prediction preferences and is not a significance test. "
        "Names are proxies, not verified genealogy.",
        "", table(family_display),
        "",
        "Gemini has 309/356 errors within family, but GLM has 233/268 outside it; "
        "`glm-5.3`→`claude-opus-5` occurs 30 times. Sibling confusion is important, not the sole problem.",
        "",
        "## Row-normalized confusion matrix", "",
        "Rows=true labels; columns=predictions; each row sums to one. Labels show percentages ≥5%; "
        "blank cells can be nonzero. [Unrounded CSV](confusion_matrix_normalized.csv).",
        "", "![Row-normalized held-out confusion](confusion_matrix_normalized.png)",
        "",
        "## Passage length", "",
        "Words split on whitespace. Accuracy weights passages equally; balanced accuracy weights present classes equally.",
        "", table(bucket_display),
        "",
        "**All buckets contain all 18 classes.** `Min class n` is the smallest class support. "
        "The code reports absent classes explicitly and excludes their undefined recalls from bucket BA; "
        "such values would not be directly comparable with 18-class BA. Length is associated with "
        "performance; topic, label mix and prompt difficulty remain possible confounders.",
        "",
        "## Variation across held-out prompts", "",
        f"Across {variability['prompts']} prompts, mean accuracy is {percent(variability['mean_accuracy'])}, "
        f"median {percent(variability['median_accuracy'])}, IQR "
        f"{percent(variability['q25_accuracy'])}–{percent(variability['q75_accuracy'])}, and population "
        f"standard deviation {100 * variability['std_accuracy_ddof0']:.2f} percentage points. "
        f"The range is {percent(variability['min_accuracy'])}–{percent(variability['max_accuracy'])}.",
        "", table(extremes),
        "",
        "Prompt accuracy equals BA because each represented class contributes one passage. "
        "Only `p002` lacks a class (`claude-fable-5`): n=17 versus n=18 elsewhere. One error moves "
        "a prompt score 5.6–5.9 points; variation combines difficulty, sampling noise and fold-model "
        "differences. [All prompts](held_out_prompts.csv).",
        "",
        "## Selected held-out passages", "",
        "Purposeful fold-0 cases, not a representative sample. Quotes show the first 18 words. "
        "Margins are top-two SVM score gaps, not calibrated probabilities. Full passages and "
        "selection rules: `artifacts/baseline_analysis/selected_examples.csv`.",
    ]
    for example in examples.head(5).to_dict(orient="records"):
        excerpt = " ".join(example["text"].split()[:18]) + ("…" if example["words"] > 18 else "")
        top = contributions.loc[contributions["id"].eq(example["id"]) & contributions["direction"].eq("toward_prediction")].head(2)
        signals = ", ".join(f"`{row.feature}` ({row.contribution_to_score_gap:+.3f})" for row in top.itertuples(index=False))
        comparison = "runner-up" if example["correct"] else "true class"
        lines.extend([
            "",
            f"- **{example['id']}** — {example['selection']}; {example['words']} words. "
            f"True **{example['true_model']}** → predicted **{example['predicted_model']}**; "
            f"top-two margin {example['top_two_margin']:.4f}. “{excerpt}” "
            f"Largest displayed feature contributions toward the prediction versus the {comparison}: {signals}.",
        ])
    lines.extend([
        "",
        "The violin and Rule 110 errors show content cues favoring the wrong model. The correct "
        "41-word GLM case shows short passages can succeed. In the tiny-margin Jupiter error, "
        "even the runner-up is wrong.",
        "",
        "## Influential features from one unchanged fold", "",
        "No fitted classifier had been saved. Fold 0 was reconstructed from its original 1,799 "
        "training passages and settings; all 900 held-out score rows match **bit for bit**. "
        "The recovered classifier is stored separately.",
        "",
        "Selected positive one-vs-rest weights; `Class train n` counts training documents of that "
        "class containing the feature. Full positive/negative lists are saved separately.",
        "", table(context_display),
        "",
        "Em-dash spacing, apostrophes, function words and connectives look stylistic; LaTeX "
        "delimiters may reflect task format. `biological`, `heat` and `like stars` look topical; "
        "`quietly` mixes style/content. `like stars` occurs in only three training documents. "
        "Shared `an` weights help explain weak sibling separation. These are hypotheses.",
        "",
        "**Coefficients do not prove causality.** Scaling, correlated n-grams and regularization "
        "affect them. Displayed local contributions multiply actual TF-IDF values by coefficient "
        "differences; full sums plus intercepts reconstruct score gaps, not causal editing effects. "
        "Details: `artifacts/baseline_analysis/`.",
        "",
        "## Prioritized next experiments (not run)", "",
        "1. **Separate content from style:** character-only/word-only ablations, then a small branch "
        "of punctuation, function-word and length statistics with fold-local scaling. Topic terms "
        "and short-passage errors motivate this; check GLM/Fable and length buckets.",
        "2. **Small linear sweep:** C=0.25 or 4, then word-branch weight 0.5 or 2, changing one "
        "factor at a time. Shared lexical cues and both tiny-/large-margin errors motivate testing "
        "regularization and branch balance.",
        "3. **If needed, target siblings:** small linear rerankers for Gemini Flash and GPT-5.6. "
        "The top pairs support this, but avoid hard family gating: 1,014 errors cross families. "
        "Train fold-locally and judge global BA, not only pair accuracy.",
        "",
        "Keep the saved folds and pooled 18-class BA. Compare paired changes by prompt with "
        "prompt-bootstrap uncertainty; keep selection small to limit validation overfitting. "
        "No proposed experiment was run.",
        "",
        "Reproduce: `.\\.venv\\Scripts\\python.exe -m src.analyze_baseline`. "
        "Machine-readable evidence: [analysis.json](analysis.json); source/support tables and charts "
        "are alongside this report. All baseline artifact hashes were checked before and after analysis.",
    ])
    (report_dir / "error_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def analyze() -> dict:
    fold = 0
    baseline_dir = PROJECT_ROOT / "artifacts" / "baseline"
    report_dir = PROJECT_ROOT / "reports" / "baseline_analysis"
    artifact_dir = PROJECT_ROOT / "artifacts" / "baseline_analysis"
    report_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    source_files = list(baseline_dir.glob("*"))
    unchanged_before = {path.name: sha256(path) for path in source_files if path.is_file()}
    if json.loads((baseline_dir / "run_status.json").read_text())["status"] != "completed":
        raise ValueError("Baseline run is not completed.")
    manifest = json.loads((baseline_dir / "output_manifest.json").read_text())
    for name, digest in manifest.items():
        if sha256(baseline_dir / name) != digest:
            raise ValueError(f"Baseline artifact changed: {name}")
    config = json.loads((baseline_dir / "config.json").read_text())
    labels = json.loads((baseline_dir / "class_labels.json").read_text())
    provenance = json.loads((baseline_dir / "provenance.json").read_text())
    if resolved_parameters(config) != json.loads((baseline_dir / "resolved_pipeline_parameters.json").read_text()):
        # Tuples serialize as lists in JSON; compare their JSON forms instead.
        if json.loads(json.dumps(resolved_parameters(config))) != json.loads((baseline_dir / "resolved_pipeline_parameters.json").read_text()):
            raise ValueError("Current pipeline parameters do not match the saved baseline.")
    for name, digest in provenance["source_sha256"].items():
        if sha256(PROJECT_ROOT / name) != digest:
            raise ValueError(f"Baseline source changed since training: {name}")
    raw_path = PROJECT_ROOT / "data" / "raw" / "train.csv"
    if sha256(raw_path) != provenance["training_file_sha256"]:
        raise ValueError("Training file differs from baseline provenance.")
    train = pd.read_csv(raw_path, dtype="string", keep_default_na=False)
    predictions = pd.read_parquet(baseline_dir / "oof_predictions.parquet")
    scores = pd.read_parquet(baseline_dir / "oof_decision_scores.parquet")
    folds = pd.read_csv(baseline_dir / "fold_assignments.csv", dtype={"id": "string", "prompt_id": "string", "model": "string"})
    verify_fold_assignments(train, folds, labels, 3)
    if not predictions["id"].is_unique or predictions["id"].tolist() != train["id"].tolist() or scores["id"].tolist() != train["id"].tolist():
        raise ValueError("Training/OOF/score row alignment failed.")
    if not predictions["true_model"].eq(train["model"]).all() or not predictions["prompt_id"].eq(train["prompt_id"]).all():
        raise ValueError("OOF target or group does not match the source.")
    if not predictions["held_out_prediction_count"].eq(1).all() or not predictions["fold"].eq(folds["fold"]).all():
        raise ValueError("OOF coverage or fold assignment differs from the baseline.")
    rows = predictions.copy()
    rows["text"] = train["text"]
    rows["words"] = rows["text"].str.split().str.len()
    rows["characters"] = rows["text"].str.len()
    if not rows["correct"].eq(rows["true_model"].eq(rows["predicted_model"])).all():
        raise ValueError("Saved correctness disagrees with held-out labels.")
    score_values = scores[labels].to_numpy()
    order = np.argsort(-score_values, axis=1, kind="stable")
    label_values = np.asarray(labels)
    if not np.array_equal(label_values[order[:, 0]], rows["predicted_model"]):
        raise ValueError("Saved score argmax does not agree with predictions.")
    rows["runner_up_model"] = label_values[order[:, 1]]
    rows["predicted_score"] = score_values[np.arange(len(rows)), order[:, 0]]
    rows["runner_up_score"] = score_values[np.arange(len(rows)), order[:, 1]]
    rows["true_score"] = score_values[np.arange(len(rows)), [labels.index(label) for label in rows["true_model"]]]
    rows["top_two_margin"] = rows["predicted_score"] - rows["runner_up_score"]
    matrix = confusion_matrix(rows["true_model"], rows["predicted_model"], labels=labels)
    per_class = pd.DataFrame({"model": labels, "rows": matrix.sum(axis=1), "correct": matrix.diagonal(),
                              "recall": matrix.diagonal() / matrix.sum(axis=1)})
    pairs = confusion_pairs(matrix, labels)
    buckets = bucket_metrics(rows, labels)
    related, families = related_model_summary(rows, labels)
    prompt_records = []
    for prompt, subset in rows.groupby("prompt_id", sort=True):
        present = [label for label in labels if subset["true_model"].eq(label).any()]
        prompt_records.append({"prompt_id": prompt, "fold": int(subset["fold"].iloc[0]), "rows": len(subset),
                               "correct": int(subset["correct"].sum()), "accuracy": float(subset["correct"].mean()),
                               "balanced_accuracy_present_classes": float(recall_score(subset["true_model"], subset["predicted_model"], labels=present, average=None, zero_division=0).mean()),
                               "classes_present": len(present), "median_words": float(subset["words"].median())})
    prompts = pd.DataFrame(prompt_records)
    prompt_summary = {"prompts": len(prompts), "mean_accuracy": float(prompts["accuracy"].mean()),
                      "std_accuracy_ddof0": float(prompts["accuracy"].std(ddof=0)),
                      "min_accuracy": float(prompts["accuracy"].min()), "max_accuracy": float(prompts["accuracy"].max()),
                      "median_accuracy": float(prompts["accuracy"].median()),
                      "q25_accuracy": float(prompts["accuracy"].quantile(0.25)), "q75_accuracy": float(prompts["accuracy"].quantile(0.75))}
    per_class.to_csv(report_dir / "per_class_recall.csv", index=False)
    pairs.to_csv(report_dir / "confused_pairs.csv", index=False)
    buckets.to_csv(report_dir / "length_buckets.csv", index=False)
    prompts.to_csv(report_dir / "held_out_prompts.csv", index=False)
    families.to_csv(report_dir / "name_family_errors.csv", index=False)
    pd.DataFrame(matrix / matrix.sum(axis=1, keepdims=True), index=pd.Index(labels, name="true_model"), columns=labels).to_csv(report_dir / "confusion_matrix_normalized.csv")
    draw_confusion(matrix, labels, report_dir / "confusion_matrix_normalized.png")
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.hist(prompts["accuracy"] * 100, bins=np.arange(-2.78, 103, 5.5556), color="#2769a8")
    ax.set(xlabel="Held-out prompt accuracy (%)", ylabel="Prompts", title="Performance across 150 held-out prompts")
    fig.tight_layout()
    fig.savefig(report_dir / "prompt_variability.png", dpi=150)
    plt.close(fig)
    pipeline, features, recovered = inspect_classifier(train, rows, scores, config, labels, artifact_dir, fold)
    examples = select_examples(rows, pairs, fold)
    examples.to_csv(artifact_dir / "selected_examples.csv", index=False)
    contributions = example_contributions(pipeline, examples, labels)
    contributions.to_csv(artifact_dir / "example_feature_contributions.csv", index=False)
    context = feature_context(pipeline, train, rows, fold)
    context.to_csv(artifact_dir / "feature_context.csv", index=False)
    if unchanged_before != {path.name: sha256(path) for path in source_files if path.is_file()}:
        raise RuntimeError("A baseline artifact changed during analysis.")
    analysis = {"pooled_accuracy": float(rows["correct"].mean()), "pooled_balanced_accuracy": float(per_class["recall"].mean()),
                "length_buckets": buckets.astype(object).where(buckets.notna(), None).to_dict(orient="records"), "related_models": related,
                "prompt_variability": prompt_summary, "inspected_classifier": recovered,
                "baseline_artifacts_unchanged": True, "baseline_file_sha256": unchanged_before,
                "analysis_source_sha256": sha256(Path(__file__)),
                "scope": "Training passages and immutable out-of-fold predictions only; no test IDs, order or placeholder labels used."}
    write_json(report_dir / "analysis.json", analysis)
    render_report(analysis, per_class, pairs, buckets, prompts, families, examples, context, contributions, report_dir)
    print(json.dumps({key: analysis[key] for key in ("pooled_accuracy", "pooled_balanced_accuracy", "length_buckets", "related_models", "prompt_variability", "inspected_classifier")}, indent=2))
    print("\nTOP PAIRS\n" + pairs.head(10).to_string(index=False))
    print(f"\nReport: {report_dir / 'error_analysis.md'}")
    return analysis


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    analyze()


if __name__ == "__main__":
    main()
