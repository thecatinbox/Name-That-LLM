"""Reproduce the local data audit: python -m src.audit."""

import argparse
import importlib.metadata
import json
import os
import platform
import re
import unicodedata
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".cache" / "matplotlib"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pyarrow.parquet as pq

from .data import PROJECT_ROOT, extract_archive, load_config, load_tables, sha256
from .validation import make_grouped_folds


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", value).casefold()).strip()


def profile_table(frame: pd.DataFrame) -> dict:
    profile = {
        "rows": len(frame),
        "columns": frame.columns.tolist(),
        "dtypes": {column: str(dtype) for column, dtype in frame.dtypes.items()},
        "missing_values": {column: int(count) for column, count in frame.isna().sum().items()},
        "whitespace_only_values": {
            column: int(frame[column].map(lambda value: isinstance(value, str) and not value.strip()).sum())
            for column in frame.columns
        },
        "duplicate_rows_extra": int(frame.duplicated().sum()),
        "duplicate_rows_involved": int(frame.duplicated(keep=False).sum()),
    }
    for column in ("id", "text"):
        if column in frame:
            values = frame[column].dropna()
            profile[f"duplicate_{column}_extra"] = int(values.duplicated().sum())
            profile[f"duplicate_{column}_involved"] = int(values.duplicated(keep=False).sum())
    if "text" in frame:
        texts = frame["text"].dropna()
        normalized = texts.map(normalize_text)
        profile["normalized_duplicate_text_extra"] = int(normalized.duplicated().sum())
        profile["normalized_duplicate_text_involved"] = int(normalized.duplicated(keep=False).sum())
        profile["unicode_replacement_character_rows"] = int(texts.str.contains("\ufffd", regex=False).sum())
    return profile


def length_rows(frame: pd.DataFrame, dataset: str) -> pd.DataFrame:
    result = frame[[column for column in ("id", "prompt_id", "model") if column in frame]].copy()
    result.insert(0, "dataset", dataset)
    texts = frame["text"]
    result["characters"] = texts.str.len()
    result["words"] = texts.str.split().str.len()
    result["lines"] = texts.map(lambda text: len(text.splitlines()) if isinstance(text, str) else None)
    return result


def summarize_lengths(lengths: pd.DataFrame) -> pd.DataFrame:
    records = []
    for dataset, subset in lengths.groupby("dataset", sort=False):
        for unit in ("characters", "words", "lines"):
            summary = subset[unit].describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
            records.append({"dataset": dataset, "unit": unit, **summary.to_dict()})
    return pd.DataFrame(records)


def markdown_table(frame: pd.DataFrame) -> str:
    """Small Markdown tables without adding the optional tabulate dependency."""
    def cell(value) -> str:
        if pd.isna(value):
            return ""
        if isinstance(value, float):
            return f"{value:,.2f}"
        return str(value).replace("|", "\\|").replace("\n", " ")

    header = "| " + " | ".join(str(column) for column in frame.columns) + " |"
    separator = "| " + " | ".join("---" for _ in frame.columns) + " |"
    rows = ["| " + " | ".join(cell(value) for value in row) + " |" for row in frame.itertuples(index=False, name=None)]
    return "\n".join([header, separator, *rows])


def make_figures(label_counts: pd.Series, lengths: pd.DataFrame, figure_dir: Path) -> None:
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(10, 7))
    ordered = label_counts.sort_values(ascending=True, kind="stable")
    ax.barh(ordered.index, ordered.values, color="#2563a6")
    for position, count in enumerate(ordered.values):
        ax.text(count + 1, position, str(count), va="center")
    ax.set(xlabel="Training passages", title="Training examples per model", xlim=(0, label_counts.max() * 1.13))
    fig.tight_layout()
    fig.savefig(figure_dir / "label_counts.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, unit in zip(axes, ("characters", "words")):
        train_values = lengths.loc[lengths["dataset"].eq("train"), unit].dropna().astype(float)
        test_values = lengths.loc[lengths["dataset"].eq("test"), unit].dropna().astype(float)
        ax.hist(train_values, bins=35, color="#2563a6", alpha=0.85, label="Train")
        for position, value in enumerate(test_values):
            ax.axvline(value, color="#c25138", alpha=0.7, linestyle="--", label="Visible test" if position == 0 else None)
        ax.set(xlabel=unit.capitalize(), ylabel="Training passages", title=f"Passage length in {unit}")
        ax.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "passage_lengths.png", dpi=150)
    plt.close(fig)


def render_report(audit: dict, report_dir: Path, counts: pd.DataFrame, lengths: pd.DataFrame) -> None:
    profiles = audit["tables"]
    structure = pd.DataFrame([
        {"file": name, "rows": profile["rows"], "columns": ", ".join(profile["columns"])}
        for name, profile in profiles.items()
    ])
    missing = pd.DataFrame([
        {
            "file": filename,
            "column": column,
            "nulls": profile["missing_values"][column],
            "whitespace only": profile["whitespace_only_values"][column],
            "dtype": profile["dtypes"][column],
        }
        for filename, profile in profiles.items()
        for column in profile["columns"]
    ])
    duplicate_columns = ["duplicate_rows_extra", "duplicate_id_extra", "duplicate_text_extra", "normalized_duplicate_text_extra"]
    duplicates = pd.DataFrame([
        {"file": name, **{column: profile.get(column, "n/a") for column in duplicate_columns}}
        for name, profile in profiles.items()
    ])
    validation = pd.DataFrame(audit["validation"]["folds"])
    if not validation.empty:
        validation = validation.drop(columns="validation_label_counts")
    checks = pd.DataFrame(audit["previous_observations"])
    validation_config = audit["validation"]["config"]
    length_columns = ["dataset", "unit", "count", "min", "25%", "50%", "75%", "max", "mean", "std"]
    sections = [
        "# Name That LLM: data audit",
        "Generated by `python -m src.audit`. No model has been trained and no data has been cleaned or dropped.",
        "## Verified structure", markdown_table(structure),
        "## Previously observed facts", markdown_table(checks),
        "These comparisons use the supplied observations as expectations; all actual values are computed from the files.",
        "## Missing values and data types", markdown_table(missing),
        "Empty CSV fields are null; literal strings such as `NA` are preserved. Whitespace-only strings are counted separately.",
        "## Duplicates", markdown_table(duplicates),
        "Duplicate counts above are extra occurrences beyond the first. JSON also records all involved rows. "
        "Normalized text uses Unicode NFKC, case folding, collapsed whitespace, and trimmed ends. Repeated placeholder model values in the sample submission are expected, not duplicate records.",
        f"Duplicate prompt/model pairs (extra): {audit['coverage']['duplicate_prompt_model_pairs_extra']}. "
        f"Exact passage groups with conflicting labels: {audit['duplicates']['exact_text_groups_with_multiple_labels']}. "
        f"Normalized passage groups with conflicting labels: {audit['duplicates']['normalized_text_groups_with_multiple_labels']}.",
        "Cross-file overlap: " + ", ".join(f"{key}={value}" for key, value in audit["overlap"].items()) + ".",
        "## Label counts", markdown_table(counts),
        "![Label counts](figures/label_counts.png)",
        "## Prompt/model coverage",
        f"{audit['coverage']['prompts']} prompts x {audit['coverage']['models']} models = "
        f"{audit['coverage']['possible_pairs']} possible pairs; {audit['coverage']['observed_pairs']} are present. "
        f"Prompts by distinct-model count: {audit['coverage']['prompts_by_distinct_model_count']}.",
        "Missing pairs: " + (", ".join(f"`{item['prompt_id']}` / `{item['model']}`" for item in audit["coverage"]["missing_pairs"]) or "none") + ".",
        "Full counts: [prompt/model matrix](prompt_model_coverage.csv), [per-prompt summary](prompt_coverage.csv).",
        "## Passage lengths", markdown_table(lengths[length_columns]),
        "Characters are Python Unicode code points. Words are whitespace-delimited units, not model tokens. "
        "Lines use Python `splitlines()`. These measurements are diagnostics only. "
        "See [per-passage lengths](passage_lengths.csv) and [lengths by model](text_length_by_model.csv).",
        "![Passage lengths](figures/passage_lengths.png)",
        "## Sample submission (read as Parquet)",
        "Read with `pandas.read_parquet(..., engine='pyarrow')`; Arrow schema:",
        "```text\n" + audit["sample_submission"]["arrow_schema"] + "\n```",
        markdown_table(pd.DataFrame(audit["sample_submission"]["preview"])),
        "Checks: " + ", ".join(f"{key}={value}" for key, value in audit["sample_submission"]["checks"].items()) + ".",
        "The sample contains format placeholders, not test labels or measured predictions.",
        "## Input roles and validation",
        "`text` is the only predictive input; `model` is the target, `id` is an output identifier, and "
        "`prompt_id` is used only to group validation. Balanced accuracy is the unweighted mean recall over labels. "
        "Use `src.validation.score_predictions` for later model evaluation; no performance score is computed in this step.",
        f"{validation_config['n_splits']} StratifiedGroupKFold splits "
        f"(shuffle={validation_config['shuffle']}, seed={validation_config['random_state'] if validation_config['shuffle'] else 'unused'}) hold out complete prompts. "
        "Both partitions must contain every label; every row is assigned exactly once and prompt overlap is checked.",
        markdown_table(validation) if not validation.empty else "Folds could not be created; see findings.",
        "Split metadata is in `artifacts/validation_folds.csv`; do not pass that table to a feature transformer. "
        "Fit any future vectorizer and feature selection only on each fold's training passages.",
        "## Findings and limitations",
        *[f"- **{finding['severity'].upper()}**: {finding['message']}" for finding in audit["findings"]],
        "## Provenance and reproducibility",
        f"Original ZIP SHA-256: `{audit['provenance']['archive_sha256']}`. "
        f"Archive unchanged: {audit['provenance']['archive_unchanged']}. Member CRCs were checked during extraction. "
        "Raw file sizes and SHA-256 hashes are in `artifacts/data_manifest.json`. Existing raw files must match the ZIP exactly.",
        "Python: `" + audit["environment"]["python"] + "`. Packages: "
        + ", ".join(f"`{name}=={version}`" for name, version in audit["environment"]["packages"].items()) + ".",
        "Machine-readable results: [data_audit.json](data_audit.json). The original `name-that-llm/` extraction is untouched.",
    ]
    (report_dir / "data_audit.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")


def run_audit(config_path: Path | None = None) -> dict:
    config = load_config(config_path)
    archive = PROJECT_ROOT / config["archive"]
    raw_dir = PROJECT_ROOT / config["raw_dir"]
    report_dir = PROJECT_ROOT / config["report_dir"]
    artifact_dir = PROJECT_ROOT / config["artifact_dir"]
    figure_dir = report_dir / "figures"
    for directory in (figure_dir, artifact_dir):
        directory.mkdir(parents=True, exist_ok=True)

    manifest = extract_archive(archive, raw_dir)
    train, test, sample = load_tables(raw_dir, config["schemas"])
    label_counts = train["model"].value_counts().sort_index()
    labels = label_counts.index.tolist()
    coverage = pd.crosstab(train["prompt_id"], train["model"]).reindex(columns=labels, fill_value=0)
    missing_pairs = [
        {"prompt_id": str(prompt), "model": str(model)}
        for prompt in coverage.index for model in coverage.columns if coverage.at[prompt, model] == 0
    ]
    prompt_summary = pd.DataFrame({
        "rows": coverage.sum(axis=1),
        "distinct_models": coverage.gt(0).sum(axis=1),
        "missing_models": coverage.eq(0).sum(axis=1),
    })
    counts_frame = label_counts.rename_axis("model").reset_index(name="rows")
    counts_frame["distinct_prompts"] = counts_frame["model"].map(train.groupby("model")["prompt_id"].nunique())

    profiles = {name: profile_table(table) for name, table in (
        ("train.csv", train), ("test.csv", test), ("sample_submission.parquet", sample)
    )}
    expected = config["previous_observations_to_verify"]
    actual_counts = {str(label): int(count) for label, count in label_counts.items()}
    expected_counts = {label: expected["rows_per_label_exceptions"].get(label, expected["default_rows_per_label"]) for label in labels}
    observations = [
        {"fact": "training rows", "expected": expected["training_rows"], "actual": len(train)},
        {"fact": "distinct labels", "expected": expected["labels"], "actual": len(labels)},
        {"fact": "distinct prompt IDs", "expected": expected["prompt_ids"], "actual": train["prompt_id"].nunique()},
        {"fact": "visible test rows", "expected": expected["visible_test_rows"], "actual": len(test)},
        {"fact": "label count pattern", "expected": str(expected_counts), "actual": str(actual_counts)},
    ]
    for observation in observations:
        observation["matches"] = observation["expected"] == observation["actual"]
    observations[-1]["expected"] = (
        f"{expected['default_rows_per_label']} per label; "
        + ", ".join(f"{label}: {count}" for label, count in expected["rows_per_label_exceptions"].items())
    )
    observations[-1]["actual"] = "; ".join(f"{count} rows: {sum(value == count for value in actual_counts.values())} labels" for count in sorted(set(actual_counts.values())))
    observations[-1]["matches"] = actual_counts == expected_counts and set(expected["rows_per_label_exceptions"]).issubset(labels)

    normalized_train = train["text"].dropna().map(normalize_text)
    normalized_test = test["text"].dropna().map(normalize_text)
    overlap = {
        "train_test_ids": len(set(train["id"].dropna()) & set(test["id"].dropna())),
        "train_test_exact_texts": len(set(train["text"].dropna()) & set(test["text"].dropna())),
        "train_test_normalized_texts": len(set(normalized_train) & set(normalized_test)),
    }
    exact_conflicts = train.groupby("text")["model"].nunique().gt(1).sum()
    normalized_conflicts = train.assign(normalized_text=train["text"].map(lambda value: normalize_text(value) if isinstance(value, str) else None)).groupby("normalized_text")["model"].nunique().gt(1).sum()
    sample_checks = {
        "columns_are_id_model": sample.columns.tolist() == ["id", "model"],
        "row_count_matches_test": len(sample) == len(test),
        "ids_match_test_in_order": "id" in sample and sample["id"].astype("string").reset_index(drop=True).equals(test["id"].reset_index(drop=True)),
        "ids_unique": "id" in sample and not sample["id"].duplicated().any(),
        "no_nulls": not sample.isna().any().any(),
        "model_placeholders_are_known_labels": "model" in sample and sample["model"].isin(labels).all(),
    }
    sample_checks = {name: bool(value) for name, value in sample_checks.items()}
    lengths = pd.concat([length_rows(train, "train"), length_rows(test, "test")], ignore_index=True)
    length_summary = summarize_lengths(lengths)
    findings = []

    def finding(severity: str, message: str) -> None:
        findings.append({"severity": severity, "message": message})

    for observation in observations:
        if not observation["matches"]:
            finding("warning", f"Previous observation differs: {observation['fact']} (actual: {observation['actual']}).")
    for filename, profile in profiles.items():
        if sum(profile["missing_values"].values()) or sum(profile["whitespace_only_values"].values()):
            finding("error", f"{filename} has null or whitespace-only values; inspect per-column counts.")
        if profile.get("duplicate_id_extra", 0):
            finding("error", f"{filename} has duplicate IDs.")
        if profile.get("duplicate_text_extra", 0) or profile.get("normalized_duplicate_text_extra", 0):
            finding("warning", f"{filename} has duplicate passages; review before modeling.")
    if missing_pairs:
        finding("warning", "Incomplete prompt/model grid: " + ", ".join(f"{pair['prompt_id']} / {pair['model']}" for pair in missing_pairs) + ". Keep the original data; do not synthesize the missing passage.")
    if (coverage > 1).any().any():
        finding("warning", "Repeated prompt/model pairs exist; review the coverage matrix.")
    if any(overlap.values()):
        finding("warning", f"Training/test overlap detected: {overlap}.")
    for name, passed in sample_checks.items():
        if not passed:
            severity = "warning" if name == "model_placeholders_are_known_labels" else "error"
            finding(severity, f"Sample submission check failed: {name}.")
    if exact_conflicts or normalized_conflicts:
        finding("warning", "Identical or normalized-identical passages have conflicting labels.")
    finding("warning", f"Only {len(test)} test passages are visible locally. They cannot establish generalization or reveal the hidden evaluation distribution.")
    finding("info", "Shared prompts require grouped validation. Random row splits can give misleading estimates of performance on new prompts.")
    finding("info", "This audit verifies local files only. Competition rules, hidden-test size, and submission runtime constraints have not been independently verified.")

    fold_summaries = []
    if not any(item["severity"] == "error" for item in findings):
        try:
            folds, fold_summaries = make_grouped_folds(train, config["validation"])
            folds.to_csv(artifact_dir / "validation_folds.csv", index=False)
        except ValueError as error:
            finding("error", f"Grouped validation could not be constructed: {error}")
    if not fold_summaries:
        # A failed audit must not leave successful split metadata from an older run.
        (artifact_dir / "validation_folds.csv").unlink(missing_ok=True)
    validation = {"config": config["validation"], "folds": fold_summaries, "model_trained": False}
    manifest["config_sha256"] = sha256(config_path or PROJECT_ROOT / "configs" / "audit.json")
    environment = {
        "python": platform.python_version(),
        "packages": {name: importlib.metadata.version(name) for name in (
            "numpy", "pandas", "scipy", "scikit-learn", "pyarrow", "joblib", "matplotlib"
        )},
    }
    audit = {
        "status": "error" if any(item["severity"] == "error" for item in findings) else "completed",
        "provenance": manifest,
        "environment": environment,
        "tables": profiles,
        "previous_observations": observations,
        "label_counts": actual_counts,
        "coverage": {
            "prompts": len(coverage), "models": len(labels),
            "possible_pairs": int(coverage.size), "observed_pairs": int(coverage.gt(0).sum().sum()),
            "missing_pairs": missing_pairs,
            "duplicate_prompt_model_pairs_extra": int(train.duplicated(["prompt_id", "model"]).sum()),
            "prompts_by_distinct_model_count": {str(count): int(prompts) for count, prompts in prompt_summary["distinct_models"].value_counts().sort_index().items()},
        },
        "duplicates": {
            "exact_text_groups_with_multiple_labels": int(exact_conflicts),
            "normalized_text_groups_with_multiple_labels": int(normalized_conflicts),
        },
        "overlap": overlap,
        "sample_submission": {
            "reader": "pandas.read_parquet(engine='pyarrow')",
            "arrow_schema": str(pq.ParquetFile(raw_dir / "sample_submission.parquet").schema_arrow),
            "preview": sample.head(10).astype(object).where(sample.head(10).notna(), None).to_dict(orient="records"),
            "checks": sample_checks,
        },
        "input_roles": config["roles"],
        "passage_lengths": length_summary.to_dict(orient="records"),
        "validation": validation,
        "findings": findings,
    }
    counts_frame.to_csv(report_dir / "label_counts.csv", index=False)
    coverage.to_csv(report_dir / "prompt_model_coverage.csv")
    prompt_summary.to_csv(report_dir / "prompt_coverage.csv")
    lengths.to_csv(report_dir / "passage_lengths.csv", index=False)
    length_summary.to_csv(report_dir / "text_length_summary.csv", index=False)
    lengths.loc[lengths["dataset"].eq("train")].groupby("model")[["characters", "words", "lines"]].agg(["count", "min", "median", "max", "mean", "std"]).to_csv(report_dir / "text_length_by_model.csv")
    make_figures(label_counts, lengths, figure_dir)
    write_json(artifact_dir / "data_manifest.json", manifest)
    write_json(artifact_dir / "validation_summary.json", validation)
    write_json(report_dir / "data_audit.json", audit)
    render_report(audit, report_dir, counts_frame, length_summary)
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None, help="JSON config; data paths are relative to the project root.")
    args = parser.parse_args()
    audit = run_audit(args.config)
    print(f"Audit {audit['status']}: {audit['tables']['train.csv']['rows']} train rows, "
          f"{len(audit['label_counts'])} labels, {audit['coverage']['prompts']} prompts, "
          f"{audit['tables']['test.csv']['rows']} visible test rows.")
    print("Report: reports/data_audit.md")
    for item in audit["findings"]:
        print(f"{item['severity'].upper()}: {item['message']}")
    if audit["status"] == "error":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
