"""Build the self-contained offline Kaggle notebook from validated project code."""

import ast
import inspect
import json
from pathlib import Path
import pprint

from .baseline import build_pipeline
from .data import PROJECT_ROOT, sha256
from .style_features import build_style_pipeline


def code_cell(source: str, identifier: str, tags=()) -> dict:
    return {"cell_type": "code", "id": identifier, "execution_count": None,
            "metadata": {"tags": list(tags)}, "outputs": [], "source": source.strip() + "\n"}


def markdown_cell(source: str, identifier: str) -> dict:
    return {"cell_type": "markdown", "id": identifier, "metadata": {}, "source": source.strip() + "\n"}


def build_notebook(*, full_style: bool = False) -> Path:
    selection_path = PROJECT_ROOT / "artifacts" / "style_experiments" / "selected_model.json"
    decision = json.loads(selection_path.read_text(encoding="utf-8"))
    status = json.loads((selection_path.parent / "run_status.json").read_text(encoding="utf-8"))
    if status["status"] != "completed" or decision["selected_variant"] != status["selected_variant"]:
        raise ValueError("Package only a completed, matching selection.")
    if not decision["retain_style"] or decision["selected_pipeline_options"]["include_raw_lengths"]:
        raise ValueError("The retained notebook source configuration changed.")
    if not any(item["variant"] == decision["selected_variant"] and item["eligible"] for item in decision["candidates"]):
        raise ValueError("Selected model did not pass retention.")
    baseline = decision["base_model_config"]
    model_config = {key: baseline[key] for key in ("class_labels", "features", "classifier", "random_state", "threads")}
    validation_source = selection_path
    if full_style:
        validation_source = selection_path.parent / "tfidf_style_full_w1" / "metrics.json"
        validation = json.loads(validation_source.read_text(encoding="utf-8"))
        options = validation["variant"]
        expected = {"name": "tfidf_style_full_w1", "tfidf": True, "style": True,
                    "include_raw_lengths": True, "style_weight": 1.0}
        if validation["status"] != "completed" or options != expected or validation["class_labels"] != model_config["class_labels"]:
            raise ValueError("The saved full-style validation artifact is incomplete or incompatible.")
        selected_variant = options["name"]
        feature_description = "33 writing-style features including raw count and sentence-length features"
        style_note = "The full block includes absolute counts, approximate sentence-length summaries, and inverse layout-count ratios. Sentence segmentation is approximate; no linguistic model is downloaded."
    else:
        options = decision["selected_pipeline_options"]
        selected_variant = decision["selected_variant"]
        feature_description = "23 length-ablated writing-style features"
        style_note = "The selected block excludes absolute counts, sentence-length summaries and inverse layout-count ratios. Sentence segmentation is approximate; no linguistic model is downloaded."
    style_options = {"include_tfidf": options["tfidf"], "include_raw_lengths": options["include_raw_lengths"], "style_weight": options["style_weight"]}

    # Freeze the already-tested transformer verbatim. Exclude its project-dependent
    # factory, then embed that factory with its one local import removed below.
    style_path = PROJECT_ROOT / "src" / "style_features.py"
    style_source = style_path.read_text(encoding="utf-8")
    tree = ast.parse(style_source)
    factory_node = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "build_style_pipeline")
    transformer_source = "\n".join(style_source.splitlines()[:factory_node.lineno - 1])
    factory = inspect.getsource(build_style_pipeline)
    local_import = "    from .baseline import build_pipeline\n"
    if factory.count(local_import) != 1:
        raise ValueError("Unexpected style factory; inspect embedding before packaging.")
    factory = factory.replace(local_import, "")
    factory_source = inspect.getsource(build_pipeline) + "\n\n" + factory
    factory_source += "\n\nMODEL_CONFIG = " + pprint.pformat(model_config, width=100, sort_dicts=False)
    factory_source += "\nSTYLE_OPTIONS = " + repr(style_options)
    factory_source += "\nALLOWED_LABELS = tuple(MODEL_CONFIG['class_labels'])\n"
    factory_source += "\nif len(ALLOWED_LABELS) != 18 or len(set(ALLOWED_LABELS)) != 18:\n    raise ValueError('Exactly 18 distinct allowed labels are required.')\n"

    settings = r'''
import os
from pathlib import Path
import importlib.metadata
import json
import time
import warnings

# Leave these environment variables unset on Kaggle. They are local smoke overrides.
DATA_DIR = Path(os.environ.get("NAME_THAT_LLM_DATA_DIR", "/kaggle/input/competitions/name-that-llm/"))
OUTPUT_DIR = Path(os.environ.get("NAME_THAT_LLM_OUTPUT_DIR", "/kaggle/working/"))
SUBMISSION_PATH = OUTPUT_DIR / "submission.parquet"
BATCH_SIZE = 256
THREADS = 1
RANDOM_SEED = 42

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(variable, str(THREADS))

import numpy as np
import pandas as pd
import pyarrow as pa
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.exceptions import ConvergenceWarning
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

np.random.seed(RANDOM_SEED)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PACKAGE_VERSIONS = {name: importlib.metadata.version(name) for name in (
    "numpy", "pandas", "scipy", "scikit-learn", "pyarrow", "threadpoolctl"
)}
print("Preinstalled package versions:", PACKAGE_VERSIONS)
print("Input:", DATA_DIR)
print("Output:", SUBMISSION_PATH)
'''

    io_source = r'''
def read_string_csv(path):
    # Preserve leading zeros and literal IDs such as NA/null. Only empty fields are null.
    return pd.read_csv(path, dtype="string", keep_default_na=False, na_values=[""])


def validate_test_input(test):
    if not {"id", "text"}.issubset(test.columns):
        raise ValueError("test.csv must contain id and text.")
    if test["id"].isna().any() or test["id"].str.strip().eq("").any():
        raise ValueError("Test IDs cannot be null or blank.")
    if not test["id"].map(lambda value: isinstance(value, str)).all():
        raise ValueError("Read test IDs as strings; never coerce them through numbers.")
    if not test["id"].is_unique:
        raise ValueError("Test IDs must be unique; duplicate IDs cannot be silently dropped.")


def validate_submission(submission, test):
    validate_test_input(test)
    if submission.columns.tolist() != ["id", "model"]:
        raise ValueError("Submission must have exactly the ordered columns id and model.")
    if len(submission) != len(test):
        raise ValueError("Submission row count does not equal test row count.")
    if submission.isna().any().any():
        raise ValueError("Submission contains null values.")
    if not submission["id"].map(lambda value: isinstance(value, str)).all():
        raise ValueError("Output IDs must be strings.")
    if not submission["id"].is_unique:
        raise ValueError("An output ID appears more than once.")
    if set(submission["id"]) != set(test["id"]):
        raise ValueError("Output IDs do not cover every test ID exactly once.")
    # Stronger than set equality: preserve every ID byte-for-character and its input order.
    if submission["id"].tolist() != test["id"].tolist():
        raise ValueError("Output IDs do not exactly match input IDs in order.")
    if not submission["model"].isin(ALLOWED_LABELS).all():
        raise ValueError("Submission contains a prediction outside the 18 exact allowed labels.")
    return True


def fit_full_model(train):
    if not {"id", "text", "model"}.issubset(train.columns):
        raise ValueError("train.csv must contain id, text and model.")
    if train["model"].isna().any() or set(train["model"]) != set(ALLOWED_LABELS):
        raise ValueError("Training targets must contain all 18 exact allowed model labels.")
    if train["id"].isna().any() or not train["id"].is_unique:
        raise ValueError("Training IDs must be non-null and unique.")
    pipeline = build_style_pipeline(MODEL_CONFIG, **STYLE_OPTIONS)
    # Only passage text enters either feature block. All learned preprocessing uses train only.
    training_text = train["text"].fillna("")
    with threadpool_limits(limits=THREADS), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        pipeline.fit(training_text, train["model"])
    if set(pipeline.named_steps["classifier"].classes_) != set(ALLOWED_LABELS):
        raise ValueError("The fitted classifier has an unexpected label set.")
    return pipeline


def predict_submission(pipeline, test, output_path, batch_size=BATCH_SIZE):
    validate_test_input(test)
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    predictions = np.empty(len(test), dtype=object)
    text = test["text"].fillna("")
    with threadpool_limits(limits=THREADS):
        for start in range(0, len(test), batch_size):
            stop = min(start + batch_size, len(test))
            predictions[start:stop] = pipeline.predict(text.iloc[start:stop])
    submission = pd.DataFrame({
        "id": pd.Series(test["id"].tolist(), dtype="string"),
        "model": pd.Series(predictions, dtype="string"),
    }, columns=["id", "model"])
    validate_submission(submission, test)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.stem + ".tmp.parquet")
    submission.to_parquet(temporary, engine="pyarrow", index=False)
    validate_submission(pd.read_parquet(temporary, engine="pyarrow"), test)
    temporary.replace(output_path)
    reloaded = pd.read_parquet(output_path, engine="pyarrow")
    validate_submission(reloaded, test)
    arrow_schema = pa.parquet.read_schema(output_path)
    if not (pa.types.is_string(arrow_schema.field("id").type) or pa.types.is_large_string(arrow_schema.field("id").type)):
        raise ValueError("Parquet id field must have an Arrow string type.")
    return reloaded
'''
    # Use the public parquet module explicitly rather than assuming pyarrow exposes it.
    settings = settings.replace("import pyarrow as pa\n", "import pyarrow as pa\nimport pyarrow.parquet as pq\n")
    io_source = io_source.replace("pa.parquet.read_schema", "pq.read_schema")
    training = r'''
RUN_STARTED = time.perf_counter()
train = read_string_csv(DATA_DIR / "train.csv")
test = read_string_csv(DATA_DIR / "test.csv")
validate_test_input(test)
print(f"Training rows: {len(train):,}; test rows: {len(test):,}; exact labels: {len(ALLOWED_LABELS)}")
fit_started = time.perf_counter()
model = fit_full_model(train)
FIT_SECONDS = time.perf_counter() - fit_started
print(f"Full-data model fitted in {FIT_SECONDS:.2f} seconds.")
'''
    prediction = r'''
prediction_started = time.perf_counter()
submission = predict_submission(model, test, SUBMISSION_PATH)
PREDICT_WRITE_SECONDS = time.perf_counter() - prediction_started
RUN_SECONDS = time.perf_counter() - RUN_STARTED
validation_summary = {
    "training_rows": len(train), "test_rows": len(test), "submission_rows": len(submission),
    "columns": submission.columns.tolist(), "ids_unique": bool(submission["id"].is_unique),
    "ids_are_strings": bool(submission["id"].map(lambda value: isinstance(value, str)).all()),
    "ids_match_input_exactly_in_order": submission["id"].tolist() == test["id"].tolist(),
    "null_values": int(submission.isna().sum().sum()),
    "all_predictions_allowed": bool(submission["model"].isin(ALLOWED_LABELS).all()),
    "parquet_read_back_passed": True,
    "fit_seconds": FIT_SECONDS, "prediction_and_write_seconds": PREDICT_WRITE_SECONDS,
    "total_seconds": RUN_SECONDS, "batch_size": BATCH_SIZE,
    "package_versions": PACKAGE_VERSIONS,
}
(OUTPUT_DIR / "run_validation.json").write_text(json.dumps(validation_summary, indent=2) + "\n", encoding="utf-8")
print(json.dumps(validation_summary, indent=2))
print("Validated submission written to:", SUBMISSION_PATH)
print("No Kaggle submission or hidden-test evaluation was performed by this notebook.")
'''

    notebook = {
        "cells": [
            markdown_cell(f"""# Name That LLM — offline classical submission

Packaged pipeline: character + word TF-IDF, {feature_description},
training-fitted MaxAbsScaler, and LinearSVC(C=1), style weight 1.0.
This notebook contains all custom code and all 18 exact labels. It requires only
Kaggle's preinstalled NumPy, pandas, SciPy, scikit-learn, PyArrow and threadpoolctl.
There are no downloads, package installers, external models or workspace imports.

Attach the competition data, set **Internet off** and **Accelerator none**, then
Save Version → Save & Run All. The default output is
`/kaggle/working/submission.parquet`. No submission is made automatically.

The code predicts the actual number of test rows in batches; it makes no three-row
assumption and does not read sample-submission labels. IDs and prompt_id are never
predictive inputs. No Kaggle score or hidden-test performance is claimed.
""", "overview"),
            code_cell(settings, "settings-and-imports", ["configuration"]),
            markdown_cell(f"""## Frozen writing-style transformer

This is the validated project's transformer embedded directly. {style_note}
""", "style-notes"),
            code_cell(transformer_source, "embedded-style", ["definitions"]),
            code_cell(factory_source, "embedded-model", ["definitions"]),
            code_cell(io_source, "submission-validation", ["definitions"]),
            markdown_cell("""## Fit once on the full training data

The two TF-IDF vocabularies, IDF weights, style scaling and classifier are fitted
only on `train.csv`. There is no cross-validation or tuning in the submission run.
""", "training-notes"),
            code_cell(training, "full-training", ["train"]),
            markdown_cell("""## Predict, write Parquet and read it back

Batching bounds the test transformation's memory use, including for approximately
4,000 hidden passages. Every output ID must match its input string in order.
""", "prediction-notes"),
            code_cell(prediction, "predict-and-validate", ["predict"]),
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "kaggle": {"accelerator": "none", "isGpuEnabled": False, "isInternetEnabled": False,
                       "language": "python", "sourceType": "notebook"},
        },
        "nbformat": 4, "nbformat_minor": 5,
    }
    # Verify there are no residual local imports or syntax/magic dependencies.
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse(cell["source"])
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.level or (node.module or "").split(".")[0] == "src"):
                raise ValueError("Notebook still imports a local project module.")
        compile(cell["source"], "<kaggle-notebook>", "exec")
    package_dir = PROJECT_ROOT / "kaggle"
    package_dir.mkdir(exist_ok=True)
    path = package_dir / ("name_that_llm_full_style.ipynb" if full_style else "name_that_llm.ipynb")
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "selected_variant": selected_variant, "style_options": style_options,
        "notebook_sha256": sha256(path), "validation_source": validation_source.relative_to(PROJECT_ROOT).as_posix(),
        "validation_source_sha256": sha256(validation_source),
        "source_sha256": {name: sha256(PROJECT_ROOT / name) for name in (
            "src/style_features.py", "src/baseline.py", "src/package_kaggle.py"
        )},
        "runtime_project_imports": False, "runtime_installation_or_downloads": False,
        "default_data_dir": "/kaggle/input/competitions/name-that-llm/",
        "default_submission_path": "/kaggle/working/submission.parquet",
    }
    if full_style:
        comparison_path = PROJECT_ROOT / "artifacts" / "full_style_comparison" / "comparison.json"
        comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
        manifest["comparison_artifact"] = comparison_path.relative_to(PROJECT_ROOT).as_posix()
        manifest["comparison_artifact_sha256"] = sha256(comparison_path)
        manifest["development_balanced_accuracy"] = comparison["candidate_balanced_accuracy"]
        manifest["current_champion_development_balanced_accuracy"] = comparison["champion_balanced_accuracy"]
        manifest["automatic_champion_replacement"] = False
    manifest_path = package_dir / ("package_manifest_full_style.json" if full_style else "package_manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Built {path}")
    return path


if __name__ == "__main__":
    build_notebook()
