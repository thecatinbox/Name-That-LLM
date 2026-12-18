# Name That LLM

Python project for classifying a passage into one of 18 LLM labels. The evaluation
metric is **balanced accuracy** (mean recall over labels). The project extracts
and audits the supplied data, and runs a character/word TF-IDF + LinearSVC baseline
with fixed three-fold GroupKFold validation.

## Run

Use Python 3.11 or newer (this project was run with Python 3.12). From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.audit
.\.venv\Scripts\python.exe -m src.baseline
```

The local `.venv` has already been created and the audit run in this workspace.
If Windows resolves `python` to a nonworking Microsoft Store alias, use the full
path to an installed Python executable to create the environment. Once created,
the `.venv\Scripts\python.exe` commands above do not depend on that alias.

On macOS/Linux, use `python3 -m venv .venv` and `.venv/bin/python` in place of
`.\.venv\Scripts\python.exe`. `requirements-lock.txt` records the exact installed
versions from the verified run; install it instead of `requirements.txt` to reuse
those versions. The dependency set contains pandas, NumPy, SciPy, scikit-learn,
PyArrow, joblib, Matplotlib, and their supporting dependencies.

## Structure

```text
name-that-llm.zip             Original archive, preserved byte for byte
data/raw/                    Exact extracted train/test/sample files; Git-ignored
src/data.py                  Archive integrity, safe extraction, table loading, input roles
src/audit.py                 Audit CLI and reproducible Markdown/JSON/CSV/PNG reports
src/validation.py            Prompt-grouped folds and balanced-accuracy scorer
src/folds.py                 Persist and reuse the baseline's three GroupKFold splits
src/baseline.py              Fold-local TF-IDF/SVM training and OOF evaluation
configs/audit.json           Paths, roles, validation settings, previous observations
configs/baseline.json        Exact labels, features, classifier and evaluation settings
notebooks/01_data_audit.ipynb Read and explore the generated audit
artifacts/                   Data hashes and checked validation fold metadata
reports/data_audit.md        Human-readable audit and charts
reports/data_audit.json      Machine-readable audit
reports/baseline/            Baseline report and OOF confusion matrix plot
artifacts/baseline/          OOF predictions/scores, metrics, versions and configuration
artifacts/folds/             Immutable, shared three-fold assignment and provenance
tests/                       Archive integrity, feature roles, grouping, metric checks
requirements.txt             Direct dependency constraints
requirements-lock.txt        Exact installed environment
```

The existing `name-that-llm/` directory is untouched. The audit reads the original
ZIP and extracts into `data/raw/`. On reruns it reuses identical raw files and
refuses to overwrite conflicting files. It checks member CRCs and records SHA-256
hashes for the archive, each raw file, and the configuration. Unexpected archive
members, including traversal paths and duplicate entries, are rejected.

## Audit outputs

Open [the data audit](reports/data_audit.md) for the verified counts, schemas,
missing values, duplicate checks, prompt/model coverage, Parquet sample submission,
passage lengths, findings, and validation checks. CSV summaries and figures live
alongside it. Character lengths count Unicode code points; word lengths split on
whitespace and are not LLM token counts. The audit does not clean, drop, or impute
any rows. Previous observations in the config are checked against the data rather
than used to determine the data's shape.

`sample_submission.parquet` is read with `pandas.read_parquet(engine="pyarrow")`.
Its IDs, order, row count, and target column are checked against the test table;
its model entries are format placeholders.

## Input and validation contract

- **Predictive input:** `text` only. `training_inputs(train).X` and
  `prediction_text(test)` return a text Series, never a table of IDs or groups.
- **Target:** `model`.
- **Output identifier:** `id`; preserve it when writing future predictions.
- **Validation grouping only:** `prompt_id`. All passages from a prompt must stay
  in the same fold. Test data does not contain this column.

The audit creates five deterministic `StratifiedGroupKFold` assignments using seed
42 in `artifacts/validation_folds.csv`. It verifies no prompt crosses a split,
every row is assigned once, and both partitions contain every label. That CSV is
split metadata, not predictive input. Later models should fit vectorizers and
feature selectors inside each training fold. Score predictions using
`src.validation.score_predictions`, which calls scikit-learn's
`balanced_accuracy_score`. These five audit folds are separate from the baseline's
three-fold GroupKFold assignment described below.

## Reproducible baseline

Run from the project root:

```powershell
.\.venv\Scripts\python.exe -m src.baseline
```

The optional `--config configs/baseline.json` argument names the saved configuration.
The default pipeline uses a `FeatureUnion` of character TF-IDF (3–5 grams,
`min_df=3`, at most 80,000 features, case preserved) and word TF-IDF (1–2 grams,
`min_df=2`, at most 40,000 features, lowercase), both with sublinear term frequency,
followed by `LinearSVC(C=1.0)`. Each TF-IDF branch uses its own L2 normalization;
there is no extra union scaling. A fresh pipeline is fitted only on the training
texts in each fold. The solver seed is 42 and numerical-library threads are
limited to one. All effective defaults are recorded with the outputs.

The baseline uses **three-fold GroupKFold, grouped by `prompt_id`, shuffle=False**.
It saves `artifacts/folds/groupkfold_3.csv` and accompanying JSON provenance once.
Subsequent experiments reuse that file by ID, even after row reordering; changed
source content, tampered folds, or mismatched labels/settings cause an error.
This keeps folds stable across scikit-learn versions, whose tie ordering for
equally sized groups can differ. Preserve both shared fold files when moving the
project. Use an explicitly different assignment path when intentionally starting
a different validation scheme; the CLI enforces three unshuffled group folds.

The [baseline report](reports/baseline/baseline_report.md) contains per-fold,
mean/std, and pooled out-of-fold balanced accuracy, per-class recall, the confusion
matrix, and comparison with the approximately 28.60% reference. Standard deviation
uses `ddof=0` by default. The reference does not affect fitting, folds or predictions.

Outputs in `artifacts/baseline/`:

- `fold_assignments.csv`: `row_index` (zero-based current CSV order), `id`,
  `prompt_id`, `model`, `fold` (zero-based). This is metadata, never model input.
- `oof_predictions.csv` and `.parquet`: metadata, exact true/predicted model labels,
  correctness, and the held-out prediction count, which must equal one for every row.
- `oof_decision_scores.parquet`: `row_index`, `id`, `fold`, then 18 columns named
  with the exact model labels in `class_labels.json` order. These are raw SVM
  decision margins, not probabilities. Every row's argmax is checked against its prediction.
- `metrics.json`, `per_class_recall.csv`, `confusion_matrix.csv`, and
  `confusion_matrix_normalized.csv`: counts use true labels as rows and predicted
  labels as columns; both axes follow the saved label order.
- `config.json`, `resolved_pipeline_parameters.json`, `package_versions.json`,
  `class_labels.json`, `provenance.json`, and `output_manifest.json`: full
  configuration/defaults, versions, source-data and assignment hashes, and output checksums.
- `run_status.json`: only `status=completed` with matching output-manifest hashes
  identifies a successful run; failed reruns must not be treated as current results.

No final model or competition submission is fitted by this validation command.
The baseline never uses either `id` or `prompt_id` as a predictive feature.

## Held-out error analysis

```powershell
.\.venv\Scripts\python.exe -m src.analyze_baseline
```

Read [the error analysis](reports/baseline_analysis/error_analysis.md) for per-class
recall/support, bidirectional confusion pairs, row-normalized confusion, passage
length buckets, held-out examples, prompt variability, feature interpretation and
prioritized experiments. Supporting CSVs, plots and JSON are in
`reports/baseline_analysis/`.

The analysis verifies saved artifact hashes and joins only labeled training data
to its OOF predictions. It leaves the baseline artifacts and configuration intact.
Because the baseline did not save fitted models, it reconstructs **original fold
0 only**, using its original training rows/settings, and requires bitwise-identical
held-out decision scores before inspecting coefficients. That recovered model,
positive/negative coefficient lists, feature document support, full selected
examples and local score-gap contributions are saved separately in
`artifacts/baseline_analysis/`.

Length buckets use whitespace word counts. Bucket balanced accuracy averages only
over true classes present; absent classes are explicitly listed and empty buckets
have undefined accuracy. All five current buckets contain all 18 classes.
Model-name families are descriptive proxies, not verified training genealogy.
Coefficients and local contributions describe associations, not causal effects.
No proposed experiment or test-label inference is performed by this command.

## Optional writing-style experiment

```powershell
.\.venv\Scripts\python.exe -m src.style_experiments
```

This compares the existing best validated TF-IDF model, style alone, and TF-IDF
plus style on the exact same three saved folds. Combined block weights are limited
to **0.1, 0.5 and 1.0**; neither the vectorizers nor LinearSVC(C=1) are retuned.
Both full and conservative length-ablated style blocks are evaluated.

`src.style_features.StyleFeatures` is a cloneable sklearn transformer with
`get_feature_names_out()`. It produces CSR matrices containing log-transformed
counts, sentence/word statistics, punctuation/layout rates, uppercase/digit ratios,
Markdown indicators and casefolded type-token ratio. Sentence segmentation is
approximate, not linguistic parsing. Empty/missing strings and zero denominators
are safe. Word counts use Unicode regex tokens; these differ from the audit's
whitespace words and from model tokens.

`make_style_block()` combines extraction with `MaxAbsScaler`, whose maxima are
learned only from the fold's training examples. Sparse text matrices are never
densified. Absolute count totals use log1p; rates use documented character, word,
letter or line denominators. Scaling validation values does not refit the scaler.

The full block has 33 features. `include_raw_lengths=False` removes seven
absolute/sentence-length summaries and three inverse layout-count ratios, leaving
23 features. In particular, paragraph count divided by word count is an exact
inverse-length shortcut in this one-paragraph dataset. Type-token ratio and other
retained rates can still correlate with length; this ablation does not establish
length independence.

The [comparison report](reports/style_experiments/style_comparison.md) includes
every candidate, failures, losses, fold scores, pooled balanced accuracy and paired
whole-prompt uncertainty intervals. Config is in `configs/style_experiments.json`;
OOF predictions, class-aligned scores, per-class recall, scaler parameters, package
versions, provenance and selection are in `artifacts/style_experiments/`.

The retention rule is fixed before running: gain ≥0.5 percentage points, improvement
in at least two folds, positive 95% interval lower bound after correction across
all eight candidates, no solver warnings, and a length-ablated model. Ten thousand
bootstrap draws sample whole prompts within the original folds. Intervals are
conditional on fitted OOF models, not an independent evaluation of a tuned model.
If no candidate qualifies, style stays disabled in `selected_model.json` and the
TF-IDF reference remains selected. The original baseline artifacts/configuration
are preserved in either case.

Use the optional sklearn pipeline directly:

```python
from src.style_features import build_style_pipeline

pipeline = build_style_pipeline(
    baseline_config,
    include_tfidf=True,
    include_raw_lengths=False,
    style_weight=0.5,  # Use the weight in selected_model.json after comparison.
)
# Within each fold only:
pipeline.fit(training_text, training_labels)
predictions = pipeline.predict(validation_text)
```

To apply the saved retention decision and selected weight automatically:

```python
from src.selected_model import load_selected_pipeline

pipeline = load_selected_pipeline()  # Returns a fresh, unfitted pipeline.
pipeline.fit(training_text, training_labels)  # Training partition only.
```

The current selected model is **TF-IDF + length-ablated style, weight 1.0**:
35.3748% pooled balanced accuracy versus 28.5215% for TF-IDF alone. Its paired
gain is +6.8533 percentage points; the multiplicity-adjusted prompt interval is
[+4.7791, +8.8575]. Style alone underperformed; full length-inclusive style combined
with TF-IDF scored 37.1156% but was excluded from conservative retention. See the
report for the complete grid, per-class losses and uncertainty limitations.

### Optional LinearSVC/style-weight tuning

```powershell
.\.venv\Scripts\python.exe -m src.style_tuning
```

This separately tests a predeclared 3-weight × 5-`C` grid around the existing
length-ablated style model. It verifies that the weight-1, `C=1` reproduction
matches the saved best OOF predictions, reuses the exact shared prompt-grouped
folds, and fits vectorizers and style scaling on training rows only. The paired
whole-prompt bootstrap adjusts for all 14 non-reference candidates.

Results are saved under `artifacts/style_tuning/` and `reports/style_tuning/`.
This is exploratory tuning on the existing folds, not an independent evaluation;
even a candidate passing the conservative comparison rule does **not** replace
`selected_model.json` automatically. The current best model and its artifacts
remain unchanged unless a later explicit decision promotes a candidate. No
Kaggle submission is made.

### Optional nested SetFit experiment

This experiment compares the existing classical pipeline with a compact
sentence-embedding model using nested prompt-grouped validation. It selects
classical style weight/C and SetFit learning rate using only inner folds, then
reports predictions from three outer held-out folds, with two inner folds per
outer training split. The pinned checkpoint revision, fixed label order, CPU
training budget, and candidate grids are predeclared in
`configs/nested_setfit.json`.

Install the optional CPU-only stack in the existing environment:

```powershell
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.7.1+cpu"
.\.venv\Scripts\python.exe -m pip install -r requirements-setfit.txt
```

Then run:

```powershell
.\.venv\Scripts\python.exe -m src.nested_setfit
```

The first run downloads the pinned `sentence-transformers/all-MiniLM-L6-v2`
checkpoint to the local Hugging Face cache. Text and model weights are not
uploaded. Outer-fold predictions, fold/class recalls, inner selections, paired
prompt-bootstrap interval, and provenance are written to
`artifacts/nested_setfit/` and `reports/nested_setfit/`. The earlier 35.37% OOF
result is shown for context only because it was used in prior model selection;
the nested classical comparator is the like-for-like outer-fold reference.
This optional experiment does not alter the selected model or Kaggle notebook.

Pass a one-dimensional sequence of text strings. IDs and prompt groups remain
metadata; the transformer rejects multi-column input tables.

## Branch guide

This repository keeps experiments isolated on branches so results and artifacts are easy to compare. The README on every branch includes the same map; **"this branch"** below describes the additional work on that branch.

| Branch | What is different |
| --- | --- |
| [`main`](https://github.com/thecatinbox/Name-That-LLM/tree/main) | Baseline audit, TF-IDF/SVM validation, error analysis, writing-style comparison, and Kaggle notebook. |
| [`experiment1`](https://github.com/thecatinbox/Name-That-LLM/tree/experiment1) | Bounded character n-gram and enhanced-style feature experiment. |
| [`experiment2`](https://github.com/thecatinbox/Name-That-LLM/tree/experiment2) | LinearSVC/style-weight tuning grid for the retained style model. |
| [`experiment3`](https://github.com/thecatinbox/Name-That-LLM/tree/experiment3) | Experiment2 tuning plus nested prompt-grouped SetFit/embedding comparison. |
| [`experiment4`](https://github.com/thecatinbox/Name-That-LLM/tree/experiment4) | Prompt-grouped feature ablations and repeated nested robustness checks. |
| [`experiment5`](https://github.com/thecatinbox/Name-That-LLM/tree/experiment5) | Repeated nested evaluation, word-feature comparisons, pinned RoBERTa, and resumable GPU packaging. |
| [`experiment6`](https://github.com/thecatinbox/Name-That-LLM/tree/experiment6) | Repeated nested evaluation and class-specific character-language-model experiments. |

### What this README/branch does differently

**`experiment3`:** Adds experiment2-style tuning plus a nested prompt-grouped SetFit/embedding experiment; it does not change the classical selected model.

## Offline Kaggle notebook

Upload [kaggle/name_that_llm.ipynb](kaggle/name_that_llm.ipynb); follow the short
[upload/run/submit guide](kaggle/README.md). The notebook embeds the retained model,
fits the full training set, batches arbitrary-size test data, writes
`/kaggle/working/submission.parquet`, and validates its Parquet read-back and exact
string-ID alignment. It installs or downloads nothing and imports no workspace code.

The exact notebook cells passed a local network-blocked smoke test on the supplied
data and a synthetic 4,000-row load test. See `artifacts/kaggle_smoke/smoke_report.json`.
No Kaggle submission or hidden-test evaluation has been performed.

The three visible test examples cannot establish generalization or reveal the
hidden evaluation distribution. Competition rules and runtime limits still need
to be checked before a competition submission.

## Checks and configuration

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m src.audit --config configs/audit.json
```

Paths inside the JSON configuration resolve against the project root. Input roles
are enforced in code. The notebook reads the CLI outputs; open it in Kaggle or an
existing Jupyter environment. A notebook server is not required for the audit CLI.
No neural-network dependencies are included.
#
