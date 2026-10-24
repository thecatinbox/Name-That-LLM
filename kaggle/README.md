# Name That LLM: offline submission notebook

Upload **`name_that_llm.ipynb`**. It is self-contained: no project files, pretrained
models, extra datasets, package installers or downloads are required at runtime.
It uses Kaggle's preinstalled NumPy, pandas, SciPy, scikit-learn, PyArrow and
threadpoolctl, and prints their versions.

The notebook packages the **retained** classical model: character/word TF-IDF plus
the 23-feature length-ablated style block, weight 1.0, MaxAbsScaler and
LinearSVC(C=1). The higher-scoring length-inclusive candidate was excluded by the
previous conservative selection rule. Training uses all of `train.csv`; only
`text` is predictive. Sentence segmentation in the style block is approximate.

## Run on Kaggle

1. Create a Python notebook and import/upload `name_that_llm.ipynb`.
2. Accept the competition rules, then use **Add Input** to attach the **Name That
   LLM competition data**. Confirm these files exist:
   `/kaggle/input/competitions/name-that-llm/train.csv` and `test.csv`.
3. In session settings, set **Internet off** and **Accelerator none** (CPU).
   Leave the notebook's default paths unchanged. No installation cells are needed.
4. Choose **Save Version → Save & Run All**. Wait for a successful complete run.
5. Check `/kaggle/working/submission.parquet` and `run_validation.json` in the
   saved version's outputs. The Parquet file must have exactly `id, model`.
6. From the saved notebook's **Output** section, choose the competition submission
   action for `submission.parquet` and confirm it yourself. Follow any
   competition-specific notebook/template instructions shown by Kaggle.

Kaggle documents [adding inputs and saving complete notebook runs](https://www.kaggle.com/docs/notebooks)
and [submitting from notebook outputs](https://www.kaggle.com/docs/competitions).
This project does not upload or submit anything on your behalf.

## Local smoke test

From the project root, with the existing local environment:

```powershell
.\.venv\Scripts\python.exe tools/smoke_kaggle_notebook.py --data-dir data/raw --output-dir artifacts/kaggle_smoke --stress-rows 4000
```

The notebook also accepts `NAME_THAT_LLM_DATA_DIR` and
`NAME_THAT_LLM_OUTPUT_DIR` environment-variable path overrides. They default to
the Kaggle paths above. The smoke runner executes the exact notebook cells,
blocks network connections, removes project import paths, and saves an executed
copy plus `smoke_report.json`. The upload notebook stays clean and unexecuted.

It fits the full training data once, validates the supplied three-row test output,
then reuses that model for 4,000 synthetic rows made by repeating visible texts
with fresh IDs (including `000000000000`, `NA` and `null`). This checks batching,
ID preservation and capacity; it is **not** hidden-test data or an accuracy test.
The runner records measured local fit/predict times. No Kaggle runtime or score
has been measured. One bounded sparse fit and 256-row prediction batches provide
substantial runtime headroom versus nine hours for this dataset size.

Completed local test: full training **12.02 s**, visible three-row prediction/write
**0.08 s**, synthetic 4,000-row prediction/write **6.64 s**, total smoke execution
**21.96 s** including imports. All submission checks passed in both cases with
network calls blocked and project import paths removed. Details are in
`artifacts/kaggle_smoke/smoke_report.json`; these are local capacity measurements.

Every submission is checked before writing and after Parquet read-back: row count,
unique string IDs, exact ID coverage/order, no nulls, exactly two columns, and
membership in the 18 embedded allowed labels. There is no assumption that the
test file has three rows; it processes every row. Sample-submission placeholders
and IDs are not used to infer labels.

To regenerate the frozen notebook after an intentional project-model update:

```powershell
.\.venv\Scripts\python.exe -m src.package_kaggle
```

Run the smoke test again after regenerating. `package_manifest.json` records the
selected configuration and source/notebook hashes.
