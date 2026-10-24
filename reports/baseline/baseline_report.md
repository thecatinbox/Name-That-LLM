# Three-fold GroupKFold baseline
Character and word TF-IDF in a FeatureUnion, followed by LinearSVC(C=1.0). Only passage text is predictive.

| Fold (zero-based) | Training rows | Validation rows | Validation prompts | Balanced accuracy |
| --- | ---: | ---: | ---: | ---: |
| 0 | 1799 | 900 | 50 | 30.0000% |
| 1 | 1799 | 900 | 50 | 26.6667% |
| 2 | 1800 | 899 | 50 | 28.8957% |

Fold mean: **28.5208%**; standard deviation (ddof=0): **1.3864%**.
Pooled OOF balanced accuracy: **28.5215%**.
Reference: approximately 28.60%; difference: -0.0785 percentage points. There is no material discrepancy under the configured 1-percentage-point threshold. The prior run's folds, solver seed and package versions were not supplied, so the exact source of the small difference cannot be determined.

## Per-class recall

| Exact model label | True support | Predicted support | OOF recall |
| --- | ---: | ---: | ---: |
| claude-fable-5 | 149 | 84 | 8.0537% |
| claude-opus-4-6 | 150 | 126 | 34.0000% |
| claude-opus-4-8 | 150 | 97 | 14.0000% |
| claude-opus-5 | 150 | 281 | 60.6667% |
| claude-sonnet-5 | 150 | 124 | 22.6667% |
| gemini-3.1-pro-preview | 150 | 212 | 64.6667% |
| gemini-3.6-flash | 150 | 166 | 36.0000% |
| gemini-3.7-flash | 150 | 180 | 35.3333% |
| gemini-3.8-flash | 150 | 153 | 26.6667% |
| glm-5.3 | 150 | 108 | 12.0000% |
| glm-5.3-flash | 150 | 101 | 9.3333% |
| gpt-5.5 | 150 | 144 | 25.3333% |
| gpt-5.6-luna | 150 | 189 | 25.3333% |
| gpt-5.6-sol | 150 | 109 | 16.6667% |
| gpt-5.6-terra | 150 | 133 | 17.3333% |
| gpt-6-astra | 150 | 204 | 48.0000% |
| kimi-k3 | 150 | 170 | 28.6667% |
| qwen3.8-max | 150 | 118 | 28.6667% |

## Validation and reproducibility checks

- All 2699 rows received exactly one held-out prediction; prediction counts range from 1 to 1.
- Prompt overlap is zero in every fold. All 18 exact labels occur in both partitions of every fold.
- A fresh pipeline is fitted separately in each fold. Vocabulary, document frequencies, IDF weights, feature selection by frequency, and classifier parameters use only the training passages.
- Three-fold GroupKFold uses shuffle=False. The original five-fold stratified audit assignments are separate.
- Shared folds are persisted in `artifacts/folds/groupkfold_3.csv`, validated by content hashes, and reused by ID. The run also saves `artifacts/baseline/fold_assignments.csv` in current row order.
- Shared assignment SHA-256: `42d14ed17c88e57a76d67420d4f799844b4d0d298355a704f53578a73df61b04`.
- Decision-score columns are the exact model labels in the saved `class_labels.json` order. Every score argmax matches the saved predicted label. These are raw SVM margins, not probabilities.
- Random seed is fixed, thread count is limited, and the full resolved pipeline parameters and package versions are saved.
- Solver warnings: 0.

## Confusion matrix

Rows are true labels; columns are predicted labels. Cell annotations are counts, while color is row-normalized.

![OOF confusion matrix](confusion_matrix.png)

## Saved outputs

`artifacts/baseline/` contains OOF predictions (CSV and Parquet), class-aligned decision scores (Parquet), metrics (JSON), per-class recall (CSV), count and normalized confusion matrices (CSV), configuration, full resolved parameters, exact labels, package versions, data/fold provenance, current-order fold assignments, output checksums, and a completed run status. No full-data model or test submission is fitted in this validation run.

Run from the project root:

```powershell
.\.venv\Scripts\python.exe -m src.baseline
```

To compare with a prior run, compare its saved fold hash and package versions first. GroupKFold's ordering of equally sized groups has changed across scikit-learn versions; different held-out prompts can materially change this small-data estimate. The reference has not been used to choose folds or tune the model.
