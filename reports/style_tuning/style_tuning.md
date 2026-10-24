# Optional LinearSVC and style-weight tuning

This is an exploratory extension of the existing selected length-ablated style model. It reuses the saved three prompt-grouped folds, fits text/style transformations on each fold's training rows only, and leaves the saved model selection and baseline artifacts unchanged.

Reference pooled balanced accuracy: **35.3748%**. Fold scores: 37.7778%, 33.4444%, 34.9002%.
The retained model is **+6.8533 pp** versus the original TF-IDF baseline (28.5215%). The highest-scoring tuning candidate was `style_no_length_w1_C0.5` at 35.3378% (-0.0370 pp versus the retained model).

## Results

Gains and simultaneous 95% intervals are percentage points versus the selected model. Intervals use paired whole-prompt bootstrap draws within the original folds and Bonferroni adjustment across all 14 planned non-reference candidates.

| Variant | C | Style weight | Fold 0 BA | Fold 1 BA | Fold 2 BA | Pooled BA | Gain (pp) | Simultaneous 95% gain CI (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| style_no_length_w0.5_C0.25 | 0.25 | 0.5 | 37.00 | 32.56 | 33.45 | 34.34 | -1.04 | [-2.34, +0.30] |
| style_no_length_w0.5_C0.5 | 0.5 | 0.5 | 37.00 | 32.44 | 33.79 | 34.41 | -0.96 | [-2.30, +0.48] |
| style_no_length_w0.5_C1 | 1 | 0.5 | 36.44 | 32.56 | 33.90 | 34.30 | -1.07 | [-2.44, +0.33] |
| style_no_length_w0.5_C2 | 2 | 0.5 | 36.11 | 32.00 | 33.68 | 33.93 | -1.44 | [-2.86, +0.07] |
| style_no_length_w0.5_C4 | 4 | 0.5 | 36.11 | 32.00 | 33.68 | 33.93 | -1.44 | [-2.93, +0.19] |
| style_no_length_w1_C0.25 | 0.25 | 1 | 37.11 | 33.22 | 35.57 | 35.30 | -0.07 | [-1.22, +1.07] |
| style_no_length_w1_C0.5 | 0.5 | 1 | 37.44 | 33.22 | 35.34 | 35.34 | -0.04 | [-0.78, +0.67] |
| style_no_length_w1_C1 | 1 | 1 | 37.78 | 33.44 | 34.90 | 35.37 | +0.00 | reference reproduction |
| style_no_length_w1_C2 | 2 | 1 | 36.44 | 32.44 | 34.79 | 34.56 | -0.82 | [-1.52, -0.19] |
| style_no_length_w1_C4 | 4 | 1 | 36.44 | 32.44 | 34.23 | 34.37 | -1.00 | [-1.82, -0.22] |
| style_no_length_w1.5_C0.25 | 0.25 | 1.5 | 38.11 | 32.22 | 35.68 | 35.34 | -0.04 | [-1.59, +1.48] |
| style_no_length_w1.5_C0.5 | 0.5 | 1.5 | 37.11 | 32.67 | 35.23 | 35.00 | -0.37 | [-1.59, +0.81] |
| style_no_length_w1.5_C1 | 1 | 1.5 | 36.78 | 32.67 | 35.34 | 34.93 | -0.44 | [-1.44, +0.52] |
| style_no_length_w1.5_C2 | 2 | 1.5 | 36.78 | 32.44 | 34.90 | 34.71 | -0.67 | [-1.63, +0.26] |
| style_no_length_w1.5_C4 | 4 | 1.5 | 36.44 | 32.00 | 34.57 | 34.34 | -1.04 | [-2.04, -0.11] |

## Interpretation

**No candidate passed the retention checks.**

No grid candidate passed every prespecified comparison check; the saved best model remains unchanged.

The predeclared retention rule requires at least 0.50 pp pooled gain, improvement in at least 2 folds, a positive multiplicity-adjusted interval lower bound, and no solver warnings. All scores remain OOF estimates on the same folds used to compare hyperparameters; these intervals do not constitute independent confirmation.

The saved `selected_model.json`, existing style comparison, baseline outputs, and Kaggle notebook were not changed. No submission was made.

See `comparison.csv` for exact values and per-variant fold details. OOF predictions for successful non-reference candidates are in `artifacts/style_tuning/`.
