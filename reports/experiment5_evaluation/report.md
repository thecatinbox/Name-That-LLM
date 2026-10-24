# Experiment 5 evaluation framework

Three deterministic repeats of three-fold shuffled GroupKFold are used. Every prompt is wholly within one partition. Two deterministic inner GroupKFold assignments are persisted within each outer-training partition for future tuning. The current procedures are fixed and require no inner selection.

Only passage text is predictive. IDs, prompt IDs, fold numbers and labels are metadata.

## Repeated outer results

| Procedure | Repeat | Seed | Balanced accuracy | Ordinary accuracy |
| --- | ---: | ---: | ---: | ---: |
| `fixed_champion` | 0 | 42 | 33.337% | 33.346% |
| `fixed_champion` | 1 | 1729 | 33.596% | 33.605% |
| `fixed_champion` | 2 | 31415 | 34.152% | 34.161% |
| `fixed_champion` mean ± population SD | — | — | 33.695% ± 0.340% | 33.704% ± 0.340% |
| `char_style_no_word` | 0 | 42 | 33.412% | 33.420% |
| `char_style_no_word` | 1 | 1729 | 34.042% | 34.050% |
| `char_style_no_word` | 2 | 31415 | 33.856% | 33.864% |
| `char_style_no_word` mean ± population SD | — | — | 33.770% ± 0.264% | 33.778% ± 0.264% |

## Paired prompt comparison

`char_style_no_word` mean gain versus the fixed champion: **+0.079 pp**; 95% paired prompt interval **[-0.716, +0.877] pp**.

Promotion decision: **fixed_champion**. Candidate failed at least one frozen promotion rule; retain the fixed champion.

A bootstrap draw samples prompt IDs and carries every class row and all repeated predictions for each sampled prompt. Repeated folds and predictions are averaged within a draw, not treated as independent observations. The interval conditions on the fitted models and does not erase historical reuse of this dataset.

## Leakage and persistence checks

- All vectorizers, IDF values, style scaling and classifiers are fitted on outer-training passages only.
- Future hyperparameters, feature selection, calibration, checkpoints and ensemble weights must use only the persisted inner folds.
- Outer labels are used only after prediction for scoring and the predeclared promotion rule.
- Every row has one outer prediction per repeat; score columns use the exact fixed 18-label order and are finite.
- `outer_fold_assignments.parquet` and `inner_fold_assignments.parquet` persist IDs, prompts, labels, folds and seeds.

## Reproduce

```powershell
.\.venv\Scripts\python.exe -m src.nested_evaluation
```

The bounded candidate list and promotion rule are in `configs/experiment5_evaluation.json`. Editing that file changes its hash and defines a new protocol version; it must be frozen before another candidate run.
