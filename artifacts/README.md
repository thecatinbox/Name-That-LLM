The audit writes `data_manifest.json` (archive and raw-file SHA-256 hashes),
`validation_folds.csv` (IDs, prompt groups, labels, fold assignments), and
`validation_summary.json` (per-fold checks). These are audit metadata, not features.
No model is trained by the audit command.

The baseline command uses `folds/groupkfold_3.csv` plus its JSON provenance as the
shared, immutable three-fold GroupKFold assignment. Its run-specific predictions,
scores, metrics, configuration, versions, hashes and completion status are saved
under `baseline/`. The five audit folds above are separate from these three folds.
