# Character and enhanced-style experiment

All results are held-out prompt-grouped balanced accuracy; training accuracy was not used.

Primary candidate: `best_text_enhanced_style_no_length_w1`; final selection: **`unchanged_current_best`**.
Primary gain versus the unchanged current model: -1.483 points; folds improved: 0/3.
One-time secondary gain: +0.037 points.

Candidate did not pass every prespecified primary/secondary consistency check; preserve the current model.

Character ranges were evaluated with the existing word branch, min_df/caps/C fixed. Only the primary winner received one lowercase comparison.
Enhanced style reuses the existing transformer and adds maximum approximate sentence length, question/exclamation and distinct quote rates, contractions, five fixed function-word categories, and Unicode bullets. No phrases were selected from validation labels.
Sentence segmentation is approximate. MaxAbsScaler, TF-IDF vocabularies and IDF are fitted inside each fold; all fused matrices remain sparse.
The raw-length ablation is required for selection. Opening/closing branches are tested once only when fusion first gains at least 0.5 points over best text.
Peak memory is Python-allocation memory from tracemalloc and understates native sparse-library memory.

See `primary_comparison.csv`, `secondary_comparison.csv`, and `per_class_recall.csv`; all OOF predictions/scores and metrics are under `artifacts/feature_upgrade/`.
