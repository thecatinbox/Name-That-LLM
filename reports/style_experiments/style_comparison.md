# Writing-style feature comparison

Reference: the best available validated TF-IDF configuration in this project, the saved character+word TF-IDF / LinearSVC(C=1) baseline. It was reproduced exactly on the existing three prompt-grouped folds; no other TF-IDF tuning result was substituted.

All models use text only, the same 18 labels, C=1 and seed 42. TF-IDF vocabularies/IDF and style MaxAbsScaler maxima are fitted only on each fold's training data. Reusing a fold's training-fitted text matrix across its candidates changes no preprocessing. Text, style and combined matrices remain CSR sparse.

## All results

BA=balanced accuracy. SD is across three folds with ddof=0; CI is paired whole-prompt bootstrap gain versus TF-IDF, adjusted for all eight candidates. Rates are percentages; gains are percentage points.

| Variant | Fold 0 BA | Fold 1 BA | Fold 2 BA | Pooled BA | Mean ± SD | Gain | Simultaneous 95% gain CI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| tfidf | 30.00 | 26.67 | 28.90 | 28.52 | 28.52 ± 1.39 | +0.00 | reference |
| style_full | 30.44 | 24.67 | 25.56 | 26.89 | 26.89 ± 2.54 | -1.63 | [-4.26, +0.96] |
| tfidf_style_full_w0.1 | 32.00 | 27.78 | 29.90 | 29.89 | 29.89 ± 1.72 | +1.37 | [+0.70, +2.11] |
| tfidf_style_full_w0.5 | 38.22 | 33.56 | 35.01 | 35.60 | 35.60 ± 1.95 | +7.07 | [+5.38, +8.78] |
| tfidf_style_full_w1 | 39.44 | 35.33 | 36.57 | 37.12 | 37.11 ± 1.72 | +8.59 | [+6.52, +10.67] |
| style_no_length | 26.78 | 22.78 | 24.11 | 24.56 | 24.56 ± 1.66 | -3.96 | [-7.00, -1.04] |
| tfidf_style_no_length_w0.1 | 31.44 | 27.78 | 29.78 | 29.67 | 29.67 ± 1.50 | +1.15 | [+0.52, +1.89] |
| tfidf_style_no_length_w0.5 | 36.44 | 32.56 | 33.90 | 34.30 | 34.30 ± 1.61 | +5.78 | [+4.12, +7.45] |
| tfidf_style_no_length_w1 | 37.78 | 33.44 | 34.90 | 35.37 | 35.37 ± 1.80 | +6.85 | [+4.78, +8.86] |

`full` includes log-transformed counts plus sentence-length mean/std. `no_length` removes all seven absolute/sentence-length features plus three inverse-layout rates. Style-only uses weight 1; the three combined weights were fixed in advance at 0.1, 0.5 and 1.0. No C or text-vectorizer tuning was done.

## Decision

**Selected: `tfidf_style_no_length_w1`. Retain style: True.** A length-ablated candidate passed every prespecified check; use it as the optional selected pipeline.

The rule was configured before running: gain ≥0.5 points, positive change in at least two folds, a strictly positive multiplicity-adjusted interval lower bound, no solver warnings, and a length-ablated candidate. Among eligible candidates, select the highest pooled BA.

The 10,000 bootstrap draws sample whole prompts with replacement within each original fold. Both models use the identical draw; recalls are pooled over all 18 classes. Bonferroni intervals cover the eight planned non-reference candidates. This is cautious OOF evidence conditional on fitted models, not independent confirmation or a retraining-uncertainty estimate.

## Failures, losses and trade-offs

Fit failures: 0. Solver warning messages: 0.
An initial incomplete run was stopped after finding a design failure: paragraph/word is exact inverse word count when every passage has one paragraph. The final ablation also removes sentence/word and newline/character rates. No interim result from that run was used for selection; the revision was motivated by this deterministic shortcut.
Models below TF-IDF: `style_full`, `style_no_length`.
- `style_full`: Raw length block included; diagnostic only under the conservative retention rule. Gain below the minimum percentage-point improvement. Too few folds improve over the reference. Multiplicity-adjusted prompt interval does not exclude zero improvement.
- `tfidf_style_full_w0.1`: Raw length block included; diagnostic only under the conservative retention rule.
- `tfidf_style_full_w0.5`: Raw length block included; diagnostic only under the conservative retention rule.
- `tfidf_style_full_w1`: Raw length block included; diagnostic only under the conservative retention rule.
- `style_no_length`: Gain below the minimum percentage-point improvement. Too few folds improve over the reference. Multiplicity-adjusted prompt interval does not exclude zero improvement.
Selected-model recall losses versus TF-IDF: claude-opus-5 -3.33 points; gpt-5.6-terra -2.00 points.
Largest gains: claude-opus-4-6 +20.00 points; qwen3.8-max +16.67 points; claude-sonnet-5 +12.00 points.

Features constant in all training folds (full block): `log1p_newline_count`, `log1p_paragraph_count`, `markdown_fence_line_ratio`, `markdown_heading_line_ratio`, `markdown_inline_backtick_rate`, `markdown_link_per_word`, `markdown_list_line_ratio`, `markdown_quote_line_ratio`, `newlines_per_character`. Constant layout/Markdown indicators cannot distinguish these examples.

## Feature definitions and limitations

33 full / 23 ablated features: log1p character, regex-word, approximate sentence, paragraph and newline counts; sentence word-length mean/std; normalized sentence/paragraph/newline rates; mean token length; punctuation/quote/dash/apostrophe rates; uppercase/digit ratios; Markdown heading/list/quote/fence, backtick/emphasis/link indicators; casefolded type-token ratio.

Sentence segmentation is approximate: terminal punctuation followed by whitespace and newlines split segments; abbreviations, dialogue and markup can be mis-segmented. Punctuation rates divide by characters, uppercase by alphabetic characters, layout indicators by nonempty lines, and lexical ratios by regex-token count. Empty/missing strings and zero denominators are safe. Apostrophe rates overlap quotation counts intentionally.

Count totals are log-transformed; MaxAbsScaler learns column maxima on training rows only and preserves sparsity. Held-out values can exceed 1. The length ablation is conservative, also removing sentence-length summaries and the inverse-layout ratios. Retained rates/type-token ratio may still correlate with length; it does not prove immunity to length or topic shortcuts.

## Reproduce and inspect

```powershell
.\.venv\Scripts\python.exe -m src.style_experiments
```

Configuration: `configs/style_experiments.json`. Each variant saves OOF labels, 18 class-aligned score columns, metrics, per-class recall and fit warnings in `artifacts/style_experiments/`. The shared fold file, package/source hashes, fitted fold-scaler details, comparison intervals and `selected_model.json` are also saved. The original baseline artifacts are unchanged. No test IDs, ordering or placeholder labels are used.
