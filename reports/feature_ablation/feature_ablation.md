# Prompt-grouped feature ablation

## Fixed-fold feature ablation

All five candidates use the existing immutable GroupKFold-by-prompt assignments, the same labels, LinearSVC C=1.0, and text-only inputs. Character and word vocabularies/IDF, plus style scaling, are fitted on each training fold only. The existing baseline and retained-model predictions were reproduced exactly before proceeding.

| Feature set | Balanced accuracy | Fold 0 | Fold 1 | Fold 2 | Change vs char+word (pp) | Paired prompt CI 95% (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| char_word_style | 35.3748% | 37.78% | 33.44% | 34.90% | +6.8533 | [+5.37, +8.33] |
| char_tfidf | 29.1519% | 31.44% | 26.78% | 29.23% | +0.6304 | [-0.48, +1.74] |
| char_word_tfidf | 28.5215% | 30.00% | 26.67% | 28.90% | +0.0000 | reference |
| word_tfidf | 24.7800% | 25.11% | 23.78% | 25.45% | -3.7415 | [-5.04, -2.44] |
| style_only | 24.5578% | 26.78% | 22.78% | 24.11% | -3.9637 | [-6.00, -1.82] |

The existing baseline already uses character 3–5-grams and word 1–2-grams. The character-only row isolates that existing character signal; no new character range was introduced.

## Repeated nested grouped validation

Fixed-fold top two candidates: char_word_style, char_tfidf. For each outer training split, two inner prompt-grouped folds choose a candidate/C pair; the selected system is then scored on held-out prompts. The fixed character+word TF-IDF C=1.0 model is the paired reference.

| Repeat seed | Nested-selected system BA | Fixed char+word TF-IDF BA | Change (pp) |
| ---: | ---: | ---: | ---: |
| 42 | 34.7077% | 28.2617% | +6.4459 |
| 1729 | 35.0035% | 29.0776% | +5.9259 |
| 31415 | 33.6694% | 28.8546% | +4.8148 |

Inner-fold choices and outer scores by repeat/fold:

| Seed | Outer fold | Selected candidate | C | Mean inner BA | Held-out BA |
| ---: | ---: | --- | ---: | ---: | ---: |
| 42 | 0 | char_word_style | 1 | 29.62% | 35.11% |
| 42 | 1 | char_word_style | 0.5 | 32.89% | 32.22% |
| 42 | 2 | char_word_style | 2 | 31.83% | 36.80% |
| 1729 | 0 | char_word_style | 2 | 29.84% | 36.44% |
| 1729 | 1 | char_word_style | 2 | 31.62% | 35.44% |
| 1729 | 2 | char_word_style | 0.5 | 30.94% | 33.12% |
| 31415 | 0 | char_word_style | 1 | 31.23% | 34.44% |
| 31415 | 1 | char_word_style | 2 | 31.39% | 30.56% |
| 31415 | 2 | char_word_style | 0.5 | 29.83% | 36.00% |

Mean repeated nested balanced accuracy: 34.4602%; mean reference: 28.7313%; mean change: +5.7289 pp.
Paired whole-prompt bootstrap interval for the mean change: [+4.5565, +6.8889] pp.

## Per-class recall

| Label | Nested-selected mean recall | Fixed reference mean recall |
| --- | ---: | ---: |
| claude-fable-5 | 9.17% | 7.83% |
| claude-opus-4-6 | 50.67% | 28.89% |
| claude-opus-4-8 | 21.11% | 16.22% |
| claude-opus-5 | 54.67% | 59.56% |
| claude-sonnet-5 | 34.89% | 21.33% |
| gemini-3.1-pro-preview | 76.67% | 67.33% |
| gemini-3.6-flash | 36.00% | 40.22% |
| gemini-3.7-flash | 38.89% | 35.56% |
| gemini-3.8-flash | 30.89% | 26.67% |
| glm-5.3 | 19.78% | 12.00% |
| glm-5.3-flash | 13.33% | 10.67% |
| gpt-5.5 | 33.33% | 20.44% |
| gpt-5.6-luna | 30.00% | 25.56% |
| gpt-5.6-sol | 13.56% | 14.67% |
| gpt-5.6-terra | 22.00% | 24.00% |
| gpt-6-astra | 57.33% | 46.89% |
| kimi-k3 | 29.78% | 28.67% |
| qwen3.8-max | 48.22% | 30.67% |

## Interpretation and limitations

The repeated-stage shortlist was selected using the fixed-fold ablation, so the repeated results are a robustness check, not an untouched final test. Prompt groups are kept intact in all inner and outer splits. Only 150 prompts are available; repeated folds reuse those prompts and do not measure future-topic or future-model distribution shift. The nested selector's per-fold choices and inner scores are saved in `artifacts/feature_ablation/inner_selections.json`.

Balanced accuracy is the primary metric; the report also includes per-class recalls. The selected model and baseline artifacts remain unchanged. No Kaggle submission was made.

Reproduce with `.\.venv\Scripts\python.exe -m src.feature_ablation`.
