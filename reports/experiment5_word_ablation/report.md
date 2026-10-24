# Direct word-block ablation on experiment5 folds

A was fitted on the persisted outer folds. Compatible B and C predictions were reused after checking data, fold, configuration and class alignment. No tuning or submission-model change was performed.

| Procedure | Mean balanced accuracy (SD) | Mean accuracy (SD) | Total fit time | Feature dimensions by fold |
| --- | ---: | ---: | ---: | --- |
| `A_char_only` | 28.918% (0.194%) | 28.924% (0.194%) | 76.6s | [80000] |
| `B_char_style` | 33.770% (0.264%) | 33.778% (0.264%) | 93.8s | [80023] |
| `C_char_word_style` | 33.695% (0.340%) | 33.704% (0.340%) | 98.7s | [114018, 114024, 114025, 114101, 114105, 114144, 114443, 114586, 114628] |

### Per-repeat scores

| Procedure | Repeat | Balanced accuracy | Ordinary accuracy |
| --- | ---: | ---: | ---: |
| `A_char_only` | 0 | 29.189% | 29.196% |
| `A_char_only` | 1 | 28.745% | 28.751% |
| `A_char_only` | 2 | 28.819% | 28.825% |
| `B_char_style` | 0 | 33.412% | 33.420% |
| `B_char_style` | 1 | 34.042% | 34.050% |
| `B_char_style` | 2 | 33.856% | 33.864% |
| `C_char_word_style` | 0 | 33.337% | 33.346% |
| `C_char_word_style` | 1 | 33.596% | 33.605% |
| `C_char_word_style` | 2 | 34.152% | 34.161% |

## Paired comparisons from champion C

- `A_char_only`: balanced-accuracy changes -4.148, -4.852, -5.334 pp (mean -4.778); accuracy changes -4.150, -4.854, -5.335 pp. Paired prompt 95% interval [-6.013, -3.519] pp.
- `B_char_style`: balanced-accuracy changes +0.075, +0.446, -0.297 pp (mean +0.075); accuracy changes +0.074, +0.445, -0.296 pp. Paired prompt 95% interval [-0.728, +0.877] pp.

## Mean per-class recall changes from champion C

Positive values favor the candidate; values are percentage points averaged over the three repeats.

| True class | A: char only | B: char + style |
| --- | ---: | ---: |
| `claude-fable-5` | +0.447 | +2.013 |
| `claude-opus-4-6` | -16.667 | +0.889 |
| `claude-opus-4-8` | -2.889 | +1.556 |
| `claude-opus-5` | +8.667 | +1.333 |
| `claude-sonnet-5` | -15.333 | +0.444 |
| `gemini-3.1-pro-preview` | -11.333 | -2.000 |
| `gemini-3.6-flash` | +0.444 | -2.222 |
| `gemini-3.7-flash` | +3.556 | +6.000 |
| `gemini-3.8-flash` | -3.556 | -0.222 |
| `glm-5.3` | -2.000 | +1.333 |
| `glm-5.3-flash` | -2.444 | +0.444 |
| `gpt-5.5` | -11.556 | -0.889 |
| `gpt-5.6-luna` | -0.889 | -0.222 |
| `gpt-5.6-sol` | +2.222 | +1.778 |
| `gpt-5.6-terra` | +0.444 | -3.333 |
| `gpt-6-astra` | -12.444 | -2.000 |
| `kimi-k3` | -7.111 | -2.889 |
| `qwen3.8-max` | -15.556 | -0.667 |

## Passage-level flips

- `A_char_only` corrects 562 and breaks 949 held-out passage/repeat predictions relative to C.
- `B_char_style` corrects 397 and breaks 391 held-out passage/repeat predictions relative to C.

Every flip—with ID, prompt ID, true label, both predictions, repeat and passage text—is in `artifacts/experiment5_word_ablation/passage_corrections_and_breaks.parquet`.

The bootstrap samples whole prompts and carries all rows and repeat predictions belonging to each sampled prompt. Repeats are averaged within each draw, not treated as independent. Intervals condition on the fitted models and do not remove historical reuse of this dataset.

A weak word-only model would not establish that word features are harmful; this report bases that question on the direct B-versus-C comparison. B's tiny mean advantage is inconsistent across repeats and its interval includes meaningful gains and losses, so the direct comparison does not resolve either benefit or harm from the word block.

Runtime values for B/C come from their compatible experiment5 run; A was timed now. Feature dimensions are actual fold-local vocabulary sizes. The 23 style columns are added to B/C.

The comparison is diagnostic and does not automatically replace the selected Kaggle model.
