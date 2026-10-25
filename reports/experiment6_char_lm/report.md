# Experiment 6: class-specific character language models

Each exact source label has its own recursive interpolated Witten-Bell character model. The unigram base uses fixed add-1/2 smoothing. Unknown characters, five start markers, and one end marker are explicit; the end marker is included in mean character log-likelihood. Original case, punctuation, spaces and Unicode are preserved.

Only maximum contexts 3 and 5 were compared. Each outer partition selected between them using its two prompt-grouped inner folds; outer labels were scored once after selection.

## Results

| Repeat | Balanced accuracy | Ordinary accuracy |
| ---: | ---: | ---: |
| 0 | 22.893% | 22.897% |
| 1 | 23.042% | 23.046% |
| 2 | 23.708% | 23.712% |
| **Mean (population SD)** | **23.214% (0.354%)** | **23.218% (0.355%)** |

Fixed champion mean balanced accuracy: **33.695%**. Paired mean difference: **-10.474 pp**, prompt-bootstrap 95% interval **[-11.875, -9.072] pp**.

Selected context counts: `{'3': 6, '5': 3}`. Complementary events across repeats: `{'breaks_champion': 1642, 'corrects_champion': 793}`.

## Per-class recall

| Class | Character LM | Change from champion |
| --- | ---: | ---: |
| `claude-fable-5` | 12.081% | +1.790 pp |
| `claude-opus-4-6` | 25.333% | -21.333 pp |
| `claude-opus-4-8` | 21.556% | +0.444 pp |
| `claude-opus-5` | 33.111% | -18.889 pp |
| `claude-sonnet-5` | 22.000% | -13.778 pp |
| `gemini-3.1-pro-preview` | 36.000% | -40.444 pp |
| `gemini-3.6-flash` | 27.778% | -8.667 pp |
| `gemini-3.7-flash` | 46.222% | +11.556 pp |
| `gemini-3.8-flash` | 24.000% | -8.000 pp |
| `glm-5.3` | 14.889% | -4.000 pp |
| `glm-5.3-flash` | 17.333% | +5.111 pp |
| `gpt-5.5` | 19.556% | -14.000 pp |
| `gpt-5.6-luna` | 24.889% | -3.556 pp |
| `gpt-5.6-sol` | 23.556% | +8.667 pp |
| `gpt-5.6-terra` | 15.778% | -4.667 pp |
| `gpt-6-astra` | 19.111% | -37.778 pp |
| `kimi-k3` | 18.222% | -10.444 pp |
| `qwen3.8-max` | 16.444% | -30.667 pp |

The interval samples prompts and carries every class row and repeated prediction for each prompt. It conditions on fitted models and does not remove historical reuse of this dataset. Repeated measurements are not independent.

## CPU benchmark and runtime

The pre-run benchmark scored 100 real passages against all 18 models in 11.40s (6287 passage characters/s). The complete nested evaluation took 1322.5s in measured fit+score time.

## Decision

This was a bounded diagnostic. The existing champion and Kaggle workflow were not modified automatically. Per-class recall changes, all 18 aligned log-likelihood columns, and every corrected/broken passage are saved in the artifact directory.
