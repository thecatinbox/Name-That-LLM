# Full-style comparison

This comparison reuses exact saved OOF artifacts on the same three prompt-grouped folds; no model was retrained. The full-style candidate is evaluated directly and is not disqualified for containing raw length features.

| Model | Balanced accuracy | Ordinary accuracy |
| --- | ---: | ---: |
| Full style | 37.116% | 37.125% |
| Current champion | 35.375% | 35.383% |

Full style changes balanced accuracy by **+1.741 pp**. Paired prompt 95% interval: **[+0.630, +2.814] pp**.

Fold changes: fold 0 +1.667 pp, fold 1 +1.889 pp, fold 2 +1.667 pp.

Complementary errors: {'corrects_champion': 131, 'breaks_champion': 84}.

## Per-class recall

| Class | Full style | Champion | Change |
| --- | ---: | ---: |
| `claude-fable-5` | 12.081% | 12.081% | +0.000 pp |
| `claude-opus-4-6` | 61.333% | 54.000% | +7.333 pp |
| `claude-opus-4-8` | 24.667% | 25.333% | -0.667 pp |
| `claude-opus-5` | 62.000% | 57.333% | +4.667 pp |
| `claude-sonnet-5` | 36.667% | 34.667% | +2.000 pp |
| `gemini-3.1-pro-preview` | 78.667% | 74.000% | +4.667 pp |
| `gemini-3.6-flash` | 37.333% | 37.333% | +0.000 pp |
| `gemini-3.7-flash` | 36.667% | 38.667% | -2.000 pp |
| `gemini-3.8-flash` | 30.667% | 33.333% | -2.667 pp |
| `glm-5.3` | 18.667% | 17.333% | +1.333 pp |
| `glm-5.3-flash` | 23.333% | 14.667% | +8.667 pp |
| `gpt-5.5` | 38.667% | 37.333% | +1.333 pp |
| `gpt-5.6-luna` | 30.000% | 30.000% | +0.000 pp |
| `gpt-5.6-sol` | 18.000% | 19.333% | -1.333 pp |
| `gpt-5.6-terra` | 19.333% | 15.333% | +4.000 pp |
| `gpt-6-astra` | 62.667% | 60.000% | +2.667 pp |
| `kimi-k3` | 30.667% | 30.667% | +0.000 pp |
| `qwen3.8-max` | 46.667% | 45.333% | +1.333 pp |

These folds were previously used during style development, so the result is development evidence rather than an independent estimate. The current champion and its notebook remain unchanged; no automatic replacement or submission occurred.
