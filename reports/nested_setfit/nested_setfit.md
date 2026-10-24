# Nested prompt-grouped SetFit experiment

Each row is predicted once by a model whose parameters were selected only within that row's outer-training prompts. All transforms and model fitting remain within the corresponding training split.

## Pooled outer-fold balanced accuracy

| Model | Balanced accuracy | Change vs nested classical (pp) |
| --- | ---: | ---: |
| Nested-tuned classical TF-IDF + style | 34.1524% | reference |
| Nested-tuned SetFit | 13.7432% | -20.4091 |

SetFit gain paired whole-prompt bootstrap interval vs nested classical: [-22.2638, -18.4852] pp.
Previous selected-model development OOF balanced accuracy was 35.3748%; SetFit's descriptive difference is -21.6316 pp. That earlier value is not an independent estimate because it was used for model selection.

## Outer folds and per-class recall

| Outer fold | Classical BA | SetFit BA | Selected SetFit learning rate |
| ---: | ---: | ---: | ---: |
| 0 | 35.5556% | 13.2222% | 2e-05 |
| 1 | 31.3333% | 13.3333% | 2e-05 |
| 2 | 35.5737% | 14.6712% | 2e-05 |

| Label | Nested classical recall | SetFit recall |
| --- | ---: | ---: |
| claude-fable-5 | 11.41% | 6.71% |
| claude-opus-4-6 | 50.67% | 10.00% |
| claude-opus-4-8 | 22.67% | 10.00% |
| claude-opus-5 | 51.33% | 38.00% |
| claude-sonnet-5 | 38.00% | 6.67% |
| gemini-3.1-pro-preview | 76.00% | 20.00% |
| gemini-3.6-flash | 35.33% | 19.33% |
| gemini-3.7-flash | 40.00% | 30.67% |
| gemini-3.8-flash | 26.67% | 22.00% |
| glm-5.3 | 19.33% | 10.00% |
| glm-5.3-flash | 16.67% | 2.67% |
| gpt-5.5 | 34.00% | 7.33% |
| gpt-5.6-luna | 26.67% | 7.33% |
| gpt-5.6-sol | 14.00% | 3.33% |
| gpt-5.6-terra | 17.33% | 13.33% |
| gpt-6-astra | 56.67% | 18.00% |
| kimi-k3 | 32.67% | 18.00% |
| qwen3.8-max | 45.33% | 4.00% |

## Protocol and limitations

Outer validation uses 3-fold StratifiedGroupKFold; prompt_id groups held out once; inner selection uses 2-fold StratifiedGroupKFold within each outer training partition. Both keep prompt_id groups intact. Inner balanced accuracy selects classical (style weight, C) and SetFit learning rate independently per outer fold. The SetFit candidate uses the pinned compact all-MiniLM-L6-v2 checkpoint, CPU execution, fixed label IDs, one epoch, and the configured small step budget.

The bootstrap resamples whole prompts within outer folds and is paired between the two nested systems. Only three outer folds are available; intervals remain uncertain and do not test future-domain shift. The selected model's earlier 35.37% OOF score is shown for context only and is not a second independent comparator.

The existing baseline, selected model, and Kaggle notebook remain unchanged. This experiment does not create a competition submission.
