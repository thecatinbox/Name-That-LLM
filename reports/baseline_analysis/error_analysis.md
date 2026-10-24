# Held-out baseline error analysis

**18 exact labels; 2,699 held-out passages.** Pooled balanced accuracy is **28.52%**; ordinary accuracy is 28.53%. All original baseline artifacts are unchanged. Each row has one held-out prediction. No test IDs, order or placeholder labels were used.

## Per-class recall and support

| model | rows | recall |
| --- | --- | --- |
| claude-fable-5 | 149 | 8.05% |
| claude-opus-4-6 | 150 | 34.00% |
| claude-opus-4-8 | 150 | 14.00% |
| claude-opus-5 | 150 | 60.67% |
| claude-sonnet-5 | 150 | 22.67% |
| gemini-3.1-pro-preview | 150 | 64.67% |
| gemini-3.6-flash | 150 | 36.00% |
| gemini-3.7-flash | 150 | 35.33% |
| gemini-3.8-flash | 150 | 26.67% |
| glm-5.3 | 150 | 12.00% |
| glm-5.3-flash | 150 | 9.33% |
| gpt-5.5 | 150 | 25.33% |
| gpt-5.6-luna | 150 | 25.33% |
| gpt-5.6-sol | 150 | 16.67% |
| gpt-5.6-terra | 150 | 17.33% |
| gpt-6-astra | 150 | 48.00% |
| kimi-k3 | 150 | 28.67% |
| qwen3.8-max | 150 | 28.67% |

## Most confused pairs

Ranked by combined error counts, with both directions shown; class supports are nearly equal.

| model_a | model_b | a_to_b | b_to_a | total_errors |
| --- | --- | --- | --- | --- |
| gemini-3.7-flash | gemini-3.8-flash | 35 | 46 | 81 |
| gemini-3.6-flash | gemini-3.7-flash | 33 | 31 | 64 |
| gpt-5.6-luna | gpt-5.6-terra | 24 | 28 | 52 |
| gpt-5.6-luna | gpt-5.6-sol | 17 | 34 | 51 |
| gemini-3.6-flash | gemini-3.8-flash | 23 | 27 | 50 |
| gemini-3.1-pro-preview | gemini-3.6-flash | 18 | 30 | 48 |
| gpt-5.6-luna | gpt-6-astra | 26 | 16 | 42 |
| claude-opus-5 | glm-5.3 | 11 | 30 | 41 |

### Are closely related models the main problem?

**915/1929 errors (47.43%) stay within the same name family**; 1014 cross families. The narrower Gemini-Flash, GPT-5.6, Claude-Opus and GLM-5.3 subgroups account for 434 errors (22.50%). Same-family errors are enriched versus 17.38% under uniform assignment to the other 17 labels. This comparator ignores prediction preferences and is not a significance test. Names are proxies, not verified genealogy.

| name_family | rows | exact_model_accuracy | same_family_errors | cross_family_errors |
| --- | --- | --- | --- | --- |
| claude | 749 | 27.90% | 232 | 308 |
| gemini | 600 | 40.67% | 309 | 47 |
| glm | 300 | 10.67% | 35 | 233 |
| gpt | 750 | 26.53% | 339 | 212 |
| kimi | 150 | 28.67% | 0 | 107 |
| qwen | 150 | 28.67% | 0 | 107 |

Gemini has 309/356 errors within family, but GLM has 233/268 outside it; `glm-5.3`→`claude-opus-5` occurs 30 times. Sibling confusion is important, not the sole problem.

## Row-normalized confusion matrix

Rows=true labels; columns=predictions; each row sums to one. Labels show percentages ≥5%; blank cells can be nonzero. [Unrounded CSV](confusion_matrix_normalized.csv).

![Row-normalized held-out confusion](confusion_matrix_normalized.png)

## Passage length

Words split on whitespace. Accuracy weights passages equally; balanced accuracy weights present classes equally.

| Words | n | Accuracy | Balanced accuracy | Classes | Min class n |
| --- | --- | --- | --- | --- | --- |
| <50 | 301 | 20.60% | 20.02% | 18 | 11 |
| 50-99 | 1021 | 24.49% | 24.30% | 18 | 45 |
| 100-149 | 619 | 30.69% | 31.11% | 18 | 23 |
| 150-199 | 444 | 32.43% | 31.73% | 18 | 16 |
| >=200 | 314 | 39.49% | 38.51% | 18 | 10 |

**All buckets contain all 18 classes.** `Min class n` is the smallest class support. The code reports absent classes explicitly and excludes their undefined recalls from bucket BA; such values would not be directly comparable with 18-class BA. Length is associated with performance; topic, label mix and prompt difficulty remain possible confounders.

## Variation across held-out prompts

Across 150 prompts, mean accuracy is 28.53%, median 27.78%, IQR 22.22%–33.33%, and population standard deviation 8.81 percentage points. The range is 5.56%–55.56%.

| prompt_id | fold | rows | correct | accuracy |
| --- | --- | --- | --- | --- |
| p066 | 2 | 18 | 1 | 5.56% |
| p021 | 2 | 18 | 2 | 11.11% |
| p028 | 1 | 18 | 2 | 11.11% |
| p000 | 1 | 18 | 10 | 55.56% |
| p044 | 0 | 18 | 9 | 50.00% |
| p001 | 0 | 18 | 8 | 44.44% |

Prompt accuracy equals BA because each represented class contributes one passage. Only `p002` lacks a class (`claude-fable-5`): n=17 versus n=18 elsewhere. One error moves a prompt score 5.6–5.9 points; variation combines difficulty, sampling noise and fold-model differences. [All prompts](held_out_prompts.csv).

## Selected held-out passages

Purposeful fold-0 cases, not a representative sample. Quotes show the first 18 words. Margins are top-two SVM score gaps, not calibrated probabilities. Full passages and selection rules: `artifacts/baseline_analysis/selected_examples.csv`.

- **ea87df425a56** — correct, largest top-two margin; 239 words. True **gemini-3.1-pro-preview** → predicted **gemini-3.1-pro-preview**; top-two margin 0.6431. “In the quiet sanctuary of the Zen aesthetic, the haiku exists as a profound paradox, a delicate vessel…” Largest displayed feature contributions toward the prediction versus the runner-up: `word__profound` (+0.046), `word__it is` (+0.041).

- **2071bc2bfd5d** — correct, shortest passage; 41 words. True **glm-5.3** → predicted **glm-5.3**; top-two margin 0.0295. “When wolves returned to Yellowstone, elk quit lingering along vulnerable streambanks, so willows and aspens rebounded. Beavers then…” Largest displayed feature contributions toward the prediction versus the runner-up: `word__then` (+0.029), `word__literally` (+0.028).

- **66243a2591c4** — incorrect, largest top-two margin; 45 words. True **gemini-3.7-flash** → predicted **gemini-3.1-pro-preview**; top-two margin 0.5511. “The bow gripped the string, releasing a rich, wooden ache that bloomed directly inside my chest. It was…” Largest displayed feature contributions toward the prediction versus the true class: `word__my` (+0.056), `word__heavy` (+0.056).

- **7bb098b90a5e** — incorrect, smallest top-two margin; 103 words. True **gpt-5.6-terra** → predicted **gpt-5.5**; top-two margin 0.0004. “Young Jupiter, swollen with gas and hungry gravity, rolled inward through the newborn solar system like a cosmic…” Largest displayed feature contributions toward the prediction versus the true class: `word__clean` (+0.024), `word__beyond the` (+0.023).

- **c6b77404d995** — incorrect, frequent confused pair; 81 words. True **gemini-3.7-flash** → predicted **gemini-3.8-flash**; top-two margin 0.3890. “Governed by an elementary rule across a simple row of binary cells, Rule 110 appears remarkably mundane at…” Largest displayed feature contributions toward the prediction versus the true class: `word__mundane` (+0.051), `word__collide` (+0.036).

The violin and Rule 110 errors show content cues favoring the wrong model. The correct 41-word GLM case shows short passages can succeed. In the tiny-margin Jupiter error, even the runner-up is wrong.

## Influential features from one unchanged fold

No fitted classifier had been saved. Fold 0 was reconstructed from its original 1,799 training passages and settings; all 900 held-out score rows match **bit for bit**. The recovered classifier is stored separately.

Selected positive one-vs-rest weights; `Class train n` counts training documents of that class containing the feature. Full positive/negative lists are saved separately.

| Model | Branch | Feature (repr) | Weight | Class train n |
| --- | --- | --- | --- | --- |
| claude-opus-4-6 | char | ' — ' | +0.667 | 23 |
| claude-sonnet-5 | char | "'s " | +0.605 | 69 |
| gpt-5.6-sol | char | '’s ' | +0.407 | 53 |
| gpt-5.6-luna | char | ' \\(' | +0.260 | 3 |
| gemini-3.7-flash | word | 'an' | +0.632 | 72 |
| gemini-3.8-flash | word | 'an' | +0.685 | 72 |
| gpt-5.6-luna | word | 'therefore' | +0.499 | 19 |
| claude-opus-4-8 | word | 'quietly' | +0.527 | 18 |
| gemini-3.1-pro-preview | word | 'biological' | +0.466 | 14 |
| gpt-5.5 | word | 'heat' | +0.409 | 10 |
| gpt-5.6-terra | word | 'like stars' | +0.350 | 3 |

Em-dash spacing, apostrophes, function words and connectives look stylistic; LaTeX delimiters may reflect task format. `biological`, `heat` and `like stars` look topical; `quietly` mixes style/content. `like stars` occurs in only three training documents. Shared `an` weights help explain weak sibling separation. These are hypotheses.

**Coefficients do not prove causality.** Scaling, correlated n-grams and regularization affect them. Displayed local contributions multiply actual TF-IDF values by coefficient differences; full sums plus intercepts reconstruct score gaps, not causal editing effects. Details: `artifacts/baseline_analysis/`.

## Prioritized next experiments (not run)

1. **Separate content from style:** character-only/word-only ablations, then a small branch of punctuation, function-word and length statistics with fold-local scaling. Topic terms and short-passage errors motivate this; check GLM/Fable and length buckets.
2. **Small linear sweep:** C=0.25 or 4, then word-branch weight 0.5 or 2, changing one factor at a time. Shared lexical cues and both tiny-/large-margin errors motivate testing regularization and branch balance.
3. **If needed, target siblings:** small linear rerankers for Gemini Flash and GPT-5.6. The top pairs support this, but avoid hard family gating: 1,014 errors cross families. Train fold-locally and judge global BA, not only pair accuracy.

Keep the saved folds and pooled 18-class BA. Compare paired changes by prompt with prompt-bootstrap uncertainty; keep selection small to limit validation overfitting. No proposed experiment was run.

Reproduce: `.\.venv\Scripts\python.exe -m src.analyze_baseline`. Machine-readable evidence: [analysis.json](analysis.json); source/support tables and charts are alongside this report. All baseline artifact hashes were checked before and after analysis.
