# RoBERTa-base nested experiment

## Status

The experiment is implemented, pinned, and smoke-tested, but the bounded outer-fold run was **not executed** in this environment. PyTorch is CPU-only (`2.7.1+cpu`), CUDA and MPS are unavailable, and `nvidia-smi` is absent. The full protocol is deliberately CUDA-gated rather than silently running an impractical 45 fine-tuning jobs on CPU or substituting a different encoder.

## Backbone and protocol

- Backbone: `FacebookAI/roberta-base`
- Immutable revision: `e2da8e2f811d1448a5b465c236feacd80ffbac7b`
- Recorded license: MIT
- Head: standard `RobertaForSequenceClassification`, 18 outputs, existing checkpoint dropout
- Input: the original text string without case folding or text cleanup
- Maximum length: 512
- Optimizer: AdamW, weight decay 0.01
- Learning rates: exactly 1e-5 and 2e-5
- Maximum epochs: 10
- Per-device batch 4, accumulation 4, effective batch 16
- Fixed initial seed: 202607

For each persisted outer partition, both persisted prompt-grouped inner folds select the learning rate and epoch by mean inner balanced accuracy. Ties prefer fewer epochs and then the lower learning rate. Every inner model and the outer refit starts from the original pinned pretrained checkpoint. Outer labels are evaluated once and never drive stopping or selection.

## Token-length audit

All 2,699 training passages were tokenized offline with the pinned tokenizer. No passage is truncated at 512 tokens.

| Statistic | Tokens |
| --- | ---: |
| Minimum | 47 |
| Median | 132 |
| 90th percentile | 264 |
| 95th percentile | 287 |
| 99th percentile | 319 |
| Maximum | 387 |
| Rows truncated | 0 (0.0%) |

## Smoke test

The offline CPU smoke test used two passages from each of all 18 labels. It verified a finite cross-entropy loss, finite nonzero gradients, an optimizer update, checkpoint save/reload, 36-by-18 inference output, finite probabilities, row sums of one, and a fixed label mapping. Initial loss was 2.9193 and gradient norm was 4.2440. These are execution checks, not validation results.

## Full-run outputs

When run on a suitable CUDA host, the script writes aligned outer predictions and probabilities, inner selection records, all inner and outer training curves, per-class recall, runtime and peak GPU memory per outer fit, nine outer checkpoints, diagnostics, and the paired prompt-bootstrap comparison with the fixed classical champion.

Because the full experiment has not run, there is no transformer outer balanced accuracy, per-class comparison, or evidence about underfitting/overfitting yet. No claim is made that RoBERTa improves on the champion.

## Commands

```powershell
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
.\.venv\Scripts\python.exe -m src.roberta_experiment --analyze-lengths
.\.venv\Scripts\python.exe -m src.roberta_experiment --smoke-test
.\.venv\Scripts\python.exe -m src.roberta_experiment --run-full
```

The full command requires the pinned snapshot at `assets/models/roberta-base-e2da8e2f` and a CUDA GPU with at least 8 GiB. The model asset is intentionally ignored by Git; attach or copy that exact directory to another host.
