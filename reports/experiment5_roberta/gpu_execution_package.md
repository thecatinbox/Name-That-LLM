# Resumable GPU execution package

## Fixed reference

The fixed champion's `repeated_oof_predictions.parquet` contains 8,097 rows: one held-out prediction for each of 2,699 passages in each of three deterministic prompt-grouped repeats. It joins exactly to all 8,097 rows in `outer_fold_assignments.parquet`. Recomputing metrics from those labels produces balanced accuracies 33.3368%, 33.5963%, and 34.1524%; their arithmetic mean is **33.6952%**, displayed as 33.70%. Ordinary accuracies are 33.3457%, 33.6050%, and 34.1608%.

The earlier **35.3748%** was the same character+word TF-IDF plus 23-feature length-ablated style pipeline on the original, single three-fold development split. That split was involved in choosing the style configuration. The 33.70% result re-evaluates the already-fixed champion over three shuffled grouped repeats, so it is the appropriate same-protocol reference for RoBERTa. Neither estimate is an untouched external test score.

## Package and Linux environment

The archive `artifacts/experiment5_roberta_gpu_package.tar` contains source, frozen configuration, training data, persisted inner/outer partitions, exact label order, champion predictions/metrics, verifier, and the pinned RoBERTa assets. It does not contain the Windows virtual environment.

On a Linux CUDA host, extract and create a fresh environment:

```bash
tar -xf experiment5_roberta_gpu_package.tar
cd name-that-llm-roberta-gpu
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Choose the CUDA wheel matching the host driver. Example for CUDA 12.6:
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements-gpu.txt
python -m pip check
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python tools/verify_roberta_gpu_package.py
```

Inspect `nvidia-smi` and confirm `python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda, torch.cuda.get_device_name(0))"` before execution. Dependency versions were selected for Python 3.12 and Transformers 4.52.4; no Windows environment or binary wheel is copied.

## Staged execution

```bash
python -m src.roberta_experiment --smoke-test
python -m src.roberta_gpu_runner --gpu-diagnostics
python -m src.roberta_gpu_runner --benchmark
python -m src.roberta_gpu_runner --stage-first-outer
python -m src.roberta_gpu_runner --review-first-inner
```

The GPU diagnostic compares evaluation-mode probabilities before and after checkpoint reload with a 1e-6 tolerance and attempts to memorize a fixed 16-row subset. Tiny-set accuracy is strictly an implementation check.

The benchmark uses the real model, 512-token cap, per-device batch 4, four-step accumulation, dynamic padding to each batch maximum, and effective batch 16. CUDA execution uses FP16 autocast with FP32 gradient scaling; the earlier CPU smoke test used FP32. It records samples/s, non-padding tokens/s, peak allocated GPU memory, and a compute-only full-protocol upper-bound estimate.

The first stage runs exactly four fits: two fixed learning rates by two persisted inner folds for repeat 0 / outer fold 0. It saves each completed fit atomically. Selection maximizes mean inner balanced accuracy across the two folds, breaking ties by lower epoch and then lower learning rate. It never reads outer-validation labels.

After inspecting the curves and confirming the cost is acceptable:

```bash
python -m src.roberta_gpu_runner --resume-full
```

The resume command skips completed inner and outer jobs only when their protocol hashes match. Every new fit recreates the model and optimizer from the original pinned checkpoint. Interrupting a fit may restart that fit, but completed fits are not repeated. Outer scores never alter the frozen grid or later execution. Until all nine outer validations finish, results remain incomplete and must not be presented as a final score.

No cloud resource is created or started by these scripts.
