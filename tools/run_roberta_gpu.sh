#!/usr/bin/env bash
set -euo pipefail

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

python tools/verify_roberta_gpu_package.py
python -m src.roberta_experiment --smoke-test
python -m src.roberta_gpu_runner --gpu-diagnostics
python -m src.roberta_gpu_runner --benchmark
python -m src.roberta_gpu_runner --stage-first-outer
python -m src.roberta_gpu_runner --review-first-inner

echo "First outer inner fits are complete. Inspect artifacts/experiment5_roberta/gpu_jobs/first_outer_inner_review.json and the four saved curves."
echo "If sound and affordable, resume without changing the frozen configuration:"
echo "python -m src.roberta_gpu_runner --resume-full"
