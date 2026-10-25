# Name That LLM: separate full-style CPU notebook

Upload **`name_that_llm_full_style.ipynb`** only when intentionally testing the
length-inclusive candidate. It is separate from—and does not modify—the retained
`name_that_llm.ipynb` notebook.

The pipeline is character/word TF-IDF plus all 33 existing style features,
including raw character/word/sentence/paragraph/newline counts, approximate
sentence-length summaries, and inverse-length layout rates. The style weight is
1.0 and the TF-IDF vectorizers and `LinearSVC(C=1)` are unchanged. All scaling,
TF-IDF vocabularies, IDF weights, and classifier parameters are fitted from
`train.csv` during the notebook run. Only `text` is predictive.

On the existing three prompt-grouped development folds, this candidate scored
37.1156% balanced accuracy versus 35.3748% for the retained length-ablated
champion: +1.7407 percentage points. All three folds improved, and the direct
paired prompt-bootstrap interval was [+0.6296, +2.8143] pp. These folds were used
during style development, so this is not an independent estimate. Raw passage
length may also shift on the hidden test set. This comparison does not
automatically replace the current champion.

## Kaggle execution

1. Upload `name_that_llm_full_style.ipynb` as a Kaggle notebook.
2. Attach `/kaggle/input/competitions/name-that-llm/`.
3. Set Internet **off** and Accelerator **none**.
4. Save and run all cells.
5. Verify `/kaggle/working/submission.parquet` and `run_validation.json`.
6. Submit the Parquet file manually only if you choose to do so.

No code submits to Kaggle automatically.

## Local smoke test

```powershell
.\.venv\Scripts\python.exe tools\smoke_kaggle_notebook.py `
  --notebook kaggle\name_that_llm_full_style.ipynb `
  --data-dir data\raw `
  --output-dir artifacts\kaggle_smoke_full_style `
  --stress-rows 4000
```

The completed offline smoke test fitted 2,699 rows in 13.74 seconds, validated the
three visible outputs, and processed 4,000 synthetic load-test rows in 6.32
seconds. Network access and project imports were blocked. This is a capacity and
packaging check, not a Kaggle score or hidden-test estimate.
