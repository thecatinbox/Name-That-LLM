"""Assign validation folds without allowing a prompt to cross the split."""

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

from .data import training_inputs


def make_grouped_folds(train: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, list[dict]]:
    if config["strategy"] != "StratifiedGroupKFold":
        raise ValueError("Validation must hold out whole prompt groups.")
    inputs = training_inputs(train)
    splitter = StratifiedGroupKFold(
        n_splits=config["n_splits"],
        shuffle=config["shuffle"],
        random_state=config["random_state"] if config["shuffle"] else None,
    )
    assignments = np.full(len(train), -1, dtype=int)
    summaries = []
    all_labels = set(inputs.y)
    for fold, (fit_index, valid_index) in enumerate(splitter.split(inputs.X, inputs.y, inputs.groups)):
        fit_groups = set(inputs.groups.iloc[fit_index])
        valid_groups = set(inputs.groups.iloc[valid_index])
        overlap = fit_groups & valid_groups
        if overlap:
            raise RuntimeError(f"Prompt leakage in fold {fold}: {sorted(overlap)}")
        if (assignments[valid_index] != -1).any():
            raise RuntimeError("A row was assigned to multiple validation folds.")
        fit_labels = set(inputs.y.iloc[fit_index])
        valid_labels = set(inputs.y.iloc[valid_index])
        if fit_labels != all_labels or valid_labels != all_labels:
            raise ValueError(f"Fold {fold} does not cover all labels in both partitions.")
        assignments[valid_index] = fold
        summaries.append({
            "fold": fold,
            "train_rows": len(fit_index),
            "validation_rows": len(valid_index),
            "train_prompts": len(fit_groups),
            "validation_prompts": len(valid_groups),
            "overlapping_prompts": len(overlap),
            "train_labels": len(fit_labels),
            "validation_labels": len(valid_labels),
            "validation_label_counts": {
                str(label): int(count)
                for label, count in inputs.y.iloc[valid_index].value_counts().sort_index().items()
            },
        })
    if (assignments < 0).any():
        raise RuntimeError("Not all rows received a validation fold.")
    # This is split metadata, not a predictive feature table.
    folds = train[["id", "prompt_id", "model"]].copy()
    folds["fold"] = assignments
    return folds, summaries


def score_predictions(y_true, y_pred) -> float:
    """Balanced accuracy: unweighted mean recall across the true classes."""
    return float(balanced_accuracy_score(y_true, y_pred))
