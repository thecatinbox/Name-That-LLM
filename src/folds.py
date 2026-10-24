"""Create once and reuse immutable GroupKFold assignments, joined by row ID."""

import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from .data import sha256, training_inputs


def dataset_fingerprint(train: pd.DataFrame) -> str:
    """Hash all source values in ID order, independent of the current row order."""
    records = train.sort_values("id")[["id", "prompt_id", "text", "model"]].to_dict(orient="records")
    payload = json.dumps(records, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def verify_fold_assignments(train: pd.DataFrame, folds: pd.DataFrame, labels: list[str], n_splits: int) -> list[dict]:
    """Validate a complete assignment in the current training row order."""
    if len(folds) != len(train) or folds["id"].tolist() != train["id"].tolist():
        raise ValueError("Fold assignments do not align with the current training rows.")
    if not np.array_equal(folds["row_index"].to_numpy(), np.arange(len(train))):
        raise ValueError("Fold row_index must match the current zero-based positional order.")
    for column in ("id", "prompt_id", "model"):
        if folds[column].tolist() != train[column].tolist():
            raise ValueError(f"Fold {column} does not match the training data.")
    if set(folds["fold"].unique()) != set(range(n_splits)):
        raise ValueError("Fold values must cover exactly the configured split indices.")
    if not folds.groupby("prompt_id")["fold"].nunique().eq(1).all():
        raise ValueError("A prompt appears in multiple validation folds.")
    summaries = []
    for fold in range(n_splits):
        valid = folds["fold"].eq(fold)
        fit_groups = set(folds.loc[~valid, "prompt_id"])
        valid_groups = set(folds.loc[valid, "prompt_id"])
        if fit_groups & valid_groups:
            raise ValueError(f"Prompt leakage in fold {fold}.")
        for mask in (valid, ~valid):
            if set(folds.loc[mask, "model"]) != set(labels):
                raise ValueError(f"Fold {fold} does not contain all exact labels in both partitions.")
        summaries.append({
            "fold": fold,
            "train_rows": int((~valid).sum()),
            "validation_rows": int(valid.sum()),
            "train_prompts": len(fit_groups),
            "validation_prompts": len(valid_groups),
            "overlapping_prompts": 0,
            "train_labels": len(set(folds.loc[~valid, "model"])),
            "validation_labels": len(set(folds.loc[valid, "model"])),
        })
    return summaries


def load_or_create_folds(train: pd.DataFrame, path: Path, labels: list[str], n_splits: int = 3) -> tuple[pd.DataFrame, dict, list[dict]]:
    inputs = training_inputs(train)
    if train["id"].duplicated().any():
        raise ValueError("Training IDs must be unique to persist folds by ID.")
    if len(labels) != len(set(labels)) or set(inputs.y) != set(labels):
        raise ValueError("Training labels must match the canonical exact-label list.")
    fingerprint = dataset_fingerprint(train)
    metadata_path = path.with_suffix(".json")
    expected_validation = {"strategy": "GroupKFold", "n_splits": n_splits, "shuffle": False, "group_column": "prompt_id"}
    if path.exists() != metadata_path.exists():
        raise ValueError("Both the saved fold CSV and its JSON provenance must exist together.")
    if path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata["assignment_sha256"] != sha256(path):
            raise ValueError("Saved fold assignment checksum differs; refusing to silently change folds.")
        if metadata["dataset_fingerprint"] != fingerprint:
            raise ValueError("Training content changed since fold creation; use an explicit new fold file.")
        if metadata["validation"] != expected_validation or metadata["class_labels"] != labels:
            raise ValueError("Saved folds use different validation settings or exact labels.")
        saved = pd.read_csv(path, dtype={"id": "string", "prompt_id": "string", "model": "string", "fold": "int64", "row_index": "int64"})
        if saved.columns.tolist() != ["row_index", "id", "prompt_id", "model", "fold"]:
            raise ValueError("Unexpected saved fold columns.")
        if saved["id"].duplicated().any() or len(saved) != len(train) or set(saved["id"]) != set(train["id"]):
            raise ValueError("Saved folds must cover every current training ID exactly once.")
        # IDs determine reuse, even if a later experiment changes the CSV row order.
        folds = saved.set_index("id").loc[train["id"].tolist()].reset_index()
        folds["row_index"] = np.arange(len(train))
        folds = folds[["row_index", "id", "prompt_id", "model", "fold"]]
    else:
        assignments = np.full(len(train), -1, dtype=int)
        splitter = GroupKFold(n_splits=n_splits, shuffle=False)
        for fold, (_, held_out) in enumerate(splitter.split(inputs.X, inputs.y, inputs.groups)):
            if (assignments[held_out] != -1).any():
                raise RuntimeError("A row received multiple held-out fold assignments.")
            assignments[held_out] = fold
        if (assignments < 0).any():
            raise RuntimeError("Not every row received a held-out fold assignment.")
        folds = train[["id", "prompt_id", "model"]].copy().reset_index(drop=True)
        folds.insert(0, "row_index", np.arange(len(train)))
        folds["fold"] = assignments
        verify_fold_assignments(train, folds, labels, n_splits)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8", newline="") as stream:
            folds.to_csv(stream, index=False, lineterminator="\n")
        metadata = {
            "dataset_fingerprint": fingerprint,
            "assignment_sha256": sha256(path),
            "validation": expected_validation,
            "class_labels": labels,
            "generated_with": {name: importlib.metadata.version(name) for name in ("numpy", "scikit-learn")},
            "reuse": "Validate content and join saved folds by id; never regenerate an existing assignment.",
        }
        with metadata_path.open("x", encoding="utf-8") as stream:
            json.dump(metadata, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
    summaries = verify_fold_assignments(train, folds, labels, n_splits)
    return folds, metadata, summaries
