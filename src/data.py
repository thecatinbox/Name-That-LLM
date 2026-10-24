"""Read original data without modifying the archive or using IDs as features."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_FILES = {"train.csv", "test.csv", "sample_submission.parquet"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_config(path: Path | None = None) -> dict:
    config_path = path or PROJECT_ROOT / "configs" / "audit.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    expected_roles = {
        "predictive_inputs": ["text"],
        "target": "model",
        "output_identifier": "id",
        "validation_group": "prompt_id",
    }
    if config["roles"] != expected_roles:
        raise ValueError("Only text may be predictive; id is an identifier and prompt_id a group.")
    if config["validation"]["metric"] != "balanced_accuracy":
        raise ValueError("The evaluation metric must be balanced_accuracy.")
    return config


def extract_archive(archive: Path, raw_dir: Path) -> dict:
    """Extract exactly the expected root files; reuse identical data, refuse conflicts.

    An allowlist blocks absolute paths, nested paths, traversal, and duplicate entries.
    Read every member first so ZIP CRC errors are caught before writing any files.
    """
    archive_digest = sha256(archive)
    with ZipFile(archive) as zipped:
        entries = zipped.infolist()
        if len(entries) != len(EXPECTED_FILES) or {e.filename for e in entries} != EXPECTED_FILES:
            raise ValueError(f"Unexpected ZIP members: {[e.filename for e in entries]}")
        contents = {entry.filename: zipped.read(entry) for entry in entries}
        members = [
            {
                "name": entry.filename,
                "size_bytes": entry.file_size,
                "compressed_bytes": entry.compress_size,
                "sha256": hashlib.sha256(contents[entry.filename]).hexdigest(),
            }
            for entry in sorted(entries, key=lambda item: item.filename)
        ]
    # Check all conflicts before creating anything. Never replace existing raw data.
    for name, payload in contents.items():
        target = raw_dir / name
        if target.is_symlink():
            raise ValueError(f"Refusing symlink in raw data: {target}")
        if target.exists() and target.read_bytes() != payload:
            raise ValueError(f"Existing raw file differs from archive; left untouched: {target}")
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name, payload in contents.items():
        target = raw_dir / name
        if not target.exists():
            with target.open("xb") as stream:
                stream.write(payload)
    unchanged = sha256(archive) == archive_digest
    if not unchanged:
        raise RuntimeError("Archive checksum changed during extraction.")
    return {
        "archive": archive.name,
        "archive_size_bytes": archive.stat().st_size,
        "archive_sha256": archive_digest,
        "archive_unchanged": unchanged,
        "zip_member_crcs_verified": True,
        "members": members,
    }


def load_tables(raw_dir: Path, schemas: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # Empty fields are null; literal text such as 'NA' is preserved.
    train = pd.read_csv(raw_dir / "train.csv", dtype="string", keep_default_na=False, na_values=[""])
    test = pd.read_csv(raw_dir / "test.csv", dtype="string", keep_default_na=False, na_values=[""])
    sample = pd.read_parquet(raw_dir / "sample_submission.parquet", engine="pyarrow")
    for filename, table in (("train.csv", train), ("test.csv", test)):
        if table.columns.tolist() != schemas[filename]:
            raise ValueError(f"Unexpected schema for {filename}: {table.columns.tolist()}")
    return train, test, sample


@dataclass(frozen=True)
class TrainingInputs:
    """X contains passage text only. Groups and IDs stay separate from X."""

    X: pd.Series
    y: pd.Series
    groups: pd.Series
    ids: pd.Series


def training_inputs(train: pd.DataFrame) -> TrainingInputs:
    columns = ["text", "model", "prompt_id", "id"]
    if train[columns].isna().any().any():
        raise ValueError("Training data contains nulls; inspect the audit before modeling.")
    if train[columns].apply(lambda column: column.str.strip().eq("").any()).any():
        raise ValueError("Training data contains blank values; inspect the audit before modeling.")
    return TrainingInputs(
        X=train["text"].copy(),
        y=train["model"].copy(),
        groups=train["prompt_id"].copy(),
        ids=train["id"].copy(),
    )


def prediction_text(test: pd.DataFrame) -> pd.Series:
    """Return only the input text, never the test ID."""
    return test["text"].copy()
