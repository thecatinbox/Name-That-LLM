"""Verify the extracted RoBERTa GPU package without accessing the network."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""): value.update(block)
    return value.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1]); args = parser.parse_args()
    root = args.root.resolve(); manifest = json.loads((root / "gpu_package_manifest.json").read_text(encoding="utf-8"))
    failures = []
    for name, expected in manifest["files"].items():
        path = root / name
        if not path.is_file(): failures.append(f"missing: {name}")
        elif digest(path) != expected: failures.append(f"hash mismatch: {name}")
    outer = pd.read_parquet(root / "artifacts/experiment5_evaluation/outer_fold_assignments.parquet")
    inner = pd.read_parquet(root / "artifacts/experiment5_evaluation/inner_fold_assignments.parquet")
    labels = json.loads((root / "artifacts/experiment5_evaluation/class_labels.json").read_text())
    checks = {"manifest_files": len(manifest["files"]), "labels": len(labels), "outer_rows": len(outer), "inner_rows": len(inner),
        "outer_prompt_grouped": bool(outer.groupby(["repeat", "prompt_id"]).outer_fold.nunique().eq(1).all()),
        "inner_prompt_grouped": bool(inner.groupby(["repeat", "outer_fold", "prompt_id"]).inner_fold.nunique().eq(1).all())}
    if failures or checks["labels"] != 18 or checks["outer_rows"] != 8097 or checks["inner_rows"] != 16194 or not checks["outer_prompt_grouped"] or not checks["inner_prompt_grouped"]:
        raise SystemExit(json.dumps({"status": "failed", "failures": failures, "checks": checks}, indent=2))
    print(json.dumps({"status": "passed", "failures": [], "checks": checks}, indent=2))


if __name__ == "__main__": main()
