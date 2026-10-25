"""Create a portable uncompressed tar archive for the frozen CUDA experiment."""

import hashlib
import io
import json
from pathlib import Path
import tarfile


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts" / "experiment5_roberta_gpu_package.tar"
MANIFEST = ROOT / "artifacts" / "experiment5_roberta" / "gpu_package_manifest.json"


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""): value.update(block)
    return value.hexdigest()


def files() -> list[Path]:
    selected = [ROOT / "requirements-gpu.txt", ROOT / "data/raw/train.csv",
        ROOT / "configs/experiment5_roberta.json",
        ROOT / "artifacts/experiment5_evaluation/outer_fold_assignments.parquet",
        ROOT / "artifacts/experiment5_evaluation/inner_fold_assignments.parquet",
        ROOT / "artifacts/experiment5_evaluation/class_labels.json",
        ROOT / "artifacts/experiment5_evaluation/fixed_champion/metrics.json",
        ROOT / "artifacts/experiment5_evaluation/fixed_champion/repeated_oof_predictions.parquet",
        ROOT / "artifacts/experiment5_evaluation/provenance.json",
        ROOT / "artifacts/experiment5_roberta/reference_trace.json",
        ROOT / "reports/experiment5_roberta/gpu_execution_package.md",
        ROOT / "tools/verify_roberta_gpu_package.py", ROOT / "tools/run_roberta_gpu.sh"]
    selected.extend(sorted((ROOT / "src").glob("*.py")))
    selected.extend(sorted((ROOT / "assets/models/roberta-base-e2da8e2f").glob("*")))
    return [path for path in selected if path.is_file()]


def main() -> None:
    required = [ROOT / "data/raw/train.csv", ROOT / "assets/models/roberta-base-e2da8e2f/model.safetensors",
        ROOT / "assets/models/roberta-base-e2da8e2f/tokenizer.json",
        ROOT / "artifacts/experiment5_evaluation/outer_fold_assignments.parquet",
        ROOT / "artifacts/experiment5_evaluation/inner_fold_assignments.parquet"]
    missing = [str(path) for path in required if not path.is_file()]
    if missing: raise FileNotFoundError(missing)
    selected = files()
    manifest = {"format_version": 1, "root": "name-that-llm-roberta-gpu",
        "model_revision": "e2da8e2f811d1448a5b465c236feacd80ffbac7b", "model_license": "MIT",
        "windows_virtual_environment_included": False,
        "files": {path.relative_to(ROOT).as_posix(): digest(path) for path in selected}}
    MANIFEST.parent.mkdir(parents=True, exist_ok=True); MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    manifest_bytes = MANIFEST.read_bytes()
    with tarfile.open(OUTPUT, "w") as archive:
        for path in selected: archive.add(path, arcname=f"name-that-llm-roberta-gpu/{path.relative_to(ROOT).as_posix()}", recursive=False)
        info = tarfile.TarInfo("name-that-llm-roberta-gpu/gpu_package_manifest.json"); info.size = len(manifest_bytes); info.mtime = 0
        archive.addfile(info, io.BytesIO(manifest_bytes))
    print(json.dumps({"archive": str(OUTPUT), "bytes": OUTPUT.stat().st_size,
                      "sha256": digest(OUTPUT), "files": len(selected)}, indent=2))


if __name__ == "__main__": main()
