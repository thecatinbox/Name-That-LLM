"""Measure resubstitution fit of the exact packaged notebook; report saved OOF separately."""

import json
import os
from pathlib import Path
import time

from sklearn.metrics import accuracy_score, balanced_accuracy_score


def main():
    root = Path(__file__).resolve().parents[1]
    output = root / "artifacts" / "training_fit"
    output.mkdir(parents=True, exist_ok=True)
    os.environ["NAME_THAT_LLM_DATA_DIR"] = str(root / "data" / "raw")
    os.environ["NAME_THAT_LLM_OUTPUT_DIR"] = str(output)
    notebook = json.loads((root / "kaggle" / "name_that_llm.ipynb").read_text(encoding="utf-8"))
    namespace = {"__name__": "__main__"}
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code" or {"train", "predict"} & set(cell["metadata"].get("tags", [])):
            continue
        exec(compile(cell["source"], f"<notebook:{cell['id']}>", "exec"), namespace)
    train = namespace["read_string_csv"](root / "data" / "raw" / "train.csv")
    started = time.perf_counter()
    model = namespace["fit_full_model"](train)
    fit_seconds = time.perf_counter() - started
    predictions = namespace["predict_submission"](model, train[["id", "text"]], output / "training_predictions.parquet")
    selected = json.loads((root / "artifacts" / "style_experiments" / "selected_model.json").read_text())
    metrics_path = root / "artifacts" / "style_experiments" / selected["selected_variant"] / "metrics.json"
    held_out = json.loads(metrics_path.read_text())
    result = {
        "model": selected["selected_variant"], "training_rows": len(train),
        "training_correct": int(train["model"].eq(predictions["model"]).sum()),
        "training_accuracy": float(accuracy_score(train["model"], predictions["model"])),
        "training_balanced_accuracy": float(balanced_accuracy_score(train["model"], predictions["model"])),
        "training_fit_seconds": fit_seconds,
        "evaluation_warning": "Resubstitution: model was fitted on the same passages being scored; not a generalization estimate.",
        "saved_three_fold_grouped_oof": {
            "pooled_balanced_accuracy": held_out["pooled_balanced_accuracy"],
            "ordinary_accuracy": held_out["ordinary_accuracy"],
            "fold_balanced_accuracies": [item["balanced_accuracy"] for item in held_out["folds"]],
            "fold_standard_deviation_ddof0": held_out["fold_std_balanced_accuracy_ddof0"],
            "all_rows_predicted_once": held_out["checks"]["all_rows_predicted_once"],
        },
        "kaggle_or_hidden_test_score": None,
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
