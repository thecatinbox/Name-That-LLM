r"""Execute the exact notebook cells locally without Jupyter, project imports or networking.

Example (from the workspace root):
  .venv\Scripts\python.exe tools/smoke_kaggle_notebook.py --data-dir data/raw --output-dir artifacts/kaggle_smoke --stress-rows 4000
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import socket
import sys
import time
import traceback
from unittest.mock import patch


def read_source(cell):
    source = cell["source"]
    return "".join(source) if isinstance(source, list) else source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--notebook", type=Path, default=root / "kaggle" / "name_that_llm.ipynb")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stress-rows", type=int, default=4000)
    args = parser.parse_args()
    notebook_path = args.notebook.resolve()
    data_dir, output_dir = args.data_dir.resolve(), args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    os.environ["NAME_THAT_LLM_DATA_DIR"] = str(data_dir)
    os.environ["NAME_THAT_LLM_OUTPUT_DIR"] = str(output_dir)
    # Runtime code cannot rely on the workspace or on files in tools/ or src/.
    excluded = {root, root / "src", root / "tools"}
    sys.path[:] = [entry for entry in sys.path if Path(entry or os.getcwd()).resolve() not in excluded]
    os.chdir(output_dir)
    namespace = {"__name__": "__main__"}
    report = {"status": "running", "notebook": str(notebook_path),
              "project_paths_removed_from_sys_path": True, "network_connections_blocked": True,
              "local_data_override": str(data_dir), "local_output_override": str(output_dir)}
    started = time.perf_counter()
    error = None

    def offline(*args, **kwargs):
        raise RuntimeError("Network access is disabled during the notebook smoke test.")

    with ExitStack() as offline_stack:
        offline_stack.enter_context(patch.object(socket.socket, "connect", offline))
        offline_stack.enter_context(patch.object(socket.socket, "connect_ex", offline))
        offline_stack.enter_context(patch.object(socket, "create_connection", offline))
        offline_stack.enter_context(patch.object(socket, "getaddrinfo", offline))
        try:
            execution_count = 0
            for cell in notebook["cells"]:
                if cell["cell_type"] != "code":
                    continue
                execution_count += 1
                cell["execution_count"] = execution_count
                stdout, stderr = io.StringIO(), io.StringIO()
                try:
                    with redirect_stdout(stdout), redirect_stderr(stderr):
                        exec(compile(read_source(cell), f"{notebook_path.name}:{cell['id']}", "exec"), namespace)
                finally:
                    cell["outputs"] = []
                    for name, stream in (("stdout", stdout), ("stderr", stderr)):
                        content = stream.getvalue()
                        if content:
                            cell["outputs"].append({"output_type": "stream", "name": name, "text": content})
                            print(content, end="", flush=True)
            report["visible_smoke"] = namespace["validation_summary"]
            if args.stress_rows:
                pd, np = namespace["pd"], namespace["np"]
                original = namespace["test"]
                if len(original) == 0:
                    raise ValueError("At least one visible text is needed for the synthetic load test.")
                count = args.stress_rows
                stress_dir = output_dir / f"synthetic_{count}"
                stress_dir.mkdir(exist_ok=True)
                ids = [f"synthetic-{index:08d}" for index in range(count)]
                for index, special in enumerate(("000000000000", "NA", "null", "00042")):
                    if index < count:
                        ids[index] = special
                synthetic = pd.DataFrame({"id": ids,
                                          "text": [original["text"].iloc[index % len(original)] for index in range(count)]})
                synthetic.to_csv(stress_dir / "test.csv", index=False)
                reread = namespace["read_string_csv"](stress_dir / "test.csv")
                stress_started = time.perf_counter()
                predictions = namespace["predict_submission"](namespace["model"], reread, stress_dir / "submission.parquet")
                stress_seconds = time.perf_counter() - stress_started
                expected = np.resize(namespace["submission"]["model"].to_numpy(), count)
                if not np.array_equal(predictions["model"].to_numpy(), expected):
                    raise ValueError("Repeated text produced different predictions after changing only IDs.")
                report["synthetic_load_test"] = {
                    "rows": count, "output_rows": len(predictions), "predict_write_seconds": stress_seconds,
                    "id_strings_and_order_preserved": predictions["id"].tolist() == ids,
                    "same_text_different_ids_same_predictions": True,
                    "visible_texts_repeated": True, "hidden_test_data_used": False,
                    "scope": "Batching, ID handling and Parquet validation only; no accuracy or hidden-performance estimate.",
                }
            report["status"] = "completed"
        except Exception as caught:
            error = caught
            report["status"] = "failed"
            report["error"] = traceback.format_exc()
            if "cell" in locals() and cell.get("cell_type") == "code":
                cell.setdefault("outputs", []).append({"output_type": "error", "ename": type(caught).__name__,
                                                       "evalue": str(caught), "traceback": traceback.format_exc().splitlines()})
        finally:
            report["total_wall_seconds"] = time.perf_counter() - started
            (output_dir / "executed_name_that_llm.ipynb").write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            (output_dir / "smoke_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    if error is not None:
        raise error


if __name__ == "__main__":
    main()
