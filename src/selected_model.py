"""Construct the optional selected model from a completed comparison's decision."""

import json
from pathlib import Path

from .baseline import build_pipeline
from .data import PROJECT_ROOT
from .style_features import build_style_pipeline


def load_selected_pipeline(selection_path: str | Path | None = None):
    """Return a fresh, unfitted sklearn pipeline; never fit on validation data.

    If style did not pass the recorded retention checks, this returns TF-IDF only.
    Fit the returned pipeline separately on each fold's training text/labels.
    """
    path = Path(selection_path) if selection_path is not None else PROJECT_ROOT / "artifacts" / "style_experiments" / "selected_model.json"
    status = json.loads((path.parent / "run_status.json").read_text(encoding="utf-8"))
    selection = json.loads(path.read_text(encoding="utf-8"))
    if status["status"] != "completed" or status["selected_variant"] != selection["selected_variant"]:
        raise ValueError("The selected model must belong to a completed, matching experiment.")
    options = selection["selected_pipeline_options"]
    if not selection["retain_style"]:
        if options["style"]:
            raise ValueError("The decision disables style but the pipeline options enable it.")
        return build_pipeline(selection["base_model_config"])
    if not options["style"] or options["include_raw_lengths"]:
        raise ValueError("Only a retained, length-ablated style candidate may be selected.")
    if not any(item["variant"] == selection["selected_variant"] and item["eligible"] for item in selection["candidates"]):
        raise ValueError("The selected style candidate did not pass the saved retention rule.")
    return build_style_pipeline(selection["base_model_config"], include_tfidf=options["tfidf"],
                                include_raw_lengths=False, style_weight=options["style_weight"])
