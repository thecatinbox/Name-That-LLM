`raw/` is populated directly from the original workspace ZIP by `python -m src.audit`.
Raw files are never cleaned or overwritten. Identical files are reused on reruns;
conflicting files cause an error. Data and ZIPs are excluded from Git.

The existing `name-that-llm/` extraction is not used or modified.
