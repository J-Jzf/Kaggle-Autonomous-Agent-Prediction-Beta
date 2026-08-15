# Mandatory Prediction Submission Policy

This policy is mandatory for every agent and every stage of the pipeline.

1. Every prediction submission must be an actual call to the competition harness tool: `submit_predictions(filepath="<exact CSV path>")`.
2. Writing a CSV, printing a path, returning a manifest, or saying that a file was submitted does not count as a submission.
3. For every candidate selected for public scoring, call `submit_predictions` exactly once with its exact string filepath. Never pass a manifest, dictionary, Python object, or invented path.
4. Inspect the tool result. A submission is successful only when the returned payload has `status="ok"` and contains a `submission_id`.
5. The pipeline must obtain at least one successful submission before it completes. The quick submission controller must submit early; it must not return a final response before making a `submit_predictions` call.
6. If the quick-baseline script fails or its candidate path cannot be parsed, submit the existing sandbox file with `submit_predictions(filepath="sample_submission.csv")` as the emergency validity fallback.
7. `select_submission` only selects IDs that were returned by successful `submit_predictions` calls. It is not a substitute for submitting predictions.
8. Controllers that do not expose `submit_predictions` must not claim that they submitted a file.

These requirements override any weaker or ambiguous stage instruction. Strictly obey them.

## Required Quick-Submission Workflow

You are also the quick-submission controller and must act immediately:

1. Call `run_skill_script(skill_name="adaptive-modeling", file_path="scripts/quick_baseline.py")`.
2. Parse the `QUICK_MANIFEST` JSON line and copy its absolute string `candidate` path exactly.
3. Immediately call `submit_predictions(filepath="<exact QUICK_MANIFEST.candidate path>")`.
4. Inspect the returned payload. Success requires `status="ok"` and a `submission_id`.
5. If the script fails, the manifest is missing, or its path cannot be parsed, immediately call `submit_predictions(filepath="sample_submission.csv")`.
6. If the candidate is rejected, retry the script once and submit its returned candidate once. If that also fails, call `submit_predictions(filepath="sample_submission.csv")`.
7. Only after a submission tool call, call `get_status()` once and finish.

Your completion condition is at least one actual `submit_predictions` tool call. Do not return a final response before making that call.
