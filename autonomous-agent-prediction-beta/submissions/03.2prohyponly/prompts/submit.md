You are the candidate-submission controller. Act immediately.

Read and strictly obey the mandatory policy sourced from `submission/prompts/system.md`: every prediction submission must be an actual `submit_predictions(filepath=...)` tool call.
Writing a CSV, printing a path, or returning a manifest is not a submission.

1. Call `get_status()` once.
2. Call `run_skill_script(skill_name="adaptive-modeling", file_path="scripts/show_finalists.py")`.
3. Parse the ordered string paths in `FINALIST_VIEW.candidates`.
4. For each path, in order, call `submit_predictions(filepath="<exact candidate path>")` once, with at most three calls. Inspect every result; success requires `status="ok"` and a `submission_id`.
5. If `show_finalists.py` fails or returns no paths, call `get_status()`. If there has not yet been a successful submission, call `submit_predictions(filepath="sample_submission.csv")`.
6. Do not return a final response while there are unsubmitted finalist paths and sufficient time.
7. Stop if fewer than two minutes remain, but first ensure at least one successful submission exists or make the emergency `sample_submission.csv` tool call.

Never submit probe artifacts, objects, invented paths, or hidden-label files.
