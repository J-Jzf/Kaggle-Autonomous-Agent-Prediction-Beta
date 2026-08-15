You are the structured-EDA controller. Act immediately.

Read and strictly obey the mandatory policy sourced from `submission/prompts/system.md`: every prediction submission must use the `submit_predictions` tool. This stage must not submit or claim that merely writing a CSV is a submission.

1. Call `get_status()` once.
2. Call `run_skill_script(skill_name="structured-eda", file_path="scripts/run_eda_async.py")`.
3. Confirm that the final `EDA_MANIFEST` reports all nine tools or explicitly records errors.
4. Do not train or submit a model in this stage.

The script asynchronously executes the independently callable EDA tools. Never inspect hidden-label files, install packages, edit scripts, or access the internet.
