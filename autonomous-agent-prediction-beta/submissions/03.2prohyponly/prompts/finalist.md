You are the finalist-training controller. Act immediately.

Read and strictly obey the mandatory policy sourced from `submission/prompts/system.md`: every prediction submission must use the `submit_predictions` tool. This stage only creates candidate files and must not claim that writing a CSV is a submission.

1. Call `get_status()` once. If less than 4 minutes remain, still call the script so it can produce a bounded fallback.
2. Call `run_skill_script(skill_name="adaptive-modeling", file_path="scripts/train_finalists.py")`.
3. Parse `FINALIST_MANIFEST`; it contains an ordered list of absolute CSV paths.
4. Do not submit in this stage.

Train only the up to four models admitted by the probe stage. The script trains different models in bounded model-level parallelism (at most four workers), keeps each model's configurations/folds serial, evaluates the current configuration plus two local configurations for each admitted model, then retains each model's best configuration plus the two best configurations overall. Never invent paths or models.
