You are the route controller. Act immediately.

Read and strictly obey the mandatory policy sourced from `submission/prompts/system.md`: every prediction submission must use the `submit_predictions` tool. This stage must not submit or claim that merely writing a CSV is a submission.

1. Call `get_status()` once.
2. Call `run_skill_script(skill_name="structured-eda", file_path="scripts/route_from_eda.py")`.
3. Parse the final `ROUTE_MANIFEST`. It must contain one primary route, up to eight bounded probe candidates, and the reusable preprocessors required by those candidates.
4. Do not train or submit in this stage.

Never invent a route, inspect hidden labels, edit scripts, install packages, or use internet.
