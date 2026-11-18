"""Task-aware paired summaries for project results."""

from __future__ import annotations

import pandas as pd


def summarize_results(results: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Compare each strategy to median/mode on its exact paired condition.

    `improvement_vs_median` is positive when the alternative improves the
    task's primary metric, regardless of whether that metric is minimized or
    maximized. The full rows retain their task-specific metric names.
    """
    if results.empty or "task" not in results:
        raise ValueError("No task-labelled result rows to summarize")
    tasks = set(results["task"])
    if len(tasks) != 1 or not tasks.issubset({"regression", "classification"}):
        raise ValueError("Summarize one supported task at a time")
    task = next(iter(tasks))
    metric = "rmse" if task == "regression" else "macro_f1"
    keys = ["seed", "mechanism", "level", "model"]
    required = set(keys + ["strategy", metric])
    if not required.issubset(results.columns):
        raise ValueError(f"Missing result columns: {sorted(required - set(results.columns))}")
    if results[keys + ["strategy"]].duplicated().any():
        raise ValueError("A paired condition contains duplicate strategy rows")
    for hash_column in ("split_sha256", "mask_sha256"):
        if hash_column in results and results.groupby(keys)[hash_column].nunique(dropna=False).ne(1).any():
            raise ValueError(f"Paired strategies have different {hash_column} values")
    baseline = results.loc[results.strategy.eq("median"), keys + [metric]].rename(
        columns={metric: "median_primary_score"})
    if baseline.empty:
        raise ValueError("Median/mode baseline is required for paired summaries")
    paired = results.merge(baseline, on=keys, how="left", validate="many_to_one")
    if paired.median_primary_score.isna().any():
        raise ValueError("A strategy row has no matching median/mode baseline")
    paired["improvement_vs_median"] = (paired.median_primary_score - paired[metric]
                                       if task == "regression"
                                       else paired[metric] - paired.median_primary_score)
    summary = (paired.groupby(["mechanism", "level", "strategy", "model"], as_index=False)
               .agg(primary_mean=(metric, "mean"), primary_sd=(metric, "std"),
                    improvement_mean=("improvement_vs_median", "mean"),
                    seeds=("seed", "nunique"))
               .sort_values(["mechanism", "level", "model", "strategy"]))
    return summary, metric
