"""Streamlit interface for bounded, task-aware DataSentry comparisons.

Run with ``streamlit run app.py`` after installing the package locally.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from datasentry.dataset import check_interactive_run, read_csv_bytes
from datasentry.experiment import ExperimentConfig, run_experiment
from datasentry.quality import profile_dataframe
from datasentry.reporting import summarize_results


SEEDS = (11, 23, 37, 53, 71)
EXAMPLES = {
    "Student grades": {
        "file": "student-por.csv", "target": "G3", "task": "regression",
        "drop": ("G1", "G2", "absences"), "categorical": (), "ordinal": False,
        "description": "Predict the final Portuguese-course grade before later-period grades are known.",
    },
    "Red wine quality": {
        "file": "winequality-red.csv", "target": "quality", "task": "classification",
        "drop": (), "categorical": (), "ordinal": True,
        "description": "Classify the ordered wine ratings. Rare ratings make macro F1 important.",
    },
    "Building heating load": {
        "file": "energy-heating.csv", "target": "heating_load", "task": "regression",
        "drop": (), "categorical": ("X6", "X8"), "ordinal": False,
        "description": "Predict simulated building heating load from design parameters.",
    },
}
MODEL_NAMES = {
    "dummy": "Simple reference", "ridge": "Ridge regression",
    "logistic": "Logistic regression", "forest": "Random forest", "mlp": "Neural MLP",
}
MECHANISM_NAMES = {
    "mcar": "Random missing cells", "mar": "Feature-dependent missingness",
    "extreme": "Numeric extremes",
}
STRATEGY_NAMES = {
    "median": "Median / mode", "knn": "KNN imputation",
    "iqr": "Median / mode + IQR cap", "adaptive": "Fixed training-guided rule",
    "validated": "Training-validation selection",
    "dedup": "Remove exact training duplicates", "normalize": "Normalize categorical text",
}

st.set_page_config(page_title="DataSentry AI", page_icon="🔎", layout="wide")


def _metric_name(metric: str) -> str:
    return "RMSE" if metric == "rmse" else "Macro F1"


def show_profile(frame: pd.DataFrame, target: str) -> None:
    report = profile_dataframe(frame, target=target)
    overview = report["overview"]
    columns = st.columns(4)
    columns[0].metric("Rows", f"{overview['rows']:,}")
    columns[1].metric("Columns", f"{overview['columns']:,}")
    columns[2].metric("Missing cells", f"{overview['missing_cells']:,} ({overview['missing_pct']:.1f}%)")
    columns[3].metric("Exact duplicate rows", f"{overview['duplicate_rows']:,}")
    st.caption("Duplicate counts include all columns. Repeated records and statistical outliers can be valid observations.")

    details = pd.DataFrame(report["columns"])
    if not details.empty:
        st.subheader("Column checks")
        st.dataframe(details, hide_index=True)
        missing = details.loc[details.missing_count.gt(0), ["name", "missing_pct"]]
        if not missing.empty:
            st.bar_chart(missing.set_index("name")["missing_pct"], y_label="Missing cells (%)")

    left, right = st.columns(2)
    with left:
        st.subheader("Potential numeric outliers")
        if report["outliers"]:
            st.dataframe(pd.DataFrame(report["outliers"]), hide_index=True)
        else:
            st.info("No numeric values crossed the 1.5-IQR review bounds.")
        st.caption("An IQR flag is a review prompt, not proof of an error.")
    with right:
        st.subheader("Text pattern variants")
        if report["inconsistent_patterns"]:
            for item in report["inconsistent_patterns"]:
                variants = ", ".join(f"{part['value']} ({part['count']})" for part in item["variants"])
                st.markdown(f"**{item['column']}** · {item['affected_rows']} affected rows")
                st.caption(f"Variants: {variants}")
        else:
            st.info("No case, spacing, or Unicode variants were flagged.")
    with st.expander("Profile notes and JSON export"):
        for note in report["notes"]:
            st.write(f"• {note}")
        st.download_button("Download quality profile", json.dumps(report, indent=2),
                           file_name="datasentry_quality_profile.json", mime="application/json")


def _run_label(row: pd.Series) -> str:
    return (f"{STRATEGY_NAMES.get(row.strategy, row.strategy)} · "
            f"{MODEL_NAMES.get(row.model, row.model)} · "
            f"{MECHANISM_NAMES.get(row.mechanism, row.mechanism)} · "
            f"{row.level:.0%} · seed {row.seed}")


def show_results(results: pd.DataFrame) -> None:
    try:
        summary, metric = summarize_results(results)
    except ValueError as exc:
        st.error(f"Results could not be summarized: {exc}")
        return
    task = results.task.iloc[0]
    primary = _metric_name(metric)
    direction = "lower" if task == "regression" else "higher"
    st.success(f"Completed {len(results):,} held-out model comparisons. {primary}: {direction} is better.")
    if "convergence_warning" in results.columns:
        warning_count = int(results["convergence_warning"].fillna(False).sum())
        if warning_count:
            st.warning(f"The neural model reached its iteration limit in {warning_count} run(s). "
                       "Interpret those MLP scores as results for this fixed training budget.")
    if "validated" in set(results.strategy):
        st.info("Training-validation selection chooses a recipe using only training rows. Its held-out result can still be worse than median / mode.")
    if set(results.strategy).intersection({"dedup", "normalize"}):
        st.caption("Duplicate removal and text normalization are optional checks; they are separate from the four-recipe research comparison.")

    st.subheader("Paired comparison")
    improvement_label = ("Improvement vs median / mode (RMSE units)" if task == "regression"
                         else "Improvement vs median / mode (Macro F1 points)")
    display = summary.rename(columns={
        "mechanism": "Corruption", "level": "Training cells changed (%)", "strategy": "Cleaning",
        "model": "Model", "primary_mean": f"Mean {primary}",
        "primary_sd": "Across-split SD", "improvement_mean": improvement_label,
        "seeds": "Splits",
    }).copy()
    display["Training cells changed (%)"] *= 100
    display["Corruption"] = display["Corruption"].map(MECHANISM_NAMES)
    display["Cleaning"] = display["Cleaning"].map(STRATEGY_NAMES)
    display["Model"] = display["Model"].map(MODEL_NAMES)
    st.dataframe(display.round(4), hide_index=True)
    st.caption("Positive improvement favors the listed strategy. Each comparison uses the same model, split, and corruption mask as median / mode. SD needs more than one split.")

    chart_left, chart_right = st.columns(2)
    with chart_left:
        view_model = st.selectbox("Chart model", sorted(results.model.unique()),
                                  format_func=lambda value: MODEL_NAMES.get(value, value))
    with chart_right:
        view_mechanism = st.selectbox("Chart corruption", sorted(results.mechanism.unique()),
                                      format_func=lambda value: MECHANISM_NAMES.get(value, value))
    chart_rows = summary.loc[summary.model.eq(view_model) & summary.mechanism.eq(view_mechanism)]
    chart = chart_rows.pivot(index="level", columns="strategy", values="primary_mean")
    chart.columns = [STRATEGY_NAMES.get(column, column) for column in chart.columns]
    chart.index = (chart.index * 100).round().astype(int)
    if len(chart) > 1:
        st.line_chart(chart, x_label="Affected training cells (%)", y_label=f"Held-out {primary}")
    else:
        st.bar_chart(chart.T, x_label="Cleaning strategy", y_label=f"Held-out {primary}")
    st.caption("Only training feature cells receive synthetic corruption. The held-out rows are not synthetically corrupted.")

    st.subheader("Inspect one run")
    run_options = results.reset_index(drop=True)
    choice = st.selectbox("Run", range(len(run_options)),
                          format_func=lambda index: _run_label(run_options.iloc[index]))
    row = run_options.iloc[choice]
    info = st.columns(4)
    if task == "regression":
        info[0].metric("RMSE", f"{row.rmse:.3f}")
        info[1].metric("MAE", f"{row.mae:.3f}")
        info[2].metric("R²", f"{row.r2:.3f}")
    else:
        info[0].metric("Macro F1", f"{row.macro_f1:.3f}")
        info[1].metric("Balanced accuracy", f"{row.balanced_accuracy:.3f}")
        info[2].metric("Accuracy", f"{row.accuracy:.3f}")
    info[3].metric("Test rows", f"{row.test_rows:,}")
    action = STRATEGY_NAMES.get(row.selected_strategy, row.selected_strategy)
    if row.strategy in {"dedup", "normalize"}:
        action += " with median / mode preprocessing"
    st.caption(f"Applied action: **{action}**. Affected training feature cells: {row.affected_cells:,}.")

    if task == "classification":
        if "ordinal_mae" in results.columns and pd.notna(row.get("ordinal_mae")):
            st.metric("Ordinal rating error (MAE)", f"{row.ordinal_mae:.3f}",
                      help="Average absolute distance between the predicted and actual numeric rating.")
        labels = json.loads(row.class_labels)
        support = json.loads(row.test_class_support)
        matrix = pd.DataFrame(json.loads(row.confusion_matrix),
                              index=pd.Index(labels, name="Actual"),
                              columns=pd.Index(labels, name="Predicted"))
        unpredicted = [label for label, count, predicted in
                       zip(labels, support, matrix.sum(axis=0).tolist())
                       if count > 0 and predicted == 0]
        if unpredicted:
            st.warning("This model did not predict the following held-out classes: "
                       + ", ".join(unpredicted)
                       + ". Check the confusion matrix before judging performance by accuracy alone.")
        left, right = st.columns([1, 2])
        with left:
            st.markdown("**Held-out class support**")
            st.dataframe(pd.DataFrame({"Rating / class": labels, "Test rows": support}),
                         hide_index=True)
        with right:
            st.markdown("**Confusion matrix**")
            st.dataframe(matrix)
        st.caption("Diagonal cells are correct predictions. Off-diagonal cells show which classes were confused.")

    with st.expander("All run records and export"):
        st.dataframe(results, hide_index=True)
        st.download_button("Download run records (CSV)", results.to_csv(index=False),
                           file_name="datasentry_experiment_results.csv", mime="text/csv")


def _source_data() -> tuple[bytes, dict, str] | None:
    with st.sidebar:
        st.header("1 · Choose data")
        source = st.selectbox("Dataset", [*EXAMPLES, "Upload a CSV"])
        if source == "Upload a CSV":
            upload = st.file_uploader("CSV file", type="csv")
            delimiter = st.selectbox("Delimiter", ["Auto detect", "Comma", "Semicolon", "Tab", "Pipe"])
            st.caption("UTF-8 CSV · up to 20 MiB, 20,000 rows, 100 columns.")
            if upload is None:
                return None
            content = upload.getvalue()
            preset = {"target": None, "task": "regression", "drop": (),
                      "categorical": (), "ordinal": False, "description": "Your uploaded dataset."}
            return content, preset, delimiter.lower().replace(" detect", "")
        preset = EXAMPLES[source]
        st.caption(preset["description"])
        return (ROOT / "data" / preset["file"]).read_bytes(), preset, "comma"


def main() -> None:
    st.title("DataSentry AI")
    st.markdown("**Find data quality issues. Measure whether cleaning helps prediction.**")
    st.caption("Profile a tabular CSV, choose a prediction task, then compare cleaning strategies on matched held-out data.")
    source = _source_data()
    if source is None:
        st.info("Select a bundled example or upload a CSV to begin.")
        return
    content, preset, delimiter = source
    source_sha = hashlib.sha256(content).hexdigest()
    token = source_sha[:12]
    try:
        frame = read_csv_bytes(content, delimiter=delimiter)
    except (OSError, ValueError, TypeError) as exc:
        st.error(f"Could not load the CSV: {exc}")
        return

    with st.sidebar:
        st.header("2 · Define prediction")
        default_target = preset["target"] if preset["target"] in frame.columns else frame.columns[-1]
        target = st.selectbox("Target column", list(frame.columns),
                              index=frame.columns.get_loc(default_target), key=f"target-{token}")
        task = st.radio("Task", ("regression", "classification"),
                        index=0 if preset["task"] == "regression" else 1,
                        format_func=lambda item: item.title(), horizontal=True,
                        key=f"task-{token}-{target}")
        if pd.api.types.is_numeric_dtype(frame[target]) and frame[target].nunique(dropna=True) <= 12:
            st.caption("A numeric target can still represent classes. Confirm the task based on what the numbers mean.")
        ordinal = False
        if task == "classification" and pd.api.types.is_numeric_dtype(frame[target]):
            ordinal = st.checkbox("Ordered numeric classes", value=bool(preset["ordinal"]),
                                  help="Adds the average number of rating points missed as a supplementary metric.",
                                  key=f"ordinal-{token}-{target}")
        feature_options = [name for name in frame.columns if name != target]
        defaults = [name for name in preset["drop"] if name in feature_options]
        exclusions = st.multiselect("Exclude unavailable, ID, or leakage-prone columns",
                                    feature_options, default=defaults,
                                    key=f"drop-{token}-{target}")
        remaining_numeric = [name for name in feature_options if name not in exclusions
                             and pd.api.types.is_numeric_dtype(frame[name])]
        categorical_defaults = [name for name in preset["categorical"] if name in remaining_numeric]
        categorical = st.multiselect("Numeric codes that are categories", remaining_numeric,
                                     default=categorical_defaults,
                                     help="Examples: orientation codes or numbered categories. They will be one-hot encoded.",
                                     key=f"cat-{token}-{target}-{task}")
        st.caption("You decide which columns are known when a prediction is made. DataSentry cannot infer every source of leakage.")

    overview, experiment, guide = st.tabs(["01  Data quality", "02  Compare cleaning", "03  How to read results"])
    with overview:
        st.subheader("Dataset preview")
        st.dataframe(frame.head(20), hide_index=True)
        show_profile(frame, target)
    with experiment:
        if frame[target].isna().any():
            st.error("The target contains missing labels. Resolve or exclude those rows before comparing models; target values are never imputed.")
            return
        if task == "regression" and not pd.api.types.is_numeric_dtype(frame[target]):
            st.error("Regression needs a numeric target. Choose classification for category labels.")
            return
        st.markdown("**Configure a paired comparison**")
        st.caption("Every strategy receives the same split and corruption mask. Only training features are synthetically changed.")
        left, right = st.columns(2)
        with left:
            mechanisms = st.multiselect("Training-data challenge", list(MECHANISM_NAMES),
                                        default=["mcar", "extreme"], format_func=lambda item: MECHANISM_NAMES[item],
                                        key=f"mechanisms-{token}-{task}")
            levels_pct = st.multiselect("Affected training cells (%)", [0, 5, 15, 30], default=[0, 15],
                                        key=f"levels-{token}-{task}")
            strategies = st.multiselect("Cleaning strategies", list(STRATEGY_NAMES),
                                        default=["median", "knn", "iqr", "adaptive"],
                                        format_func=lambda item: STRATEGY_NAMES[item],
                                        key=f"strategies-{token}-{task}")
            st.caption("Training-validation selection tests three recipes inside each training split. "
                       "Add it when you want a measured recommendation; it takes longer.")
        with right:
            available_models = (["dummy", "ridge", "forest", "mlp"] if task == "regression"
                                else ["dummy", "logistic", "forest", "mlp"])
            default_models = ["ridge", "forest"] if task == "regression" else ["logistic", "forest"]
            models = st.multiselect("Models", available_models, default=default_models,
                                    format_func=lambda item: MODEL_NAMES[item],
                                    key=f"models-{token}-{task}")
            seed_count = st.slider("Repeated grouped splits", min_value=1, max_value=5, value=1,
                                   key=f"seeds-{token}-{task}")
            st.caption("More splits increase runtime and show how much the result varies.")
            if "mlp" in models:
                st.caption("The small neural MLP uses a fixed training budget; convergence warnings can limit its result.")
        if "median" not in strategies:
            st.warning("Include Median / mode so every strategy has a matched reference.")
        if task == "classification":
            counts = frame[target].value_counts(dropna=False)
            st.caption(f"Observed classes: {len(counts)}. Smallest class: {int(counts.min())} rows. "
                       "Grouped splitting may require more examples for a rare class.")
        config = ExperimentConfig(
            seeds=SEEDS[:seed_count], levels=tuple(value / 100 for value in sorted(levels_pct)),
            mechanisms=tuple(mechanisms), strategies=tuple(strategies), models=tuple(models),
            task=task, ordinal_target=ordinal, drop_columns=tuple(exclusions),
            categorical_columns=tuple(categorical),
        )
        valid = bool(mechanisms and levels_pct and models and strategies and "median" in strategies)
        if "extreme" in mechanisms and not any(name not in categorical for name in remaining_numeric):
            st.warning("Numeric-extreme corruption needs at least one numeric measurement feature.")
            valid = False
        if valid:
            try:
                fits = check_interactive_run(frame, target, config)
                st.caption(f"Estimated work: up to **{fits:,} model fits**, including inner validation when selected. "
                           "The interactive limit is 120; use fewer settings for a quicker run.")
            except (ValueError, KeyError) as exc:
                st.warning(str(exc))
                valid = False
        run_spec = (source_sha, target, task, ordinal, tuple(exclusions), tuple(categorical),
                    tuple(mechanisms), tuple(sorted(levels_pct)), tuple(strategies), tuple(models), seed_count)
        if st.button("Run comparison", type="primary", disabled=not valid):
            st.session_state.pop("results", None)
            st.session_state.pop("results_spec", None)
            with st.spinner("Fitting models on paired training splits…"):
                try:
                    st.session_state["results"] = run_experiment(frame, target, config)
                    st.session_state["results_spec"] = run_spec
                except (TypeError, ValueError, KeyError) as exc:
                    st.error(f"Comparison could not run: {exc}")
        if st.session_state.get("results_spec") == run_spec:
            show_results(st.session_state["results"])
    with guide:
        st.subheader("What this comparison answers")
        st.markdown("""1. DataSentry groups identical feature rows and makes a held-out split.
2. It damages a chosen fraction of **training feature cells** for a controlled challenge. The target and held-out rows stay unchanged.
3. Each cleaning method and model fits on the training side. The validation-based method chooses its recipe within that side.
4. The same held-out rows score every method in a matched condition.
5. A positive improvement versus median / mode means lower RMSE for regression or higher macro F1 for classification.""")
        st.markdown("**Challenge settings:** At 0%, no synthetic cells are changed. Random missingness hides selected training values; feature-dependent missingness hides values more often when another observed feature is high; numeric extremes replace selected numeric training values with deliberately distant numbers. The percentage counts eligible training feature cells, not rows.")
        st.markdown("**Terms:** RMSE is the typical size of a numeric prediction error with large mistakes penalized more. Macro F1 averages class-level precision and recall equally, including rare classes. A confusion matrix counts actual versus predicted classes. An IQR outlier is only a statistical flag.")
        st.info("If this app runs on a shared server, uploaded CSV data are processed on that server. Run it locally for sensitive data.")


if __name__ == "__main__":
    main()
