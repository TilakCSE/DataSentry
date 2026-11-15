"""Bounded CSV ingestion for interactive DataSentry sessions."""

from __future__ import annotations

from dataclasses import dataclass
import csv
from io import BytesIO, StringIO

import pandas as pd


@dataclass(frozen=True)
class UploadLimits:
    max_bytes: int = 20 * 1024 * 1024
    max_rows: int = 20_000
    max_columns: int = 100


@dataclass(frozen=True)
class InteractiveRunLimits:
    """Conservative limits for a shared interactive process, not the CLI."""

    max_fits: int = 120
    max_encoded_features: int = 500
    max_knn_rows: int = 3_000


def check_interactive_run(frame: pd.DataFrame, target: str, config,
                          limits: InteractiveRunLimits | None = None) -> int:
    """Return an upper bound on fits or explain why a run is too large.

    This is a preflight check for the UI. The reproducible research runner is
    deliberately not limited by these interactive defaults.
    """
    limits = limits or InteractiveRunLimits()
    models = config.models if config.models is not None else (
        ("ridge", "forest", "mlp") if config.task == "regression"
        else ("logistic", "forest", "mlp")
    )
    conditions = len(config.seeds) * len(config.levels) * len(config.mechanisms) * len(models)
    fits = conditions * (len(config.strategies) + 9 * ("validated" in config.strategies))
    if fits > limits.max_fits:
        raise ValueError(f"This comparison needs about {fits:,} model fits; "
                         f"the interactive limit is {limits.max_fits:,}. Select fewer settings.")
    features = frame.drop(columns=[target, *config.drop_columns])
    categorical = [name for name in features if name in config.categorical_columns
                   or not pd.api.types.is_numeric_dtype(features[name])]
    numeric_count = len(features.columns) - len(categorical)
    encoded = numeric_count + sum(max(1, features[name].nunique(dropna=True)) for name in categorical)
    if encoded > limits.max_encoded_features:
        raise ValueError(f"Categorical encoding may create about {encoded:,} features; "
                         f"the interactive limit is {limits.max_encoded_features:,}. Exclude ID/text columns.")
    if len(frame) > limits.max_knn_rows and set(config.strategies).intersection({"knn", "validated", "adaptive"}):
        raise ValueError(f"KNN-based comparisons are limited to {limits.max_knn_rows:,} rows "
                         "in the interactive app. Select median/IQR or use the research CLI.")
    return fits


def read_csv_bytes(content: bytes, delimiter: str = "auto",
                   limits: UploadLimits | None = None) -> pd.DataFrame:
    """Parse a UTF-8 CSV without silently renaming duplicate headers.

    This deliberately bounded path is for interactive uploads. The separate
    research CLI can still read its verified source datasets directly.
    """
    limits = limits or UploadLimits()
    if not content:
        raise ValueError("The CSV is empty")
    if len(content) > limits.max_bytes:
        raise ValueError(f"CSV exceeds the {limits.max_bytes // (1024 * 1024)} MiB upload limit")
    try:
        decoded = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("CSV must be UTF-8 encoded") from exc
    if "\x00" in decoded:
        raise ValueError("CSV contains a NUL byte and cannot be parsed safely")
    separators = {"comma": ",", "semicolon": ";", "tab": "\t", "pipe": "|"}
    if delimiter == "auto":
        try:
            separator = csv.Sniffer().sniff(decoded[:8192], delimiters=",;\t|").delimiter
        except csv.Error:
            separator = ","
    elif delimiter in separators:
        separator = separators[delimiter]
    elif delimiter in separators.values():
        separator = delimiter
    else:
        raise ValueError("Unsupported CSV delimiter")
    try:
        header = next(csv.reader(StringIO(decoded), delimiter=separator))
    except (csv.Error, StopIteration) as exc:
        raise ValueError("CSV has no readable header") from exc
    if len(header) < 2:
        raise ValueError("CSV needs at least two columns: a feature and a target")
    if len(header) > limits.max_columns:
        raise ValueError(f"CSV has more than {limits.max_columns} columns")
    if any(not name.strip() for name in header):
        raise ValueError("CSV contains a blank column name")
    if len(header) != len(set(header)):
        raise ValueError("CSV contains duplicate column names")
    try:
        frame = pd.read_csv(BytesIO(content), sep=separator, nrows=limits.max_rows + 1,
                            encoding="utf-8-sig", on_bad_lines="error")
    except (pd.errors.ParserError, UnicodeError) as exc:
        raise ValueError(f"CSV could not be parsed: {exc}") from exc
    if len(frame) > limits.max_rows:
        raise ValueError(f"CSV has more than {limits.max_rows:,} rows")
    if frame.empty:
        raise ValueError("CSV contains no data rows")
    return frame
