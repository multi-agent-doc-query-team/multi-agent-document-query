import math
import logging
from typing import Callable, Dict, Any, Optional, List, Tuple, Union
from uuid import UUID
import pandas as pd
import numpy as np

from app.contracts import CalculationPacket

logger = logging.getLogger(__name__)


def _source_row_id(index: Any) -> str:
    """Preserve parser-generated row IDs instead of inventing new provenance."""
    value = str(index)
    if value.startswith("row_"):
        return value
    try:
        UUID(value)
        return value
    except (ValueError, AttributeError):
        return f"row_{value}"


def _apply_filters(df: pd.DataFrame, filters: Optional[Dict[str, Any]]) -> Tuple[pd.DataFrame, List[str]]:
    """
    Applies deterministic filters to a DataFrame.
    Supports equality (`col: val`), comparison ops (`col: {op: '>', val: 10}` or `col: {gt: 10}`),
    and `in` lists (`col: {in: [a, b]}`).
    Returns filtered DataFrame and source row indices.
    """
    if filters is not None and not isinstance(filters, dict):
        raise ValueError("Filters must be a mapping of column names to conditions.")

    if df is None or df.empty or not filters:
        source_rows = [_source_row_id(i) for i in df.index] if df is not None else []
        return (df if df is not None else pd.DataFrame()), source_rows

    filtered_df = df.copy()

    for col, cond in filters.items():
        if col not in filtered_df.columns:
            raise ValueError(f"Filter column '{col}' not found in dataset.")

        try:
            if isinstance(cond, dict):
                if set(cond) == {"op", "val"}:
                    op, val = cond["op"], cond["val"]
                    if op == "==":
                        filtered_df = filtered_df[filtered_df[col] == val]
                    elif op == "!=":
                        filtered_df = filtered_df[filtered_df[col] != val]
                    elif op == ">":
                        filtered_df = filtered_df[filtered_df[col] > val]
                    elif op == ">=":
                        filtered_df = filtered_df[filtered_df[col] >= val]
                    elif op == "<":
                        filtered_df = filtered_df[filtered_df[col] < val]
                    elif op == "<=":
                        filtered_df = filtered_df[filtered_df[col] <= val]
                    else:
                        raise ValueError(f"Unsupported filter operator '{op}' for column '{col}'.")
                elif len(cond) == 1:
                    operator, value = next(iter(cond.items()))
                    if operator == "gt":
                        filtered_df = filtered_df[filtered_df[col] > value]
                    elif operator == "gte":
                        filtered_df = filtered_df[filtered_df[col] >= value]
                    elif operator == "lt":
                        filtered_df = filtered_df[filtered_df[col] < value]
                    elif operator == "lte":
                        filtered_df = filtered_df[filtered_df[col] <= value]
                    elif operator == "eq":
                        filtered_df = filtered_df[filtered_df[col] == value]
                    elif operator == "neq":
                        filtered_df = filtered_df[filtered_df[col] != value]
                    elif operator == "in":
                        if not isinstance(value, list):
                            raise ValueError(f"Filter operator 'in' for column '{col}' requires a list.")
                        filtered_df = filtered_df[filtered_df[col].isin(value)]
                    else:
                        raise ValueError(f"Unsupported filter operator '{operator}' for column '{col}'.")
                else:
                    raise ValueError(
                        f"Malformed filter condition for column '{col}'; use {{'op': ..., 'val': ...}} "
                        "or one supported shorthand operator."
                    )
            elif isinstance(cond, (list, tuple)):
                filtered_df = filtered_df[filtered_df[col].isin(cond)]
            else:
                if isinstance(cond, str):
                    exact_match = (filtered_df[col] == cond)
                    if not exact_match.any():
                        filtered_df = filtered_df[filtered_df[col].astype(str).str.contains(cond, case=False, na=False)]
                    else:
                        filtered_df = filtered_df[exact_match]
                else:
                    filtered_df = filtered_df[filtered_df[col] == cond]
        except (TypeError, ValueError) as exc:
            if isinstance(exc, ValueError) and (
                "Unsupported filter" in str(exc)
                or "Malformed filter" in str(exc)
                or "requires a list" in str(exc)
            ):
                raise
            raise ValueError(
                f"Filter value for column '{col}' is incompatible with its data type: {exc}"
            ) from exc

    source_rows = [_source_row_id(i) for i in filtered_df.index]
    return filtered_df, source_rows


def _filter_error_packet(
    operation: str,
    inputs: Dict[str, Any],
    filters: Optional[Dict[str, Any]],
    source_file: str,
    source_sheet: Optional[str],
    error: ValueError,
) -> CalculationPacket:
    return CalculationPacket(
        operation=operation,
        inputs=inputs,
        filters=filters,
        result=None,
        source_file=source_file,
        source_sheet=source_sheet,
        status="error",
        error_message=str(error),
    )


def _validated_numeric_series(series: pd.Series, column: str) -> pd.Series:
    """Convert numeric text while rejecting non-null values that cannot be converted."""
    converted = pd.to_numeric(series, errors="coerce")
    invalid_mask = series.notna() & converted.isna()
    if invalid_mask.any():
        invalid_rows = [_source_row_id(index) for index in series.index[invalid_mask]]
        raise ValueError(
            f"Column '{column}' contains non-numeric values at {invalid_rows}; "
            "calculation was not executed."
        )
    return converted


def _numeric_error_packet(
    operation: str,
    inputs: Dict[str, Any],
    filters: Optional[Dict[str, Any]],
    source_rows: List[str],
    source_file: str,
    source_sheet: Optional[str],
    error: ValueError,
) -> CalculationPacket:
    return CalculationPacket(
        operation=operation,
        inputs=inputs,
        filters=filters,
        result=None,
        source_rows=source_rows,
        source_file=source_file,
        source_sheet=source_sheet,
        status="error",
        error_message=str(error),
    )


def inspect_schema(df: pd.DataFrame, source_file: str, source_sheet: Optional[str] = None) -> CalculationPacket:
    """Inspects DataFrame schema, row count, column data types, and missing values."""
    if df is None:
        return CalculationPacket(
            operation="inspect_schema",
            inputs={"source_file": source_file, "source_sheet": source_sheet},
            result=None,
            source_file=source_file,
            source_sheet=source_sheet,
            status="error",
            error_message="DataFrame is None"
        )

    col_info = {}
    for col in df.columns:
        col_info[str(col)] = {
            "dtype": str(df[col].dtype),
            "null_count": int(df[col].isnull().sum()),
            "non_null_count": int(df[col].notnull().sum())
        }

    result = {
        "row_count": len(df),
        "column_count": len(df.columns),
        "columns": col_info
    }

    return CalculationPacket(
        operation="inspect_schema",
        inputs={"source_file": source_file, "source_sheet": source_sheet},
        result=result,
        source_rows=[_source_row_id(i) for i in df.index],
        source_file=source_file,
        source_sheet=source_sheet,
        status="success"
    )


def filter_rows(df: pd.DataFrame, filters: Dict[str, Any], source_file: str, source_sheet: Optional[str] = None) -> CalculationPacket:
    """Filters table rows based on input criteria."""
    if df is None:
        return CalculationPacket(
            operation="filter_rows",
            inputs={"filters": filters},
            result=None,
            source_file=source_file,
            source_sheet=source_sheet,
            status="error",
            error_message="DataFrame is None"
        )

    try:
        filtered_df, source_rows = _apply_filters(df, filters)
    except ValueError as exc:
        return _filter_error_packet(
            "filter_rows", {"filters": filters}, filters, source_file, source_sheet, exc
        )

    result = {
        "matching_rows_count": len(filtered_df),
        "sample_data": filtered_df.head(10).to_dict(orient="records")
    }

    return CalculationPacket(
        operation="filter_rows",
        inputs={"filters": filters},
        filters=filters,
        result=result,
        source_rows=source_rows,
        source_file=source_file,
        source_sheet=source_sheet,
        status="success"
    )


def sum_column(df: pd.DataFrame, column: str, filters: Optional[Dict[str, Any]] = None, source_file: str = "", source_sheet: Optional[str] = None) -> CalculationPacket:
    """Calculates sum of a numeric column after applying optional row filters."""
    inputs = {"column": column, "filters": filters, "null_policy": "exclude"}

    if df is None or column not in df.columns:
        return CalculationPacket(
            operation="sum_column",
            inputs=inputs,
            result=None,
            source_file=source_file,
            source_sheet=source_sheet,
            status="error",
            error_message=f"Column '{column}' not found in dataset."
        )

    try:
        filtered_df, source_rows = _apply_filters(df, filters)
    except ValueError as exc:
        return _filter_error_packet(
            "sum_column", inputs, filters, source_file, source_sheet, exc
        )
    try:
        numeric_series = _validated_numeric_series(filtered_df[column], column)
    except ValueError as exc:
        return _numeric_error_packet(
            "sum_column", inputs, filters, source_rows, source_file, source_sheet, exc
        )

    if numeric_series.dropna().empty:
        return CalculationPacket(
            operation="sum_column",
            inputs=inputs,
            filters=filters,
            result=None,
            source_rows=source_rows,
            source_file=source_file,
            source_sheet=source_sheet,
            status="error",
            error_message=f"No valid numeric data in column '{column}' to compute sum."
        )

    total_sum = float(numeric_series.sum(skipna=True))

    return CalculationPacket(
        operation="sum_column",
        inputs=inputs,
        filters=filters,
        result=total_sum,
        source_rows=source_rows,
        source_file=source_file,
        source_sheet=source_sheet,
        status="success"
    )


def min_max_column(df: pd.DataFrame, column: str, filters: Optional[Dict[str, Any]] = None, source_file: str = "", source_sheet: Optional[str] = None) -> CalculationPacket:
    """Calculates min and max of a numeric column after applying optional row filters."""
    inputs = {"column": column, "filters": filters, "null_policy": "exclude"}

    if df is None or column not in df.columns:
        return CalculationPacket(
            operation="min_max_column",
            inputs=inputs,
            result=None,
            source_file=source_file,
            source_sheet=source_sheet,
            status="error",
            error_message=f"Column '{column}' not found in dataset."
        )

    try:
        filtered_df, source_rows = _apply_filters(df, filters)
    except ValueError as exc:
        return _filter_error_packet(
            "min_max_column", inputs, filters, source_file, source_sheet, exc
        )
    try:
        numeric_series = _validated_numeric_series(filtered_df[column], column).dropna()
    except ValueError as exc:
        return _numeric_error_packet(
            "min_max_column", inputs, filters, source_rows, source_file, source_sheet, exc
        )

    if numeric_series.empty:
        return CalculationPacket(
            operation="min_max_column",
            inputs=inputs,
            filters=filters,
            result=None,
            source_rows=source_rows,
            source_file=source_file,
            source_sheet=source_sheet,
            status="error",
            error_message=f"No valid numeric data in column '{column}' to compute min/max."
        )

    result_val = {
        "min": float(numeric_series.min()),
        "max": float(numeric_series.max()),
        "min_row": _source_row_id(numeric_series.idxmin()),
        "max_row": _source_row_id(numeric_series.idxmax())
    }

    return CalculationPacket(
        operation="min_max_column",
        inputs=inputs,
        filters=filters,
        result=result_val,
        source_rows=source_rows,
        source_file=source_file,
        source_sheet=source_sheet,
        status="success"
    )


def average_column(df: pd.DataFrame, column: str, filters: Optional[Dict[str, Any]] = None, source_file: str = "", source_sheet: Optional[str] = None) -> CalculationPacket:
    """Calculates average/mean of a numeric column after applying optional row filters."""
    inputs = {"column": column, "filters": filters, "null_policy": "exclude"}

    if df is None or column not in df.columns:
        return CalculationPacket(
            operation="average_column",
            inputs=inputs,
            result=None,
            source_file=source_file,
            source_sheet=source_sheet,
            status="error",
            error_message=f"Column '{column}' not found in dataset."
        )

    try:
        filtered_df, source_rows = _apply_filters(df, filters)
    except ValueError as exc:
        return _filter_error_packet(
            "average_column", inputs, filters, source_file, source_sheet, exc
        )
    try:
        numeric_series = _validated_numeric_series(filtered_df[column], column).dropna()
    except ValueError as exc:
        return _numeric_error_packet(
            "average_column", inputs, filters, source_rows, source_file, source_sheet, exc
        )

    if numeric_series.empty:
        return CalculationPacket(
            operation="average_column",
            inputs=inputs,
            filters=filters,
            result=None,
            source_rows=source_rows,
            source_file=source_file,
            source_sheet=source_sheet,
            status="error",
            error_message=f"No valid numeric data in column '{column}' to compute average."
        )

    avg_val = float(numeric_series.mean())

    return CalculationPacket(
        operation="average_column",
        inputs=inputs,
        filters=filters,
        result=avg_val,
        source_rows=source_rows,
        source_file=source_file,
        source_sheet=source_sheet,
        status="success"
    )


def group_and_sum(df: pd.DataFrame, group_column: str, sum_column_name: str, filters: Optional[Dict[str, Any]] = None, source_file: str = "", source_sheet: Optional[str] = None) -> CalculationPacket:
    """Groups dataset by a category column and computes total sum for target numeric column."""
    inputs = {
        "group_column": group_column,
        "sum_column": sum_column_name,
        "filters": filters,
        "null_policy": "exclude",
    }

    if df is None:
        return CalculationPacket(
            operation="group_and_sum",
            inputs=inputs,
            result=None,
            source_file=source_file,
            source_sheet=source_sheet,
            status="error",
            error_message="DataFrame is None"
        )

    missing_cols = [c for c in [group_column, sum_column_name] if c not in df.columns]
    if missing_cols:
        return CalculationPacket(
            operation="group_and_sum",
            inputs=inputs,
            result=None,
            source_file=source_file,
            source_sheet=source_sheet,
            status="error",
            error_message=f"Missing column(s) in dataset: {missing_cols}"
        )

    try:
        filtered_df, source_rows = _apply_filters(df, filters)
    except ValueError as exc:
        return _filter_error_packet(
            "group_and_sum", inputs, filters, source_file, source_sheet, exc
        )
    filtered_df = filtered_df.copy()
    try:
        filtered_df[sum_column_name] = _validated_numeric_series(
            filtered_df[sum_column_name], sum_column_name
        )
    except ValueError as exc:
        return _numeric_error_packet(
            "group_and_sum", inputs, filters, source_rows, source_file, source_sheet, exc
        )

    grouped = filtered_df.groupby(group_column)[sum_column_name].sum(skipna=True).to_dict()

    return CalculationPacket(
        operation="group_and_sum",
        inputs=inputs,
        filters=filters,
        result=grouped,
        source_rows=source_rows,
        source_file=source_file,
        source_sheet=source_sheet,
        status="success"
    )


def _calculate_percentage_values(val1: float, val2: float, source_file: str = "", source_sheet: Optional[str] = None) -> CalculationPacket:
    """
    Calculates percentage change from val1 to val2: ((val2 - val1) / abs(val1)) * 100.
    Handles divide-by-zero safely.
    """
    inputs = {"val1": val1, "val2": val2}

    if val1 == 0:
        return CalculationPacket(
            operation="calculate_percentage_change",
            inputs=inputs,
            result=None,
            source_file=source_file,
            source_sheet=source_sheet,
            status="error",
            error_message="Cannot calculate percentage change when initial value (val1) is zero."
        )

    pct_change = float(((val2 - val1) / abs(val1)) * 100.0)

    return CalculationPacket(
        operation="calculate_percentage_change",
        inputs=inputs,
        result=pct_change,
        units="%",
        source_file=source_file,
        source_sheet=source_sheet,
        status="success"
    )


def calculate_percentage_change(
    df: pd.DataFrame,
    start_row_id: str,
    start_column: str,
    end_row_id: str,
    end_column: str,
    source_file: str = "",
    source_sheet: Optional[str] = None,
) -> CalculationPacket:
    """Calculate percentage change from two explicit, traceable table cells."""
    inputs = {
        "start_row_id": str(start_row_id),
        "start_column": str(start_column),
        "end_row_id": str(end_row_id),
        "end_column": str(end_column),
    }
    source_rows = [str(start_row_id), str(end_row_id)]

    if df is None or df.empty:
        return CalculationPacket(
            operation="calculate_percentage_change",
            inputs=inputs,
            result=None,
            source_rows=source_rows,
            source_file=source_file,
            source_sheet=source_sheet,
            status="error",
            error_message="Authorized table is empty; percentage change cannot be calculated.",
        )

    missing_columns = [
        column for column in (start_column, end_column) if column not in df.columns
    ]
    if missing_columns:
        return CalculationPacket(
            operation="calculate_percentage_change",
            inputs=inputs,
            result=None,
            source_rows=source_rows,
            source_file=source_file,
            source_sheet=source_sheet,
            status="error",
            error_message=f"Percentage-change column(s) not found: {missing_columns}.",
        )

    missing_rows = [row_id for row_id in source_rows if row_id not in df.index]
    if missing_rows:
        return CalculationPacket(
            operation="calculate_percentage_change",
            inputs=inputs,
            result=None,
            source_rows=source_rows,
            source_file=source_file,
            source_sheet=source_sheet,
            status="error",
            error_message=f"Percentage-change source row ID(s) not found: {missing_rows}.",
        )

    start_value = pd.to_numeric(
        pd.Series([df.at[str(start_row_id), start_column]]), errors="coerce"
    ).iloc[0]
    end_value = pd.to_numeric(
        pd.Series([df.at[str(end_row_id), end_column]]), errors="coerce"
    ).iloc[0]
    if pd.isna(start_value) or pd.isna(end_value):
        return CalculationPacket(
            operation="calculate_percentage_change",
            inputs=inputs,
            result=None,
            source_rows=source_rows,
            source_file=source_file,
            source_sheet=source_sheet,
            status="error",
            error_message=(
                "Percentage-change source cells must both contain numeric cached values."
            ),
        )

    resolved_inputs = {
        **inputs,
        "start_value": float(start_value),
        "end_value": float(end_value),
    }
    packet = _calculate_percentage_values(
        float(start_value),
        float(end_value),
        source_file=source_file,
        source_sheet=source_sheet,
    )
    return CalculationPacket(
        operation=packet.operation,
        inputs=resolved_inputs,
        filters=packet.filters,
        result=packet.result,
        units=packet.units,
        source_rows=source_rows,
        source_file=packet.source_file,
        source_sheet=packet.source_sheet,
        status=packet.status,
        error_message=packet.error_message,
    )


def compare_columns(df: pd.DataFrame, col1: str, col2: str, filters: Optional[Dict[str, Any]] = None, source_file: str = "", source_sheet: Optional[str] = None) -> CalculationPacket:
    """Compares summary statistics (mean, sum, min, max) between two numeric columns."""
    inputs = {"col1": col1, "col2": col2, "filters": filters, "null_policy": "exclude"}

    if df is None:
        return CalculationPacket(
            operation="compare_columns",
            inputs=inputs,
            result=None,
            source_file=source_file,
            source_sheet=source_sheet,
            status="error",
            error_message="DataFrame is None"
        )

    missing = [c for c in [col1, col2] if c not in df.columns]
    if missing:
        return CalculationPacket(
            operation="compare_columns",
            inputs=inputs,
            result=None,
            source_file=source_file,
            source_sheet=source_sheet,
            status="error",
            error_message=f"Missing column(s) in dataset: {missing}"
        )

    try:
        filtered_df, source_rows = _apply_filters(df, filters)
    except ValueError as exc:
        return _filter_error_packet(
            "compare_columns", inputs, filters, source_file, source_sheet, exc
        )
    try:
        s1 = _validated_numeric_series(filtered_df[col1], col1).dropna()
        s2 = _validated_numeric_series(filtered_df[col2], col2).dropna()
    except ValueError as exc:
        return _numeric_error_packet(
            "compare_columns", inputs, filters, source_rows, source_file, source_sheet, exc
        )

    res = {
        col1: {
            "mean": float(s1.mean()) if not s1.empty else None,
            "sum": float(s1.sum()) if not s1.empty else None,
            "min": float(s1.min()) if not s1.empty else None,
            "max": float(s1.max()) if not s1.empty else None,
            "count": len(s1)
        },
        col2: {
            "mean": float(s2.mean()) if not s2.empty else None,
            "sum": float(s2.sum()) if not s2.empty else None,
            "min": float(s2.min()) if not s2.empty else None,
            "max": float(s2.max()) if not s2.empty else None,
            "count": len(s2)
        },
        "mean_difference": float(s2.mean() - s1.mean()) if (not s1.empty and not s2.empty) else None
    }

    return CalculationPacket(
        operation="compare_columns",
        inputs=inputs,
        filters=filters,
        result=res,
        source_rows=source_rows,
        source_file=source_file,
        source_sheet=source_sheet,
        status="success"
    )


def analyze_las_interval(
    las_df: pd.DataFrame,
    curve: str,
    start_depth: float,
    stop_depth: float,
    depth_curve: Optional[str] = "DEPT",
    null_value: Optional[float] = -999.25,
    depth_unit: Optional[str] = None,
    source_file: str = "",
    source_sheet: Optional[str] = None,
) -> CalculationPacket:
    """
    Analyzes LAS curve values (min, max, mean, sample count, null count)
    within a specified depth interval [start_depth, stop_depth].
    """
    inputs = {
        "curve": curve,
        "start_depth": start_depth,
        "stop_depth": stop_depth,
        "depth_curve": depth_curve,
        "null_value": null_value,
        "depth_unit": depth_unit,
    }

    if las_df is None or las_df.empty:
        return CalculationPacket(
            operation="analyze_las_interval",
            inputs=inputs,
            result=None,
            source_file=source_file,
            source_sheet=source_sheet,
            status="error",
            error_message="LAS DataFrame is empty or None"
        )

    # Determine depth index / column
    if not depth_curve:
        return CalculationPacket(
            operation="analyze_las_interval",
            inputs=inputs,
            result=None,
            source_file=source_file,
            source_sheet=source_sheet,
            status="error",
            error_message="LAS schema does not declare a depth_column.",
        )
    if depth_curve in las_df.columns:
        depth_series = las_df[depth_curve]
    elif las_df.index.name and str(las_df.index.name) == str(depth_curve):
        depth_series = las_df.index.to_series()
    else:
        return CalculationPacket(
            operation="analyze_las_interval",
            inputs=inputs,
            result=None,
            source_file=source_file,
            source_sheet=source_sheet,
            status="error",
            error_message=(
                f"Depth column '{depth_curve}' not found in LAS dataset. "
                f"Available columns: {list(las_df.columns)}"
            ),
        )

    if curve not in las_df.columns:
        return CalculationPacket(
            operation="analyze_las_interval",
            inputs=inputs,
            result=None,
            source_file=source_file,
            source_sheet=source_sheet,
            status="error",
            error_message=f"Curve '{curve}' not found in LAS dataset. Available curves: {list(las_df.columns)}"
        )

    min_d, max_d = min(start_depth, stop_depth), max(start_depth, stop_depth)
    mask = (depth_series >= min_d) & (depth_series <= max_d)
    interval_df = las_df[mask]

    source_rows = [_source_row_id(idx) for idx in interval_df.index]

    raw_vals = interval_df[curve]
    # Filter null markers
    valid_vals = raw_vals.notnull()
    if null_value is not None:
        valid_vals &= raw_vals != null_value
    valid_vals = raw_vals[valid_vals]

    if valid_vals.empty:
        result = {
            "curve": curve,
            "start_depth": start_depth,
            "stop_depth": stop_depth,
            "depth_unit": depth_unit,
            "total_samples": len(interval_df),
            "valid_samples": 0,
            "null_count": len(raw_vals) - len(valid_vals),
            "mean": None,
            "min": None,
            "max": None
        }
    else:
        result = {
            "curve": curve,
            "start_depth": start_depth,
            "stop_depth": stop_depth,
            "depth_unit": depth_unit,
            "total_samples": len(interval_df),
            "valid_samples": len(valid_vals),
            "null_count": int(
                ((raw_vals == null_value).sum() if null_value is not None else 0)
                + raw_vals.isnull().sum()
            ),
            "mean": float(valid_vals.mean()),
            "min": float(valid_vals.min()),
            "max": float(valid_vals.max())
        }

    return CalculationPacket(
        operation="analyze_las_interval",
        inputs=inputs,
        result=result,
        source_rows=source_rows,
        source_file=source_file,
        source_sheet=source_sheet,
        status="success"
    )


# Approved operation registry allowlist
APPROVED_OPERATIONS = {
    "inspect_schema": inspect_schema,
    "filter_rows": filter_rows,
    "sum_column": sum_column,
    "average_column": average_column,
    "min_max_column": min_max_column,
    "group_and_sum": group_and_sum,
    "calculate_percentage_change": calculate_percentage_change,
    "compare_columns": compare_columns,
    "analyze_las_interval": analyze_las_interval,
}


def _execute_dataframe_calculation(
    operation: str,
    df: Optional[pd.DataFrame] = None,
    kwargs: Optional[Dict[str, Any]] = None,
    source_file: str = "",
    source_sheet: Optional[str] = None
) -> CalculationPacket:
    """
    Central dispatcher facade for Agent 3 tool execution.
    Only allows pre-approved deterministic operations. Rejects arbitrary code/SQL.
    """
    kwargs = kwargs or {}

    if operation not in APPROVED_OPERATIONS:
        return CalculationPacket(
            operation=operation,
            inputs=kwargs,
            result=None,
            source_file=source_file,
            source_sheet=source_sheet,
            status="error",
            error_message=f"Operation '{operation}' is not an approved controlled calculation tool."
        )

    op_func = APPROVED_OPERATIONS[operation]

    try:
        if operation == "calculate_percentage_change":
            grounded_keys = {
                "start_row_id",
                "start_column",
                "end_row_id",
                "end_column",
            }
            if grounded_keys.issubset(kwargs):
                return calculate_percentage_change(
                    df=df,
                    start_row_id=str(kwargs["start_row_id"]),
                    start_column=str(kwargs["start_column"]),
                    end_row_id=str(kwargs["end_row_id"]),
                    end_column=str(kwargs["end_column"]),
                    source_file=source_file,
                    source_sheet=source_sheet,
                )
            return CalculationPacket(
                operation=operation,
                inputs=kwargs,
                result=None,
                source_file=source_file,
                source_sheet=source_sheet,
                status="error",
                error_message=(
                    "calculate_percentage_change requires start_row_id, start_column, "
                    "end_row_id, and end_column. Free scalar operands are not accepted."
                ),
            )
        elif operation == "inspect_schema":
            return op_func(df=df, source_file=source_file, source_sheet=source_sheet)
        elif operation == "filter_rows":
            filters = kwargs.get("filters", {})
            return op_func(df=df, filters=filters, source_file=source_file, source_sheet=source_sheet)
        elif operation in {"sum_column", "average_column", "min_max_column"}:
            column = kwargs.get("column", "")
            filters = kwargs.get("filters")
            return op_func(df=df, column=column, filters=filters, source_file=source_file, source_sheet=source_sheet)
        elif operation == "group_and_sum":
            group_col = kwargs.get("group_column", "")
            sum_col = kwargs.get("sum_column", "")
            filters = kwargs.get("filters")
            return op_func(df=df, group_column=group_col, sum_column_name=sum_col, filters=filters, source_file=source_file, source_sheet=source_sheet)
        elif operation == "compare_columns":
            col1 = kwargs.get("col1", "")
            col2 = kwargs.get("col2", "")
            filters = kwargs.get("filters")
            return op_func(df=df, col1=col1, col2=col2, filters=filters, source_file=source_file, source_sheet=source_sheet)
        elif operation == "analyze_las_interval":
            curve = kwargs.get("curve", "")
            start_depth = float(kwargs.get("start_depth", 0))
            stop_depth = float(kwargs.get("stop_depth", 0))
            depth_curve = kwargs.get("depth_curve", "DEPT")
            raw_null_value = kwargs.get("null_value", -999.25)
            null_val = float(raw_null_value) if raw_null_value is not None else None
            return op_func(
                las_df=df,
                curve=curve,
                start_depth=start_depth,
                stop_depth=stop_depth,
                depth_curve=depth_curve,
                null_value=null_val,
                depth_unit=_normalized_unit(kwargs.get("depth_unit")),
                source_file=source_file,
                source_sheet=source_sheet,
            )
        else:
            return CalculationPacket(
                operation=operation,
                inputs=kwargs,
                result=None,
                source_file=source_file,
                source_sheet=source_sheet,
                status="error",
                error_message=f"Unhandled operation dispatch: {operation}"
            )
    except Exception as e:
        return CalculationPacket(
            operation=operation,
            inputs=kwargs,
            result=None,
            source_file=source_file,
            source_sheet=source_sheet,
            status="error",
            error_message=f"Execution error in '{operation}': {str(e)}"
        )


# Intern 4/5 supplies this loader at application composition time. It must return
# a tabular_schema only after applying active-user/current-session authorization.
AuthorizedTableLoader = Callable[[str, str, str, Optional[str], Optional[str]], Dict[str, Any]]
_authorized_table_loader: Optional[AuthorizedTableLoader] = None


def configure_authorized_table_loader(loader: Optional[AuthorizedTableLoader]) -> None:
    """Inject the authorization-aware table loader without coupling tools to storage."""
    global _authorized_table_loader
    if loader is not None and not callable(loader):
        raise TypeError("Authorized table loader must be callable.")
    _authorized_table_loader = loader


def _load_authorized_schema_from_storage(
    user_id: str,
    session_id: str,
    file_id: str,
    table_id: Optional[str],
    sheet_name: Optional[str],
) -> Dict[str, Any]:
    """Adapt Intern 4's authorized repository objects to Intern 3's schema."""
    from app.storage.tabular_repository import list_authorized_tables, load_authorized_table

    selected_table_id = table_id
    if not selected_table_id:
        summaries = list_authorized_tables(
            user_id=user_id,
            session_id=session_id,
            user_file_id=file_id,
        )
        if sheet_name:
            matches = [
                summary for summary in summaries
                if summary.sheet_name.casefold() == str(sheet_name).strip().casefold()
            ]
        else:
            matches = list(summaries)
        if not matches:
            raise ValueError("No authorized tabular data matches the selected file/sheet.")
        if len(matches) > 1:
            raise ValueError(
                "The selected file contains multiple tables; provide table_id or a unique sheet_name."
            )
        selected_table_id = str(matches[0].table_id)

    table = load_authorized_table(
        user_id=user_id,
        session_id=session_id,
        user_file_id=file_id,
        table_id=selected_table_id,
    )
    return {
        "file_name": table.filename,
        "sheet_name": table.sheet_name,
        "table_id": str(table.table_id),
        "canonical_table_id": str(table.canonical_table_id),
        "citation_locator": dict(table.citation_locator),
        "columns": [
            {
                "name": column.name,
                "data_type": column.data_type,
                "units": column.unit,
                "unit_source": "storage",
            }
            for column in table.columns
        ],
        "rows": [
            {
                "row_id": str(row.row_id),
                "row_number": row.row_number,
                "values": dict(row.values),
            }
            for row in table.rows
        ],
        "formula_cells": [
            {
                "coordinate": formula_cell.coordinate,
                "physical_row": formula_cell.physical_row,
                "normalized_column_name": formula_cell.normalized_column_name,
                "expression": formula_cell.expression,
                "cached_displayed_value": formula_cell.cached_displayed_value,
                "displayed_value_available": formula_cell.displayed_value_available,
            }
            for formula_cell in getattr(table, "formula_cells", ())
        ],
        "formula_policy": dict(getattr(table, "formula_policy", {})),
        "depth_column": getattr(table, "depth_column", None),
        "depth_unit": getattr(table, "depth_unit", None),
        "null_value": getattr(table, "null_value", None),
    }


def _error_packet(operation: str, inputs: Dict[str, Any], message: str) -> CalculationPacket:
    return CalculationPacket(
        operation=operation,
        inputs=inputs,
        filters=inputs.get("filters"),
        result=None,
        source_file="",
        status="error",
        error_message=message,
    )


def _required_argument(arguments: Dict[str, Any], name: str, *aliases: str) -> Any:
    for key in (name, *aliases):
        value = arguments.get(key)
        if value is not None and value != "":
            return value
    raise ValueError(f"Missing required calculation argument '{name}'.")


def _dataframe_from_schema(schema: Dict[str, Any]) -> pd.DataFrame:
    rows = schema.get("rows")
    columns = schema.get("columns")
    if not isinstance(rows, list) or not isinstance(columns, list):
        raise ValueError("Authorized table data is missing tabular_schema rows or columns.")
    records: List[Dict[str, Any]] = []
    row_ids: List[str] = []
    for row in rows:
        if not isinstance(row, dict) or not row.get("row_id") or not isinstance(row.get("values"), dict):
            raise ValueError("Authorized table contains a row without stable row_id/values metadata.")
        row_ids.append(str(row["row_id"]))
        records.append(row["values"])
    return pd.DataFrame(records, index=row_ids)


def _normalized_unit(value: Any) -> Optional[str]:
    """Normalize absent/placeholder units without inventing a measurement unit."""
    if value is None:
        return None
    normalized = str(value).strip()
    if not normalized or normalized.casefold() == "unknown":
        return None
    return normalized


def _column_units(schema: Dict[str, Any]) -> Dict[str, Optional[str]]:
    return {
        str(column.get("name")): _normalized_unit(column.get("units"))
        for column in schema.get("columns", [])
        if isinstance(column, dict) and column.get("name") is not None
    }


_REQUIRED_FORMULA_POLICY = {
    "execute_formulas": False,
    "value_source": "cached_displayed_value",
    "missing_cached_value_behavior": "reject_calculation",
    "policy_version": "1.0",
}


def _calculation_columns(operation: str, arguments: Dict[str, Any]) -> set[str]:
    """Return columns whose values participate in an operation."""
    if operation in {"sum_column", "average_column", "min_max_column"}:
        return {str(arguments["column"])}
    if operation == "group_and_sum":
        return {str(arguments["group_column"]), str(arguments["sum_column"])}
    if operation == "calculate_percentage_change":
        return {str(arguments["start_column"]), str(arguments["end_column"])}
    if operation == "compare_columns":
        return {str(arguments["col1"]), str(arguments["col2"])}
    if operation == "analyze_las_interval":
        return {str(arguments["curve"]), str(arguments["depth_curve"])}
    if operation == "filter_rows":
        filters = arguments.get("filters") or {}
        return {str(column) for column in filters}
    return set()


def _enforce_formula_policy(
    schema: Dict[str, Any],
    operation: str,
    arguments: Dict[str, Any],
) -> None:
    """Reject calculations that would consume unresolved formula values."""
    formula_cells = schema.get("formula_cells") or []
    if not formula_cells:
        return
    if not isinstance(formula_cells, list):
        raise ValueError("Authorized formula_cells metadata must be an ordered list.")

    formula_policy = schema.get("formula_policy")
    if not isinstance(formula_policy, dict):
        raise ValueError("Authorized formula_policy metadata must be an object.")
    for key, required_value in _REQUIRED_FORMULA_POLICY.items():
        if formula_policy.get(key) != required_value:
            raise ValueError(
                f"Unsupported formula policy: {key} must be {required_value!r}."
            )

    selected_columns = _calculation_columns(operation, arguments)
    unresolved = [
        formula_cell
        for formula_cell in formula_cells
        if isinstance(formula_cell, dict)
        and str(formula_cell.get("normalized_column_name")) in selected_columns
        and formula_cell.get("displayed_value_available") is not True
    ]
    if unresolved:
        locations = ", ".join(
            f"{cell.get('coordinate')} ({cell.get('normalized_column_name')})"
            for cell in unresolved
        )
        raise ValueError(
            "Calculation rejected because cached displayed values are unavailable for "
            f"formula cell(s): {locations}. Open and recalculate the workbook in Excel, "
            "save cached values, then upload it again."
        )


def execute_calculation(
    operation: str,
    df: Optional[pd.DataFrame] = None,
    kwargs: Optional[Dict[str, Any]] = None,
    source_file: str = "",
    source_sheet: Optional[str] = None,
    *,
    arguments: Optional[Dict[str, Any]] = None,
    user_id: Optional[str] = None,
    session_id: Optional[str] = None,
    authorized_manifest: Optional[List[str]] = None,
) -> CalculationPacket:
    """Execute directly for tests or through Agent 3's authorized table boundary."""
    if arguments is None:
        return _execute_dataframe_calculation(operation, df, kwargs, source_file, source_sheet)

    inputs = dict(arguments)
    if operation not in APPROVED_OPERATIONS:
        return _error_packet(operation, inputs, f"Operation '{operation}' is not approved.")
    if not user_id or not session_id:
        return _error_packet(operation, inputs, "Immutable user_id and session_id are required.")

    try:
        file_id = str(_required_argument(inputs, "file_id"))
    except ValueError as exc:
        return _error_packet(operation, inputs, str(exc))
    if file_id not in set(authorized_manifest or []):
        return _error_packet(operation, inputs, "Selected file is not in the authorized session manifest.")
    table_id = inputs.get("table_id")
    requested_sheet = inputs.get("sheet_name")
    try:
        loader = _authorized_table_loader or _load_authorized_schema_from_storage
        schema = loader(user_id, session_id, file_id, table_id, requested_sheet)
        frame = _dataframe_from_schema(schema)
        units = _column_units(schema)

        normalized = dict(inputs)
        if operation == "group_and_sum":
            normalized["group_column"] = _required_argument(inputs, "group_column", "group_by")
            normalized["sum_column"] = _required_argument(inputs, "sum_column", "column")
        elif operation == "calculate_percentage_change":
            normalized["start_row_id"] = str(_required_argument(inputs, "start_row_id"))
            normalized["start_column"] = str(_required_argument(inputs, "start_column"))
            normalized["end_row_id"] = str(_required_argument(inputs, "end_row_id"))
            normalized["end_column"] = str(_required_argument(inputs, "end_column"))
        elif operation == "compare_columns":
            normalized["col1"] = _required_argument(inputs, "col1", "group_by")
            normalized["col2"] = _required_argument(inputs, "col2", "column")
            unit1, unit2 = units.get(str(normalized["col1"])), units.get(str(normalized["col2"]))
            if unit1 is None or unit2 is None:
                raise ValueError(
                    "Cannot compare columns because compare_columns requires known units for both "
                    f"columns; received {unit1!r} and {unit2!r}."
                )
            if unit1 != unit2:
                raise ValueError(f"Cannot compare columns with incompatible units: {unit1!r} and {unit2!r}.")
        elif operation == "analyze_las_interval":
            normalized["curve"] = _required_argument(inputs, "curve", "column")
            normalized["start_depth"] = _required_argument(inputs, "start_depth", "depth_start")
            normalized["stop_depth"] = _required_argument(inputs, "stop_depth", "depth_end")
            normalized["depth_curve"] = inputs.get("depth_curve") or schema.get("depth_column")
            if not normalized["depth_curve"]:
                raise ValueError(
                    "Authorized LAS schema does not declare depth_column; interval analysis cannot run."
                )
            normalized["depth_unit"] = _normalized_unit(schema.get("depth_unit"))
            # LAS execution metadata is authoritative.  Request arguments must
            # never override the null marker declared by the authorized source.
            normalized["null_value"] = schema.get("null_value")
        elif operation in {"sum_column", "average_column", "min_max_column"}:
            normalized["column"] = _required_argument(inputs, "column")

        _enforce_formula_policy(schema, operation, normalized)

        packet = _execute_dataframe_calculation(
            operation,
            frame,
            normalized,
            str(schema.get("file_name") or file_id),
            schema.get("sheet_name"),
        )
        result_unit: Optional[str] = None
        if operation in {"sum_column", "average_column", "min_max_column"}:
            result_unit = units.get(str(normalized["column"]))
        elif operation == "group_and_sum":
            result_unit = units.get(str(normalized["sum_column"]))
        elif operation == "analyze_las_interval":
            result_unit = units.get(str(normalized["curve"]))
        elif operation == "calculate_percentage_change":
            result_unit = "%"
        elif operation == "compare_columns":
            result_unit = units.get(str(normalized["col1"]))
        return packet.model_copy(update={"units": result_unit})
    except (TypeError, ValueError, KeyError) as exc:
        return _error_packet(operation, inputs, str(exc))
    except Exception:
        logger.exception("Authorized calculation loader/execution failed for operation=%s", operation)
        return _error_packet(
            operation,
            inputs,
            "Authorized table data could not be loaded or calculated safely.",
        )
