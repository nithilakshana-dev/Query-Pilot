
import math
import operator as op
from decimal import Decimal, InvalidOperation

import pandas as pd


OPERATIONS = {
    "sum", "mean", "median", "min",
    "max", "count", "std", "nunique"
}
COMPARISONS = {
    "==": op.eq, "!=": op.ne, ">": op.gt,
    "<": op.lt, ">=": op.ge, "<=": op.le,
}


def validate_column(df, column):
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found.")


def validate_operation(df, column, operation):
    validate_column(df, column)

    if operation not in OPERATIONS:
        raise ValueError("Unsupported operation.")

    if operation in {"count", "nunique"}:
        return

    valid = df[column].count()
    if operation == "std" and valid < 2:
        raise ValueError("Sample standard deviation requires at least two valid observations.")
    if not valid:
        raise ValueError("No valid values in the column.")
    if not pd.api.types.is_numeric_dtype(df[column]):
        raise ValueError("A numerical column is required.")


def _require_finite(value):
    if pd.isna(value) or not math.isfinite(value):
        raise ValueError("Aggregation produced a missing or non-finite result.")


def aggregate_data(df, column, operation):
    validate_operation(df, column, operation)

    result = df[column].agg(operation)
    _require_finite(result)

    return {
        "column": column,
        "operation": operation,
        "result": result.item() if hasattr(result, "item") else result,
        "valid_rows": int(df[column].count()),
        "missing_rows": int(df[column].isna().sum())
    }


def _numeric_filter(value):
    try:
        number = Decimal(str(value))
    except InvalidOperation:
        raise ValueError("A finite numeric filter value is required.") from None
    if not number.is_finite():
        raise ValueError("A finite numeric filter value is required.")
    return number


def filter_data(df, column, operator, value):
    validate_column(df, column)
    if operator not in COMPARISONS:
        raise ValueError("Unsupported filter operator.")

    series = df[column]
    if pd.api.types.is_integer_dtype(series):
        number = _numeric_filter(value)
        if number == number.to_integral_value() and -(2**63) <= number < 2**64:
            value = int(number)
        else:
            # Keep fractional thresholds exact even for IDs beyond float precision.
            series, value = series.astype(object), number
    elif pd.api.types.is_numeric_dtype(series):
        value = float(_numeric_filter(value))
        if not math.isfinite(value):
            raise ValueError("A finite numeric filter value is required.")
    elif pd.api.types.infer_dtype(series, skipna=True) == "decimal":
        value = _numeric_filter(value)
    elif not pd.api.types.is_scalar(value) or pd.isna(value):
        raise ValueError("A non-missing scalar filter value is required.")

    try:
        mask = COMPARISONS[operator](series, value)
    except (TypeError, ValueError, InvalidOperation):
        raise ValueError("Filter value or comparison is incompatible with the column.") from None
    return df[series.notna() & mask.fillna(False)].copy()


def group_and_compare(df, group_column, value_column, operation):
    validate_column(df, group_column)
    validate_operation(df, value_column, operation)

    grouped = df.groupby(
        group_column, dropna=False
    )[value_column]

    if operation == "std" and (grouped.count() < 2).any():
        raise ValueError("Sample standard deviation requires at least two valid observations per group.")
    if operation == "sum":
        result = grouped.sum(min_count=1)
    else:
        result = grouped.agg(operation)

    for value in result:
        _require_finite(value)

    name = f"{value_column}_{operation}" if group_column == value_column else value_column
    return result.sort_values(ascending=False).reset_index(name=name)


def sort_data(df, column, ascending=False, limit=5):
    validate_column(df, column)

    if not isinstance(limit, int) or limit < 1:
        raise ValueError("Limit must be a positive integer.")

    return df.sort_values(
        by=column,
        ascending=ascending
    ).head(limit)


def unique_values(df, column):
    validate_column(df, column)

    return {
        "column": column,
        "unique_count": int(df[column].nunique()),
        "values": df[column].dropna().unique().tolist()
    }
