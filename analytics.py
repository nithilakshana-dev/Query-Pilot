
import pandas as pd


OPERATIONS = {
    "sum", "mean", "median", "min",
    "max", "count", "std", "nunique"
}


def validate_column(df, column):
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found.")


def validate_operation(df, column, operation):
    validate_column(df, column)

    if operation not in OPERATIONS:
        raise ValueError("Unsupported operation.")

    if operation not in {"count", "nunique"}:
        if not pd.api.types.is_numeric_dtype(df[column]):
            raise ValueError("A numerical column is required.")


def aggregate_data(df, column, operation):
    validate_operation(df, column, operation)

    if df[column].dropna().empty:
        raise ValueError("No valid values in the column.")

    result = df[column].agg(operation)

    return {
        "column": column,
        "operation": operation,
        "result": result.item() if hasattr(result, "item") else result,
        "valid_rows": int(df[column].count()),
        "missing_rows": int(df[column].isna().sum())
    }


def filter_data(df, column, operator, value):
    validate_column(df, column)

    series = df[column]

    if pd.api.types.is_numeric_dtype(series):
        value = float(value)

    if operator == "==":
        mask = series == value
    elif operator == "!=":
        mask = series != value
    elif operator == ">":
        mask = series > value
    elif operator == "<":
        mask = series < value
    elif operator == ">=":
        mask = series >= value
    elif operator == "<=":
        mask = series <= value
    else:
        raise ValueError("Unsupported filter operator.")

    return df[mask.fillna(False)].copy()


def group_and_compare(df, group_column, value_column, operation):
    validate_column(df, group_column)
    validate_operation(df, value_column, operation)

    grouped = df.groupby(
        group_column, dropna=False
    )[value_column]

    if operation == "sum":
        result = grouped.sum(min_count=1)
    else:
        result = grouped.agg(operation)

    return (
        result.sort_values(ascending=False)
        .reset_index()
    )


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
