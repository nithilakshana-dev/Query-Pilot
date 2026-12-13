
import math

import pandas as pd


def _finite_or_none(value):
    return float(value) if pd.notna(value) and math.isfinite(value) else None


def check_data_quality(df, *, include_unique=False):
    missing = df.isnull().sum()
    unique = df.nunique().to_dict()

    return {
        **({"unique_counts": unique} if include_unique else {}),
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "total_missing_values": int(missing.sum()),
        "missing_by_column": {
            col: int(count)
            for col, count in missing.items()
            if count > 0
        },
        "duplicate_rows": int(df.duplicated().sum()),
        "constant_columns": [
            col for col in df.columns
            if unique[col] == 1
        ],
        "numeric_columns": df.select_dtypes(
            include="number"
        ).columns.tolist(),
        "categorical_columns": df.select_dtypes(
            include=["object", "string", "category"]
        ).columns.tolist()
    }


def numerical_summary(df):
    numeric = df.select_dtypes(include="number")

    if numeric.empty:
        return {"message": "No numerical columns found."}

    summary = numeric.describe().round(2).to_dict()
    return {
        column: {stat: _finite_or_none(value) for stat, value in stats.items()}
        for column, stats in summary.items()
    }


def detect_outliers(df):
    results = {}

    for col in df.select_dtypes(include="number").columns:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)

        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        outliers = df[
            (df[col] < lower) | (df[col] > upper)
        ]

        results[col] = {
            "lower_bound": _finite_or_none(lower),
            "upper_bound": _finite_or_none(upper),
            "outlier_count": len(outliers)
        }

    return results
