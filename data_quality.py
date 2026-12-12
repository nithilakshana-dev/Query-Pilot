
import pandas as pd


def check_data_quality(df):
    missing = df.isnull().sum()

    return {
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
            if df[col].nunique() == 1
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

    return numeric.describe().round(2).to_dict()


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
            "lower_bound": float(lower),
            "upper_bound": float(upper),
            "outlier_count": len(outliers)
        }

    return results
