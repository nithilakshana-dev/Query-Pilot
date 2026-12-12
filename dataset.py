
import pandas as pd


def load_dataset(source):
    df = pd.read_csv(source)

    if df.empty:
        raise ValueError("The dataset is empty.")

    return df


def inspect_dataset(df):
    return {
        "rows": len(df),
        "columns": len(df.columns),
        "column_names": df.columns.tolist(),
        "data_types": {
            col: str(dtype)
            for col, dtype in df.dtypes.items()
        },
        "missing_values": df.isnull().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum())
    }
