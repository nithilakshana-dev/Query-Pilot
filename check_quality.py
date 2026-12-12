
import pandas as pd
from pprint import pprint
from dataset import load_dataset
from data_quality import (
    check_data_quality,
    numerical_summary,
    detect_outliers
)

df = load_dataset("data/sales.csv")

print("\n--- CLEAN DATASET ---")
pprint(check_data_quality(df))

print("\n--- NUMERICAL SUMMARY ---")
pprint(numerical_summary(df))

print("\n--- OUTLIER DETECTION ---")
pprint(detect_outliers(df))

# Create a deliberately corrupted copy
dirty_df = df.copy()

dirty_df.loc[0, "Revenue"] = None

dirty_df = pd.concat(
    [dirty_df, dirty_df.iloc[[1]]],
    ignore_index=True
)

dirty_df["Currency"] = "INR"

print("\n--- CORRUPTED DATASET ---")
pprint(check_data_quality(dirty_df))
