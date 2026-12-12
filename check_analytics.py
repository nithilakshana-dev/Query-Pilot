
from pprint import pprint
from dataset import load_dataset
from analytics import (
    aggregate_data,
    filter_data,
    group_and_compare,
    sort_data,
    unique_values
)

df = load_dataset("data/sales.csv")

print("\n--- TOTAL REVENUE ---")
pprint(aggregate_data(df, "Revenue", "sum"))

print("\n--- AVERAGE REVENUE ---")
pprint(aggregate_data(df, "Revenue", "mean"))

print("\n--- SOUTH REGION ORDERS ---")
print(filter_data(df, "Region", "==", "South"))

print("\n--- ORDERS ABOVE 20000 ---")
print(filter_data(df, "Revenue", ">", 20000))

print("\n--- REVENUE BY REGION ---")
print(group_and_compare(df, "Region", "Revenue", "sum"))

print("\n--- REVENUE BY PRODUCT ---")
print(group_and_compare(df, "Product", "Revenue", "sum"))

print("\n--- TOP 3 ORDERS ---")
print(sort_data(df, "Revenue", limit=3))

print("\n--- UNIQUE PRODUCTS ---")
pprint(unique_values(df, "Product"))

print("\n--- INVALID COLUMN TEST ---")
try:
    aggregate_data(df, "Profit", "sum")
except ValueError as e:
    print("Correctly rejected:", e)

print("\n--- INVALID DATA TYPE TEST ---")
try:
    aggregate_data(df, "Product", "mean")
except ValueError as e:
    print("Correctly rejected:", e)

print("\n--- AUTOMATED VERIFICATION ---")

assert aggregate_data(df, "Revenue", "sum")["result"] == 325900
assert aggregate_data(df, "Revenue", "mean")["result"] == 32590
assert len(filter_data(df, "Region", "==", "South")) == 3
assert len(filter_data(df, "Revenue", ">", 20000)) == 5
assert unique_values(df, "Product")["unique_count"] == 5

print("All analytical assertions passed!")
