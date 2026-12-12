
from dataset import load_dataset, inspect_dataset
from pprint import pprint

df = load_dataset("data/sales.csv")

print("\nDataset Preview:")
print(df.head())

print("\nDataset Information:")
pprint(inspect_dataset(df))
