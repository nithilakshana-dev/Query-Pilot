
from dataset import load_dataset
from visualization import generate_chart

df = load_dataset("data/sales.csv")

tests = [
    ("bar", "Product", "Revenue", "sum"),
    ("pie", "Region", "Revenue", "sum"),
    ("line", "Order_ID", "Revenue", None),
    ("scatter", "Quantity", "Revenue", None),
    ("histogram", "Price", None, None),
    ("box", "Revenue", None, None)
]

for chart_type, x, y, aggregation in tests:

    fig = generate_chart(
        df,
        chart_type=chart_type,
        x=x,
        y=y,
        aggregation=aggregation
    )

    assert len(fig.data) > 0

    print(f"PASSED: {chart_type} chart")

print("\n--- INVALID CHART TEST ---")

try:
    generate_chart(df, "invalid", "Revenue")
except ValueError as e:
    print("Correctly rejected:", e)
else:
    raise AssertionError("Invalid chart was accepted.")

print("\n--- INVALID COLUMN TEST ---")

try:
    generate_chart(df, "bar", "Product", "Profit")
except ValueError as e:
    print("Correctly rejected:", e)
else:
    raise AssertionError("Invalid column was accepted.")

print("\n--- CHART DATA VERIFICATION ---")

fig = generate_chart(
    df, "bar", "Product", "Revenue", "sum"
)

assert sum(fig.data[0].y) == 325900
assert fig.data[0].x[0] == "Laptop"
assert fig.data[0].y[0] == 225000

print("Chart values verified successfully!")
print("\nAll visualization tests passed!")

# Display an example in the browser
fig.show()
