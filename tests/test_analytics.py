import json
import statistics
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest

from analytics import aggregate_data, filter_data, group_and_compare, sort_data, unique_values
from dataset import load_dataset
from dataset_tools import create_dataset_tools
from visualization import generate_chart


BIG = 9007199254740992
COUNTS = {"Laptop": 3, "Mouse": 2, "Keyboard": 2, "Monitor": 2, "Headphones": 1}


@pytest.fixture
def sales():
    return load_dataset(Path(__file__).resolve().parents[1] / "data" / "sales.csv")


@pytest.fixture
def numbers():
    return pd.DataFrame({"x": [-4, 0, 2, 2, None], "g": ["a", "b", "a", "b", "b"]})


@pytest.mark.parametrize("operation, expected", [
    ("sum", 0), ("mean", 0), ("median", 1), ("min", -4), ("max", 2),
    ("count", 4), ("std", statistics.stdev([-4, 0, 2, 2])), ("nunique", 3),
])
def test_aggregate(numbers, operation, expected):
    result = aggregate_data(numbers, "x", operation)
    assert result["result"] == pytest.approx(expected)
    assert (result["valid_rows"], result["missing_rows"]) == (4, 1)
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("operator, rows", [
    ("==", [1]), ("!=", [0, 2, 3]), (">", [2, 3]), ("<", [0]),
    (">=", [1, 2, 3]), ("<=", [0, 1]),
])
def test_comparisons(numbers, operator, rows):
    assert filter_data(numbers, "x", operator, "0").index.tolist() == rows


@pytest.mark.parametrize("dtype", ["int64", "Int64", "UInt64"])
@pytest.mark.parametrize("target", [BIG, BIG + 1])
def test_adjacent_ids(dtype, target):
    ids = [BIG, BIG + 1] + ([] if dtype == "int64" else [None])
    df = pd.DataFrame({"id": pd.Series(ids, dtype=dtype)})
    assert filter_data(df, "id", "==", str(target)).id.tolist() == [target]
    assert filter_data(df, "id", "!=", str(target)).id.tolist() == [2 * BIG + 1 - target]
    assert filter_data(df, "id", ">", f"{BIG}.5").id.tolist() == [BIG + 1]


@pytest.mark.parametrize("kind", [float, Decimal])
def test_decimal_negative(kind):
    df = pd.DataFrame({"x": [kind("-1.25"), kind("0.5"), None]})
    assert filter_data(df, "x", "<=", "-1.25").index.tolist() == [0]


def test_categories():
    df = pd.DataFrame({"x": pd.Categorical(["red", "blue", None])})
    assert filter_data(df, "x", "==", "red").index.tolist() == [0]
    with pytest.raises(ValueError, match="incompatible"):
        filter_data(df, "x", ">", "blue")


@pytest.mark.parametrize("value", ["abc", "NaN", "-inf", None, "1e999", []])
def test_filter_invalid(numbers, value):
    with pytest.raises(ValueError, match="numeric"):
        filter_data(numbers, "x", "==", value)


@pytest.mark.parametrize("fn, args", [
    (aggregate_data, ("unknown", "sum")), (aggregate_data, ("x", "bad")),
    (aggregate_data, ("g", "mean")), (filter_data, ("x", "~", 2)),
    (filter_data, ("bad", "==", 2)), (group_and_compare, ("bad", "x", "sum")),
    (sort_data, ("x", False, 0)), (unique_values, ("bad",)),
])
def test_invalid_arguments(numbers, fn, args):
    with pytest.raises(ValueError):
        fn(numbers, *args)


@pytest.mark.parametrize("values", [[1], [None, 1], [None, None]])
def test_std_minimum(values):
    with pytest.raises(ValueError, match="two valid"):
        aggregate_data(pd.DataFrame({"x": values}), "x", "std")


def test_all_null():
    df = pd.DataFrame({"x": pd.Series([None, None], dtype="Int64")})
    for operation in ("count", "nunique"):
        assert aggregate_data(df, "x", operation)["result"] == 0
    for operation in ("sum", "mean", "median", "min", "max"):
        with pytest.raises(ValueError, match="No valid"):
            aggregate_data(df, "x", operation)


@pytest.mark.parametrize("operation, value", [
    ("sum", float("inf")), ("mean", float("-inf")), ("min", float("-inf")),
    ("max", float("inf")), ("median", float("inf")),
])
def test_nonfinite(operation, value):
    df = pd.DataFrame({"g": ["a", "a"], "x": [value, value]})
    with pytest.raises(ValueError, match="non-finite"):
        aggregate_data(df, "x", operation)
    with pytest.raises(ValueError, match="non-finite"):
        group_and_compare(df, "g", "x", operation)


def test_grouped(numbers):
    result = group_and_compare(numbers, "g", "x", "sum")
    assert result.to_dict("list") == {"g": ["b", "a"], "x": [2, -2]}
    std = group_and_compare(numbers, "g", "x", "std")
    assert std.x.tolist() == pytest.approx([statistics.stdev([-4, 2]), statistics.stdev([0, 2])])


def test_sort_unique(numbers):
    assert sort_data(numbers, "x", limit=2).x.tolist() == [2, 2]
    assert sort_data(numbers, "x", ascending=True, limit=2).x.tolist() == [-4, 0]
    assert unique_values(numbers, "x") == {"column": "x", "unique_count": 3, "values": [-4, 0, 2]}


def test_same_column(sales):
    result = group_and_compare(sales, "Product", "Product", "count")
    assert result.columns.tolist() == ["Product", "Product_count"]
    assert dict(zip(result.Product, result.Product_count)) == COUNTS


@pytest.mark.parametrize("kind", ["bar", "pie", "line"])
def test_chart(sales, kind):
    trace = generate_chart(sales, kind, "Product", "Product", "count").data[0]
    labels, values = (trace.labels, trace.values) if kind == "pie" else (trace.x, trace.y)
    assert dict(zip(labels, values)) == COUNTS


def invoke(tools, name, **kwargs):
    result = tools[name].invoke(kwargs)
    json.dumps(result, allow_nan=False)
    return result


def test_group_and_chart_tools(sales):
    charts = []
    tools = {tool.name: tool for tool in create_dataset_tools(sales, charts)}
    result = invoke(tools, "group_and_compare", group_column="Product",
                    value_column="Product", operation="count")
    assert {r["Product"]: r["Product_count"] for r in result["records"]} == COUNTS
    chart = invoke(tools, "generate_chart", chart_type="bar", x="Product",
                   y="Product", aggregation="count")
    assert chart["status"] == "success"
    assert dict(zip(charts[0].data[0].x, charts[0].data[0].y)) == COUNTS


def test_filter_tool():
    df = pd.DataFrame({"id": [BIG, BIG + 1]})
    tools = {tool.name: tool for tool in create_dataset_tools(df)}
    result = invoke(tools, "filter_data", column="id", operator="==", value=str(BIG + 1))
    assert result["records"] == [{"id": BIG + 1}]
    assert "error" in invoke(tools, "filter_data", column="id", operator="==", value="oops")


def test_tool_errors_and_json():
    df = pd.DataFrame({"g": ["a", "b"], "x": [1, None]})
    tools = {tool.name: tool for tool in create_dataset_tools(df)}
    assert "two valid" in invoke(tools, "aggregate_data", column="x", operation="std")["error"]
    assert invoke(tools, "numerical_summary")["x"]["std"] is None
    for operation in ("sum", "mean", "std"):
        assert "error" in invoke(tools, "group_and_compare", group_column="g",
                                 value_column="x", operation=operation)


def test_singleton_group():
    df = pd.DataFrame({"g": ["a", "a", "b"], "x": [1, 2, 3]})
    with pytest.raises(ValueError, match="per group"):
        group_and_compare(df, "g", "x", "std")


@pytest.mark.parametrize("dtype", ["float64", "Int64"])
def test_null_statistics_json(dtype):
    df = pd.DataFrame({"x": pd.Series([None, None], dtype=dtype)})
    tools = {tool.name: tool for tool in create_dataset_tools(df)}
    assert invoke(tools, "numerical_summary")["x"]["mean"] is None
    assert invoke(tools, "detect_outliers")["x"]["lower_bound"] is None


def test_infinite_tool_results():
    tools = {t.name: t for t in create_dataset_tools(pd.DataFrame({"x": [float("inf")]}))}
    assert "error" in invoke(tools, "unique_values", column="x")
    assert "error" in invoke(tools, "aggregate_data", column="x", operation="sum")
