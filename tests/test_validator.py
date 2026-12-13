import json
from decimal import Decimal
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from dataset import load_dataset
from dataset_tools import create_dataset_tools
from validator import collect_numbers, extract_evidence, extract_numbers, validate_result


def aggregate(value, column="Revenue", operation="sum", **extra):
    return {"tool": "aggregate_data", "data": {
        "column": column, "operation": operation, "result": value, **extra
    }}


def status(text, *items):
    return validate_result(text, items)["status"]


@pytest.mark.parametrize("text, expected", [
    ("+12 -4 .5 -.5", [12, -4, Decimal(".5"), Decimal("-.5")]),
    ("1e3 2.5e-4 -3E+2", [1000, Decimal(".00025"), -300]),
    ("325,900 12,34,567.25", [325900, Decimal("1234567.25")]),
    ("9007199254740993", [9007199254740993]),
    ("25% and 2 percentage points", [25, 2]),
    ("Q1 FY2026 order_12 metric2 3rd AB-123", []),
    ("2026-12-13 13/12/2026 v1.2.3", []),
    ("12,34 1,234,56", []),
])
def test_tokens(text, expected):
    assert extract_numbers(text) == expected


@pytest.mark.parametrize("text, value, expected", [
    ("1e3", 1000, "numeric_match"), (".5", .5, "numeric_match"),
    ("25%", .25, "needs_review"),  # A bare scalar does not establish a ratio.
    ("1000000001", 1000000000, "needs_review"),
    ("9007199254740993", 9007199254740992, "needs_review"),
    ("9007199254740993", 9007199254740993, "numeric_match"),
    ("-.5", -.5, "numeric_match"), ("2.5e-4", .00025, "numeric_match"),
    ("1.24", Decimal("1.235"), "numeric_match"),
    ("1.23", Decimal("1.235"), "needs_review"),
    ("1.230", Decimal("1.234"), "needs_review"),
    ("-1.24", Decimal("-1.235"), "numeric_match"),
    ("1,23,456", 123456, "numeric_match"),
    ("0", float("nan"), "needs_review"), ("1", float("inf"), "needs_review"),
    ("NaN", 0, "needs_review"), ("-Infinity", 0, "needs_review"),
])
def test_numeric_policy(text, value, expected):
    assert status(text, {"tool": "aggregate_data", "data": value}) == expected


@pytest.mark.parametrize("answer, value, unit, ok", [
    ("25%", .25, "ratio", True), ("25 percent", .25, "proportion", True),
    ("25%", 25, "percentage", True), ("25%", 25, "count", False),
    ("25%", .25, "", False), ("25", .25, "ratio", False),
    ("0.25", 25, "count", False), ("25%", 25, "percentage_points", False),
    ("25 percentage points", 25, "percentage_points", True),
    ("25 pp", .25, "ratio", False), ("25", 25, "percentage_points", False),
])
def test_units(answer, value, unit, ok):
    assert (status(answer, aggregate(value, unit=unit)) == "numeric_match") == ok


@pytest.fixture
def revenue():
    return aggregate(325900, valid_rows=10, missing_rows=0)


@pytest.mark.parametrize("text, expected", [
    ("Total revenue is 325,900.", "numeric_match"),
    ("Revenue is 325,900 across 10 orders.", "numeric_match"),
    ("Revenue is 325,900 across 15 orders.", "needs_review"),
    ("The total revenue is 10.", "needs_review"), ("Total 10", "needs_review"),
    ("Total revenue is 0.", "needs_review"), ("10 valid rows", "numeric_match"),
    ("10 missing rows", "needs_review"), ("Mean revenue is 325900", "needs_review"),
    ("Total profit is 325900", "needs_review"), ("Revenue doubled to 325900", "needs_review"),
    ("Total revenue is not 325900", "needs_review"),
    ("Revenue increased by 325900%", "needs_review"),
    ("Sales data is available.", "not_applicable"),
])
def test_context(text, expected, revenue):
    assert status(text, revenue) == expected


def test_conflicts_and_multiple_claims(revenue):
    mean = aggregate(32590, operation="mean")
    assert status("Total revenue 325900 and average revenue 32590", revenue, mean) == "numeric_match"
    assert status("Total revenue 32590 and average revenue 325900", revenue, mean) == "needs_review"
    assert status("Total revenue 325900", revenue, aggregate(9)) == "needs_review"
    assert status("Revenue 325900", revenue, mean) == "needs_review"
    assert status("Revenue 325900") == "no_evidence"


def test_percentiles():
    summary = {"tool": "numerical_summary", "data": {"Revenue": {"25%": 99, "50%": 120, "75%": 162}}}
    assert collect_numbers(summary["data"]) == [99, 120, 162]
    assert status("Revenue 25%: 99", summary) == "numeric_match"
    assert status("Revenue 50th percentile is 120", summary) == "numeric_match"
    assert status("Revenue 75%: 99", summary) == "needs_review"
    assert status("Revenue 25%", summary) == "needs_review"
    assert status("25", summary) == "needs_review"


@pytest.mark.parametrize("content, state", [
    ("{", "success"), ("[]", "success"), ('{"error":"failed","result":1}', "success"),
    ('{"result":1}', "error"), ('{"status":"failed","result":1}', "success"),
])
def test_failed_messages(content, state):
    msg = ToolMessage(content=content, name="aggregate_data", status=state, tool_call_id="bad")
    assert extract_evidence([msg]) == []


def test_call_context_and_precision():
    call = AIMessage(content="", tool_calls=[dict(name="aggregate_data", id="x",
                     args={"column": "Revenue", "operation": "mean"})])
    msg = ToolMessage(content='{"result": 0.1234567890123456789}', tool_call_id="x")
    evidence = extract_evidence([call, msg])
    assert evidence[0]["tool_call_id"] == "x"
    assert status("Mean revenue .1234567890123456789", *evidence) == "numeric_match"
    assert status("Total revenue .1234567890123456789", *evidence) == "needs_review"


@pytest.fixture(scope="module")
def tools():
    df = load_dataset(Path(__file__).resolve().parents[1] / "data" / "sales.csv")
    return {t.name: t for t in create_dataset_tools(df)}


@pytest.mark.parametrize("name, args, claim", [
    ("inspect_dataset", {}, "10 rows and 7 columns"),
    ("check_data_quality", {}, "0 duplicate rows"),
    ("numerical_summary", {}, "Mean revenue 32590"),
    ("detect_outliers", {}, "Quantity outliers: 1"),
    ("aggregate_data", dict(column="Revenue", operation="sum"), "Total revenue 325900"),
    ("filter_data", dict(column="Region", operator="==", value="South", limit=1), "3 matched rows"),
    ("sort_data", dict(column="Revenue"), "Returned row 1 Revenue 90000"),
    ("unique_values", dict(column="Product"), "Unique Product count 5"),
    ("group_and_compare", dict(group_column="Product", value_column="Revenue", operation="sum"),
     "Laptop revenue 225000 and Monitor revenue 75000"),
])
def test_real_tool(tools, name, args, claim):
    result = tools[name].invoke(args)
    message = ToolMessage(name=name, content=json.dumps(result), tool_call_id="tool")
    assert status(claim, *extract_evidence([message])) == "numeric_match"


def test_groups(tools):
    result = tools["group_and_compare"].invoke(dict(group_column="Product", value_column="Revenue",
                                                    operation="sum"))
    item = {"tool": "group_and_compare", "data": result}
    assert status("Laptop revenue 75000", item) == "needs_review"
    assert status("Laptop mean revenue 225000", item) == "needs_review"
    assert status("Tablet revenue 225000", item) == "needs_review"
    assert status("Total revenue 225000", item) == "needs_review"
    result["records"] = result["records"][:1]
    assert status("Laptop revenue 225000", item) == "needs_review"


def test_chart_and_partial_results(tools):
    chart = tools["generate_chart"].invoke(dict(chart_type="bar", x="Product", y="Revenue",
                                               title="Total revenue 10"))
    assert status("Revenue 10", {"tool": "generate_chart", "data": chart}) == "needs_review"
    partial = {"tool": "filter_data", "data": {"matched_rows": 90, "returned_rows": 1,
                                               "records": [{"Revenue": 90000}]}}
    assert status("Total revenue 90000", partial) == "needs_review"
    assert status("1 matched rows", partial) == "needs_review"
    assert status("90 matched rows", partial) == "numeric_match"


def test_reverse_percentage_requires_context():
    pct = aggregate(25, column="Share", unit="percent")
    assert status("Proportion is .25", pct) == "numeric_match"
    assert status(".25", pct) == "needs_review"
    assert status("25%", aggregate(.25, operation="count", unit="ratio")) == "needs_review"
    assert status("25%", aggregate(25, operation="count", unit="percentage")) == "needs_review"


def test_reject_malformed_grouping_and_failed_payloads(revenue):
    assert status("Total revenue 325,900 and 12,34", revenue) == "needs_review"
    assert status("Revenue 325900", dict(revenue, truncated=True)) == "needs_review"
    assert status("Revenue 325900", aggregate(325900, success=False)) == "no_evidence"
    assert status("Revenue 325900", dict(revenue, args={"column": "Price"})) == "needs_review"
    assert status("10 valid rows", {"tool": "unknown", "data": {"valid_rows": 10}}) == "needs_review"


def test_explicit_counts_and_identifiers():
    assert status("Count of orders 10", aggregate(10, "orders", "count")) == "numeric_match"
    assert status("Count of orders 10.001", aggregate(10, "orders", "count")) == "needs_review"
    assert status("Order_ID 9007199254740993", aggregate(9007199254740992, "Order_ID", "max")) == "needs_review"


def test_same_column_group_count(tools):
    data = tools["group_and_compare"].invoke(
        dict(group_column="Product", value_column="Product", operation="count")
    )
    item = {"tool": "group_and_compare", "data": data}
    assert status("Laptop count 3", item) == "numeric_match"
    assert status("Mouse count 3", item) == "needs_review"


def test_existing_report_keys(revenue):
    report = validate_result("Revenue is 325,900 across 15 orders.", [revenue])
    assert report["tools_used"] == ["aggregate_data"]
    assert report["evidence_count"] == 1
    assert report["matched_numbers"] == [325900]
    assert report["unmatched_numbers"] == [15]


@pytest.mark.parametrize("kind", ["text", "json", "string"])
def test_nested_summary_blocks_and_precision(tools, kind):
    data = tools["numerical_summary"].invoke({})
    block = {"type": "text", "text": json.dumps(data)}
    if kind == "json":
        block = {"type": "json", "json": data}
    elif kind == "string":
        block = json.dumps(data)
    msg = ToolMessage(name="numerical_summary", content=[block], tool_call_id="summary")
    evidence = extract_evidence([msg])
    assert status("Price: min 500.00, max 45,000, mean 17,040.0 and median 8,500",
                  *evidence) == "numeric_match"
    assert status("Price: median 17,040", *evidence) == "needs_review"
    assert status("Price: mean 17,040.001", *evidence) == "needs_review"
    assert status("Price: mean 17,040%", *evidence) == "needs_review"
    assert status("Price: minimum 45,000", *evidence) == "needs_review"
    assert status("Price: mean 17,040") == "no_evidence"


def test_structured_failure_is_not_evidence():
    for result, state in [({"rows": 10}, "error"), ({"rows": 10, "error": "bad"}, "success"),
                          ({"success": False, "rows": 10}, "success")]:
        msg = ToolMessage(name="inspect_dataset", tool_call_id="bad", status=state,
                          content=[{"type": "json", "json": result}])
        assert status("10 rows", *extract_evidence([msg])) == "no_evidence"


def test_markdown_preserves_column_and_group_identity(tools):
    args = dict(group_column="Product", value_column="Revenue", operation="sum")
    data = tools["group_and_compare"].invoke(args)
    item = {"tool": "group_and_compare", "data": data}
    table = "| Product | Total revenue |\n|---|---|\n| Laptop | 225,000.00 |"
    assert status(table, item) == "numeric_match"
    for old, new in [("Laptop", "Monitor"), ("Product", "Region"),
                     ("revenue", "price"), ("Total", "Average"), ("225,000", "75,000")]:
        assert status(table.replace(old, new), item) == "needs_review"
    assert status(table, dict(item, args={"operation": "mean"})) == "needs_review"
    assert status(table, dict(item, data=dict(data, returned_groups=2))) == "needs_review"


def test_summary_table_and_dimensions(tools):
    summary = {"tool": "numerical_summary", "data": tools["numerical_summary"].invoke({})}
    table = "| Column | Minimum | Maximum | Mean | Median |\n|---|---|---|---|---|\n" \
            "| Price | 500 | 45,000 | 17,040 | 8,500 |"
    assert status(table, summary) == "numeric_match"
    assert status(table.replace("Price", "Revenue"), summary) == "needs_review"
    assert status("Price: mean 17,040 and Revenue: mean 32,590", summary) == "numeric_match"
    assert status("Price: minimum 500. Maximum 45,000", summary) == "needs_review"
    info = {"tool": "inspect_dataset", "data": tools["inspect_dataset"].invoke({})}
    assert status("This dataset has 10 rows and 7 columns.", info) == "numeric_match"
    assert status("The dataset has 7 rows and 10 columns.", info) == "needs_review"
    assert status("The dataset does not have 10 rows.", info) == "needs_review"
