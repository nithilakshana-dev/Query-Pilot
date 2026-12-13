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


@pytest.fixture(scope="module")
def description(tools):
    calls = [("inspect_dataset", {}), ("numerical_summary", {})]
    calls.extend(("unique_values", {"column": c}) for c in ("Category", "Product", "Region"))
    return extract_evidence([
        tools[name].invoke(dict(type="tool_call", id=str(i), name=name, args=args))
        for i, (name, args) in enumerate(calls)
    ])


@pytest.mark.parametrize("claim", [
    "Number of rows: 10", "Number of records: 10", "Number of features: 7",
    "Total columns: 7", "5 unique products", "2 distinct categories", "4 unique regions",
    "- **Product**\n  - Unique values: 5", "Average Quantity: 3.7",
    "Quantity range: 1 to 10", "Mean Price = 17,040.00", "Average Revenue = ₹32,590",
    "Price range: $500 – $45,000", "Revenue ranges from 2,500 to 90,000.",
    "### *Price*\n  - Average: `17,040`\n  - Range: 500 to 45,000",
    "Price median 8500", "Price 50th percentile 8,500", "Price Q1 1200",
    "Price third quartile 37,500", "Price standard deviation 20,079.74",
    "1. 10 rows\n2. 7 columns", "1) **Quantity**\n   - *Average*: 3.70",
])
def test_description_claims(description, claim):
    assert status(claim, *description) == "numeric_match"


@pytest.mark.parametrize("claim", [
    "Unique products 4", "5 distinct regions", "Number of columns: 10",
    "Price range: 45000 to 500", "Revenue range: 500 to 45000",
    "Price average 18,000", "Revenue average 50,000", "Quantity average 3.7%",
    "Price mean 32,590", "Price maximum 500", "Price Q1 8500",
    "1. 10 rows\n2. 8 columns", "**Price**\n- Average: 17040\n**Unknown**\n- Average: 17040",
])
def test_reject_wrong_description(description, claim):
    assert status(claim, *description) == "needs_review"


def test_unique_requires_successful_evidence(description):
    assert status("5 unique products", *description[:2]) == "needs_review"
    assert status("5 unique products", dict(description[3], status="failed")) == "no_evidence"
    assert status("Price range: -3.5 to -1", {
        "tool": "numerical_summary", "data": {"Price": {"min": -3.5, "max": -1}}
    }) == "numeric_match"


@pytest.mark.parametrize("claim,expected", [
    ("1. Laptop: 225,000", True), ("2. Monitor: 75,000", True),
    ("* Headphones → 10,000", True), ("- **Keyboard**: $8,400.00", True),
    ("*Mouse*: `7,500`", True), ("Laptop → 75,000", False),
    ("2. Monitor: 225,000", False), ("3. Tablet: 7,500", False),
    ("4. Monitor: 75,001", False), ("5. Monitor mean Revenue: 75,000", False),
    ("- Laptop Price: 225,000", False), ("1. Laptop: 225,000 and 2", False),
])
def test_group_associations(tools, claim, expected):
    args = dict(group_column="Product", value_column="Revenue", operation="sum")
    result = tools["group_and_compare"].invoke(args)
    item = {"tool": "group_and_compare", "data": result}
    report = validate_result(claim, [item], question="Compare total revenue by product.")
    assert report["status"] == ("numeric_match" if expected else "needs_review")


def test_ordered_numbering_only_at_line_start():
    assert extract_numbers("1. Laptop: 225,000\n  2. Monitor: 75,000") == [225000, 75000]
    assert extract_numbers("1. 1 row\n2. 2 columns\n3. Average: 3.7") == [1, 2, Decimal("3.7")]
    assert extract_numbers("1.5 and -2.3") == [Decimal("1.5"), Decimal("-2.3")]


@pytest.mark.parametrize("encoding", ["raw", "json", "block"])
def test_record_list_uses_call_identity(encoding):
    rows = [{"Product": "Laptop", "Revenue": 225000}, {"Product": "Monitor", "Revenue": 75000}]
    args = dict(group_column="Product", value_column="Revenue", operation="sum")
    call = AIMessage(content="", tool_calls=[dict(name="group_and_compare", id="g", args=args)])
    payload = {"raw": rows, "json": json.dumps(rows), "block": [{"type": "json", "json": rows}]}
    msg = ToolMessage(tool_call_id="g", content=payload[encoding])
    evidence = extract_evidence([call, msg, msg])
    assert len(evidence) == 1
    assert status("1. Laptop: 225000", *evidence) == "numeric_match"
    assert status("1. Laptop: 75000", *evidence) == "needs_review"
    for question in ("Mean revenue by product", "Total price by product", "Total revenue by region"):
        assert validate_result("Laptop: 225000", evidence, question=question)["status"] == "needs_review"
    assert not extract_evidence([call, msg.model_copy(update={"status": "error"})])


@pytest.mark.parametrize("operation,label,value", [
    ("sum", "total", 225000), ("mean", "average", 75000), ("count", "count", 3),
    ("min", "minimum", 45000), ("max", "maximum", 90000), ("median", "median", 90000),
])
def test_group_operations(tools, operation, label, value):
    args = dict(group_column="Product", value_column="Revenue", operation=operation)
    data = tools["group_and_compare"].invoke(args)
    item = {"tool": "group_and_compare", "data": data}
    assert status(f"Laptop {label} revenue {value}", item) == "numeric_match"
    assert status(f"Laptop {label} price {value}", item) == "needs_review"
    assert status(f"**{label} Revenue by Product**\n1. Laptop: {value}", item) == "numeric_match"
    assert status(f"{label} Revenue by Region\n1. Laptop: {value}", item) == "needs_review"
    assert status(f"{label} Price by Product\n1. Laptop: {value}", item) == "needs_review"


def test_category_count_scope(description):
    assert status("Product: 5 unique products", *description) == "numeric_match"
    assert status("Product\n- 2 unique categories", *description) == "needs_review"


def test_grouped_count_by_region(tools):
    args = dict(group_column="Region", value_column="Revenue", operation="count")
    result = tools["group_and_compare"].invoke(args)
    report = validate_result("1. South: 3", [{"tool": "group_and_compare", "data": result}],
                             question="Count revenue by region")
    assert report["status"] == "numeric_match" and report["matched_numbers"] == [3]


@pytest.mark.parametrize("text", [
    "Price (min: 500, max: 45,000)",
    "Price range: 500-45,000",
    "Price 1st quartile: 1200",
    "Price: mean 17040, median 8500, standard deviation 20079.74",
    "Price: 1st quartile 1200, 2nd quartile 8500, 3rd quartile 37500",
])
def test_statistical_formats(description, text):
    assert status(text, *description) == "numeric_match"
    assert status(text.replace("Price", "Revenue"), *description) == "needs_review"


def test_contribution_is_not_a_total(tools):
    data = tools["group_and_compare"].invoke(dict(group_column="Product", value_column="Revenue",
                                                  operation="sum"))
    item = {"tool": "group_and_compare", "data": data}
    assert status("Laptop Revenue share 69.04%", item) == "numeric_match"
    assert status("Monitor Revenue share 69.04%", item) == "needs_review"
    assert status("Laptop Revenue share 225000%", item) == "needs_review"
    assert status("Laptop total Revenue 69.04%", item) == "needs_review"


def test_live_dimensions_and_examples(description):
    answer = """**Dataset Dimensions:** 10 rows and 7 columns
- **Category**: 2 unique values (Electronics, Accessories)
- **Region**: 4 unique values (South, North, East, West)
- **Product**: 5 unique values (Laptop, Mouse, Keyboard, Monitor, and Headphones)"""
    assert status(answer, *description) == "numeric_match"
    assert status(answer.replace("South", "Laptop"), *description) == "needs_review"
    assert status(answer.replace("5 unique", "4 unique"), *description) == "needs_review"


def test_live_typed_description(description):
    text = """Total rows: 10
Total columns: 7
- **Order_ID**: int64 (Count: 10, Mean: 105.50, Std: 3.03, Min: 101.00, 25%: 103.25, 50%: 105.50, 75%: 107.75, Max: 110.00, Missing: 0)
- Product: str (Unique values: 5, Missing: 0)
- Category: str (Unique values: 2, Missing: 0)
- Region: str (Unique values: 4, Missing: 0)
- Quantity: int64 (Count: 10, Mean: 3.70, Std: 2.58, Min: 1.00, 25%: 2.00, 50%: 3.00, 75%: 4.75, Max: 10.00, Missing: 0)
- Price: int64 (Count: 10, Mean: 17,040.00, Std: 20,079.74, Min: 500.00, 25%: 1,200.00, 50%: 8,500.00, 75%: 37,500.00, Max: 45,000.00, Missing: 0)
- Revenue: int64 (Count: 10, Mean: 32,590.00, Std: 34,474.09, Min: 2,500.00, 25%: 4,850.00, 50%: 20,000.00, 75%: 45,000.00, Max: 90,000.00, Missing: 0)"""
    report = validate_result(text, description)
    assert report["status"] == "numeric_match", report["unmatched_numbers"]
    assert len(report["matched_numbers"]) == 44
    readable = text.replace("int64", "Integer").replace(": str ", ": String ")
    assert validate_result(readable, description) == report
    for old, new in [("4,850.00", "1,200.00"), ("Missing: 0", "Missing: 1"),
                     ("int64", "str"), ("Unique values: 5", "Unique values: 4")]:
        assert status(text.replace(old, new), *description) == "needs_review"


def test_live_readable_types(description):
    text = """Total rows: 10
Total columns: 7
Order_ID: Integer (Mean: 105.5, Min: 101, Max: 110, Std: 3.03)
Product: String (Unique Count: 5)
Category: String (Unique Count: 2)
Region: String (Unique Count: 4)
Quantity: Integer (Mean: 3.7, Min: 1, Max: 10, Std: 2.58)
Price: Integer (Mean: 17,040, Min: 500, Max: 45,000, Std: 20,079.74)
Revenue: Integer (Mean: 32,590, Min: 2,500, Max: 90,000, Std: 34,474.09)"""
    report = validate_result(text, description)
    assert report["status"] == "numeric_match" and len(report["matched_numbers"]) == 21
    assert status(text.replace("Integer", "String"), *description) == "needs_review"
    assert status(text.replace("34,474.09", "20,079.74"), *description) == "needs_review"


def test_structured_gemini_response(description):
    # Verbatim response. Only the three categorical unique_values calls succeeded.
    answer = """Total rows: 10
Total columns: 7

Columns:
- Order_ID: dtype=int64, min=101, max=110, mean=105.5, unique_count=10
- Product: dtype=str, unique_count=5 (Headphones, Keyboard, Laptop, Monitor, Mouse)
- Category: dtype=str, unique_count=2 (Accessories, Electronics)
- Region: dtype=str, unique_count=4 (East, North, South, West)
- Quantity: dtype=int64, min=1, max=10, mean=3.7, unique_count=7
- Price: dtype=int64, min=500, max=45000, mean=17040, unique_count=8
- Revenue: dtype=int64, min=2500, max=90000, mean=32590, unique_count=9"""
    report = validate_result(answer, description)
    assert report["status"] == "needs_review"
    assert report["evidence_count"] == 5
    assert report["matched_numbers"] == [
        10, 7, 101, 110, Decimal("105.5"), 5, 2, 4, 1, 10, Decimal("3.7"),
        500, 45000, 17040, 2500, 90000, 32590,
    ]
    assert report["unmatched_numbers"] == [10, 7, 8, 9]


@pytest.mark.parametrize("text", [
    "Product: dtype=str, unique_count=5",
    "Category: dtype=str, unique_count=2",
    "Region: dtype=str, unique_count=4",
    "Product: str (unique_count=5)",
    "Category: String (unique_count=2)",
    "Region: String (unique_count=4)",
    "Product unique_count=5",
    "Product: dtype=String, distinct_count=5",
    "Region: dtype=str, unique_count=4 (North, South), missing=0",
    "Product: dtype=str, nunique=5 (Laptop, Mouse)",
    "Product:\n  dtype=str\n  unique_count=5\nCategory:\n  dtype=str\n  unique_count=2",
    "**Product**: `dtype=str`, **unique_count**=5 (Mouse, Laptop)",
    "Region: dtype=str,unique_count=4 (East, North, South, West)",
    "Category: dtype=str, unique count: 2 (Accessories, Electronics)",
    "Quantity: dtype=Integer, min=1, max=10, mean=3.7",
    "Revenue: dtype=int64,min=2,500,max=90,000,mean=32,590",
    "Price: Integer (mean=17,040, min=500, max=45,000)",
    "Product:\n  dtype=str\n  unique_count=5\n  values=(Laptop, Mouse, Keyboard, Monitor, Headphones)",
    "**Region:**\n  - dtype=String\n  - distinct_count=4\n  - values=(North, West, East, South)",
    "Price:\n  dtype=Integer\n  min=500\n  max=45,000\n  mean=17,040",
])
def test_structured_fields(description, text):
    assert status(text, *description) == "numeric_match"


@pytest.mark.parametrize("text", [
    "Product unique_count=2", "Category unique_count=5", "Region unique_count=2",
    "Tablet unique_count=5", "Quantity unique_count=7", "Price unique_count=8",
    "Order_ID unique_count=10", "Revenue unique_count=9",
    "Product: dtype=str, unique_count=2 (Laptop, Mouse)",
    "Category: String (distinct_count=5)",
    "Region: dtype=String, unique_count=4 (East, North, South, Laptop)",
    "Product: dtype=Integer, unique_count=5",
    "Price: dtype=String, min=500, max=45,000",
    "Product: Integer (unique_count=5)",
    "Region:\n  dtype=int64\n  unique_count=4",
    "Product:\n  dtype=str\n  unique_count=5\n  values=(Laptop, South)",
    "Category:\n  dtype=str\n  unique_count=5\nRegion:\n  dtype=str\n  unique_count=2",
])
def test_structured_fields_reject_wrong_context(description, text):
    assert status(text, *description) == "needs_review"


def test_structured_count_is_local_to_turn_and_column(description):
    text = "Product: dtype=str, unique_count=5"
    inspection = description[0]
    product = next(i for i in description if i["data"].get("column") == "Product")
    assert status(text, inspection, product) == "numeric_match"
    # Same number for another column, failed call, and subsequent turn without evidence.
    other = dict(product, data=dict(product["data"], column="Region"), args={"column": "Region"})
    assert status(text, inspection, other) == "needs_review"
    assert status(text, inspection, dict(product, status="failed")) == "needs_review"
    assert status(text, inspection, {"tool": "unique_values", "data": {"unique_count": 5}}) == "needs_review"
    assert status(text, inspection) == "needs_review"
    assert status(text) == "no_evidence"


def test_structured_fields_non_sales_data():
    evidence = [
        {"tool": "inspect_dataset", "data": {"data_types": {"City_Name": "str"}}},
        {"tool": "unique_values", "data": {"column": "City_Name", "unique_count": 3,
                                           "values": ["York", "Leeds", "Bath"]}},
    ]
    claim = "City_Name: dtype=String, unique_count=3 (Bath, Leeds, York)"
    assert status(claim, *evidence) == "numeric_match"
    assert status(claim.replace("=3", "=5"), *evidence) == "needs_review"


def test_live_nested_statistics(description):
    # Verbatim response. The tool calls covered three categorical unique counts.
    answer = """Total rows: 10
Total columns: 7

Order_ID: int64, Unique values: 10, Statistics: count: 10, mean: 105.5, std: 3.03, min: 101, 25%: 103.25, 50%: 105.5, 75%: 107.75, max: 110
Product: str, Unique values: 5, Statistics: examples: Laptop, Mouse, Keyboard, Monitor, Headphones
Category: str, Unique values: 2, Statistics: examples: Electronics, Accessories
Region: str, Unique values: 4, Statistics: examples: South, North, East, West
Quantity: int64, Unique values: 7, Statistics: count: 10, mean: 3.7, std: 2.58, min: 1, 25%: 2, 50%: 3, 75%: 4.75, max: 10
Price: int64, Unique values: 9, Statistics: count: 10, mean: 17040, std: 20079.74, min: 500, 25%: 1200, 50%: 8500, 75%: 37500, max: 45000
Revenue: int64, Unique values: 10, Statistics: count: 10, mean: 32590, std: 34474.09, min: 2500, 25%: 4850, 50%: 20000, 75%: 45000, max: 90000"""
    report = validate_result(answer, description)
    assert report["status"] == "needs_review"
    assert report["evidence_count"] == 5
    assert report["unmatched_numbers"] == [10, 7, 9, 10]
    assert report["matched_numbers"] == [
        10, 7,
        10, Decimal("105.5"), Decimal("3.03"), 101, Decimal("103.25"),
        Decimal("105.5"), Decimal("107.75"), 110,
        5, 2, 4,
        10, Decimal("3.7"), Decimal("2.58"), 1, 2, 3, Decimal("4.75"), 10,
        10, 17040, Decimal("20079.74"), 500, 1200, 8500, 37500, 45000,
        10, 32590, Decimal("34474.09"), 2500, 4850, 20000, 45000, 90000,
    ]


@pytest.mark.parametrize("separator", [", ", "\n  - "])
def test_nested_fields_retain_column_and_operation(description, separator):
    answer = "Price: dtype=Integer" + separator + "Statistics: " + separator.join([
        "count: 10", "average: 17,040", "standard deviation: 20,079.74",
        "minimum: 500", "25%: 1,200", "median: 8,500", "75%: 37,500", "maximum: 45,000",
    ])
    report = validate_result(answer, description)
    assert report["status"] == "numeric_match"
    assert report["matched_numbers"] == [10, 17040, Decimal("20079.74"), 500, 1200, 8500, 37500, 45000]


def test_nested_multiline_column_boundaries(description):
    answer = """**Price:**
  dtype=int64
  Unique values: 9
  **Statistics:**
    count: 10
    mean: 17,040
    25%: 1200
    50%: 8500
    75%: 37500
**Quantity:** int64
  Statistics:
    min: 1
    mean: 3.7
Revenue: Statistics: min: 2500,max: 90000"""
    report = validate_result(answer, description)
    assert report["matched_numbers"] == [10, 17040, 1200, 8500, 37500, 1, Decimal("3.7"), 2500, 90000]
    assert report["unmatched_numbers"] == [9]
    assert report["status"] == "needs_review"


@pytest.mark.parametrize("separator", [", ", "\n  "])
@pytest.mark.parametrize("column,field", [
    ("Price", "mean: 18000"), ("Price", "mean: 3.7"), ("Price", "max: 10"),
    ("Revenue", "min: 500"), ("Price", "median: 17040"), ("Price", "50%: 20000"),
    ("Price", "25%: 37500"), ("Price", "75%: 1200"), ("Price", "std: 34474.09"),
    ("Quantity", "unique_count=7"),
])
def test_wrong_nested_statistic(description, separator, column, field):
    answer = f"{column}: int64{separator}Statistics: count: 10{separator}{field}"
    report = validate_result(answer, description)
    assert report["status"] == "needs_review"
    assert report["matched_numbers"] == [10]
    assert len(report["unmatched_numbers"]) == 1


@pytest.mark.parametrize("separator", [", ", "\n  "])
def test_nested_statistics_require_current_successful_summary(description, separator):
    text = f"Price: int64{separator}Statistics: mean: 17040{separator}median: 8500"
    inspection, summary = description[:2]
    assert status(text, inspection, summary) == "numeric_match"
    assert status(text, inspection) == "needs_review"
    assert status(text, inspection, dict(summary, status="failed")) == "needs_review"
    assert status(text) == "no_evidence"


def test_nested_statistics_stop_at_unknown_fields(description):
    assert status("Price: Statistics: mean: 17040, unrelated: text, max: 45000",
                  *description) == "needs_review"
    assert status("Price: str, Statistics: min: 500, mean: 17040", *description) == "needs_review"
    assert status("Price: Statistics: mean: 17040\nUnknown: Statistics: min: 500",
                  *description) == "needs_review"
    assert status("Price: Statistics: mean: 17040.\nMax: 45000", *description) == "needs_review"
