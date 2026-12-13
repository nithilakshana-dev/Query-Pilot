
from visualization import generate_chart as build_chart
from langchain_core.tools import tool
from typing import Literal
import json
import math

import dataset
import data_quality
import analytics


def create_dataset_tools(df, charts=None, *, bar_request=None):

    if charts is None:
        charts = []

    def records(frame):
        return json.loads(
            frame.to_json(orient="records")
        )

    @tool
    def inspect_dataset() -> dict:
        """Inspect dataset dimensions, columns, data types,
        missing values and duplicate records."""
        return dataset.inspect_dataset(df)

    @tool
    def check_data_quality() -> dict:
        """Check the dataset for missing values, duplicates
        and constant columns."""
        return data_quality.check_data_quality(df)

    @tool
    def numerical_summary() -> dict:
        """Calculate descriptive statistics for numerical
        columns in the dataset."""
        return data_quality.numerical_summary(df)

    @tool
    def detect_outliers() -> dict:
        """Detect potential numerical outliers using
        the interquartile range method."""
        return data_quality.detect_outliers(df)

    @tool
    def aggregate_data(
        column: str,
        operation: Literal[
            "sum", "mean", "median", "min",
            "max", "count", "std", "nunique"
        ]
    ) -> dict:
        """Calculate an aggregate statistic for a dataset column."""
        try:
            return analytics.aggregate_data(
                df, column, operation
            )
        except (ValueError, TypeError) as e:
            return {"error": str(e)}

    @tool
    def filter_data(
        column: str,
        operator: Literal["==", "!=", ">", "<", ">=", "<="],
        value: str,
        limit: int = 20
    ) -> dict:
        """Filter dataset records using a column, comparison
        operator and value. Return matching rows and count."""
        try:
            result = analytics.filter_data(
                df, column, operator, value
            )
            limit = max(1, min(limit, 50))

            return {
                "matched_rows": len(result),
                "returned_rows": min(len(result), limit),
                "records": records(result.head(limit))
            }

        except (ValueError, TypeError) as e:
            return {"error": str(e)}

    @tool
    def group_and_compare(
        group_column: str,
        value_column: str,
        operation: Literal[
            "sum", "mean", "median", "min",
            "max", "count", "std", "nunique"
        ]
    ) -> dict:
        """Group records by a column and compare aggregated
        values across the groups."""
        try:
            result = analytics.group_and_compare(
                df, group_column, value_column, operation
            )

            output = {
                "group_column": group_column,
                "value_column": value_column,
                "operation": operation,
                "total_groups": len(result),
                "returned_groups": min(len(result), 50),
                "records": records(result.head(50))
            }
            if operation == "sum" and len(result) <= 50 and group_column != value_column:
                total = math.fsum(result[value_column])
                if total and math.isfinite(total):
                    output["shares_percent"] = (result[value_column] / total * 100).tolist()
            return output

        except (ValueError, TypeError) as e:
            return {"error": str(e)}

    @tool
    def sort_data(
        column: str,
        ascending: bool = False,
        limit: int = 5
    ) -> dict:
        """Rank dataset records by a column and return
        the highest or lowest records."""
        try:
            result = analytics.sort_data(
                df, column, ascending,
                max(1, min(limit, 50))
            )

            return {"records": records(result)}

        except (ValueError, TypeError) as e:
            return {"error": str(e)}

    @tool
    def unique_values(column: str) -> dict:
        """Find distinct non-null values in a dataset column."""
        try:
            result = analytics.unique_values(df, column)
            result["values"] = result["values"][:50]
            if any(isinstance(v, float) and not math.isfinite(v) for v in result["values"]):
                return {"error": "Unique values include non-finite numbers."}
            result["returned_values"] = len(result["values"])
            return result

        except (ValueError, TypeError) as e:
            return {"error": str(e)}

    # NEW: Autonomous chart generation tool

    @tool
    def generate_chart(
        chart_type: Literal[
            "bar", "pie", "line",
            "scatter", "histogram", "box"
        ],
        x: str,
        y: str | None = None,
        aggregation: Literal[
            "sum", "mean", "median",
            "min", "max", "count"
        ] | None = None,
        title: str | None = None
    ) -> dict:
        """Generate an interactive Plotly chart from the dataset.
        Always use this tool when the user requests a chart,
        graph, plot or visualization.

        Use bar charts for categorical comparisons,
        pie charts for proportional contributions,
        line charts for ordered trends,
        scatter plots for relationships,
        histograms for numerical distributions,
        and box plots for spread and outliers.
        """

        try:
            if bar_request and chart_type == "bar":
                aggregation, y, x = bar_request
                title = f"{aggregation.title()} of {y} by {x}"
            fig = build_chart(
                df,
                chart_type,
                x,
                y,
                aggregation,
                title
            )

            charts.append(fig)

            return {
                "status": "success",
                "chart_type": chart_type,
                "x": x,
                "y": y,
                "aggregation": aggregation,
                "title": fig.layout.title.text
            }

        except (ValueError, TypeError) as e:
            return {"error": str(e)}

    return [
        inspect_dataset,
        check_data_quality,
        numerical_summary,
        detect_outliers,
        aggregate_data,
        filter_data,
        group_and_compare,
        sort_data,
        unique_values,
        generate_chart
    ]
