
import plotly.express as px
import pandas as pd

from analytics import validate_column, group_and_compare


CHART_TYPES = {
    "bar", "pie", "line",
    "scatter", "histogram", "box"
}


def generate_chart(
    df,
    chart_type,
    x,
    y=None,
    aggregation=None,
    title=None
):
    chart_type = chart_type.lower()

    if chart_type not in CHART_TYPES:
        raise ValueError("Unsupported chart type.")

    validate_column(df, x)

    if y is not None:
        validate_column(df, y)

    if chart_type in {"bar", "pie", "line", "scatter"}:
        if y is None:
            raise ValueError("This chart requires a y column.")

    if aggregation is not None:
        if chart_type not in {"bar", "pie", "line"}:
            raise ValueError(
                "Aggregation is not supported for this chart."
            )

        chart_df = group_and_compare(
            df, x, y, aggregation
        )
        # Same-column aggregations have a distinct result label, e.g. Product_count.
        y = chart_df.columns[1]
    else:
        chart_df = df.copy()

    if chart_type == "bar":
        fig = px.bar(chart_df, x=x, y=y)

    elif chart_type == "pie":
        if not pd.api.types.is_numeric_dtype(chart_df[y]):
            raise ValueError("Pie values must be numerical.")

        if (chart_df[y].dropna() < 0).any():
            raise ValueError("Pie values cannot be negative.")

        if chart_df[y].sum() <= 0:
            raise ValueError("Pie values must have a positive total.")

        fig = px.pie(chart_df, names=x, values=y)

    elif chart_type == "line":
        chart_df = chart_df.sort_values(x)
        fig = px.line(chart_df, x=x, y=y, markers=True)

    elif chart_type == "scatter":
        fig = px.scatter(chart_df, x=x, y=y)

    elif chart_type == "histogram":
        fig = px.histogram(chart_df, x=x)

    elif chart_type == "box":
        if y is None:
            fig = px.box(chart_df, y=x)
        else:
            fig = px.box(chart_df, x=x, y=y)

    fig.update_layout(
        title=title or f"{chart_type.title()} chart of {x}",
        template="plotly_white",
        title_x=0.5,
        font=dict(size=13),
        margin=dict(l=40, r=40, t=70, b=40)
    )

    return fig
