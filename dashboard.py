"""Read-only views of the active session's CSV."""
import pandas as pd
import streamlit as st

from analytics import sort_data
from data_quality import check_data_quality, detect_outliers, numerical_summary
from visualization import generate_chart


def dataset_profile(df):
    cache = st.session_state.dashboard_cache
    if "profile" not in cache:
        cache["profile"] = check_data_quality(df, include_unique=True)
    return cache["profile"]


def schema_table(df, profile):
    missing = pd.Series(profile["missing_by_column"], dtype="int64").reindex(
        df.columns, fill_value=0
    )
    return pd.DataFrame({
        "Column": df.columns,
        "Type": df.dtypes.astype(str),
        "Missing": missing,
        "Missing %": missing * 100 / len(df),
        "Non-null": len(df) - missing,
        "Unique": pd.Series(profile["unique_counts"]),
    }).reset_index(drop=True)


def preview_rows(df, columns, query, sort_by, descending, limit):
    view = df.loc[:, columns]
    if query:
        matches = pd.Series(False, index=view.index)
        for column in columns:
            matches |= view[column].astype("string").str.contains(
                query, case=False, regex=False, na=False
            )
        view = view.loc[matches]
    if sort_by is not None:
        return sort_data(view, sort_by, ascending=not descending, limit=limit)
    return view.head(limit)


def render_preview(df):
    st.subheader("Dataset preview")
    with st.container(border=True):
        columns = st.multiselect(
            "Visible columns", df.columns, default=df.columns.tolist(),
            key="dashboard_columns", persist_state="session"
        )
        if not columns:
            st.info(f"Select columns to preview records. Showing 0 of {len(df):,} rows.")
            return

        search, sort, direction, size = st.columns([3, 2, 1.5, 1.5], vertical_alignment="bottom")
        query = search.text_input(
            "Search visible columns", key="dashboard_search", persist_state="session"
        )
        if st.session_state.get("dashboard_sort") not in columns:
            st.session_state.pop("dashboard_sort", None)
        sort_by = sort.selectbox(
            "Sort by", columns, index=None, placeholder="File order",
            key="dashboard_sort", persist_state="session"
        )
        descending = direction.toggle(
            "Descending", disabled=sort_by is None,
            key="dashboard_desc", persist_state="session"
        )
        limit = size.number_input(
            "Row limit", min_value=1, value=100, step=1,
            key="dashboard_limit", persist_state="session"
        )
        rows = preview_rows(df, columns, query, sort_by, descending, limit)
        st.caption(f"Showing {len(rows):,} of {len(df):,} rows.")
        if rows.empty:
            st.info("No matching rows. Try another search or select more columns.")
        else:
            st.dataframe(rows, hide_index=True, alt="Records matching the preview controls")


def render_explorer(df, name):
    profile = dataset_profile(df)
    cache = st.session_state.dashboard_cache
    if "bytes" not in cache:
        cache["bytes"] = df.memory_usage(deep=True).sum()
    size = cache["bytes"]
    st.text(name)
    metrics = [
        ("Rows", f"{len(df):,}"),
        ("Columns", f"{len(df.columns):,}"),
        ("Numerical", len(profile["numeric_columns"])),
        ("Categorical", len(profile["categorical_columns"])),
        ("Memory", f"{size / 1048576:.2f} MiB" if size >= 1048576 else f"{size / 1024:.2f} KiB"),
    ]
    for cell, (label, value) in zip(st.columns(len(metrics)), metrics):
        cell.metric(label, value)

    render_preview(df)
    st.subheader("Column schema")
    st.caption("Unique counts exclude missing values. All summaries use the full dataset.")
    st.dataframe(
        schema_table(df, profile), hide_index=True,
        column_config={"Missing %": st.column_config.NumberColumn(format="%.2f%%")},
        alt="Data types, missing, non-null and distinct values per column"
    )
    st.subheader("Numerical statistics")
    if not profile["numeric_columns"]:
        st.info("No numerical columns found.")
        return
    if "statistics" not in cache:
        cache["statistics"] = pd.DataFrame.from_dict(
            numerical_summary(df), orient="index"
        ).rename_axis("Column").reset_index().rename(columns={
            "count": "Count", "mean": "Mean", "std": "Std dev", "min": "Minimum",
            "25%": "Q1", "50%": "Median", "75%": "Q3", "max": "Maximum"
        })
    st.caption("Missing values are excluded. A dash indicates an undefined statistic.")
    st.dataframe(cache["statistics"], hide_index=True, placeholder="—",
                 alt="Counts, averages, sample standard deviations, quartiles and extremes")


def render_health(df):
    profile = dataset_profile(df)
    missing = profile["total_missing_values"]
    duplicates = profile["duplicate_rows"]
    left, right = st.columns(2)
    left.metric("Missing Values", f"{missing:,}")
    right.metric("Duplicate Rows", f"{duplicates:,}")
    left.caption(f"{missing / df.size:.2%} of {df.size:,} cells")
    right.caption(f"{duplicates / len(df):.2%} of rows repeat an earlier row across all columns.")

    st.subheader("Completeness")
    table = schema_table(df, profile)[["Column", "Missing", "Missing %", "Non-null"]]
    table["Complete"] = 100 - table["Missing %"]
    st.dataframe(
        table, hide_index=True,
        column_config={
            "Missing %": st.column_config.NumberColumn(format="%.2f%%"),
            "Complete": st.column_config.ProgressColumn(
                min_value=0, max_value=100, format="%.2f%%", color="#85B995"
            ),
        },
        alt="Share of populated cells and missing counts by column"
    )
    st.subheader("Constant columns")
    constants = profile["constant_columns"]
    if constants:
        st.caption(f"{len(constants)} columns have exactly one distinct non-null value.")
        st.text("  ·  ".join(constants))
    else:
        st.caption("No columns have exactly one distinct non-null value.")

    st.subheader("Potential outliers")
    numeric = profile["numeric_columns"]
    if not numeric:
        st.info("No numerical columns found.")
        return
    cache = st.session_state.dashboard_cache
    if "outliers" not in cache:
        cache["outliers"] = detect_outliers(df)
    results = cache["outliers"]
    st.caption("Values more than 1.5 interquartile ranges below Q1 or above Q3 are flagged. "
               "A dash means the bounds could not be calculated. No rows are removed.")
    table = pd.DataFrame.from_dict(results, orient="index").rename_axis("Column").reset_index()
    table.columns = ["Column", "Lower bound", "Upper bound", "Outliers"]
    st.dataframe(table, hide_index=True, placeholder="—",
                 alt="IQR bounds and potential outlier counts for each numerical column")
    column = st.selectbox(
        "Box plot column", numeric, index=None, placeholder="Choose a numerical column",
        key="dashboard_box", persist_state="session"
    )
    if column is None:
        return
    result = results[column]
    if result["lower_bound"] is None or result["upper_bound"] is None:
        st.info("This column has no usable IQR bounds.")
        return
    fig = generate_chart(df[[column]], "box", column)
    fig.update_traces(marker_color="#FF9855", line_color="#FF9855")
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="#211E1B", plot_bgcolor="#211E1B",
        font_color="#FFF1E4", yaxis_gridcolor="#38302A", height=360
    )
    st.plotly_chart(
        fig, theme=None, key="dashboard_box_plot",
        alt=f"{column} has {result['outlier_count']} potential IQR outliers."
    )
