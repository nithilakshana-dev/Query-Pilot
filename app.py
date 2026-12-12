
import streamlit as st
import hashlib
import io

from pathlib import Path
from html import escape

from dataset import CSVValidationError, load_dataset, inspect_dataset

from session_manager import (
    initialize_session,
    set_dataset,
    clear_dataset,
    has_dataset
)


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="QueryPilot",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# INITIALIZATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

st.html(BASE_DIR / "assets" / "style.css")

initialize_session()


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.html("""
        <div class="qp-brand">
            <div class="qp-logo">✦</div>
            <div class="qp-brand-name">QueryPilot</div>
        </div>
        <div class="qp-brand-caption">
            Intelligence Workspace
        </div>
    """)

    st.divider()

    st.caption("WORKSPACE")

    page = st.radio(
        "Navigation",
        [
            "AI Workspace",
            "Dataset Explorer",
            "Data Health"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.caption("DATA SOURCE")


    # CSV UPLOAD

    uploaded_file = st.file_uploader(
        "Upload CSV dataset",
        type=["csv"],
        key=f"upload_{st.session_state.upload_version}",
        label_visibility="collapsed"
    )

    if uploaded_file is not None:

        file_bytes = uploaded_file.getvalue()

        file_hash = hashlib.sha256(
            file_bytes
        ).hexdigest()

        dataset_id = (
            f"{uploaded_file.name}:{file_hash}"
        )

        if dataset_id != st.session_state.dataset_id:

            try:

                df = load_dataset(
                    io.BytesIO(file_bytes)
                )

                set_dataset(
                    df,
                    uploaded_file.name,
                    dataset_id
                )

                st.success("Dataset loaded.")

            except CSVValidationError as error:
                st.error(str(error))
                if has_dataset():
                    st.caption("Your previous dataset is still active.")

            except Exception:

                st.error(
                    "Unable to load this CSV file. "
                    "Check its format and contents."
                )


    # SAMPLE DATASET

    if st.button(
        "Use sample dataset",
        width="stretch"
    ):

        try:

            df = load_dataset(
                BASE_DIR / "data" / "sales.csv"
            )

            set_dataset(
                df,
                "sales.csv",
                "sample_sales"
            )

            st.session_state.upload_version += 1

            st.rerun()

        except Exception:

            st.error("Unable to load sample dataset.")


    # ACTIVE DATASET

    if has_dataset():

        df = st.session_state.df

        safe_name = escape(
            st.session_state.dataset_name
        )

        st.html(f"""
            <div class="qp-dataset-card">

                <div class="qp-dataset-status">
                    <span class="qp-connected-dot"></span>
                    DATASET CONNECTED
                </div>

                <div class="qp-dataset-name">
                    {safe_name}
                </div>

                <div class="qp-dataset-meta">
                    {len(df):,} rows
                    &nbsp; · &nbsp;
                    {len(df.columns):,} columns
                </div>

            </div>
        """)

        if st.button(
            "Clear dataset",
            width="stretch"
        ):

            clear_dataset()
            st.rerun()

    else:

        st.caption("No active dataset")


    st.divider()

    st.caption("ENGINE")

    st.write("Gemini + LangChain")

    st.html("""
        <div class="qp-version">
            <span class="qp-status-dot"></span>
            QueryPilot · Version 1.0
        </div>
    """)


# ==========================================
# WORKSPACE HEADER
# ==========================================

st.html(f"""
    <div class="qp-eyebrow">
        Workspace / {page}
    </div>
""")


# ==========================================
# AI WORKSPACE
# ==========================================

if page == "AI Workspace":

    st.html("""
        <div class="qp-hero">
            <div class="qp-hero-icon">✦</div>

            <h1>Curiosity meets <span>data.</span></h1>

            <p>
                Ask better questions. Discover meaningful answers.<br>
                Your intelligent partner for data analysis.
            </p>
        </div>
    """)

    left, center, right = st.columns([1, 6, 1])

    with center:

        if has_dataset():

            df = st.session_state.df

            info = inspect_dataset(df)

            safe_name = escape(
                st.session_state.dataset_name
            )

            st.html(f"""
                <div class="qp-ready-message">
                    <span class="qp-connected-dot"></span>
                    {safe_name} is ready to explore
                </div>
            """)

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Records",
                f"{info['rows']:,}"
            )

            c2.metric(
                "Columns",
                info["columns"]
            )

            c3.metric(
                "Missing",
                int(df.isna().sum().sum())
            )

            c4.metric(
                "Duplicates",
                info["duplicate_rows"]
            )

            st.html('<div class="qp-spacer"></div>')


        # QUESTION INPUT

        st.text_input(
            "Ask QueryPilot",
            placeholder="What would you like to discover?",
            label_visibility="collapsed",
            disabled=True
        )

        if has_dataset():

            st.caption(
                "Dataset connected. "
                "AI analysis will be enabled next."
            )

        else:

            st.caption(
                "Connect a dataset to begin your analysis."
            )


        # FEATURE CARDS

        if not has_dataset():

            st.html('<div class="qp-spacer"></div>')

            features = [
                (
                    "01 / EXPLORE",
                    "Understand",
                    "Get familiar with your dataset, columns "
                    "and statistical properties."
                ),
                (
                    "02 / DISCOVER",
                    "Analyse",
                    "Uncover patterns, compare values "
                    "and discover meaningful insights."
                ),
                (
                    "03 / VISUALIZE",
                    "See the story",
                    "Transform raw numbers into "
                    "interactive visualizations."
                )
            ]

            columns = st.columns(3)

            for col, feature in zip(columns, features):

                number, title, description = feature

                with col:

                    st.html(f"""
                        <div class="qp-card">
                            <div class="qp-card-number">
                                {number}
                            </div>
                            <h3>{title}</h3>
                            <p>{description}</p>
                        </div>
                    """)


# ==========================================
# DATASET EXPLORER
# ==========================================

elif page == "Dataset Explorer":

    st.html("""
        <div class="qp-page-header">
            <div class="qp-section-label">
                EXPLORE YOUR DATA
            </div>
            <h1>Dataset Explorer</h1>
            <p>
                Understand your dataset structure,
                columns and individual records.
            </p>
        </div>
    """)

    if has_dataset():

        df = st.session_state.df

        st.subheader("Dataset Preview")

        st.dataframe(
            df.head(100),
            width="stretch",
            hide_index=True
        )

        st.caption(
            f"Showing {min(len(df), 100):,} "
            f"of {len(df):,} records."
        )

    else:

        st.html("""
            <div class="qp-empty-state">
                <div class="qp-empty-icon">▤</div>
                <h3>No dataset connected</h3>
                <p>
                    Upload a dataset to explore its contents
                    and statistical properties.
                </p>
            </div>
        """)


# ==========================================
# DATA HEALTH
# ==========================================

elif page == "Data Health":

    st.html("""
        <div class="qp-page-header">
            <div class="qp-section-label">
                DATA QUALITY
            </div>
            <h1>Data Health</h1>
            <p>
                Identify missing values, duplicate records
                and potential statistical outliers.
            </p>
        </div>
    """)

    if has_dataset():

        df = st.session_state.df

        c1, c2 = st.columns(2)

        c1.metric(
            "Missing Values",
            int(df.isna().sum().sum())
        )

        c2.metric(
            "Duplicate Rows",
            int(df.duplicated().sum())
        )

        st.caption(
            "Detailed quality analysis will be added "
            "in the next phase."
        )

    else:

        st.html("""
            <div class="qp-empty-state">
                <div class="qp-empty-icon">◎</div>
                <h3>No dataset connected</h3>
                <p>
                    Connect a dataset to evaluate its quality
                    and discover potential issues.
                </p>
            </div>
        """)


# ==========================================
# FOOTER
# ==========================================

st.html("""
    <div class="qp-footer">
        AUTONOMOUS ANALYSIS
        &nbsp; · &nbsp;
        EVIDENCE-BACKED INSIGHTS
    </div>
""")
