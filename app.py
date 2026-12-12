
import streamlit as st
from pathlib import Path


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
# LOAD STYLESHEET
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

CSS_PATH = BASE_DIR / "assets" / "style.css"

st.html(CSS_PATH)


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

    st.write("No active dataset")

    st.caption("Connect a dataset to get started.")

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

        st.text_input(
            "Ask QueryPilot",
            placeholder="What would you like to discover?",
            label_visibility="collapsed",
            disabled=True
        )

        st.caption(
            "Connect a dataset to begin your analysis."
        )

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
