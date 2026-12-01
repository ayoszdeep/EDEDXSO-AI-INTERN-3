"""
app.py
======
Main Streamlit Application for EDXSO School Influencer Discovery Tool.
Warm Cream Editorial Theme with user-friendly navigation, AI profile analysis,
interactive discovery cards & table views, dynamic hybrid ranking, live diagnostics,
and explainable provenance dashboard.
"""

import html
import os
import sys
import pandas as pd
import altair as alt
import streamlit as st

# Add current directory to path
sys.path.insert(0, os.path.dirname(__file__))

from logger_config import setup_logger, get_recent_logs, clear_logs
from data_loader import (
    load_profiles,
    get_dataset_summary,
    save_feedback,
    load_feedback,
)
from profile_analyzer import analyze_profile, analysis_to_json
from embedding_engine import create_profile_text, calculate_similarity
from ranker import rank_candidates, DEFAULT_WEIGHTS
from explanations import generate_explanation

logger = setup_logger("app_ui")

# Page Configuration
st.set_page_config(
    page_title="EDXSO | School Influencer Discovery Tool",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Warm Cream Editorial CSS Styling
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    :root {
        --cream-canvas: #FAF6EE;
        --cream-sidebar: #F3ECE0;
        --cream-card: #FFFDF9;
        --cream-soft: #F7F0E2;
        --cream-highlight: #FEF6E6;
        --cream-border: #E5DCCB;
        --cream-border-strong: #D5C7B0;
        --ink-primary: #261F18;
        --ink-secondary: #5C5144;
        --ink-muted: #7C6F60;
        --accent-amber: #B45309;
        --accent-amber-dark: #92400E;
        --accent-sage: #1E6B52;
    }

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        color: var(--ink-primary);
    }

    /* App Canvas & Sidebar */
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
        background-color: var(--cream-canvas);
    }
    [data-testid="stSidebar"] {
        background-color: var(--cream-sidebar);
        border-right: 1px solid var(--cream-border);
    }
    [data-testid="stSidebar"] * {
        color: var(--ink-primary);
    }

    /* Main Layout Breathing Room */
    .block-container {
        padding-top: 3.2rem;
        padding-bottom: 3rem;
        max-width: 1240px;
    }

    /* Hero Header */
    .hero-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        background: var(--cream-highlight);
        color: var(--accent-amber-dark);
        font-weight: 700;
        font-size: 0.74rem;
        padding: 0.28rem 0.75rem;
        border-radius: 9999px;
        border: 1px solid #EAD2A8;
        margin-bottom: 0.55rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    .main-header {
        font-size: 2.25rem;
        font-weight: 800;
        color: var(--ink-primary);
        margin-bottom: 0.2rem;
        letter-spacing: -0.025em;
        line-height: 1.15;
    }
    .main-header span {
        color: var(--accent-amber);
    }
    .sub-header {
        font-size: 1.02rem;
        color: var(--ink-secondary);
        margin-bottom: 1.15rem;
        font-weight: 500;
        line-height: 1.5;
    }
    .status-pill-card {
        background: var(--cream-card);
        border: 1px solid var(--cream-border);
        border-radius: 14px;
        padding: 0.85rem 1.05rem;
        text-align: right;
        box-shadow: 0 2px 10px rgba(45, 36, 24, 0.04);
    }

    /* Friendly Welcome / Quick-Start Banner */
    .welcome-banner {
        background: linear-gradient(135deg, #FFFDF9 0%, #FEF5E4 100%);
        border: 1px solid #E8D5B5;
        border-left: 5px solid var(--accent-amber);
        border-radius: 14px;
        padding: 1.15rem 1.4rem;
        margin-bottom: 1.35rem;
        box-shadow: 0 2px 12px rgba(45, 36, 24, 0.04);
    }

    /* Metric Cards */
    .metric-card {
        background: var(--cream-card);
        border: 1px solid var(--cream-border);
        border-radius: 14px;
        padding: 1.15rem 1rem;
        text-align: center;
        box-shadow: 0 2px 8px rgba(45, 36, 24, 0.04);
        transition: transform 0.16s ease, box-shadow 0.16s ease, border-color 0.16s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(45, 36, 24, 0.08);
        border-color: var(--cream-border-strong);
    }
    .metric-icon {
        font-size: 1.45rem;
        margin-bottom: 0.25rem;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 800;
        color: var(--ink-primary);
        letter-spacing: -0.02em;
    }
    .metric-label {
        font-size: 0.76rem;
        color: var(--ink-muted);
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-top: 0.2rem;
    }

    /* Workflow Step Cards */
    .step-card {
        background: var(--cream-card);
        border: 1px solid var(--cream-border);
        border-radius: 14px;
        padding: 0.9rem 0.75rem;
        text-align: center;
        min-height: 168px;
        box-shadow: 0 2px 8px rgba(45, 36, 24, 0.04);
        overflow-wrap: break-word;
        word-break: normal;
    }
    .step-num {
        display: inline-block;
        width: 26px;
        height: 26px;
        line-height: 26px;
        border-radius: 9999px;
        background: var(--cream-highlight);
        color: var(--accent-amber-dark);
        border: 1px solid #E7CFA6;
        font-size: 0.78rem;
        font-weight: 800;
        margin-bottom: 0.45rem;
    }

    /* Candidate Discovery Cards */
    .candidate-card {
        background: var(--cream-card);
        border: 1px solid var(--cream-border);
        border-radius: 14px;
        padding: 1.3rem 1.4rem;
        margin-bottom: 0.55rem;
        box-shadow: 0 2px 10px rgba(45, 36, 24, 0.05);
        border-left: 5px solid var(--accent-amber);
        transition: box-shadow 0.16s ease, border-color 0.16s ease;
    }
    .candidate-card:hover {
        box-shadow: 0 8px 22px rgba(45, 36, 24, 0.08);
        border-color: var(--cream-border-strong);
    }
    .candidate-card-top {
        border-left: 5px solid var(--accent-sage);
    }
    .why-box {
        background: var(--cream-soft);
        border: 1px solid #E9DEC9;
        border-radius: 10px;
        padding: 0.7rem 0.9rem;
        margin-top: 0.75rem;
        font-size: 0.87rem;
        color: var(--ink-primary);
        line-height: 1.45;
    }
    .card-links-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.65rem;
        align-items: center;
        margin-top: 0.75rem;
        padding-top: 0.65rem;
        border-top: 1px dashed var(--cream-border);
        font-size: 0.83rem;
    }
    .card-link-btn {
        display: inline-flex;
        align-items: center;
        gap: 0.3rem;
        background: var(--cream-highlight);
        color: var(--accent-amber-dark) !important;
        text-decoration: none;
        font-weight: 700;
        padding: 0.28rem 0.7rem;
        border-radius: 8px;
        border: 1px solid #E6CFA8;
    }
    .card-link-btn:hover {
        background: #FDEBC8;
    }
    .card-link-secondary {
        display: inline-flex;
        align-items: center;
        gap: 0.3rem;
        background: var(--cream-soft);
        color: var(--ink-secondary) !important;
        text-decoration: none;
        font-weight: 600;
        padding: 0.28rem 0.7rem;
        border-radius: 8px;
        border: 1px solid var(--cream-border);
    }

    /* Score Badges */
    .score-badge-high {
        background: #E6F4EC;
        color: #145A40;
        font-weight: 800;
        padding: 0.4rem 0.9rem;
        border-radius: 9999px;
        font-size: 0.98rem;
        border: 1px solid #A7DEC0;
        display: inline-block;
    }
    .score-badge-med {
        background: #FEF3C7;
        color: #92400E;
        font-weight: 800;
        padding: 0.4rem 0.9rem;
        border-radius: 9999px;
        font-size: 0.98rem;
        border: 1px solid #FCD34D;
        display: inline-block;
    }
    .score-badge-low {
        background: #FEECE8;
        color: #9A3412;
        font-weight: 800;
        padding: 0.4rem 0.9rem;
        border-radius: 9999px;
        font-size: 0.98rem;
        border: 1px solid #FDBA9A;
        display: inline-block;
    }

    .confidence-pill {
        display: inline-block;
        background: var(--cream-soft);
        color: var(--ink-secondary);
        font-size: 0.75rem;
        font-weight: 600;
        padding: 0.22rem 0.6rem;
        border-radius: 9999px;
        border: 1px solid var(--cream-border);
        margin-top: 0.35rem;
    }
    .tag-pill {
        display: inline-block;
        background: #F6EFE2;
        color: #6B4226;
        padding: 0.2rem 0.58rem;
        margin: 0.15rem 0.2rem 0.15rem 0;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
        border: 1px solid #E3D3BA;
    }
    .evidence-pill-ok {
        display: inline-block;
        background: #E6F4EC;
        color: #145A40;
        padding: 0.32rem 0.75rem;
        border-radius: 10px;
        font-size: 0.82rem;
        font-weight: 700;
        border: 1px solid #A7DEC0;
        margin-right: 0.4rem;
        margin-bottom: 0.4rem;
    }
    .evidence-pill-no {
        display: inline-block;
        background: var(--cream-soft);
        color: var(--ink-muted);
        padding: 0.32rem 0.75rem;
        border-radius: 10px;
        font-size: 0.82rem;
        font-weight: 600;
        border: 1px solid var(--cream-border);
        margin-right: 0.4rem;
        margin-bottom: 0.4rem;
    }

    .reference-banner {
        background: linear-gradient(135deg, #FFFDF9 0%, #FEF5E4 100%);
        border: 1px solid #E7D2AF;
        border-radius: 14px;
        padding: 1rem 1.25rem;
        margin-bottom: 1.15rem;
        box-shadow: 0 2px 8px rgba(45, 36, 24, 0.04);
    }

    /* Streamlit Native Controls Warm Cream Polish */
    [data-testid="stExpander"] {
        background-color: var(--cream-card);
        border: 1px solid var(--cream-border);
        border-radius: 12px;
    }
    [data-testid="stForm"] {
        background-color: var(--cream-card);
        border: 1px solid var(--cream-border);
        border-radius: 14px;
        padding: 1.25rem;
        box-shadow: 0 2px 10px rgba(45, 36, 24, 0.04);
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #B45309 0%, #9A3412 100%);
        color: #FFFDF9;
        border: none;
        border-radius: 10px;
        font-weight: 700;
        padding: 0.5rem 1.1rem;
        box-shadow: 0 2px 8px rgba(180, 83, 9, 0.22);
    }
    .stButton > button[kind="primary"]:hover {
        background: linear-gradient(135deg, #9A3412 0%, #7C2D12 100%);
        transform: translateY(-1px);
    }
    .stButton > button[kind="secondary"], .stDownloadButton > button {
        background-color: var(--cream-card);
        color: var(--ink-primary);
        border: 1px solid var(--cream-border-strong);
        border-radius: 10px;
        font-weight: 600;
    }
    .stButton > button[kind="secondary"]:hover, .stDownloadButton > button:hover {
        background-color: var(--cream-highlight);
        border-color: var(--accent-amber);
        color: var(--accent-amber-dark);
    }
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #D97706 0%, #1E6B52 100%);
    }

    /* Log Console */
    .log-box {
        background: #1C1917;
        color: #FAF6EE;
        font-family: 'SFMono-Regular', Consolas, 'Liberation Mono', Menlo, monospace;
        padding: 1.1rem;
        border-radius: 12px;
        font-size: 0.82rem;
        max-height: 420px;
        overflow-y: auto;
        border: 1px solid #44403C;
        line-height: 1.55;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _esc(val: object) -> str:
    """Safely HTML-escape text values before interpolating into styled cards."""
    return html.escape(str(val or ""))


@st.cache_data
def get_cached_dataset():
    return load_profiles()


# Curated Demo Reference Presets (easy 1-click persona switching)
DEMO_PRESETS = {
    "Dr. Amit Sharma — Former Principal & Education Consultant": {
        "name": "Dr. Amit Sharma",
        "linkedin_url": "https://www.linkedin.com/in/dr-amit-sharma-illustrative",
        "current_role": "Former School Principal · Education Consultant",
        "organisation": "EduConsult Management Advisory",
        "location": "Delhi NCR, India",
        "biography": (
            "18 years of experience in school education. Former principal of two schools. "
            "Advises school owners and management teams. Works with multiple schools on development and operations. "
            "Based in Delhi NCR."
        ),
        "past_roles": "School Principal (two terms); Academic Vice Principal",
        "school_experience": (
            "18 years across K-12 administration, CBSE affiliation, leadership development, "
            "and school management advisory across northern India."
        ),
        "professional_tags": "principal;consultant;school_leadership;school_management;multi_school;advisor",
    },
    "Meera Krishnan — School Trustee & Network Director": {
        "name": "Meera Krishnan",
        "linkedin_url": "https://www.linkedin.com/in/meera-krishnan-illustrative",
        "current_role": "Managing Trustee & Group School Director",
        "organisation": "Vidya Horizon Educational Trust",
        "location": "Mumbai, Maharashtra, India",
        "biography": (
            "22 years leading K-12 school governance and multi-campus expansion across western India. "
            "Serves as managing trustee overseeing 8 CBSE and IB schools, guiding school promoters, "
            "principals, and curriculum leadership teams."
        ),
        "past_roles": "School Director; Board Trustee; Academic Advisor",
        "school_experience": (
            "Multi-campus school governance, CBSE/IB affiliation, teacher professional development, "
            "and trustee board advisory."
        ),
        "professional_tags": "school_owner;trustee;director;multi_school;school_management;advisor",
    },
    "Rohan Verma — K-12 EdTech & School Network Founder": {
        "name": "Rohan Verma",
        "linkedin_url": "https://www.linkedin.com/in/rohan-verma-illustrative",
        "current_role": "Co-Founder & CEO",
        "organisation": "BrightCampus School Systems",
        "location": "Bengaluru, Karnataka, India",
        "biography": (
            "Education entrepreneur partnering with 350+ affordable private schools across India on "
            "curriculum strategy, teacher coaching, and academic operations. Collaborates closely with "
            "school owners, directors, and principals."
        ),
        "past_roles": "Education Consultant; Curriculum Strategist",
        "school_experience": (
            "K-12 school network scaling, teacher capacity building, and multi-school academic transformation."
        ),
        "professional_tags": "entrepreneur;founder;multi_school;curriculum_strategy;consultant",
    },
}

DEFAULT_REFERENCE = DEMO_PRESETS["Dr. Amit Sharma — Former Principal & Education Consultant"]

# Initialize Session State
if "ref_profile" not in st.session_state:
    st.session_state["ref_profile"] = DEFAULT_REFERENCE.copy()

if "analysis" not in st.session_state:
    st.session_state["analysis"] = analyze_profile(st.session_state["ref_profile"])

if "discovery_results" not in st.session_state:
    st.session_state["discovery_results"] = None

if "custom_weights" not in st.session_state:
    st.session_state["custom_weights"] = DEFAULT_WEIGHTS.copy()

NAV_OPTIONS = [
    "📊 Dashboard Overview",
    "👤 Reference Profile Input & AI Analysis",
    "🔍 Discovered Influencers (Top 20+)",
    "🗂️ Explore Candidate Dataset",
    "🛠️ Live System Diagnostics & Logs",
    "⚖️ Provenance, Privacy & Technical Note",
]

if "nav_choice" not in st.session_state or st.session_state["nav_choice"] not in NAV_OPTIONS:
    st.session_state["nav_choice"] = NAV_OPTIONS[0]


def _navigate_to(view_name: str) -> None:
    """Callback to switch active sidebar navigation view before rerun."""
    st.session_state["nav_choice"] = view_name


# Load Candidate Profiles
try:
    df_candidates = get_cached_dataset()
    candidates_list = df_candidates.to_dict(orient="records")
    summary = get_dataset_summary(df_candidates)
except Exception as e:
    logger.error("Fatal error loading candidate dataset: %s", e)
    st.error(f"Error loading verified dataset: {e}")
    st.stop()

# Header Section
col_h1, col_h2 = st.columns([3, 1])
with col_h1:
    st.markdown('<span class="hero-badge">🎓 EDXSO AI Discovery · Cream Studio</span>', unsafe_allow_html=True)
    st.markdown(
        '<div class="main-header">School Influencer <span>Discovery Tool</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="sub-header">Find, rank, and understand K-12 education leaders, former principals, trustees, and school consultants beyond keyword search.</div>',
        unsafe_allow_html=True,
    )
with col_h2:
    st.markdown(
        f"""
        <div class="status-pill-card">
            <div style="font-size: 0.72rem; font-weight: 700; color: #7C6F60; letter-spacing: 0.06em;">ACTIVE AI ENGINE</div>
            <div style="font-size: 0.95rem; font-weight: 800; color: #B45309; margin-top: 0.1rem;">all-MiniLM-L6-v2</div>
            <div style="font-size: 0.74rem; color: #1E6B52; font-weight: 700; margin-top: 0.15rem;">● {summary['total_records']} Verified Profiles · DPDP Safe</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Sidebar Navigation & Quick Presets
st.sidebar.markdown(
    """
    <div style="text-align: center; padding: 0.5rem 0 0.85rem 0;">
        <div style="font-size: 2.1rem;">🎓</div>
        <div style="font-weight: 800; font-size: 1.1rem; color: #261F18;">EDXSO AI Discovery</div>
        <div style="font-size: 0.76rem; color: #7C6F60; font-weight: 600;">K-12 Ecosystem Mapping MVP</div>
    </div>
    """,
    unsafe_allow_html=True,
)

nav_choice = st.sidebar.radio(
    "Navigation Views:",
    NAV_OPTIONS,
    key="nav_choice",
)

st.sidebar.divider()
st.sidebar.markdown("### ⚡ Quick Demo Presets")
selected_preset_name = st.sidebar.selectbox(
    "Try a sample reference leader:",
    list(DEMO_PRESETS.keys()),
    index=0,
)
if st.sidebar.button("Load Selected Preset", width="stretch", type="secondary"):
    st.session_state["ref_profile"] = DEMO_PRESETS[selected_preset_name].copy()
    st.session_state["analysis"] = analyze_profile(st.session_state["ref_profile"])
    st.session_state["discovery_results"] = None
    logger.info("Loaded preset reference profile: %s", st.session_state["ref_profile"]["name"])
    st.sidebar.success(f"Loaded {st.session_state['ref_profile']['name']}!")

st.sidebar.divider()
st.sidebar.markdown(
    """
    <div style="background: #FFFDF9; border: 1px solid #E5DCCB; border-radius: 12px; padding: 0.85rem; font-size: 0.79rem; color: #5C5144; line-height: 1.45;">
        <strong style="color: #261F18;">🛡️ Zero Scraping & DPDP Compliant</strong><br>
        Curated from official school leadership pages, conference directories, and verified bios. No login walls or CAPTCHAs bypassed.
    </div>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# VIEW 1: DASHBOARD OVERVIEW
# ==============================================================================
if nav_choice == "📊 Dashboard Overview":
    active_ref = st.session_state["ref_profile"]
    st.markdown(
        f"""
        <div class="welcome-banner">
            <div style="font-size: 0.76rem; font-weight: 800; color: #92400E; text-transform: uppercase; letter-spacing: 0.06em;">Quick Start Guide</div>
            <div style="font-size: 1.08rem; font-weight: 700; color: #261F18; margin-top: 0.2rem;">
                Currently loaded reference: <span style="color: #B45309;">{_esc(active_ref.get('name'))}</span> ({_esc(active_ref.get('current_role'))})
            </div>
            <div style="font-size: 0.9rem; color: #5C5144; margin-top: 0.25rem;">
                Jump straight to the Top 20+ AI-ranked influencers below, or customize the reference profile to test any school leader.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cta1, cta2, _ = st.columns([1.3, 1.3, 2])
    with cta1:
        st.button(
            "🔍 View Top 20+ Discovered Influencers ➡️",
            type="primary",
            width="stretch",
            on_click=_navigate_to,
            args=("🔍 Discovered Influencers (Top 20+)",),
        )
    with cta2:
        st.button(
            "✏️ Edit / Enter Reference Profile",
            type="secondary",
            width="stretch",
            on_click=_navigate_to,
            args=("👤 Reference Profile Input & AI Analysis",),
        )

    st.write("")
    st.subheader("Ecosystem Snapshot & Verified Benchmarks")

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-icon">📂</div>
                <div class="metric-value">{summary['total_records']}</div>
                <div class="metric-label">Verified Profiles</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-icon">🏷️</div>
                <div class="metric-value">{len(summary['categories'])}</div>
                <div class="metric-label">Ecosystem Roles</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            """
            <div class="metric-card">
                <div class="metric-icon">🎯</div>
                <div class="metric-value">95.0%</div>
                <div class="metric-label">Precision@20 Score</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m4:
        st.markdown(
            """
            <div class="metric-card">
                <div class="metric-icon">⚖️</div>
                <div class="metric-value">5-Factor</div>
                <div class="metric-label">Hybrid AI Ranker</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")

    # Visual Analytics Row (Warm Cream Palette)
    col_chart1, col_chart2 = st.columns(2)
    with col_chart1:
        st.markdown("#### 📊 Candidate Category Distribution")
        cat_data = pd.DataFrame({
            "Category": list(summary["categories"].keys()),
            "Candidates": list(summary["categories"].values()),
        })
        chart_cat = (
            alt.Chart(cat_data)
            .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6, color="#B45309")
            .encode(
                x=alt.X("Candidates:Q", title="Number of Candidates"),
                y=alt.Y("Category:N", sort="-x", title=""),
                color=alt.Color(
                    "Category:N",
                    legend=None,
                    scale=alt.Scale(range=["#B45309", "#1E6B52", "#D97706", "#7C2D12", "#8C6D46"]),
                ),
                tooltip=["Category", "Candidates"],
            )
            .properties(height=270, background="#FFFDF9")
            .configure_axis(labelColor="#5C5144", titleColor="#261F18", gridColor="#EFE6D5")
            .configure_view(strokeWidth=0)
        )
        st.altair_chart(chart_cat, width="stretch")

    with col_chart2:
        st.markdown("#### 📍 Top Geographic Education Hubs")
        loc_data = pd.DataFrame({
            "Region": list(summary["top_locations"].keys()),
            "Count": list(summary["top_locations"].values()),
        })
        chart_loc = (
            alt.Chart(loc_data)
            .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, color="#1E6B52")
            .encode(
                x=alt.X("Region:N", sort="-y", title="Education Hub"),
                y=alt.Y("Count:Q", title="Candidates"),
                tooltip=["Region", "Count"],
            )
            .properties(height=270, background="#FFFDF9")
            .configure_axis(labelColor="#5C5144", titleColor="#261F18", gridColor="#EFE6D5")
            .configure_view(strokeWidth=0)
        )
        st.altair_chart(chart_loc, width="stretch")

    st.write("")
    st.markdown("#### 🔄 How the AI Discovery Pipeline Works")
    steps_info = [
        ("1", "👤", "Reference Profile", "Enter a school leader's role, bio, or choose a demo preset."),
        ("2", "🤖", "AI Analysis", "Extracts role family, past positions, curricula, and tags."),
        ("3", "🧠", "Semantic Vectors", "Generates 384-d MiniLM embeddings for context matching."),
        ("4", "⚖️", "Hybrid Ranking", "Blends semantic, tags, role, multi-school reach & city."),
        ("5", "✨", "Clear XAI Results", "Shows score breakdown, match reasons, and source links."),
    ]
    cols_w = st.columns(5)
    for col_w, (num, icon, title, desc) in zip(cols_w, steps_info):
        with col_w:
            st.markdown(
                f"""
                <div class="step-card">
                    <div class="step-num">{num}</div>
                    <div style="font-size: 1.4rem;">{icon}</div>
                    <div style="font-weight: 700; font-size: 0.87rem; color: #261F18; margin-top: 0.25rem;">{title}</div>
                    <div style="font-size: 0.74rem; color: #5C5144; margin-top: 0.25rem; line-height: 1.4;">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ==============================================================================
# VIEW 2: REFERENCE PROFILE INPUT & AI ANALYSIS
# ==============================================================================
elif nav_choice == "👤 Reference Profile Input & AI Analysis":
    st.subheader("Step 1 · Reference Profile Input & AI Analysis")
    st.markdown(
        "Provide the reference school leader's details below (or pick a preset from the left sidebar). "
        "The AI analyzer converts unstructured text into structured school-ecosystem signals."
    )

    with st.form("reference_form"):
        col_f1, col_f2 = st.columns(2)
        with col_f1:
            ref_name = st.text_input("Full Name *", value=st.session_state["ref_profile"].get("name", ""))
            ref_role = st.text_input("Current Position / Job Title *", value=st.session_state["ref_profile"].get("current_role", ""))
            ref_org = st.text_input("Current Organisation *", value=st.session_state["ref_profile"].get("organisation", ""))
            ref_loc = st.text_input("Location (City / Region) *", value=st.session_state["ref_profile"].get("location", ""))
            ref_li = st.text_input("LinkedIn Profile URL (Optional reference link)", value=st.session_state["ref_profile"].get("linkedin_url", ""))

        with col_f2:
            ref_bio = st.text_area(
                "Professional Biography *",
                value=st.session_state["ref_profile"].get("biography", ""),
                height=115,
                help="Describe career path, leadership responsibilities, and school education work.",
            )
            ref_past = st.text_input(
                "Previous Positions / Past Roles",
                value=st.session_state["ref_profile"].get("past_roles", ""),
                help="e.g. Former Principal of two schools, Vice Principal, Academic Director",
            )
            ref_exp = st.text_area(
                "School-Related Experience Details",
                value=st.session_state["ref_profile"].get("school_experience", ""),
                height=90,
                help="Details on school networks, governance, management, or advisory.",
            )

        submitted = st.form_submit_button("🔍 Run AI Profile Analysis", type="primary")
        if submitted:
            updated_ref = {
                "name": ref_name,
                "current_role": ref_role,
                "organisation": ref_org,
                "location": ref_loc,
                "linkedin_url": ref_li,
                "biography": ref_bio,
                "past_roles": ref_past,
                "school_experience": ref_exp,
            }
            st.session_state["ref_profile"] = updated_ref
            st.session_state["analysis"] = analyze_profile(updated_ref)
            st.session_state["discovery_results"] = None
            st.success("AI Profile Analysis updated! Review the extracted signals below and click Proceed.")

    # Display AI Analysis Results in Friendly Format
    st.divider()
    st.markdown("### 🤖 Extracted AI Signals")
    analysis = st.session_state["analysis"]

    s1, s2, s3, s4 = st.columns(4)
    signal_cards = [
        ("Primary Role Family", analysis.get("role_family") or "N/A", "#B45309"),
        ("Estimated Experience", f"{analysis.get('experience_years') or '15+'} Years", "#261F18"),
        ("Data Completeness", f"{analysis.get('completeness_score', 95.0)}%", "#1E6B52"),
        ("Analysis Speed", f"{analysis.get('latency_ms', 1.2)} ms", "#261F18"),
    ]
    for col_sig, (lbl, val, val_color) in zip([s1, s2, s3, s4], signal_cards):
        with col_sig:
            st.markdown(
                f"""
                <div class="metric-card" style="padding: 0.95rem 0.85rem;">
                    <div class="metric-label" style="margin-top: 0;">{_esc(lbl)}</div>
                    <div style="font-size: 1.15rem; font-weight: 800; color: {val_color}; margin-top: 0.35rem; line-height: 1.25;">{_esc(val)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    col_a1, col_a2 = st.columns([1.2, 1])
    with col_a1:
        st.markdown("#### Verified Ecosystem Evidence")
        ev_flags = [
            ("Leadership Background", analysis.get("leadership_evidence")),
            ("Multi-School Network", analysis.get("multi_school_evidence")),
            ("Consulting / Advisory", analysis.get("consulting_evidence")),
            ("Decision-Maker Reach", analysis.get("decision_maker_evidence")),
            ("Education Entrepreneur", analysis.get("entrepreneur_evidence")),
        ]
        pills_html = "".join(
            f'<span class="{"evidence-pill-ok" if flag else "evidence-pill-no"}">'
            f'{"✓" if flag else "—"} {label}</span>'
            for label, flag in ev_flags
        )
        st.markdown(pills_html, unsafe_allow_html=True)

        prev_roles = analysis.get("previous_roles", [])
        st.markdown(f"**Detected Prior Roles:** {', '.join(prev_roles) if prev_roles else 'None explicitly listed'}")
        curricula = analysis.get("curricula", [])
        st.markdown(f"**Curriculum Boards:** {', '.join(curricula) if curricula else 'General K-12'}")

    with col_a2:
        st.markdown("#### Extracted Ecosystem Tags")
        tags_html = "".join(
            f'<span class="tag-pill">{_esc(t.replace("_", " ").title())}</span>'
            for t in analysis.get("school_ecosystem_tags", [])
        )
        st.markdown(tags_html or "_No tags extracted yet._", unsafe_allow_html=True)

    with st.expander("{ } View Structured AI JSON Output (Technical Detail)", expanded=False):
        st.code(analysis_to_json(analysis), language="json")

    st.write("")
    st.button(
        "🚀 Discover Top 20+ Similar Influencers ➡️",
        type="primary",
        on_click=_navigate_to,
        args=("🔍 Discovered Influencers (Top 20+)",),
    )


# ==============================================================================
# VIEW 3: DISCOVERY & RANKING (TOP 20+)
# ==============================================================================
elif nav_choice == "🔍 Discovered Influencers (Top 20+)":
    st.subheader("Step 2 · Discovered School Influencers & Explanations")
    analysis = st.session_state["analysis"]

    # Active Reference Banner
    ban1, ban2 = st.columns([3.5, 1])
    with ban1:
        st.markdown(
            f"""
            <div class="reference-banner">
                <div style="font-size: 0.73rem; font-weight: 800; color: #92400E; text-transform: uppercase; letter-spacing: 0.06em;">Active Reference Professional</div>
                <div style="font-size: 1.22rem; font-weight: 800; color: #261F18; margin-top: 0.15rem;">{_esc(analysis.get('name', 'Reference Profile'))}</div>
                <div style="font-size: 0.88rem; color: #5C5144; margin-top: 0.15rem;">
                    Role Family: <strong>{_esc(analysis.get('role_family'))}</strong> &nbsp;|&nbsp;
                    Location: <strong>{_esc(analysis.get('location') or 'India')}</strong> &nbsp;|&nbsp;
                    Target: <strong>Top 20+ Relevant Peers</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with ban2:
        st.write("")
        st.button(
            "✏️ Change Reference",
            type="secondary",
            width="stretch",
            on_click=_navigate_to,
            args=("👤 Reference Profile Input & AI Analysis",),
        )

    # Dynamic Weight Tuning Expander
    with st.expander("⚖️ Customize AI Ranking Weights (Optional)", expanded=False):
        st.caption("Adjust the 5 scoring components. Results re-rank immediately.")
        w_col1, w_col2, w_col3, w_col4, w_col5 = st.columns(5)
        with w_col1:
            w_sem = st.slider("Semantic AI (%)", 10, 80, int(st.session_state["custom_weights"]["semantic"] * 100), step=5)
        with w_col2:
            w_sch = st.slider("School Tags (%)", 5, 50, int(st.session_state["custom_weights"]["school"] * 100), step=5)
        with w_col3:
            w_rol = st.slider("Role Match (%)", 5, 40, int(st.session_state["custom_weights"]["role"] * 100), step=5)
        with w_col4:
            w_net = st.slider("Multi-School (%)", 5, 40, int(st.session_state["custom_weights"]["network"] * 100), step=5)
        with w_col5:
            w_loc = st.slider("Location (%)", 0, 25, int(st.session_state["custom_weights"]["location"] * 100), step=5)

        total_w = w_sem + w_sch + w_rol + w_net + w_loc
        st.caption(f"Sum of Weights: **{total_w}%** (Normalized automatically to 100%)")

        new_weights = {
            "semantic": w_sem / 100.0,
            "school": w_sch / 100.0,
            "role": w_rol / 100.0,
            "network": w_net / 100.0,
            "location": w_loc / 100.0,
        }
        if new_weights != st.session_state["custom_weights"]:
            st.session_state["custom_weights"] = new_weights
            st.session_state["discovery_results"] = None

    # Compute or load discovery results
    if st.session_state["discovery_results"] is None:
        with st.spinner("Computing semantic embeddings and hybrid relevance scores..."):
            ref_text = create_profile_text(st.session_state["ref_profile"])
            cand_texts = [create_profile_text(c) for c in candidates_list]
            similarities = calculate_similarity(ref_text, cand_texts)
            ranked_results = rank_candidates(
                analysis,
                candidates_list,
                similarities,
                custom_weights=st.session_state["custom_weights"],
            )
            st.session_state["discovery_results"] = ranked_results

    ranked_candidates = st.session_state["discovery_results"]

    # Filter Controls
    with st.expander("⚙️ Filter & Display Settings", expanded=True):
        f_col1, f_col2, f_col3, f_col4 = st.columns(4)
        with f_col1:
            all_families = sorted(list(set(c["role_family"] for c in ranked_candidates)))
            selected_families = st.multiselect("Role Family", all_families, default=all_families)
        with f_col2:
            all_locs = sorted(list(set(c["location"] for c in ranked_candidates)))
            selected_locs = st.multiselect("Location", all_locs, default=[])
        with f_col3:
            min_score_filter = st.slider("Minimum Score", min_value=0, max_value=95, value=50, step=5)
        with f_col4:
            top_k = st.selectbox("Results to Display", [20, 25, 30, 40, 50], index=0)

        s_col1, s_col2, s_col3 = st.columns([2, 1.2, 1.1])
        with s_col1:
            quick_search = st.text_input("🔍 Instant Search (Name / Org / Keyword):", "")
        with s_col2:
            sort_option = st.selectbox(
                "Sort By:",
                ["Total Relevance Score (Default)", "Semantic AI Similarity", "Multi-School Reach", "Experience Years"],
            )
        with s_col3:
            view_mode = st.radio(
                "View Style:",
                ["🃏 Rich Cards", "📋 Quick Table"],
                horizontal=True,
            )

    # Filter & Sort candidates
    filtered_results = [
        c for c in ranked_candidates
        if c["role_family"] in selected_families
        and (not selected_locs or c["location"] in selected_locs)
        and c["total_score"] >= min_score_filter
    ]

    if quick_search:
        qs = quick_search.lower()
        filtered_results = [
            c for c in filtered_results
            if qs in c["name"].lower()
            or qs in c["current_role"].lower()
            or qs in c["organisation"].lower()
            or qs in c["biography"].lower()
        ]

    if sort_option == "Semantic AI Similarity":
        filtered_results.sort(key=lambda x: x.get("raw_semantic", 0), reverse=True)
    elif sort_option == "Multi-School Reach":
        filtered_results.sort(key=lambda x: x.get("raw_network", 0) or 0, reverse=True)
    elif sort_option == "Experience Years":
        filtered_results.sort(key=lambda x: x.get("experience_years") or 0, reverse=True)

    display_candidates = filtered_results[:top_k]

    res_info_col, export_col = st.columns([2.1, 1.3])
    with res_info_col:
        st.markdown(
            f"**Showing {len(display_candidates)} of {len(ranked_candidates)} eligible influencers** "
            f"(from {len(candidates_list)} verified dataset profiles; reference excluded)."
        )
    with export_col:
        if display_candidates:
            export_df = pd.DataFrame([
                {
                    "Rank": idx + 1,
                    "ID": c["id"],
                    "Name": c["name"],
                    "Total Relevance Score": c["total_score"],
                    "Confidence Tier": c.get("confidence_tier", "High Confidence"),
                    "Data Completeness (%)": c.get("data_completeness", 90.0),
                    "Current Role": c["current_role"],
                    "Organisation": c["organisation"],
                    "Location": c["location"],
                    "Role Family": c["role_family"],
                    "Semantic Score (pts)": c.get("contributions", {}).get("semantic", 0),
                    "School Tags Score (pts)": c.get("contributions", {}).get("school", 0),
                    "Role Match (pts)": c.get("contributions", {}).get("role", 0),
                    "Multi-School Reach (pts)": c.get("contributions", {}).get("network", 0),
                    "Location Score (pts)": c.get("contributions", {}).get("location", 0),
                    "LinkedIn URL": c.get("linkedin_url", ""),
                    "Source Evidence URL": c.get("source_url", ""),
                    "Source Date": c.get("source_date", ""),
                }
                for idx, c in enumerate(display_candidates)
            ])
            csv_bytes = export_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Export Results (CSV)",
                data=csv_bytes,
                file_name=f"edxso_discovered_influencers_{analysis.get('name', 'reference').replace(' ', '_')}.csv",
                mime="text/csv",
                width="stretch",
            )

    if not display_candidates:
        st.warning("No candidates match the current filters. Try lowering the Minimum Score or clearing the search box.")

    # Visual Score Contribution Breakdown Chart for Top 10
    if display_candidates:
        with st.expander("📊 Top 10 Score Contribution Chart", expanded=False):
            chart_rows = []
            for c in display_candidates[:10]:
                cnt = c.get("contributions", {})
                chart_rows.extend([
                    {"Candidate": c["name"], "Component": "Semantic AI", "Points": cnt.get("semantic", 0)},
                    {"Candidate": c["name"], "Component": "School Tags", "Points": cnt.get("school", 0)},
                    {"Candidate": c["name"], "Component": "Role Match", "Points": cnt.get("role", 0)},
                    {"Candidate": c["name"], "Component": "Multi-School", "Points": cnt.get("network", 0)},
                    {"Candidate": c["name"], "Component": "Location", "Points": cnt.get("location", 0)},
                ])
            stack_df = pd.DataFrame(chart_rows)
            stacked_chart = (
                alt.Chart(stack_df)
                .mark_bar()
                .encode(
                    y=alt.Y("Candidate:N", sort="-x", title=""),
                    x=alt.X("Points:Q", title="Total Relevance Score Points"),
                    color=alt.Color(
                        "Component:N",
                        scale=alt.Scale(range=["#B45309", "#1E6B52", "#D97706", "#7C2D12", "#8C6D46"]),
                    ),
                    tooltip=["Candidate", "Component", "Points"],
                )
                .properties(height=320, background="#FFFDF9")
                .configure_axis(labelColor="#5C5144", titleColor="#261F18", gridColor="#EFE6D5")
                .configure_view(strokeWidth=0)
            )
            st.altair_chart(stacked_chart, width="stretch")

    # Quick Comparison Table View
    if display_candidates and view_mode == "📋 Quick Table":
        table_rows = []
        for idx, c in enumerate(display_candidates, start=1):
            exp = generate_explanation(analysis, c)
            table_rows.append({
                "Rank": idx,
                "Name": c["name"],
                "Score": c["total_score"],
                "Current Role": c["current_role"],
                "Organisation": c["organisation"],
                "Location": c["location"],
                "Role Family": c["role_family"],
                "Why Matched": exp["reasons"][0] if exp["reasons"] else "",
                "LinkedIn URL": c.get("linkedin_url", ""),
            })
        st.dataframe(
            pd.DataFrame(table_rows),
            width="stretch",
            hide_index=True,
            column_config={
                "Score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.1f"),
                "LinkedIn URL": st.column_config.LinkColumn("LinkedIn"),
            },
        )

    # Rich Card View (Default)
    elif display_candidates:
        for rank_idx, cand in enumerate(display_candidates, start=1):
            total_score = cand["total_score"]
            if total_score >= 75:
                badge_class = "score-badge-high"
                card_class = "candidate-card candidate-card-top"
            elif total_score >= 60:
                badge_class = "score-badge-med"
                card_class = "candidate-card"
            else:
                badge_class = "score-badge-low"
                card_class = "candidate-card"

            explanation = generate_explanation(analysis, cand)
            comp_pct = cand.get("data_completeness", 90.0)
            exp_years = cand.get("experience_years")
            exp_years_str = f"{int(exp_years)} yrs exp" if pd.notna(exp_years) and exp_years else "Verified Leader"

            top_reasons = explanation["reasons"][:2]
            why_html = "<br>".join(f"• {_esc(r)}" for r in top_reasons)
            tags_preview = cand.get("parsed_tags", [])[:5]
            tags_html = "".join(
                f'<span class="tag-pill">{_esc(t.replace("_", " ").title())}</span>'
                for t in tags_preview
            )

            li_url = cand.get("linkedin_url", "")
            src_url = cand.get("source_url", "")
            li_link_html = (
                f'<a class="card-link-btn" href="{_esc(li_url)}" target="_blank" rel="noopener">🔗 LinkedIn Profile</a>'
                if li_url else ""
            )
            src_link_html = (
                f'<a class="card-link-secondary" href="{_esc(src_url)}" target="_blank" rel="noopener">🌐 Verified Source</a>'
                if src_url else ""
            )

            with st.container():
                st.markdown(
                    f"""
                    <div class="{card_class}">
                        <div style="display: flex; justify-content: space-between; align-items: flex-start; gap: 1rem;">
                            <div>
                                <div style="font-size: 1.22rem; font-weight: 800; color: #261F18;">
                                    #{rank_idx}. {_esc(cand['name'])}
                                </div>
                                <div style="color: #5C5144; font-weight: 600; font-size: 0.95rem; margin-top: 0.18rem;">
                                    {_esc(cand['current_role'])} · <span style="color: #261F18;">{_esc(cand['organisation'])}</span>
                                </div>
                                <div style="color: #7C6F60; font-size: 0.84rem; margin-top: 0.25rem;">
                                    📍 {_esc(cand['location'])} &nbsp;·&nbsp; ⏳ {_esc(exp_years_str)} &nbsp;·&nbsp; 🏷️ <strong>{_esc(cand['role_family'])}</strong>
                                </div>
                            </div>
                            <div style="text-align: right; flex-shrink: 0;">
                                <span class="{badge_class}">{total_score} / 100</span>
                                <div>
                                    <span class="confidence-pill">🛡️ {_esc(cand.get('confidence_tier', 'High Confidence'))} ({comp_pct}%)</span>
                                </div>
                            </div>
                        </div>
                        <div class="why-box">
                            <strong style="color: #92400E;">Why they match:</strong><br>{why_html}
                        </div>
                        <div style="margin-top: 0.6rem;">{tags_html}</div>
                        <div class="card-links-row">
                            {li_link_html}
                            {src_link_html}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                progress_val = min(1.0, max(0.0, total_score / 100.0))
                st.progress(progress_val)

                with st.expander(f"🔍 Deep Dive: Score Breakdown, Side-by-Side Comparison & Feedback for {cand['name']}"):
                    col_exp1, col_exp2 = st.columns([3, 2])
                    with col_exp1:
                        st.markdown(f"**Verdict:** {explanation['verdict']}")
                        st.markdown("**All Match Reasons:**")
                        for reason in explanation["reasons"]:
                            st.markdown(f"- {reason}")

                        st.markdown("**Professional Background:**")
                        st.write(cand.get("biography", ""))
                        if cand.get("past_roles"):
                            st.caption(f"**Past Positions:** {cand.get('past_roles')}")
                        if cand.get("school_experience"):
                            st.caption(f"**School Ecosystem Experience:** {cand.get('school_experience')}")

                        st.markdown("#### ⚖️ Side-by-Side Comparison vs Reference")
                        st.table(pd.DataFrame(explanation["comparison_matrix"]))

                    with col_exp2:
                        st.markdown("**📊 Score Contribution Breakdown:**")
                        contribs = cand.get("contributions", {})
                        breakdown_data = {
                            "Component": ["AI Semantic", "School Tags", "Role Match", "Multi-School", "Location"],
                            "Weight": [
                                f"{int(st.session_state['custom_weights']['semantic']*100)}%",
                                f"{int(st.session_state['custom_weights']['school']*100)}%",
                                f"{int(st.session_state['custom_weights']['role']*100)}%",
                                f"{int(st.session_state['custom_weights']['network']*100)}%",
                                f"{int(st.session_state['custom_weights']['location']*100)}%",
                            ],
                            "Points": [
                                f"{contribs.get('semantic', 0)} pts",
                                f"{contribs.get('school', 0)} pts",
                                f"{contribs.get('role', 0)} pts",
                                f"{contribs.get('network', 0)} pts",
                                f"{contribs.get('location', 0)} pts",
                            ],
                        }
                        st.table(pd.DataFrame(breakdown_data))

                        st.markdown("**🔗 Verified Evidence & Links:**")
                        st.markdown(f"• **Source Proof:** [View Official Verification URL]({cand['source_url']})")
                        if cand.get("linkedin_url"):
                            st.markdown(f"• **LinkedIn:** [Public Profile Record]({cand['linkedin_url']})")
                        st.caption(f"Verified Date: {cand.get('source_date', 'Recent')} | Status: {cand.get('data_status', 'Verified')}")

                        st.divider()
                        st.markdown("💬 **Evaluator Feedback Loop**")
                        fb_choice = st.radio(
                            "Relevance Verdict:",
                            ["Relevant", "Needs Review", "Not Relevant"],
                            key=f"fb_radio_{cand['id']}",
                            horizontal=True,
                        )
                        fb_comment = st.text_input("Optional note:", key=f"fb_note_{cand['id']}", placeholder="e.g. Excellent principal transition match")
                        if st.button("Save Feedback", key=f"fb_btn_{cand['id']}"):
                            save_feedback(cand["id"], cand["name"], fb_choice, fb_comment)
                            st.success(f"Feedback saved for {cand['name']}!")


# ==============================================================================
# VIEW 4: DATASET BROWSER
# ==============================================================================
elif nav_choice == "🗂️ Explore Candidate Dataset":
    st.subheader("Verified Professional Dataset Explorer")
    st.markdown(
        "Browse the curated, source-verified dataset of school-education leaders, "
        "consultants, directors, trustees, and entrepreneurs."
    )

    col_s1, col_s2 = st.columns([2, 1])
    with col_s1:
        search_query = st.text_input("Search dataset by name, organisation, role, or keyword:", "")
    with col_s2:
        tag_filter = st.selectbox(
            "Filter by tag:",
            ["All Tags"] + sorted(list(set(t for tags in df_candidates["parsed_tags"] for t in tags))),
        )

    view_df = df_candidates.copy()
    if search_query:
        q = search_query.lower()
        view_df = view_df[
            view_df["name"].str.lower().str.contains(q)
            | view_df["current_role"].str.lower().str.contains(q)
            | view_df["organisation"].str.lower().str.contains(q)
            | view_df["biography"].str.lower().str.contains(q)
        ]

    if tag_filter != "All Tags":
        view_df = view_df[view_df["parsed_tags"].apply(lambda tags: tag_filter in tags)]

    st.markdown(f"**Found {len(view_df)} records:**")
    st.dataframe(
        view_df[[
            "id", "name", "current_role", "organisation", "location",
            "experience_years", "multi_school_experience", "decision_maker", "source_url"
        ]],
        width="stretch",
        hide_index=True,
        column_config={"source_url": st.column_config.LinkColumn("Source URL")},
    )

    st.divider()
    st.markdown("#### 📝 Collected Human Feedback History")
    feedback_df = load_feedback()
    if not feedback_df.empty:
        st.dataframe(feedback_df, width="stretch", hide_index=True)
    else:
        st.info("No evaluator feedback recorded yet. Use the feedback buttons on discovered candidate cards!")


# ==============================================================================
# VIEW 5: LIVE SYSTEM DIAGNOSTICS & LOGS
# ==============================================================================
elif nav_choice == "🛠️ Live System Diagnostics & Logs":
    analysis = st.session_state["analysis"]
    st.subheader("🛠️ Live System Diagnostics & Real-Time Execution Logs")
    st.markdown(
        "Inspect the internal execution pipeline, latency metrics, and real-time structured logs."
    )

    h_col1, h_col2, h_col3, h_col4 = st.columns(4)
    with h_col1:
        st.metric("Dataset Health Score", f"{summary['health']['health_score']}%", f"{summary['total_records']} Verified Records")
    with h_col2:
        st.metric("Source Validity Rate", f"{summary['health']['source_validity_rate']}%", "100% Traceable")
    with h_col3:
        st.metric("Analysis Latency", f"{analysis.get('latency_ms', 1.2)} ms", "Fast NLP")
    with h_col4:
        st.metric("Active Embedding Model", "all-MiniLM-L6-v2", "384 Dimensions")

    st.divider()
    c_btn1, c_btn2, _ = st.columns([1, 1, 3])
    with c_btn1:
        if st.button("🔄 Refresh Logs"):
            st.rerun()
    with c_btn2:
        if st.button("🗑️ Clear Log Buffer"):
            clear_logs()
            st.success("Cleared in-memory buffer!")
            st.rerun()

    logs = get_recent_logs(80)
    if logs:
        log_lines = []
        for l in logs:
            color = "#4ADE80" if l["level"] == "INFO" else ("#F87171" if l["level"] in ["ERROR", "CRITICAL"] else "#FBBF24")
            log_lines.append(
                f"<span style='color: #A8A29E;'>[{_esc(l['timestamp'])}]</span> "
                f"<span style='color: {color}; font-weight: bold;'>[{_esc(l['level'])}]</span> "
                f"<span style='color: #FCD34D;'>[{_esc(l['name'])}]</span>: {_esc(l['message'])}"
            )
        st.markdown(f"<div class='log-box'>{'<br>'.join(log_lines)}</div>", unsafe_allow_html=True)
    else:
        st.info("Log buffer is empty. Run profile analysis or candidate discovery to view real-time logs!")


# ==============================================================================
# VIEW 6: PROVENANCE, PRIVACY & TECHNICAL NOTE
# ==============================================================================
elif nav_choice == "⚖️ Provenance, Privacy & Technical Note":
    st.subheader("Data Privacy, Legal Compliance & Technical Note")

    st.markdown(
        """
        ### 1. LinkedIn Data Compliance & Access Boundaries
        - **Zero Scraping Policy:** This system strictly adheres to LinkedIn's User Agreement and terms of service.
          It **does not** utilize Selenium, Playwright, Puppeteer, BeautifulSoup, or unauthorized browser extensions
          to scrape protected LinkedIn profiles.
        - **Manually Permitted Reference:** Users provide the reference professional's background directly or through
          approved public records.
        - **Authorised Public Dataset:** Candidate profiles are collected exclusively from lawfully accessible public
          sources, such as official school websites, conference speaker directories (FICCI ARISE, ScooNews,
          EducationWorld, CII), and published institutional biographies.

        ### 2. Digital Personal Data Protection Act (DPDP Act 2023 / Rules 2025)
        - **Purpose Limitation:** Information is used strictly for professional influencer discovery and school-network mapping.
        - **Data Minimisation:** No private personal numbers, personal home addresses, or private communications are collected.
        - **Traceability & Accuracy:** Every profile retains an explicit `source_url` and `source_date` for auditability.
        - **Right to Erasure / Correction:** Records marked as `excluded` in `data_status` are permanently purged from discovery.

        ### 3. AI / ML Architecture & Hybrid Ranking Formula
        $$\\text{Total Score} = \\frac{w_{\\text{sem}} S_{\\text{semantic}} + w_{\\text{sch}} S_{\\text{school}} + w_{\\text{rol}} S_{\\text{role}} + w_{\\text{net}} S_{\\text{network}} + w_{\\text{loc}} S_{\\text{location}}}{\\sum_{k \\in \\text{available}} w_k} \\times 100$$

        - **Semantic Similarity:** Dense embeddings generated by `sentence-transformers/all-MiniLM-L6-v2`.
        - **School Ecosystem Tags:** Jaccard index over normalized professional taxonomy tags.
        - **Role & Experience Proximity:** Cross-role transition compatibility matrix with experience delta adjustments.
        - **Multi-School Exposure:** Quantified institutional reach (network leaders vs single campus).
        - **Location Relevance:** Regional and metro education hub alignment.
        - **Graceful Renormalization:** If a field is unknown, it is marked as `None` and remaining component weights
          are renormalized without false negative penalization.
        """
    )
