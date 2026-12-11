"""Streamlit multipage interface for the Customer Intelligence Platform.

Enterprise-grade, responsive customer intelligence platform featuring:
- Multipage URL routing with a custom 404 Page Not Found view
- Executive KPI dashboard with interactive Plotly visualizations
- Customer 360 return likelihood, CLV forecast, SHAP drivers & recommendations
- Fast vectorized batch cohort scoring and CSV export
- Dynamic RFM and K-Means customer segmentation with 2D PCA cluster space
- Interactive Market Basket FP-Growth rule mining & cross-sell cart simulator
- Model governance, stratified CV, global SHAP explainability, and MLflow leaderboard
- Data ingestion audit and real Parquet cache inspection
"""

from __future__ import annotations

import gc
import html
import os
import random
import tempfile
import time
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data.loader import DataQualityError, parse_products
from src.data.preprocessing import dashboard_data
from src.evaluation.tracking import get_experiment_runs
from src.models.market_basket import get_basket_cross_sell, mine_association_rules
from src.models.purchase_predictor import (
    _model_probability,
    customer_feature_row,
    load_artifact,
    predict_customer_purchase,
    train_and_save,
)
from src.models.recommender import recommend_products
from src.utils.config import (
    AVAILABLE_MODELS,
    BAND_HIGH_THRESHOLD,
    BAND_MEDIUM_THRESHOLD,
    FEATURE_COLUMNS,
    MODEL_DISPLAY_NAMES,
    REC_WEIGHT_ASSOCIATION,
    REC_WEIGHT_CONTEXT,
    REC_WEIGHT_PERSONAL,
    REC_WEIGHT_POPULARITY,
)

PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DATASET = PROJECT_DIR / "data" / "raw" / "Retail_Transactions_Dataset.csv"
SAMPLE_DATASET = PROJECT_DIR / "data" / "sample" / "retail_transactions_sample.csv"
DEFAULT_DATASET = RAW_DATASET if RAW_DATASET.exists() else SAMPLE_DATASET
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
MODEL_FILE = PROJECT_DIR / "models" / "purchase_predictor.joblib"

IS_HOSTED_ENV = bool(
    os.environ.get("RENDER")
    or os.environ.get("CLOUD_FREE_TIER")
    or os.environ.get("SESSION_SCOPED_MODELS", "").lower() in {"1", "true", "yes"}
)
MAX_HOSTED_ROWS = int(os.environ.get("MAX_TRAINING_ROWS", "15000"))
MAX_HOSTED_CV = int(os.environ.get("MAX_CV_FOLDS", "3"))

ROUTES: list[dict[str, str]] = [
    {
        "path": "",
        "title": "Executive Dashboard",
        "icon": ":material/monitoring:",
        "desc": "KPI summary, monthly revenue trajectory, metro performance, and top products.",
    },
    {
        "path": "customer-profile",
        "title": "Customer Profile",
        "icon": ":material/person_search:",
        "desc": "Individual repeat purchase probability, CLV forecast, SHAP drivers, and recommendations.",
    },
    {
        "path": "batch-scoring",
        "title": "Batch Scoring",
        "icon": ":material/groups:",
        "desc": "Vectorized cohort scoring, persona tagging, and portfolio CSV export.",
    },
    {
        "path": "segmentation",
        "title": "Segmentation",
        "icon": ":material/donut_large:",
        "desc": "RFM K-Means behavioral personas, cluster metrics, and 2D PCA projection.",
    },
    {
        "path": "market-basket",
        "title": "Market Basket",
        "icon": ":material/shopping_cart:",
        "desc": "FP-Growth association rule explorer and interactive cart cross-sell simulator.",
    },
    {
        "path": "model-governance",
        "title": "Model Governance",
        "icon": ":material/model_training:",
        "desc": "Holdout evaluation, k-fold CV, global SHAP explainability, CLV, and MLflow history.",
    },
    {
        "path": "data-quality",
        "title": "Data Quality",
        "icon": ":material/verified_user:",
        "desc": "Schema validation summary, date coverage, and Parquet storage inspection.",
    },
]
VALID_ROUTE_PATHS: set[str] = {r["path"] for r in ROUTES}
ROUTE_BY_PATH: dict[str, dict[str, str]] = {r["path"]: r for r in ROUTES}

SEGMENT_STRATEGY_MAP: list[tuple[str, str, str, str]] = [
    (
        "champions",
        "#10b981",
        "rgba(16, 185, 129, 0.08)",
        "VIP reward programs, early product access, and high-margin upsells.",
    ),
    (
        "at risk",
        "#ef4444",
        "rgba(239, 68, 68, 0.08)",
        "Targeted win-back incentives, churn prevention outreach, and feedback surveys.",
    ),
    (
        "new",
        "#f59e0b",
        "rgba(245, 158, 11, 0.08)",
        "Onboarding welcome bundles, second-order nudges, and category discovery.",
    ),
    (
        "regular",
        "#6366f1",
        "rgba(99, 102, 241, 0.08)",
        "Loyalty tier progression, cross-category bundles, and cadence reminders.",
    ),
]


# ============================================================================
# STYLING & UI HELPERS
# ============================================================================
def inject_custom_css() -> None:
    """Inject responsive, theme-aware CSS while keeping native loading status visible."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        /* Hide unnecessary Streamlit deploy/menu/footer chrome; preserve status widget & nav */
        .stAppDeployButton,
        [data-testid="stDeployButton"],
        [data-testid="stDecoration"],
        #MainMenu,
        footer {
            display: none !important;
            visibility: hidden !important;
        }

        header[data-testid="stHeader"] {
            backdrop-filter: blur(8px);
            border-bottom: 1px solid rgba(148, 163, 184, 0.16);
        }

        /* Main content container */
        .main .block-container {
            padding-top: 1.25rem !important;
            padding-bottom: 2.5rem !important;
            padding-left: clamp(0.85rem, 2.2vw, 2rem) !important;
            padding-right: clamp(0.85rem, 2.2vw, 2rem) !important;
            max-width: 1400px;
        }

        /* Theme-aware cards */
        .ui-card {
            background: var(--secondary-background-color, rgba(128, 128, 150, 0.08));
            border: 1px solid rgba(148, 163, 184, 0.25);
            border-radius: 12px;
            padding: 1.2rem 1.4rem;
            margin-bottom: 1.15rem;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
        }

        /* Responsive equal-height KPI & Card Grids */
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
            gap: 0.85rem;
            margin-bottom: 1rem;
            align-items: stretch;
        }
        .kpi-grid-compact {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
            gap: 0.85rem;
            margin-bottom: 1rem;
            align-items: stretch;
        }
        .card-grid-4 {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 0.85rem;
            margin-bottom: 1rem;
            align-items: stretch;
        }

        .kpi-container {
            background: var(--secondary-background-color, rgba(128, 128, 150, 0.08));
            border: 1px solid rgba(148, 163, 184, 0.25);
            border-radius: 10px;
            padding: 1rem 1.15rem;
            height: 100%;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            min-width: 0;
        }
        .kpi-label {
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #8892b0;
            margin-bottom: 0.3rem;
        }
        .kpi-value {
            font-size: clamp(1.2rem, 1.7vw, 1.55rem);
            font-weight: 700;
            line-height: 1.25;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .kpi-value-wrap {
            font-size: clamp(1.02rem, 1.35vw, 1.25rem);
            font-weight: 700;
            line-height: 1.3;
            word-break: break-word;
        }
        .kpi-subtext {
            font-size: 0.75rem;
            margin-top: 0.3rem;
            color: #10b981;
            font-weight: 500;
        }
        .kpi-subtext-muted {
            font-size: 0.75rem;
            margin-top: 0.3rem;
            color: #8892b0;
            font-weight: 500;
        }

        /* Hero Banner */
        .hero-banner {
            background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
            color: #ffffff;
            border-radius: 12px;
            padding: 1.35rem 1.65rem;
            margin-bottom: 1.25rem;
            border: 1px solid rgba(255, 255, 255, 0.12);
        }
        .hero-title {
            font-size: clamp(1.3rem, 2.2vw, 1.7rem);
            font-weight: 700;
            letter-spacing: -0.01em;
            margin-bottom: 0.3rem;
            color: #ffffff !important;
        }
        .hero-subtitle {
            font-size: 0.88rem;
            color: #cbd5e1 !important;
            max-width: 820px;
            line-height: 1.5;
            margin-bottom: 0.8rem;
        }
        .hero-chips {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            align-items: center;
        }
        .hero-chip {
            background: rgba(255, 255, 255, 0.08);
            border: 1px solid rgba(255, 255, 255, 0.16);
            border-radius: 6px;
            padding: 3px 10px;
            font-size: 0.75rem;
            font-weight: 500;
            color: #e2e8f0;
        }

        /* Theme-safe translucent badges */
        .badge {
            display: inline-flex;
            align-items: center;
            padding: 3px 11px;
            border-radius: 9999px;
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.02em;
            white-space: nowrap;
        }
        .badge-high {
            background: rgba(16, 185, 129, 0.14);
            color: #10b981;
            border: 1px solid rgba(16, 185, 129, 0.45);
        }
        .badge-medium {
            background: rgba(245, 158, 11, 0.14);
            color: #d97706;
            border: 1px solid rgba(245, 158, 11, 0.45);
        }
        .badge-low {
            background: rgba(148, 163, 184, 0.15);
            color: #64748b;
            border: 1px solid rgba(148, 163, 184, 0.4);
        }
        .badge-segment {
            background: rgba(99, 102, 241, 0.15);
            color: #6366f1;
            border: 1px solid rgba(99, 102, 241, 0.45);
        }

        /* Progress meter */
        .meter-wrapper {
            background: rgba(148, 163, 184, 0.2);
            border-radius: 999px;
            height: 10px;
            width: 100%;
            overflow: hidden;
            margin-top: 6px;
        }
        .meter-fill {
            height: 100%;
            border-radius: 999px;
            transition: width 0.3s ease;
        }

        /* Persona & Driver cards */
        .persona-card {
            border-radius: 10px;
            padding: 1rem 1.1rem;
            border: 1px solid rgba(148, 163, 184, 0.28);
            height: 100%;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            gap: 0.6rem;
        }
        .driver-card {
            background: var(--secondary-background-color, rgba(128, 128, 150, 0.08));
            border: 1px solid rgba(148, 163, 184, 0.25);
            border-radius: 10px;
            padding: 0.9rem 1rem;
            height: 100%;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
        }

        /* Custom 404 Page */
        .error-404-card {
            max-width: 780px;
            margin: 1.5rem auto;
            background: var(--secondary-background-color, rgba(128, 128, 150, 0.08));
            border: 1px solid rgba(148, 163, 184, 0.28);
            border-radius: 16px;
            padding: 2rem;
            text-align: center;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.08);
        }
        .error-404-code {
            display: inline-block;
            font-size: 0.85rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            padding: 4px 12px;
            border-radius: 999px;
            background: rgba(239, 68, 68, 0.14);
            color: #ef4444;
            border: 1px solid rgba(239, 68, 68, 0.4);
            margin-bottom: 0.75rem;
        }
        .error-404-path {
            display: inline-block;
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 0.85rem;
            padding: 4px 10px;
            border-radius: 6px;
            background: rgba(148, 163, 184, 0.14);
            border: 1px solid rgba(148, 163, 184, 0.25);
            margin: 0.5rem 0 1rem 0;
            word-break: break-all;
        }
        .nav-cta-primary {
            display: inline-block;
            padding: 0.6rem 1.25rem;
            border-radius: 8px;
            background: #4f46e5;
            color: #ffffff !important;
            text-decoration: none !important;
            font-weight: 600;
            font-size: 0.9rem;
            margin-top: 0.4rem;
            border: 1px solid #4338ca;
        }
        .nav-cta-primary:hover {
            background: #4338ca;
        }
        .route-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
            gap: 0.75rem;
            margin-top: 1.25rem;
            text-align: left;
        }
        .route-card-link {
            display: block;
            padding: 0.85rem 1rem;
            border-radius: 10px;
            border: 1px solid rgba(148, 163, 184, 0.25);
            background: rgba(128, 128, 150, 0.05);
            text-decoration: none !important;
            color: inherit !important;
            transition: border-color 0.15s ease, transform 0.15s ease;
        }
        .route-card-link:hover {
            border-color: #6366f1;
            transform: translateY(-1px);
        }

        .chart-title {
            font-size: 0.98rem;
            font-weight: 600;
            margin: 0.25rem 0 0.2rem 0;
            line-height: 1.3;
        }
        [data-testid="stDataFrame"] {
            margin-top: 0.75rem !important;
        }

        /* Responsive column stacking on tablet & mobile (Streamlit 1.40+ stColumn testid) */
        @media (max-width: 900px) {
            [data-testid="stHorizontalBlock"] {
                flex-wrap: wrap !important;
            }
            [data-testid="stColumn"] {
                min-width: 100% !important;
                flex: 1 1 100% !important;
                margin-bottom: 0.4rem !important;
            }
            .hero-banner {
                padding: 1rem 1.15rem !important;
            }
            .error-404-card {
                padding: 1.35rem 1rem;
            }
        }

        @media (max-width: 640px) {
            .kpi-grid,
            .kpi-grid-compact {
                grid-template-columns: repeat(2, minmax(0, 1fr));
                gap: 0.65rem;
                margin-bottom: 0.85rem;
            }
            .kpi-grid > .kpi-container:last-child:nth-child(odd),
            .kpi-grid-compact > .kpi-container:last-child:nth-child(odd),
            .kpi-card-wide {
                grid-column: 1 / -1;
            }
            .kpi-container {
                padding: 0.75rem 0.85rem;
            }
            .kpi-value {
                font-size: clamp(1rem, 4.1vw, 1.25rem);
            }
            .kpi-value-wrap {
                font-size: clamp(0.95rem, 3.6vw, 1.12rem);
            }
            .hero-banner {
                padding: 0.9rem 1rem !important;
                margin-bottom: 0.9rem;
            }
            .hero-subtitle {
                font-size: 0.82rem;
                margin-bottom: 0.6rem;
            }
            [data-testid="stDataFrame"] [data-testid="stElementToolbar"] {
                display: none !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def format_percent(value: float | None) -> str:
    """Format floating-point fraction as human-readable percentage."""
    return "N/A" if value is None or pd.isna(value) else f"{value:.1%}"


def format_currency(value: float | None) -> str:
    """Format numerical value as USD currency."""
    return "$0.00" if value is None or pd.isna(value) else f"${value:,.2f}"


def build_kpi_card(
    label: str,
    value: str,
    subtext: str = "",
    *,
    wrap_value: bool = False,
    muted_subtext: bool = False,
    wide: bool = False,
) -> str:
    """Return HTML for one escaped KPI metric card."""
    value_cls = "kpi-value-wrap" if wrap_value else "kpi-value"
    sub_cls = "kpi-subtext-muted" if muted_subtext else "kpi-subtext"
    wide_cls = " kpi-card-wide" if wide else ""
    sub_html = f"<div class='{sub_cls}'>{html.escape(subtext)}</div>" if subtext else ""
    safe_label = html.escape(label)
    safe_value = html.escape(value)
    return (
        f'<div class="kpi-container{wide_cls}">'
        f'<div><div class="kpi-label">{safe_label}</div>'
        f'<div class="{value_cls}" title="{safe_value}">{safe_value}</div></div>'
        f"{sub_html}</div>"
    )


def render_kpi_grid(
    cards: list[dict[str, Any]],
    *,
    compact: bool = False,
) -> None:
    """Render a responsive equal-height grid of KPI cards."""
    grid_cls = "kpi-grid-compact" if compact else "kpi-grid"
    inner = "".join(
        build_kpi_card(
            card["label"],
            card["value"],
            card.get("subtext", ""),
            wrap_value=card.get("wrap_value", False),
            muted_subtext=card.get("muted_subtext", False),
            wide=card.get("wide", False),
        )
        for card in cards
    )
    st.markdown(f'<div class="{grid_cls}">{inner}</div>', unsafe_allow_html=True)


PLOTLY_CHART_CONFIG: dict[str, Any] = {"displayModeBar": False, "responsive": True}


def render_plotly_chart(
    fig: go.Figure,
    title: str,
    *,
    x_prefix: str = "",
    y_prefix: str = "",
    show_legend: bool = True,
    horizontal_legend: bool = False,
    legend_y: float = -0.18,
    bottom_margin: int | None = None,
    height: int = 380,
    nticks_x: int = 5,
) -> None:
    """Render a Plotly chart with external title, bottom legend option, and modebar disabled."""
    st.markdown(f'<div class="chart-title">{html.escape(title)}</div>', unsafe_allow_html=True)
    resolved_bottom = bottom_margin if bottom_margin is not None else (76 if horizontal_legend else 24)
    layout_kwargs: dict[str, Any] = {
        "title": None,
        "height": height,
        "margin": {"l": 12, "r": 12, "t": 12, "b": resolved_bottom},
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "showlegend": show_legend,
        "coloraxis_showscale": False,
    }
    if x_prefix:
        layout_kwargs["xaxis_tickprefix"] = x_prefix
    if y_prefix:
        layout_kwargs["yaxis_tickprefix"] = y_prefix
    if horizontal_legend:
        layout_kwargs["legend"] = {
            "orientation": "h",
            "yanchor": "top",
            "y": legend_y,
            "xanchor": "center",
            "x": 0.5,
            "title_text": "",
        }
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(tickangle=0, automargin=True, nticks=nticks_x)
    fig.update_yaxes(automargin=True)
    st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CHART_CONFIG)


# ============================================================================
# DATA LOADING, NORMALIZATION & CACHED INDEXING
# ============================================================================
def _normalize_transactions_df(transactions: pd.DataFrame) -> pd.DataFrame:
    """Ensure Product_List contains parsed lists (never stringified literals) and valid dates."""
    if transactions.empty:
        return transactions

    needs_list_parse = False
    if "Product_List" in transactions.columns:
        non_null = transactions["Product_List"].dropna()
        sample_val = non_null.iloc[0] if not non_null.empty else None
        needs_list_parse = isinstance(sample_val, str) or pd.api.types.is_string_dtype(transactions["Product_List"])

    needs_dt_parse = (
        "Timestamp" in transactions.columns
        and not pd.api.types.is_datetime64_any_dtype(transactions["Timestamp"])
    )

    if not needs_list_parse and not needs_dt_parse:
        return transactions

    df = transactions.copy()
    if needs_list_parse:
        df["Product_List"] = pd.Series(
            [
                parse_products(v) if isinstance(v, str) else (v if isinstance(v, list) else [])
                for v in df["Product_List"]
            ],
            index=df.index,
            dtype=object,
        )
    if needs_dt_parse:
        df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    return df


@st.cache_resource(show_spinner="Loading trained model artifact and transaction data...")
def get_cached_artifact(model_file: str, modified_time: float) -> dict[str, Any]:
    """Cache the saved model artifact and normalize transaction list fields."""
    artifact = load_artifact(model_file)
    if "transactions" in artifact and isinstance(artifact["transactions"], pd.DataFrame):
        artifact["transactions"] = _normalize_transactions_df(artifact["transactions"])
    return artifact


def get_active_artifact() -> tuple[dict[str, Any], float]:
    """Load session or disk model artifact, auto-bootstrapping from sample data if missing."""
    if "session_artifact" in st.session_state:
        return (
            st.session_state["session_artifact"],
            float(st.session_state.get("session_artifact_mtime", 0.0)),
        )

    if not MODEL_FILE.exists():
        if SAMPLE_DATASET.exists():
            try:
                with st.spinner("Initializing starter model from bundled sample dataset..."):
                    train_and_save(
                        SAMPLE_DATASET,
                        MODEL_FILE,
                        horizon_days=365,
                        model_name="xgboost",
                        cv_folds=0,
                        compute_shap=True,
                    )
                gc.collect()
            except Exception as error:
                st.error(f"Auto-initialization failed: {error}")
                st.stop()
        else:
            st.warning("No pre-trained model artifact found. Use **Train / Update Model** in the sidebar to initialize.")
            st.stop()

    mtime = MODEL_FILE.stat().st_mtime
    try:
        artifact = get_cached_artifact(str(MODEL_FILE), mtime)
    except Exception as error:
        st.error(f"Failed to read model artifact: {error}. Please retrain the model from the sidebar.")
        st.stop()
    return artifact, mtime


@st.cache_data(max_entries=2, show_spinner="Preparing executive dashboard metrics...")
def get_cached_dashboard_data(_transactions: pd.DataFrame, cache_key: tuple[float, int]) -> dict[str, pd.DataFrame]:
    """Compute and cache aggregate tables for the Executive Dashboard."""
    _ = cache_key
    return dashboard_data(_transactions)


@st.cache_data(max_entries=2, show_spinner="Indexing customer directory...")
def get_customer_directory(_transactions: pd.DataFrame, cache_key: tuple[float, int]) -> tuple[list[str], str | None]:
    """Return sorted unique customers and the top historical spender."""
    _ = cache_key
    if _transactions.empty:
        return [], None
    all_customers = sorted(_transactions["Customer_Name"].dropna().astype(str).unique().tolist())
    top_spender = str(_transactions.groupby("Customer_Name")["Total_Cost"].sum().idxmax()) if all_customers else None
    return all_customers, top_spender


@st.cache_data(max_entries=2, show_spinner="Building recommendation co-occurrence index...")
def build_recommender_index(_transactions: pd.DataFrame, cache_key: tuple[float, int]) -> dict[str, Any]:
    """Precompute popularity, context, and basket co-occurrence once per artifact load."""
    _ = cache_key
    popularity: Counter[str] = Counter()
    context_counts: dict[tuple[str, str, str], Counter[str]] = defaultdict(Counter)
    co_occurrence: dict[str, Counter[str]] = defaultdict(Counter)

    for row in _transactions.itertuples(index=False):
        basket = list(dict.fromkeys(row.Product_List)) if isinstance(row.Product_List, list) else []
        if not basket:
            continue
        popularity.update(basket)
        ctx_key = (str(row.City), str(row.Store_Type), str(row.Customer_Category))
        context_counts[ctx_key].update(basket)
        for product in basket:
            co_occurrence[product].update(other for other in basket if other != product)

    max_pop = max(popularity.values(), default=0)
    popularity_norm = {k: v / max_pop for k, v in popularity.items()} if max_pop else {}
    return {
        "popularity_norm": popularity_norm,
        "context_counts": dict(context_counts),
        "co_occurrence": dict(co_occurrence),
        "candidates": set(popularity),
    }


def fast_top_recommendation(
    customer_history: pd.DataFrame,
    index_data: dict[str, Any],
) -> str:
    """Compute top-1 product recommendation for a customer using the precomputed index."""
    if customer_history.empty or not index_data["candidates"]:
        return "N/A"
    latest = customer_history.iloc[-1]
    ctx_key = (str(latest["City"]), str(latest["Store_Type"]), str(latest["Customer_Category"]))
    ctx_counter = index_data["context_counts"].get(ctx_key, Counter())
    max_ctx = max(ctx_counter.values(), default=0)
    ctx_norm = {k: v / max_ctx for k, v in ctx_counter.items()} if max_ctx else {}

    personal = Counter(
        product
        for basket in customer_history["Product_List"]
        if isinstance(basket, list)
        for product in basket
    )
    max_pers = max(personal.values(), default=0)
    pers_norm = {k: v / max_pers for k, v in personal.items()} if max_pers else {}

    latest_basket = set(latest["Product_List"]) if isinstance(latest["Product_List"], list) else set()
    assoc: Counter[str] = Counter()
    for prod in latest_basket:
        assoc.update(index_data["co_occurrence"].get(prod, Counter()))
    max_assoc = max(assoc.values(), default=0)
    assoc_norm = {k: v / max_assoc for k, v in assoc.items()} if max_assoc else {}

    pop_norm = index_data["popularity_norm"]
    best_product = "N/A"
    best_key: tuple[float, str] = (-1.0, "")
    for product in index_data["candidates"]:
        score = round(
            float(
                REC_WEIGHT_POPULARITY * pop_norm.get(product, 0.0)
                + REC_WEIGHT_CONTEXT * ctx_norm.get(product, 0.0)
                + REC_WEIGHT_PERSONAL * pers_norm.get(product, 0.0)
                + REC_WEIGHT_ASSOCIATION * assoc_norm.get(product, 0.0)
            ),
            3,
        )
        # Match recommend_products tie-breaker: higher score, then alphabetical product name
        if score > best_key[0] or (score == best_key[0] and (not best_key[1] or product < best_key[1])):
            best_key = (score, product)
            best_product = product
    return best_product


@st.cache_data(max_entries=2, show_spinner="Scoring customer cohort...")
def compute_batch_cohort(
    _artifact: dict[str, Any],
    batch_size: int,
    cache_key: tuple[float, int],
) -> pd.DataFrame:
    """Vectorized cohort scoring for the top-N historical spenders."""
    transactions: pd.DataFrame = _artifact["transactions"]
    if transactions.empty:
        return pd.DataFrame()

    top_names = (
        transactions.groupby("Customer_Name")["Total_Cost"]
        .sum()
        .sort_values(ascending=False)
        .head(batch_size)
        .index.tolist()
    )
    if not top_names:
        return pd.DataFrame()

    subset = transactions[transactions["Customer_Name"].isin(top_names)].sort_values("Timestamp")
    grouped = {name: grp for name, grp in subset.groupby("Customer_Name", sort=False)}

    feature_rows: list[pd.DataFrame] = []
    meta_rows: list[dict[str, Any]] = []
    index_data = build_recommender_index(transactions, cache_key)

    seg_lookup: dict[str, str] = {}
    segmentation = _artifact.get("segmentation")
    if segmentation and "rfm_df" in segmentation:
        rfm_sub = segmentation["rfm_df"][segmentation["rfm_df"]["Customer_Name"].isin(top_names)]
        seg_lookup = dict(zip(rfm_sub["Customer_Name"], rfm_sub["Segment"], strict=True))

    for c_name in top_names:
        hist = grouped[c_name]
        f_row, _ = customer_feature_row(hist, c_name)
        feature_rows.append(f_row)
        meta_rows.append(
            {
                "Customer Name": c_name,
                "Persona": seg_lookup.get(c_name, "Unassigned"),
                "Top Recommendation": fast_top_recommendation(hist, index_data),
                "Historical Orders": int(len(hist)),
                "Historical Spend ($)": float(hist["Total_Cost"].sum()),
            }
        )

    batch_features = pd.concat(feature_rows, ignore_index=True)[FEATURE_COLUMNS]
    probs = _model_probability(_artifact["model"], batch_features)

    clv_model = _artifact.get("clv_model")
    if clv_model is not None:
        try:
            clv_preds = np.clip(clv_model.predict(batch_features), 0.0, None)
        except Exception:
            clv_preds = np.zeros(len(batch_features))
    else:
        clv_preds = np.zeros(len(batch_features))

    output_rows: list[dict[str, Any]] = []
    for idx, meta in enumerate(meta_rows):
        prob = float(probs[idx])
        band = "High" if prob >= BAND_HIGH_THRESHOLD else "Medium" if prob >= BAND_MEDIUM_THRESHOLD else "Low"
        output_rows.append(
            {
                "Customer Name": meta["Customer Name"],
                "Repeat Likelihood": f"{prob:.1%}",
                "Raw Probability": prob,
                "Opportunity Band": band,
                "Projected CLV ($)": round(float(clv_preds[idx]), 2),
                "Persona": meta["Persona"],
                "Top Recommendation": meta["Top Recommendation"],
                "Historical Orders": meta["Historical Orders"],
                "Historical Spend ($)": meta["Historical Spend ($)"],
            }
        )
    return pd.DataFrame(output_rows)


@st.cache_data(max_entries=2, show_spinner="Mining FP-Growth association rules...")
def get_cached_market_basket_rules(
    _transactions: pd.DataFrame,
    min_support: float,
    min_confidence: float,
    min_lift: float,
    cache_key: tuple[float, int],
) -> pd.DataFrame:
    """Mine association rules with caching."""
    _ = cache_key
    return mine_association_rules(
        _transactions,
        min_support=min_support,
        min_confidence=min_confidence,
        min_lift=min_lift,
    )


@st.cache_data(ttl=15, max_entries=2, show_spinner="Loading MLflow experiment history...")
def get_cached_mlflow_runs() -> pd.DataFrame:
    """Retrieve historical MLflow runs with short TTL caching."""
    return get_experiment_runs()


# ============================================================================
# ROUTING & CUSTOM 404 HANDLER
# ============================================================================
def detect_invalid_route() -> tuple[str | None, str | None]:
    """Detect invalid URL paths or invalid route query parameters.

    Returns
    -------
    (invalid_route, redirect_target_path)
        If invalid_route is not None, render the 404 page for that route.
        If redirect_target_path is not None, switch cleanly to that valid route.
    """
    raw_url = st.context.url or ""
    url_path = urlparse(raw_url).path.strip("/")

    if url_path not in VALID_ROUTE_PATHS:
        return f"/{url_path}", None

    for key in ("page", "route", "tab"):
        if key in st.query_params:
            raw_val = str(st.query_params[key]).strip().strip("/")
            normalized = "" if raw_val == "dashboard" else raw_val
            if normalized in VALID_ROUTE_PATHS:
                return None, normalized
            return f"?{key}={raw_val}", None

    return None, None


def render_404_page(invalid_route: str) -> None:
    """Render a custom, user-friendly 404 Page Not Found screen."""
    safe_route = html.escape(invalid_route)
    route_cards_html = "".join(
        f'<a href="/{html.escape(r["path"])}" target="_self" class="route-card-link">'
        f'<div style="font-weight:600; font-size:0.92rem; margin-bottom:4px;">{html.escape(r["title"])}</div>'
        f'<div style="font-size:0.78rem; color:#8892b0; line-height:1.4;">{html.escape(r["desc"])}</div>'
        f"</a>"
        for r in ROUTES
    )

    st.markdown(
        f"""
        <div class="error-404-card">
            <div class="error-404-code">404 · Page Not Found</div>
            <h1 style="margin:0.25rem 0 0.5rem 0; font-size:1.85rem; font-weight:700;">
                We couldn&apos;t find that page
            </h1>
            <p style="color:#8892b0; font-size:0.95rem; max-width:540px; margin:0 auto 0.75rem auto; line-height:1.55;">
                The requested route does not match any active view in the Customer Intelligence Platform.
                Check the URL or jump directly to one of the available platform views below.
            </p>
            <div class="error-404-path">Requested route: {safe_route}</div>
            <div>
                <a href="/" target="_self" class="nav-cta-primary">Return to Executive Dashboard</a>
            </div>
            <div class="route-grid">{route_cards_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================================
# SHARED CHROME: SIDEBAR & HERO BANNER
# ============================================================================
def _count_csv_rows(source: Path | BytesIO) -> int:
    """Count approximate data rows in a CSV source without loading into pandas."""
    if isinstance(source, BytesIO):
        raw_bytes = source.getvalue()
        return max(0, raw_bytes.count(b"\n") - 1)
    with open(source, "rb") as fh:
        return max(0, sum(chunk.count(b"\n") for chunk in iter(lambda: fh.read(65536), b"")) - 1)


def render_sidebar() -> None:
    """Render model configuration and retraining controls in the sidebar."""
    with st.sidebar:
        st.subheader("Model Configuration")
        if IS_HOSTED_ENV:
            st.caption(
                f"Cloud mode: training runs on up to {MAX_HOSTED_ROWS:,} rows and is stored per session."
            )
        else:
            st.caption("Algorithm, forward prediction horizon, and dataset settings.")

        model_choice = st.selectbox(
            "Classifier",
            options=AVAILABLE_MODELS,
            format_func=lambda k: MODEL_DISPLAY_NAMES.get(k, k),
            index=AVAILABLE_MODELS.index("xgboost") if "xgboost" in AVAILABLE_MODELS else 0,
            help="Model used to predict repeat purchase probability.",
        )

        horizon = st.slider(
            "Prediction Horizon (Days)",
            min_value=30,
            max_value=730,
            value=365,
            step=30,
            help="Window to check whether a customer makes a repeat purchase.",
        )

        max_cv = MAX_HOSTED_CV if IS_HOSTED_ENV else 10
        cv_folds = st.slider(
            "Cross-Validation Folds",
            min_value=0,
            max_value=max_cv,
            value=0,
            step=1,
            help="Set to 0 to skip CV. Lower folds train faster on constrained resources.",
        )

        default_sample = 1.0 if not RAW_DATASET.exists() else 0.1
        sample_rate = st.select_slider(
            "Training Data Sampling",
            options=[0.05, 0.1, 0.25, 0.5, 1.0],
            value=default_sample,
            format_func=lambda x: f"{int(x * 100)}% ({'Fast' if x <= 0.1 else 'Standard'})",
            help="Subsample fraction for fast iteration or full small-dataset training.",
        )

        upload = st.file_uploader(
            "Upload Dataset (CSV)",
            type=["csv"],
            help="Upload a custom CSV matching transaction schema or synonyms.",
        )

        train_clicked = st.button("Train / Update Model", type="primary", use_container_width=True)

        if "session_artifact" in st.session_state and st.button(
            "Reset to Default Model", use_container_width=True
        ):
            st.session_state.pop("session_artifact", None)
            st.session_state.pop("session_artifact_mtime", None)
            st.session_state.pop("customer_select_box", None)
            st.cache_data.clear()
            gc.collect()
            st.rerun()

        if train_clicked:
            if upload is None and not DEFAULT_DATASET.exists():
                st.error("Default dataset not found on disk. Please upload a valid CSV file.")
                return

            if upload is not None and upload.size == 0:
                st.error("The uploaded CSV file is empty. Please choose a valid dataset.")
                return

            source: Path | BytesIO = BytesIO(upload.getvalue()) if upload is not None else DEFAULT_DATASET
            effective_sample = float(sample_rate) if sample_rate < 1.0 else None

            if IS_HOSTED_ENV:
                total_rows = _count_csv_rows(source)
                projected_rows = int(total_rows * (effective_sample or 1.0))
                if projected_rows > MAX_HOSTED_ROWS and total_rows > 0:
                    effective_sample = max(0.01, MAX_HOSTED_ROWS / total_rows)
                    st.info(
                        f"Free-tier memory guard: sampling ~{MAX_HOSTED_ROWS:,} of {total_rows:,} rows."
                    )

            try:
                pct_label = int((effective_sample or 1.0) * 100)
                with st.spinner(
                    f"Training {MODEL_DISPLAY_NAMES.get(model_choice, model_choice)} ({pct_label}% sample)..."
                ):
                    if IS_HOSTED_ENV:
                        if "session_tmp_dir" not in st.session_state:
                            st.session_state["session_tmp_dir"] = tempfile.mkdtemp(prefix="cip_session_")
                        session_model_path = Path(st.session_state["session_tmp_dir"]) / "session_model.joblib"
                        trained_artifact = train_and_save(
                            source,
                            session_model_path,
                            int(horizon),
                            model_name=model_choice,
                            cv_folds=int(cv_folds),
                            sample_frac=effective_sample,
                            compute_shap=True,
                        )
                        if "transactions" in trained_artifact:
                            trained_artifact["transactions"] = _normalize_transactions_df(
                                trained_artifact["transactions"]
                            )
                        st.session_state["session_artifact"] = trained_artifact
                        st.session_state["session_artifact_mtime"] = time.time()
                    else:
                        train_and_save(
                            source,
                            MODEL_FILE,
                            int(horizon),
                            model_name=model_choice,
                            cv_folds=int(cv_folds),
                            sample_frac=effective_sample,
                            compute_shap=True,
                        )
                        get_cached_artifact.clear()

                st.cache_data.clear()
                st.session_state.pop("customer_select_box", None)
                gc.collect()
                st.success("Model updated successfully.")
                st.rerun()
            except (DataQualityError, ValueError, OSError) as error:
                st.error(f"Training failed: {error}")
            except Exception as error:
                st.error(f"Unexpected error during training: {error}")


def render_hero_banner(artifact: dict[str, Any]) -> None:
    """Render top summary banner displaying active model metadata from the artifact."""
    transactions = artifact["transactions"]
    quality = artifact.get("quality", {})
    active_model_name = html.escape(
        MODEL_DISPLAY_NAMES.get(artifact.get("model_name", "xgboost"), artifact.get("model_name", "Model"))
    )
    horizon_days = int(artifact.get("horizon_days", 365))
    source_rows = int(quality.get("valid_rows", len(transactions)))
    active_rows = len(transactions)
    row_chip = (
        f"Active Sample: {active_rows:,} / {source_rows:,} tx"
        if active_rows != source_rows
        else f"Transactions: {active_rows:,}"
    )
    trained_timestamp = html.escape(str(artifact.get("trained_at", "Unknown")))

    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-title">Customer Intelligence Platform</div>
            <div class="hero-subtitle">
                Predictive repeat purchase likelihood, forward-looking Customer Lifetime Value (CLV),
                behavioral RFM segmentation, and real-time cross-sell recommendations.
            </div>
            <div class="hero-chips">
                <span class="hero-chip">Model: {active_model_name}</span>
                <span class="hero-chip">Horizon: {horizon_days} Days</span>
                <span class="hero-chip">{row_chip}</span>
                <span class="hero-chip">Last Trained: {trained_timestamp}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================================
# PAGE 1: EXECUTIVE DASHBOARD
# ============================================================================
def page_dashboard() -> None:
    """Render Executive Dashboard KPIs and interactive Plotly analytics."""
    artifact, mtime = get_active_artifact()
    transactions = artifact["transactions"]
    if transactions.empty:
        st.warning("No transaction records available in the loaded artifact.")
        return

    render_hero_banner(artifact)
    st.subheader("Key Performance Indicators")

    dash_data = get_cached_dashboard_data(transactions, (mtime, len(transactions)))
    total_rev = float(transactions["Total_Cost"].sum())
    total_orders = len(transactions)
    unique_custs = int(transactions["Customer_Name"].nunique())
    aov = total_rev / total_orders if total_orders > 0 else 0.0
    repeat_customers = int((transactions.groupby("Customer_Name").size() > 1).sum())
    repeat_rate = repeat_customers / max(unique_custs, 1)

    render_kpi_grid(
        [
            {"label": "Total Revenue", "value": format_currency(total_rev), "subtext": "Active dataset volume"},
            {"label": "Total Orders", "value": f"{total_orders:,}", "subtext": "Processed transactions"},
            {"label": "Active Customers", "value": f"{unique_custs:,}", "subtext": "Unique profiles"},
            {"label": "Average Order Value", "value": format_currency(aov), "subtext": "Mean basket size"},
            {
                "label": "Repeat Customer Rate",
                "value": f"{repeat_rate:.1%}",
                "subtext": f"{repeat_customers:,} repeat buyers",
            },
        ]
    )

    st.markdown("---")

    row1_left, row1_right = st.columns([1.3, 1.0])
    with row1_left:
        monthly_df = dash_data["monthly"]
        if monthly_df.empty:
            st.info("Insufficient date data for monthly revenue trajectory.")
        else:
            fig_rev = px.area(
                monthly_df,
                x="Transaction_Month",
                y="Revenue",
                markers=True,
                labels={"Transaction_Month": "Month", "Revenue": "Gross Revenue ($)"},
                color_discrete_sequence=["#6366f1"],
            )
            fig_rev.update_traces(line_shape="spline", fillcolor="rgba(99, 102, 241, 0.16)")
            fig_rev.update_layout(hovermode="x unified")
            render_plotly_chart(
                fig_rev,
                "Monthly Revenue Trajectory",
                y_prefix="$",
                show_legend=False,
                height=360,
                nticks_x=5,
            )

    with row1_right:
        city_df = dash_data["city"].sort_values("Revenue", ascending=True).tail(8)
        if city_df.empty:
            st.info("No metro region data available.")
        else:
            fig_city = px.bar(
                city_df,
                x="Revenue",
                y="City",
                orientation="h",
                labels={"City": "", "Revenue": "Revenue ($)"},
                color="Revenue",
                color_continuous_scale=["#818cf8", "#6366f1", "#4f46e5", "#3730a3"],
            )
            render_plotly_chart(
                fig_city,
                "Top Metro Regions by Revenue",
                x_prefix="$",
                show_legend=False,
                height=360,
                nticks_x=4,
            )

    row2_left, row2_right = st.columns([1.15, 1.0])
    with row2_left:
        top_prod_df = dash_data["products"].sort_values("Times purchased", ascending=True).tail(10)
        if top_prod_df.empty:
            st.info("No product purchase frequency data available.")
        else:
            fig_prod = px.bar(
                top_prod_df,
                x="Times purchased",
                y="Product",
                orientation="h",
                labels={"Product": "", "Times purchased": "Times Purchased"},
                color="Times purchased",
                color_continuous_scale=["#38bdf8", "#6366f1", "#4338ca"],
            )
            render_plotly_chart(
                fig_prod,
                "Top 10 Purchased Products",
                show_legend=False,
                height=400,
                nticks_x=4,
            )

    with row2_right:
        if "Payment_Method" in transactions.columns:
            pm_counts = transactions["Payment_Method"].value_counts().reset_index()
            pm_counts.columns = ["Payment Method", "Orders"]
            fig_pm = px.pie(
                pm_counts,
                names="Payment Method",
                values="Orders",
                hole=0.55,
                color_discrete_sequence=px.colors.qualitative.Safe,
            )
            fig_pm.update_traces(
                textposition="inside",
                textinfo="percent",
                domain={"x": [0.06, 0.94], "y": [0.14, 0.98]},
            )
            render_plotly_chart(
                fig_pm,
                "Payment Method Breakdown",
                show_legend=True,
                horizontal_legend=True,
                legend_y=-0.05,
                bottom_margin=64,
                height=400,
            )
        else:
            st.info("Payment method column not present in this dataset.")


# ============================================================================
# PAGE 2: CUSTOMER PROFILE & SCORING
# ============================================================================
def _set_customer_selection(customer_name: str) -> None:
    """Button callback to update the active customer selectbox state."""
    st.session_state["customer_select_box"] = customer_name


def page_customer_profile() -> None:
    """Render 360-degree individual customer scoring, SHAP drivers, and recommendations."""
    artifact, mtime = get_active_artifact()
    transactions = artifact["transactions"]
    if transactions.empty:
        st.warning("No transaction records available.")
        return

    render_hero_banner(artifact)
    st.subheader("Customer Profile & Prediction")
    st.caption("Evaluate repeat purchase probability, forward-looking CLV spend, and personalized recommendations.")

    all_customers, top_spender = get_customer_directory(transactions, (mtime, len(transactions)))
    if not all_customers:
        st.warning("No customer profiles found in the active dataset.")
        return

    # Ensure session state points to a valid customer in the current dataset
    if st.session_state.get("customer_select_box") not in all_customers:
        st.session_state["customer_select_box"] = all_customers[0]

    col_sel, col_btn1, col_btn2 = st.columns([2.4, 1.3, 1.3], vertical_alignment="bottom")
    with col_sel:
        selected_customer = st.selectbox(
            "Select Customer Profile",
            options=all_customers,
            key="customer_select_box",
        )
    with col_btn1:
        st.button(
            "Random Customer",
            use_container_width=True,
            on_click=lambda: _set_customer_selection(random.choice(all_customers)),
        )
    with col_btn2:
        st.button(
            "Top Spender",
            use_container_width=True,
            disabled=top_spender is None,
            on_click=lambda: _set_customer_selection(top_spender) if top_spender else None,
        )

    with st.spinner(f"Scoring profile and generating recommendations for {selected_customer}..."):
        try:
            pred_result = predict_customer_purchase(artifact, selected_customer)
            recommendations = recommend_products(transactions, selected_customer, top_n=5)
        except KeyError as error:
            st.error(f"Customer lookup error: {error}")
            return
        except Exception as error:
            st.error(f"Failed to generate prediction for {selected_customer}: {error}")
            return

    likelihood = float(pred_result.get("probability", 0.0))
    opp_band = pred_result.get("band", "Low")
    pred_clv = float(pred_result.get("predicted_clv", 0.0))
    tx_count = int(pred_result.get("transaction_count", 0))
    total_spend = float(pred_result.get("total_spend", 0.0))
    last_date = pred_result.get("last_purchase")

    # Latest real profile context from customer's transactions
    cust_history = transactions.loc[transactions["Customer_Name"] == selected_customer].sort_values("Timestamp")
    latest_tx = cust_history.iloc[-1]
    context_summary = " · ".join(
        str(latest_tx.get(col, ""))
        for col in ("City", "Store_Type", "Customer_Category")
        if col in cust_history.columns and pd.notna(latest_tx.get(col))
    )

    segment_name = "Unassigned"
    if artifact.get("segmentation") and "rfm_df" in artifact["segmentation"]:
        rfm_df = artifact["segmentation"]["rfm_df"]
        s_match = rfm_df.loc[rfm_df["Customer_Name"] == selected_customer, "Segment"]
        if not s_match.empty:
            segment_name = str(s_match.iloc[0])

    band_class = "badge-high" if opp_band == "High" else "badge-medium" if opp_band == "Medium" else "badge-low"
    meter_color = (
        "linear-gradient(90deg, #10b981, #059669)"
        if likelihood >= BAND_HIGH_THRESHOLD
        else "linear-gradient(90deg, #f59e0b, #d97706)"
        if likelihood >= BAND_MEDIUM_THRESHOLD
        else "linear-gradient(90deg, #64748b, #475569)"
    )

    snapshot_max = pd.to_datetime(transactions["Timestamp"].max())
    if pd.notna(last_date) and pd.notna(snapshot_max):
        days_since_snapshot = max(0, int((snapshot_max - pd.to_datetime(last_date)).days))
        recency_subtext = "Latest dataset snapshot date" if days_since_snapshot == 0 else f"{days_since_snapshot:,} days before latest tx"
        last_date_str = pd.to_datetime(last_date).strftime("%d %b %Y")
    else:
        recency_subtext = "Date unavailable"
        last_date_str = "N/A"

    safe_name = html.escape(selected_customer)
    initials = html.escape(selected_customer[:2].upper() or "CU")
    safe_context = html.escape(context_summary or "Retail Customer Profile")
    safe_band = html.escape(opp_band)
    safe_segment = html.escape(segment_name)
    horizon_days = int(artifact.get("horizon_days", 365))

    st.markdown(
        f"""
        <div class="ui-card">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px;">
                <div style="display:flex; align-items:center; gap:12px;">
                    <div style="width:42px; height:42px; border-radius:50%; background:#4f46e5; color:#ffffff; display:flex; align-items:center; justify-content:center; font-weight:700; font-size:1rem; flex-shrink:0;">
                        {initials}
                    </div>
                    <div>
                        <h3 style="margin:0; font-size:1.25rem; font-weight:700;">{safe_name}</h3>
                        <div style="font-size:0.8rem; color:#8892b0;">{safe_context}</div>
                    </div>
                </div>
                <div style="display:flex; gap:8px; align-items:center; flex-wrap:wrap;">
                    <span class="badge {band_class}">{safe_band} Opportunity</span>
                    <span class="badge badge-segment">{safe_segment}</span>
                </div>
            </div>
            <hr style="margin:0.85rem 0; border:0; border-top:1px solid rgba(148,163,184,0.2);">
            <div style="margin-bottom:0.25rem;">
                <div style="display:flex; justify-content:space-between; font-weight:600; font-size:0.85rem;">
                    <span>Repeat Purchase Probability ({horizon_days}-Day Horizon)</span>
                    <span style="color:#6366f1;">{likelihood:.1%}</span>
                </div>
                <div class="meter-wrapper">
                    <div class="meter-fill" style="width:{min(likelihood * 100, 100):.1f}%; background:{meter_color};"></div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_kpi_grid(
        [
            {"label": "Forecasted Spend (CLV)", "value": format_currency(pred_clv), "subtext": f"Next {horizon_days} days"},
            {"label": "Historical Spend", "value": format_currency(total_spend), "subtext": "Cumulative order total"},
            {"label": "Total Orders", "value": f"{tx_count:,}", "subtext": "Completed purchases"},
            {
                "label": "Last Transaction",
                "value": last_date_str,
                "subtext": recency_subtext,
                "wrap_value": True,
                "muted_subtext": True,
            },
        ]
    )

    st.subheader("Key Drivers (SHAP Explainability)")
    factors_df = pred_result.get("local_factors")
    if factors_df is not None and not factors_df.empty:
        driver_cards_html: list[str] = []
        for i, (_, row) in enumerate(factors_df.head(4).iterrows()):
            factor_name = html.escape(str(row.get("Factor", row.get("Feature", f"Factor #{i + 1}"))))
            impact_desc = str(row.get("Impact", ""))
            magnitude_val = str(row.get("Magnitude", ""))
            is_positive = (
                "higher" in impact_desc.lower()
                or "increase" in impact_desc.lower()
                or magnitude_val.startswith("+")
            )
            badge_style = "color:#10b981;" if is_positive else "color:#ef4444;"
            direction_tag = "+ Pushes Higher" if is_positive else "- Pushes Lower"
            mag_html = (
                f"<div style='font-size:0.78rem; color:#8892b0;'>Impact: <b>{html.escape(magnitude_val)}</b></div>"
                if magnitude_val
                else ""
            )
            driver_cards_html.append(
                f'<div class="driver-card">'
                f'<div><div style="font-size:0.72rem; text-transform:uppercase; color:#8892b0; font-weight:600;">Driver #{i + 1}</div>'
                f'<div style="font-weight:600; font-size:0.9rem; margin:4px 0;">{factor_name}</div></div>'
                f'<div>{mag_html}<div style="font-size:0.78rem; font-weight:600; margin-top:4px; {badge_style}">{direction_tag}</div></div>'
                f"</div>"
            )
        st.markdown(f'<div class="card-grid-4">{"".join(driver_cards_html)}</div>', unsafe_allow_html=True)
    else:
        st.info("Local SHAP explainability drivers are unavailable for the current model or customer record.")

    st.markdown("---")
    st.subheader("Personalized Product Recommendations")
    st.caption("Ranked using personal repeat affinity, latest basket co-occurrence, store context, and popularity.")

    if not recommendations.empty:
        st.dataframe(
            recommendations,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Recommended product": st.column_config.TextColumn("Product", width="medium"),
                "Recommendation score": st.column_config.NumberColumn("Score", format="%.3f", width="small"),
                "Why it is recommended": st.column_config.TextColumn("Rationale", width="large"),
            },
        )
        safe_slug = "".join(ch if ch.isalnum() else "_" for ch in selected_customer.lower()).strip("_") or "customer"
        st.download_button(
            "Export Recommendations (CSV)",
            data=recommendations.to_csv(index=False).encode("utf-8"),
            file_name=f"recommendations_{safe_slug}.csv",
            mime="text/csv",
            use_container_width=True,
        )
    else:
        st.info("No product recommendations could be computed for this customer.")


# ============================================================================
# PAGE 3: BATCH SCORING
# ============================================================================
def page_batch_scoring() -> None:
    """Render vectorized multi-customer cohort scoring and CSV export."""
    artifact, mtime = get_active_artifact()
    transactions = artifact["transactions"]
    if transactions.empty:
        st.warning("No transaction records available.")
        return

    render_hero_banner(artifact)
    st.subheader("Batch Customer Scoring")
    st.caption("Score top historical spenders for repeat purchase likelihood, projected forward CLV, and target personas.")

    max_unique = max(10, min(250, int(transactions["Customer_Name"].nunique())))
    col_b1, col_b2 = st.columns([2.2, 1.0], vertical_alignment="bottom")
    with col_b1:
        batch_size = st.slider(
            "Select Cohort Size (Top Spenders)",
            min_value=10,
            max_value=max_unique,
            value=min(30, max_unique),
            step=10 if max_unique >= 20 else 1,
        )
    with col_b2:
        refresh_clicked = st.button("Score Customer Cohort", type="primary", use_container_width=True)

    if refresh_clicked:
        compute_batch_cohort.clear()

    try:
        batch_df = compute_batch_cohort(artifact, int(batch_size), (mtime, len(transactions)))
    except Exception as error:
        st.error(f"Batch scoring failed: {error}")
        return

    if batch_df.empty:
        st.info("No customer records available to score.")
        return

    tot_clv_forecast = float(batch_df["Projected CLV ($)"].sum())
    avg_prob = float(batch_df["Raw Probability"].mean())
    high_opp_count = int((batch_df["Opportunity Band"] == "High").sum())

    render_kpi_grid(
        [
            {"label": "Total Cohort Forecast (CLV)", "value": format_currency(tot_clv_forecast), "subtext": "Projected forward spend"},
            {"label": "Cohort Mean Likelihood", "value": f"{avg_prob:.1%}", "subtext": "Average repeat probability"},
            {"label": "High Opportunity Count", "value": f"{high_opp_count} / {len(batch_df)}", "subtext": "High-band customers"},
        ]
    )

    display_df = batch_df.drop(columns=["Raw Probability"]).copy()
    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Customer Name": st.column_config.TextColumn("Customer"),
            "Repeat Likelihood": st.column_config.TextColumn("Prob."),
            "Opportunity Band": st.column_config.TextColumn("Band"),
            "Projected CLV ($)": st.column_config.NumberColumn("CLV ($)", format="$%.2f"),
            "Top Recommendation": st.column_config.TextColumn("Top Pick"),
            "Historical Orders": st.column_config.NumberColumn("Orders", format="%d"),
            "Historical Spend ($)": st.column_config.NumberColumn("Spend ($)", format="$%.2f"),
        },
    )

    csv_df = display_df.copy()
    csv_df["Projected CLV ($)"] = csv_df["Projected CLV ($)"].map(lambda x: f"{x:.2f}")
    csv_df["Historical Spend ($)"] = csv_df["Historical Spend ($)"].map(lambda x: f"{x:.2f}")
    st.download_button(
        "Download Scored Portfolio (CSV)",
        data=csv_df.to_csv(index=False).encode("utf-8"),
        file_name="retail_batch_scoring.csv",
        mime="text/csv",
        use_container_width=True,
    )


# ============================================================================
# PAGE 4: CUSTOMER SEGMENTATION (RFM + PCA)
# ============================================================================
def _segment_style_and_strategy(segment_name: str) -> tuple[str, str, str]:
    """Match an actual K-Means segment name to accent styling and marketing strategy."""
    lowered = segment_name.lower()
    for prefix, accent, bg, strategy in SEGMENT_STRATEGY_MAP:
        if prefix in lowered:
            return accent, bg, strategy
    return "#64748b", "rgba(100, 116, 139, 0.08)", "Monitor purchase cadence and tailor seasonal category offers."


def page_segmentation() -> None:
    """Render RFM K-Means personas, cluster quality KPIs, and PCA visualizations."""
    artifact, _ = get_active_artifact()
    render_hero_banner(artifact)

    st.subheader("Customer Segmentation (RFM + K-Means)")
    st.caption("Unsupervised behavioral clustering based on Recency, Frequency, and Monetary value.")

    segmentation = artifact.get("segmentation")
    if not segmentation or "rfm_df" not in segmentation or "segment_summary" not in segmentation:
        st.info("Segmentation model not present in the active artifact. Click Train / Update Model in the sidebar.")
        return

    with st.spinner("Rendering customer segments and PCA cluster plots..."):
        rfm_df: pd.DataFrame = segmentation["rfm_df"]
        summary_df: pd.DataFrame = segmentation["segment_summary"].sort_values("Avg_Total_Spend", ascending=False)
        sil_score = float(segmentation.get("silhouette_score", 0.0))

        render_kpi_grid(
            [
                {"label": "Segmented Customers", "value": f"{len(rfm_df):,}", "subtext": "Clustered RFM sample"},
                {"label": "Behavioral Segments", "value": f"{len(summary_df):,}", "subtext": "K-Means clusters"},
                {"label": "Silhouette Score", "value": f"{sil_score:.3f}", "subtext": "Cluster separation quality"},
            ]
        )

        st.markdown("##### Discovered Segment Profiles & Strategy")
        persona_cards_html: list[str] = []
        for _, row in summary_df.iterrows():
            seg_name = str(row["Segment"])
            accent, bg, strategy = _segment_style_and_strategy(seg_name)
            cust_cnt = int(row["Customer_Count"])
            avg_spend = float(row["Avg_Total_Spend"])
            avg_freq = float(row["Avg_Frequency"])
            avg_rec = float(row["Avg_Recency_Days"])
            persona_cards_html.append(
                f'<div class="persona-card" style="background:{bg}; border-color:{accent};">'
                f'<div>'
                f'<div style="font-size:1.05rem; font-weight:700; color:{accent};">{html.escape(seg_name)}</div>'
                f'<div style="font-size:0.78rem; color:#8892b0; margin:4px 0;">'
                f'{cust_cnt:,} customers · Avg Spend {format_currency(avg_spend)} · '
                f'{avg_freq:.2f} orders · {avg_rec:.0f}d recency</div>'
                f"</div>"
                f'<div style="font-size:0.8rem; line-height:1.4;"><b>Strategy:</b> {html.escape(strategy)}</div>'
                f"</div>"
            )
        st.markdown(f'<div class="card-grid-4">{"".join(persona_cards_html)}</div>', unsafe_allow_html=True)

        plot_df = rfm_df.sample(n=min(2500, len(rfm_df)), random_state=42) if len(rfm_df) > 2500 else rfm_df
        if len(rfm_df) > 2500:
            st.caption(f"Scatter charts display a representative sample of {len(plot_df):,} of {len(rfm_df):,} segmented customers.")

        sc_left, sc_right = st.columns(2)
        with sc_left:
            fig_pca = px.scatter(
                plot_df,
                x="PCA1",
                y="PCA2",
                color="Segment",
                hover_name="Customer_Name",
                hover_data={"Recency": True, "Frequency": True, "Monetary": ":$.2f", "PCA1": False, "PCA2": False},
                color_discrete_sequence=px.colors.qualitative.Safe,
            )
            render_plotly_chart(
                fig_pca,
                "2D Latent Cluster Space (PCA Projection)",
                show_legend=True,
                horizontal_legend=True,
                legend_y=-0.20,
                bottom_margin=82,
                height=400,
                nticks_x=5,
            )

        with sc_right:
            fig_rfm = px.scatter(
                plot_df,
                x="Recency",
                y="Monetary",
                size="Frequency",
                color="Segment",
                hover_name="Customer_Name",
                labels={"Recency": "Days Since Last Purchase", "Monetary": "Total Spend ($)"},
                color_discrete_sequence=px.colors.qualitative.Safe,
            )
            fig_rfm.update_xaxes(rangemode="tozero")
            render_plotly_chart(
                fig_rfm,
                "Recency vs. Total Spend (Size = Frequency)",
                y_prefix="$",
                show_legend=True,
                horizontal_legend=True,
                legend_y=-0.20,
                bottom_margin=82,
                height=400,
                nticks_x=5,
            )

        st.markdown("##### Segment Mean Metrics")
        st.dataframe(
            summary_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Customer_Count": st.column_config.NumberColumn("Customers", format="%d"),
                "Avg_Recency_Days": st.column_config.NumberColumn("Recency (d)", format="%.1f"),
                "Avg_Frequency": st.column_config.NumberColumn("Orders", format="%.2f"),
                "Avg_Total_Spend": st.column_config.NumberColumn("Avg Spend", format="$%.2f"),
                "Avg_Order_Value": st.column_config.NumberColumn("AOV", format="$%.2f"),
            },
        )


# ============================================================================
# PAGE 5: MARKET BASKET ANALYSIS
# ============================================================================
def page_market_basket() -> None:
    """Render FP-Growth association rule miner and cart cross-sell simulator."""
    artifact, mtime = get_active_artifact()
    transactions = artifact["transactions"]
    render_hero_banner(artifact)

    st.subheader("Market Basket Analysis & Cross-Sell")
    st.caption("Discover frequent co-occurring items and complementary cross-sell affinities using FP-Growth.")

    if transactions.empty:
        st.warning("No transaction baskets available.")
        return

    precomputed_rules = artifact.get("market_basket")
    has_precomputed = isinstance(precomputed_rules, pd.DataFrame) and not precomputed_rules.empty

    with st.expander("Association Rule Mining Thresholds", expanded=not has_precomputed):
        t_col1, t_col2, t_col3 = st.columns(3)
        with t_col1:
            min_support = st.slider(
                "Minimum Support",
                min_value=0.001,
                max_value=0.020,
                value=0.005 if has_precomputed else 0.002,
                step=0.001,
                format="%.3f",
            )
        with t_col2:
            min_confidence = st.slider(
                "Minimum Confidence",
                min_value=0.02,
                max_value=0.50,
                value=0.10 if has_precomputed else 0.05,
                step=0.01,
                format="%.2f",
            )
        with t_col3:
            min_lift_threshold = st.slider(
                "Minimum Lift",
                min_value=1.00,
                max_value=2.00,
                value=1.02 if has_precomputed else 1.01,
                step=0.01,
                format="%.2f",
            )

    use_precomputed = (
        has_precomputed
        and abs(min_support - 0.005) < 1e-6
        and abs(min_confidence - 0.10) < 1e-6
        and abs(min_lift_threshold - 1.02) < 1e-6
    )
    if use_precomputed:
        rules_df = precomputed_rules
    else:
        rules_df = get_cached_market_basket_rules(
            transactions,
            float(min_support),
            float(min_confidence),
            float(min_lift_threshold),
            (mtime, len(transactions)),
        )

    if rules_df is not None and not rules_df.empty:
        render_kpi_grid(
            [
                {"label": "Mined Association Rules", "value": f"{len(rules_df):,}", "subtext": "Discovered affinities"},
                {"label": "Peak Affinity Lift", "value": f"{rules_df['Lift'].max():.2f}x", "subtext": "Max correlation vs chance"},
                {"label": "Mean Confidence", "value": f"{rules_df['Confidence'].mean():.1%}", "subtext": "Conditional probability"},
            ]
        )

        st.markdown("---")
        st.subheader("Cart Cross-Sell Simulator")
        st.caption("Select items in an active cart to surface complementary cross-sell recommendations.")

        all_products = sorted(
            {
                product
                for basket in transactions["Product_List"]
                if isinstance(basket, list)
                for product in basket
            }
        )
        # Seed default cart with the top rule's antecedent so cross-sell suggestions appear immediately
        top_antecedent = [item.strip() for item in str(rules_df.iloc[0]["Antecedent"]).split(",")]
        default_cart = [item for item in top_antecedent if item in all_products]
        if not default_cart:
            default_cart = all_products[:1]

        cart_selection = st.multiselect(
            "Active Items in Cart",
            options=all_products,
            default=default_cart,
        )

        if cart_selection:
            with st.spinner("Matching cart items against association rules..."):
                cross_sells = get_basket_cross_sell(rules_df, cart_selection, top_n=5)
            if not cross_sells.empty:
                st.success(f"Found {len(cross_sells)} complementary product(s) from mined baskets:")
                st.dataframe(
                    cross_sells,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Cross-Sell Product": st.column_config.TextColumn("Product"),
                        "Lift Multiplier": st.column_config.NumberColumn("Lift", format="%.2fx"),
                        "Confidence": st.column_config.NumberColumn("Conf.", format="%.3f"),
                        "Why Recommended": st.column_config.TextColumn("Why Recommended", width="large"),
                    },
                )
            else:
                st.info("No affinity rules matched this exact cart combination. Try adding or swapping items.")
        else:
            st.info("Select one or more items above to simulate cart cross-sell suggestions.")

        st.markdown("---")
        st.subheader("Association Rules Catalog")
        max_lift = max(float(rules_df["Lift"].max()), float(min_lift_threshold) + 0.05)
        filter_lift = st.slider(
            "Filter Catalog by Minimum Lift Multiplier",
            min_value=1.00,
            max_value=round(max_lift, 2),
            value=min(float(min_lift_threshold), round(max_lift, 2)),
            step=0.01,
        )
        filtered_rules = rules_df[rules_df["Lift"] >= filter_lift]
        st.dataframe(
            filtered_rules,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Support": st.column_config.NumberColumn("Supp.", format="%.4f"),
                "Confidence": st.column_config.NumberColumn("Conf.", format="%.3f"),
                "Lift": st.column_config.NumberColumn("Lift", format="%.2fx"),
            },
        )
    else:
        st.info(
            "No association rules met the selected support, confidence, and lift thresholds. "
            "Try lowering Minimum Support or Minimum Confidence above."
        )


# ============================================================================
# PAGE 6: MODEL GOVERNANCE & SHAP EXPLAINABILITY
# ============================================================================
def page_model_governance() -> None:
    """Render classification metrics, CV summary, global SHAP plots, CLV, and MLflow runs."""
    artifact, _ = get_active_artifact()
    summary = artifact.get("training_summary", {})
    render_hero_banner(artifact)

    st.subheader("Model Evaluation & Governance")
    st.caption("Holdout classification metrics, cross-validation, global SHAP feature importance, and MLflow run history.")

    st.markdown("##### Holdout Evaluation Metrics")
    render_kpi_grid(
        [
            {"label": "Accuracy", "value": format_percent(summary.get("accuracy")), "subtext": "Holdout score"},
            {"label": "ROC-AUC", "value": format_percent(summary.get("roc_auc")), "subtext": "Discrimination power"},
            {"label": "Precision", "value": format_percent(summary.get("precision")), "subtext": "Positive accuracy"},
            {"label": "Recall", "value": format_percent(summary.get("recall")), "subtext": "Sensitivity"},
            {"label": "F1-Score", "value": format_percent(summary.get("f1_score")), "subtext": "Harmonic mean"},
            {"label": "Avg Precision", "value": format_percent(summary.get("average_precision")), "subtext": "PR curve AUC"},
        ],
        compact=True,
    )

    if summary.get("evaluation_note"):
        st.caption(str(summary["evaluation_note"]))

    if summary.get("is_low_confidence"):
        st.warning("This dataset has a sparse positive repeat rate. Consider training with a longer horizon.")

    st.markdown("---")
    st.markdown("##### Stratified Cross-Validation")
    if "cv" in summary and summary["cv"].get("fold_metrics"):
        cv = summary["cv"]
        cv_df = pd.DataFrame(cv["fold_metrics"]).rename(
            columns={
                "fold": "Fold",
                "accuracy": "Accuracy",
                "precision": "Precision",
                "recall": "Recall",
                "f1_score": "F1",
                "roc_auc": "ROC-AUC",
                "average_precision": "Avg Precision",
            }
        )
        st.dataframe(cv_df, use_container_width=True, hide_index=True)

        mean_s = {k: f"{v:.4f}" for k, v in cv.get("mean", {}).items() if v is not None}
        std_s = {k: f"+/-{v:.4f}" for k, v in cv.get("std", {}).items() if v is not None}
        if mean_s:
            agg_df = pd.DataFrame([mean_s, std_s], index=["Fold Mean", "Fold Std"])
            st.dataframe(agg_df, use_container_width=True)
    else:
        st.info(
            "Cross-validation was skipped (`0` folds) for the active artifact. "
            "Set Cross-Validation Folds > 1 in the sidebar and click Train / Update Model to generate fold metrics."
        )

    st.markdown("---")
    st.markdown("##### Global Feature Importance (SHAP)")
    shap_data = artifact.get("shap")
    if shap_data and shap_data.get("error"):
        st.warning(f"SHAP explanation computation encountered an issue: {shap_data['error']}")
    elif shap_data:
        bar_path = shap_data.get("bar_plot_path")
        summary_path = shap_data.get("summary_plot_path")
        bar_exists = bool(bar_path and Path(bar_path).exists())
        summary_exists = bool(summary_path and Path(summary_path).exists())
        imp_df_raw = shap_data.get("importance_df")
        has_imp_df = isinstance(imp_df_raw, pd.DataFrame) and not imp_df_raw.empty

        sh_left, sh_right = st.columns(2)
        with sh_left:
            if has_imp_df:
                imp_df = imp_df_raw.head(12).sort_values("Mean_Abs_SHAP", ascending=True)
                fig_imp = px.bar(
                    imp_df,
                    x="Mean_Abs_SHAP",
                    y="Feature",
                    orientation="h",
                    labels={"Feature": "", "Mean_Abs_SHAP": "Mean |SHAP|"},
                    color="Mean_Abs_SHAP",
                    color_continuous_scale=["#38bdf8", "#6366f1", "#4338ca"],
                )
                render_plotly_chart(
                    fig_imp,
                    "Global Feature Importance (Mean |SHAP|)",
                    show_legend=False,
                    height=380,
                    nticks_x=4,
                )
            elif bar_exists:
                st.image(str(bar_path), caption="Global Feature Importance (Mean |SHAP|)", use_container_width=True)
        with sh_right:
            if summary_exists:
                st.image(str(summary_path), caption="SHAP Beeswarm Distribution Plot", use_container_width=True)
    else:
        st.info("No global SHAP data is present in the active artifact.")

    if artifact.get("clv_summary"):
        st.markdown("---")
        st.markdown("##### Forward Spend Regressor (CLV)")
        clv_s = artifact["clv_summary"]
        clv_algo = str(clv_s.get("model_type", "Regressor")).split("(")[-1].replace(")", "")
        render_kpi_grid(
            [
                {"label": "CLV Algorithm", "value": clv_algo, "subtext": f"{clv_s.get('training_samples', 0):,} train rows"},
                {"label": "Mean Absolute Error", "value": format_currency(clv_s.get("mae")), "subtext": "Holdout MAE"},
                {"label": "Root Mean Sq Error", "value": format_currency(clv_s.get("rmse")), "subtext": "Holdout RMSE"},
                {"label": "R-Squared Score", "value": f"{clv_s.get('r2_score', 0.0):.4f}", "subtext": "Explained variance"},
            ]
        )

    st.markdown("---")
    st.markdown("##### Experiment Run History (MLflow)")
    runs = get_cached_mlflow_runs()
    if not runs.empty:
        col_map = {
            "tags.mlflow.runName": "Run Name",
            "params.model_key": "Model",
            "params.horizon_days": "Horizon (Days)",
            "metrics.accuracy": "Accuracy",
            "metrics.f1_score": "F1 Score",
            "metrics.roc_auc": "ROC-AUC",
            "metrics.clv_mae": "CLV MAE ($)",
            "start_time": "Started",
        }
        keep_cols = [c for c in col_map if c in runs.columns]
        display_runs = runs[keep_cols].copy()
        if "start_time" in display_runs.columns:
            display_runs = display_runs.sort_values("start_time", ascending=False)
        display_runs = display_runs.rename(columns=col_map).head(15)
        st.dataframe(display_runs, use_container_width=True, hide_index=True)
    else:
        st.info("No MLflow experiment runs logged yet. Retrain a model from the sidebar to record a run.")


# ============================================================================
# PAGE 7: DATA QUALITY
# ============================================================================
def page_data_quality() -> None:
    """Render real dataset ingestion audit and Parquet storage inspection."""
    artifact, _ = get_active_artifact()
    transactions = artifact["transactions"]
    quality = artifact.get("quality", {})
    render_hero_banner(artifact)

    st.subheader("Data Ingestion Audit")
    st.caption("Schema validation summary, date coverage, and processed Parquet cache status.")

    with st.spinner("Auditing dataset quality and storage status..."):
        date_start = str(quality.get("date_start", "N/A"))
        date_end = str(quality.get("date_end", "N/A"))
        date_span = f"{date_start} – {date_end}"

        render_kpi_grid(
            [
                {
                    "label": "Source Input Records",
                    "value": f"{int(quality.get('input_rows', len(transactions))):,}",
                    "subtext": "Raw CSV rows read",
                },
                {
                    "label": "Valid Source Records",
                    "value": f"{int(quality.get('valid_rows', len(transactions))):,}",
                    "subtext": f"Active sample: {len(transactions):,} rows",
                },
                {
                    "label": "Sanitized / Dropped",
                    "value": f"{int(quality.get('dropped_rows', 0)):,}",
                    "subtext": "Excluded invalid records",
                },
                {
                    "label": "Date Range Span",
                    "value": date_span,
                    "subtext": "Chronological span",
                    "wrap_value": True,
                    "muted_subtext": True,
                },
            ]
        )

        parquet_files = (
            sorted(PROCESSED_DIR.glob("*.parquet"), key=lambda p: p.stat().st_mtime, reverse=True)
            if PROCESSED_DIR.exists()
            else []
        )
        cache_exists = len(parquet_files) > 0
        latest_cache = parquet_files[0] if cache_exists else None
        cache_size_mb = (latest_cache.stat().st_size / (1024 * 1024)) if latest_cache else 0.0
        cache_label = html.escape(latest_cache.name) if latest_cache else "None"

        raw_csv_size_mb = (DEFAULT_DATASET.stat().st_size / (1024 * 1024)) if DEFAULT_DATASET.exists() else None
        raw_csv_text = f"{raw_csv_size_mb:.1f} MB ({html.escape(DEFAULT_DATASET.name)})" if raw_csv_size_mb is not None else "Not present locally"

        st.markdown(
            f"""
            <div class="ui-card">
                <h4 style="margin-top:0; margin-bottom:0.4rem;">Storage & Parquet Cache Status</h4>
                <p style="font-size:0.85rem; color:#8892b0; margin-bottom:0.85rem;">
                    Processed transaction datasets are cached in Apache Parquet format under <code>data/processed/</code>.
                </p>
                <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(210px, 1fr)); gap:12px; font-size:0.85rem;">
                    <div><b>Cache Status:</b> {'Active' if cache_exists else 'Not Cached'}</div>
                    <div><b>Cached Artifact:</b> {cache_label}</div>
                    <div><b>Parquet Footprint:</b> {cache_size_mb:.1f} MB</div>
                    <div><b>Source CSV File:</b> {raw_csv_text}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ============================================================================
# APPLICATION ROUTER ENTRYPOINT
# ============================================================================
def main() -> None:
    """Configure page layout, validate routes, and dispatch active page."""
    st.set_page_config(
        page_title="Customer Intelligence Platform",
        page_icon=":material/analytics:",
        layout="wide",
        initial_sidebar_state="auto",
    )
    inject_custom_css()

    invalid_route, redirect_path = detect_invalid_route()
    if invalid_route is not None:
        render_404_page(invalid_route)
        return

    render_sidebar()

    page_callables = {
        "": page_dashboard,
        "customer-profile": page_customer_profile,
        "batch-scoring": page_batch_scoring,
        "segmentation": page_segmentation,
        "market-basket": page_market_basket,
        "model-governance": page_model_governance,
        "data-quality": page_data_quality,
    }

    pages = [
        st.Page(
            page_callables[r["path"]],
            title=r["title"],
            icon=r["icon"],
            url_path=r["path"] if r["path"] else None,
            default=(r["path"] == ""),
        )
        for r in ROUTES
    ]
    pages_by_path = {r["path"]: p for r, p in zip(ROUTES, pages, strict=True)}

    pg = st.navigation(pages, position="top")

    if redirect_path is not None and redirect_path in pages_by_path:
        st.query_params.clear()
        st.switch_page(pages_by_path[redirect_path])

    try:
        pg.run()
    except Exception as error:
        st.error(f"An unexpected error occurred while rendering this page: {error}")


if __name__ == "__main__":
    main()
