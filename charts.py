"""
charts.py — Visualization charts for DataForge using Plotly.
All charts use a dark theme consistent with the app's aesthetic.
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st


# ── Color palette ──────────────────────────────────────────────────────────────
COLORS = {
    "primary":  "#0066FF",
    "accent":   "#00D4AA",
    "danger":   "#FF4757",
    "warning":  "#FFA502",
    "success":  "#2ED573",
    "muted":    "#7B80A8",
    "bg":       "#0D0F1A",
    "surface":  "#1E2135",
    "border":   "#2A2D45",
    "text":     "#E8EAFF",
}

LAYOUT_BASE = dict(
    paper_bgcolor=COLORS["surface"],
    plot_bgcolor=COLORS["surface"],
    font=dict(family="IBM Plex Mono, monospace", color=COLORS["text"], size=11),
    margin=dict(l=40, r=20, t=40, b=40),
    xaxis=dict(gridcolor=COLORS["border"], linecolor=COLORS["border"], zerolinecolor=COLORS["border"]),
    yaxis=dict(gridcolor=COLORS["border"], linecolor=COLORS["border"], zerolinecolor=COLORS["border"]),
)


def _apply_layout(fig, title=""):
    fig.update_layout(**LAYOUT_BASE, title=dict(text=title, font=dict(size=13, color=COLORS["text"])))
    return fig


# ── Chart 1: Missing values by column (before vs after) ───────────────────────
def chart_missing(df_orig: pd.DataFrame, df_clean: pd.DataFrame):
    miss_orig  = df_orig.isnull().sum().rename("Original")
    miss_clean = df_clean.reindex(columns=df_orig.columns).isnull().sum().rename("Cleaned")
    combined   = pd.concat([miss_orig, miss_clean], axis=1).fillna(0)
    combined   = combined[combined["Original"] > 0].sort_values("Original", ascending=True)

    if combined.empty:
        st.success("✅ No missing values detected in the original dataset!")
        return

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Before", y=combined.index, x=combined["Original"],
        orientation="h", marker_color=COLORS["danger"], opacity=0.8,
    ))
    fig.add_trace(go.Bar(
        name="After", y=combined.index, x=combined["Cleaned"],
        orientation="h", marker_color=COLORS["success"], opacity=0.9,
    ))
    fig.update_layout(
        **LAYOUT_BASE,
        title="Missing Values by Column — Before vs After",
        barmode="group",
        legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor=COLORS["border"]),
        height=max(300, len(combined) * 35 + 100),
    )
    st.plotly_chart(fig, use_container_width=True)


# ── Chart 2: Data type distribution (pie / donut) ─────────────────────────────
def chart_dtype_dist(df_orig: pd.DataFrame, df_clean: pd.DataFrame):
    def dtype_label(dtype):
        s = str(dtype)
        if "int" in s or "float" in s:
            return "Numeric"
        if "datetime" in s:
            return "Datetime"
        if "bool" in s:
            return "Boolean"
        return "Text"

    orig_labels  = [dtype_label(d) for d in df_orig.dtypes]
    clean_labels = [dtype_label(d) for d in df_clean.dtypes]

    from collections import Counter
    orig_counts  = Counter(orig_labels)
    clean_counts = Counter(clean_labels)

    all_types = sorted(set(orig_counts) | set(clean_counts))
    palette   = [COLORS["primary"], COLORS["accent"], COLORS["warning"], COLORS["success"], COLORS["danger"]]

    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{"type": "pie"}, {"type": "pie"}]],
        subplot_titles=["Original", "Cleaned"],
    )
    fig.add_trace(go.Pie(
        labels=list(orig_counts.keys()),
        values=list(orig_counts.values()),
        hole=0.5,
        marker_colors=palette,
        textfont_size=10,
    ), row=1, col=1)
    fig.add_trace(go.Pie(
        labels=list(clean_counts.keys()),
        values=list(clean_counts.values()),
        hole=0.5,
        marker_colors=palette,
        textfont_size=10,
    ), row=1, col=2)
    fig.update_layout(
        **LAYOUT_BASE,
        title="Column Data Type Distribution",
        height=320,
        showlegend=True,
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_annotations(font_size=11, font_color=COLORS["text"])
    st.plotly_chart(fig, use_container_width=True)


# ── Chart 3: Completeness comparison (gauge-style) ────────────────────────────
def chart_completeness(orig_stats: dict, clean_stats: dict):
    fig = go.Figure()

    for label, val, color in [
        ("Before", orig_stats["completeness"], COLORS["danger"]),
        ("After",  clean_stats["completeness"], COLORS["success"]),
    ]:
        fig.add_trace(go.Indicator(
            mode="gauge+number",
            value=val,
            title={"text": label, "font": {"size": 13, "color": COLORS["text"]}},
            number={"suffix": "%", "font": {"size": 20, "color": COLORS["text"]}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": COLORS["muted"]},
                "bar": {"color": color, "thickness": 0.3},
                "bgcolor": COLORS["border"],
                "threshold": {
                    "line": {"color": COLORS["accent"], "width": 2},
                    "thickness": 0.8,
                    "value": 90,
                },
                "steps": [
                    {"range": [0, 60],  "color": "rgba(255,71,87,0.1)"},
                    {"range": [60, 80], "color": "rgba(255,165,2,0.1)"},
                    {"range": [80, 100],"color": "rgba(46,213,115,0.1)"},
                ],
            },
        ))

    fig.update_layout(
        **LAYOUT_BASE,
        title="Dataset Completeness",
        grid={"rows": 1, "columns": 2, "pattern": "independent"},
        height=280,
    )
    st.plotly_chart(fig, use_container_width=True)


# ── Chart 4: Row & column counts before/after ─────────────────────────────────
def chart_shape_comparison(orig_stats: dict, clean_stats: dict):
    categories = ["Rows", "Columns", "Missing Values", "Duplicates"]
    before = [orig_stats["rows"], orig_stats["cols"], orig_stats["missing"], orig_stats["duplicates"]]
    after  = [clean_stats["rows"], clean_stats["cols"], clean_stats["missing"], clean_stats["duplicates"]]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Before", x=categories, y=before,
        marker_color=COLORS["primary"], opacity=0.75,
    ))
    fig.add_trace(go.Bar(
        name="After", x=categories, y=after,
        marker_color=COLORS["accent"], opacity=0.9,
    ))
    fig.update_layout(
        **LAYOUT_BASE,
        title="Dataset Shape — Before vs After",
        barmode="group",
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        height=320,
    )
    st.plotly_chart(fig, use_container_width=True)


# ── Chart 5: Numeric column distributions (box plots) ─────────────────────────
def chart_distributions(df_orig: pd.DataFrame, df_clean: pd.DataFrame):
    num_cols_orig  = df_orig.select_dtypes(include=[float, int]).columns.tolist()
    num_cols_clean = df_clean.select_dtypes(include=[float, int]).columns.tolist()
    common = [c for c in num_cols_orig if c in num_cols_clean][:8]

    if not common:
        st.info("No numeric columns to compare distributions for.")
        return

    fig = go.Figure()
    for col in common:
        fig.add_trace(go.Box(
            y=df_orig[col].dropna(), name=f"{col} (orig)",
            marker_color=COLORS["primary"], opacity=0.7,
            boxmean=True, showlegend=False,
        ))
        fig.add_trace(go.Box(
            y=df_clean[col].dropna(), name=f"{col} (clean)",
            marker_color=COLORS["accent"], opacity=0.9,
            boxmean=True, showlegend=False,
        ))

    fig.update_layout(
        **LAYOUT_BASE,
        title="Numeric Column Distributions — Original (blue) vs Cleaned (green)",
        height=400,
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)


# ── Chart 6: Pipeline change log bar chart ────────────────────────────────────
def chart_pipeline_log(log: list):
    if not log:
        return
    infos = sum(1 for e in log if e.get("level") != "warning")
    warns = sum(1 for e in log if e.get("level") == "warning")

    fig = go.Figure(go.Bar(
        x=["Info steps", "Warnings"],
        y=[infos, warns],
        marker_color=[COLORS["accent"], COLORS["warning"]],
        text=[infos, warns],
        textposition="outside",
    ))
    fig.update_layout(
        **LAYOUT_BASE,
        title="Pipeline Step Summary",
        height=280,
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)


# ── Master render ──────────────────────────────────────────────────────────────
def render_all(df_orig, df_clean, log, orig_stats, clean_stats):
    st.markdown("#### 📊 Visual Analysis")

    col1, col2 = st.columns(2)
    with col1:
        chart_completeness(orig_stats, clean_stats)
    with col2:
        chart_shape_comparison(orig_stats, clean_stats)

    chart_missing(df_orig, df_clean)

    col3, col4 = st.columns(2)
    with col3:
        chart_dtype_dist(df_orig, df_clean)
    with col4:
        chart_pipeline_log(log)

    chart_distributions(df_orig, df_clean)
