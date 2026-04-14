"""
DataForge - Professional Data Cleaning App
Built with Streamlit for a clean, production-ready experience.
"""

import streamlit as st
import pandas as pd
import numpy as np
import io
import json
from datetime import datetime

from cleaner import DataCleaner, CleaningOptions
from pdf_parser import extract_pdf_data
from reporter import generate_report
import charts

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DataForge · Data Cleaner",
    page_icon="🔧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;500;600;700&display=swap');

/* Global */
html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
}

/* Hide default Streamlit branding */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

/* Root variables */
:root {
    --primary: #0066FF;
    --primary-dark: #0047b3;
    --accent: #00D4AA;
    --danger: #FF4757;
    --warning: #FFA502;
    --bg: #0D0F1A;
    --surface: #151726;
    --surface2: #1E2135;
    --border: #2A2D45;
    --text: #E8EAFF;
    --text-muted: #7B80A8;
    --success: #2ED573;
    --mono: 'IBM Plex Mono', monospace;
}

/* Main container background */
.stApp {
    background: #0D0F1A;
}

.main .block-container {
    padding: 1.5rem 2rem;
    max-width: 1400px;
}

/* ── Header ── */
.forge-header {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 1rem 0 1.5rem 0;
    border-bottom: 1px solid #2A2D45;
    margin-bottom: 1.5rem;
}

.forge-logo {
    font-size: 1.8rem;
    font-weight: 700;
    color: #0066FF;
    font-family: 'IBM Plex Mono', monospace;
    letter-spacing: -1px;
}

.forge-tagline {
    font-size: 0.8rem;
    color: #7B80A8;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-top: 2px;
}

/* ── Upload area ── */
.upload-zone {
    background: linear-gradient(135deg, #151726 0%, #1a1d30 100%);
    border: 2px dashed #2A2D45;
    border-radius: 12px;
    padding: 2.5rem;
    text-align: center;
    transition: border-color 0.2s;
}

.upload-zone:hover {
    border-color: #0066FF;
}

/* ── Stat cards ── */
.stat-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
    gap: 12px;
    margin: 1rem 0;
}

.stat-card {
    background: #1E2135;
    border: 1px solid #2A2D45;
    border-radius: 10px;
    padding: 1rem;
    text-align: center;
}

.stat-value {
    font-size: 1.6rem;
    font-weight: 700;
    color: #E8EAFF;
    font-family: 'IBM Plex Mono', monospace;
}

.stat-label {
    font-size: 0.72rem;
    color: #7B80A8;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-top: 4px;
}

.stat-card.good .stat-value  { color: #2ED573; }
.stat-card.warn .stat-value  { color: #FFA502; }
.stat-card.danger .stat-value { color: #FF4757; }
.stat-card.blue .stat-value  { color: #0066FF; }

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: #151726;
    border-radius: 8px;
    padding: 4px;
    gap: 4px;
    border: 1px solid #2A2D45;
}

.stTabs [data-baseweb="tab"] {
    background: transparent;
    border-radius: 6px;
    color: #7B80A8;
    font-weight: 500;
    font-size: 0.85rem;
    padding: 8px 18px;
    border: none;
}

.stTabs [aria-selected="true"] {
    background: #0066FF !important;
    color: white !important;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: #151726;
    border-right: 1px solid #2A2D45;
}

section[data-testid="stSidebar"] .block-container {
    padding: 1rem;
}

/* ── Buttons ── */
.stButton > button {
    background: #0066FF;
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    font-size: 0.9rem;
    padding: 0.6rem 1.5rem;
    transition: background 0.2s, transform 0.1s;
    width: 100%;
}

.stButton > button:hover {
    background: #0047b3;
    transform: translateY(-1px);
}

.stButton > button:active {
    transform: translateY(0);
}

/* ── Data tables ── */
.stDataFrame {
    border: 1px solid #2A2D45;
    border-radius: 8px;
    overflow: hidden;
}

/* ── Progress bar ── */
.stProgress > div > div {
    background: linear-gradient(90deg, #0066FF, #00D4AA);
    border-radius: 4px;
}

/* ── Info / Warning boxes ── */
.stAlert {
    border-radius: 8px;
    border: none;
}

/* ── Selectbox / Checkbox ── */
.stSelectbox label, .stCheckbox label, .stMultiSelect label {
    color: #A0A5C8;
    font-size: 0.83rem;
}

/* ── Divider ── */
hr {
    border-color: #2A2D45;
    margin: 0.8rem 0;
}

/* ── Quality badge ── */
.quality-badge {
    display: inline-block;
    padding: 4px 14px;
    border-radius: 20px;
    font-size: 0.8rem;
    font-weight: 700;
    font-family: 'IBM Plex Mono', monospace;
    letter-spacing: 1px;
}

.quality-excellent { background: rgba(46,213,115,0.15); color: #2ED573; border: 1px solid rgba(46,213,115,0.3); }
.quality-good      { background: rgba(0,102,255,0.15);  color: #5599ff; border: 1px solid rgba(0,102,255,0.3); }
.quality-fair      { background: rgba(255,165,2,0.15);  color: #FFA502; border: 1px solid rgba(255,165,2,0.3); }
.quality-poor      { background: rgba(255,71,87,0.15);  color: #FF4757; border: 1px solid rgba(255,71,87,0.3); }

/* ── Report text ── */
.report-block {
    background: #1E2135;
    border: 1px solid #2A2D45;
    border-radius: 10px;
    padding: 1.5rem;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.8rem;
    color: #B0B8E8;
    line-height: 1.7;
    white-space: pre-wrap;
    max-height: 500px;
    overflow-y: auto;
}

/* ── Pipeline steps ── */
.pipeline-step {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 8px 12px;
    background: #1E2135;
    border-left: 3px solid #0066FF;
    border-radius: 0 8px 8px 0;
    margin: 6px 0;
    font-size: 0.82rem;
    color: #A0A5C8;
    font-family: 'IBM Plex Mono', monospace;
}

.pipeline-step.done {
    border-left-color: #2ED573;
    color: #2ED573;
}

/* ── Change list ── */
.change-item {
    padding: 6px 10px;
    border-radius: 6px;
    font-size: 0.82rem;
    margin: 4px 0;
    background: rgba(0,212,170,0.07);
    color: #A0A5C8;
    border-left: 2px solid #00D4AA;
}

.change-item.warning {
    background: rgba(255,165,2,0.07);
    border-left-color: #FFA502;
    color: #FFA502;
}

.section-label {
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 2px;
    color: #7B80A8;
    margin: 1rem 0 0.4rem 0;
}
</style>
""", unsafe_allow_html=True)


# ── Session state init ──────────────────────────────────────────────────────────
def init_state():
    defaults = {
        "original_df": None,
        "cleaned_df": None,
        "cleaning_log": [],
        "quality_score": None,
        "file_name": None,
        "file_type": None,
        "pdf_warnings": [],
        "run_complete": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()


# ── Helpers ────────────────────────────────────────────────────────────────────
def compute_stats(df: pd.DataFrame) -> dict:
    total_cells = df.shape[0] * df.shape[1]
    missing = int(df.isnull().sum().sum())
    duplicates = int(df.duplicated().sum())
    completeness = round((1 - missing / total_cells) * 100, 1) if total_cells else 100.0
    return {
        "rows": df.shape[0],
        "cols": df.shape[1],
        "missing": missing,
        "duplicates": duplicates,
        "completeness": completeness,
        "dtypes": df.dtypes.value_counts().to_dict(),
    }


def quality_label(score: float) -> tuple[str, str]:
    if score >= 90:
        return "EXCELLENT", "quality-excellent"
    if score >= 75:
        return "GOOD", "quality-good"
    if score >= 55:
        return "FAIR", "quality-fair"
    return "POOR", "quality-poor"


def stat_card(value, label, cls=""):
    return f"""
    <div class="stat-card {cls}">
        <div class="stat-value">{value}</div>
        <div class="stat-label">{label}</div>
    </div>"""


def render_stats(stats: dict, prefix=""):
    comp = stats["completeness"]
    missing_cls = "good" if comp > 90 else "warn" if comp > 70 else "danger"
    dup_cls = "good" if stats["duplicates"] == 0 else "warn"

    cards = (
        stat_card(f"{stats['rows']:,}", "Rows", "blue")
        + stat_card(f"{stats['cols']}", "Columns", "blue")
        + stat_card(f"{stats['missing']:,}", "Missing", missing_cls)
        + stat_card(f"{stats['duplicates']:,}", "Duplicates", dup_cls)
        + stat_card(f"{comp}%", "Complete", "good" if comp > 90 else "warn")
    )
    st.markdown(f'<div class="stat-grid">{cards}</div>', unsafe_allow_html=True)


# ── Sidebar: Cleaning Options ──────────────────────────────────────────────────
def sidebar_options() -> CleaningOptions:
    st.sidebar.markdown("## 🔧 Cleaning Options")
    st.sidebar.markdown("---")

    opts = CleaningOptions()

    st.sidebar.markdown('<div class="section-label">Structure</div>', unsafe_allow_html=True)
    opts.drop_empty_rows    = st.sidebar.checkbox("Drop empty rows",    value=True)
    opts.drop_empty_cols    = st.sidebar.checkbox("Drop empty columns", value=True)
    opts.standardize_names  = st.sidebar.checkbox("Standardize column names (snake_case)", value=True)
    opts.remove_duplicates  = st.sidebar.checkbox("Remove duplicate rows", value=True)

    st.sidebar.markdown('<div class="section-label">Text Cleaning</div>', unsafe_allow_html=True)
    opts.trim_spaces = st.sidebar.checkbox("Trim whitespace in text fields", value=True)
    opts.normalize_case = st.sidebar.selectbox(
        "Normalize text case",
        ["none", "lower", "upper", "title"],
        index=0,
        help="Applied to string columns only. 'none' preserves original case.",
    )
    opts.remove_emojis = st.sidebar.checkbox(
        "Remove emojis",
        value=False,
        help="Disable to preserve emoji signals for sentiment analysis tasks.",
    )
    opts.remove_punctuation = st.sidebar.checkbox(
        "Remove punctuation",
        value=False,
        help="Useful for text vectorization; disable to keep stylistic punctuation context.",
    )
    opts.remove_stopwords = st.sidebar.checkbox(
        "Remove English stopwords",
        value=False,
        help="Removes common fillers like 'the', 'is', and 'and' from text fields.",
    )
    opts.lemmatize_text = st.sidebar.checkbox(
        "Lemmatize words (verb-focused)",
        value=False,
        help="Normalizes verbs to base form (e.g., running/ran -> run) when NLTK is available.",
    )

    st.sidebar.markdown('<div class="section-label">Email & URL</div>', unsafe_allow_html=True)
    opts.normalize_urls = st.sidebar.checkbox(
        "Normalize URLs (remove http/https/www)",
        value=True,
        help="Keeps domains/paths but strips protocol and leading www.",
    )
    opts.split_email_features = st.sidebar.checkbox(
        "Create email username/domain columns",
        value=False,
        help="Adds engineered features without altering original email values.",
    )

    st.sidebar.markdown('<div class="section-label">Type Inference</div>', unsafe_allow_html=True)
    opts.convert_booleans  = st.sidebar.checkbox("Convert yes/no/true/false → boolean", value=True)
    opts.infer_numeric     = st.sidebar.checkbox("Auto-convert to numeric", value=True)
    opts.infer_datetime    = st.sidebar.checkbox("Auto-convert to datetime", value=True)

    st.sidebar.markdown('<div class="section-label">Missing Values</div>', unsafe_allow_html=True)
    opts.missing_strategy = st.sidebar.selectbox(
        "Missing value strategy",
        ["drop_rows", "fill_mean", "fill_median", "fill_zero", "fill_mode", "fill_unknown", "none"],
        index=6,
        format_func=lambda x: {
            "drop_rows": "Drop rows with missing",
            "fill_mean": "Fill with mean",
            "fill_median": "Fill with median",
            "fill_zero": "Fill with zero",
            "fill_mode": "Fill with mode",
            "fill_unknown": 'Fill with "unknown"',
            "none": "Leave as-is",
        }[x],
    )
    opts.sparse_col_threshold = st.sidebar.slider(
        "Drop columns with more than X% missing",
        min_value=0, max_value=100, value=80,
        help="Set to 100 to disable sparse column removal.",
    )

    st.sidebar.markdown('<div class="section-label">Outliers</div>', unsafe_allow_html=True)
    opts.outlier_method = st.sidebar.selectbox(
        "Outlier handling",
        ["none", "clip", "remove"],
        format_func=lambda x: {"none": "Do nothing", "clip": "Clip to IQR bounds", "remove": "Remove outlier rows"}[x],
    )

    st.sidebar.markdown("---")

    # Manual column removal
    if st.session_state.original_df is not None:
        all_cols = list(st.session_state.original_df.columns)
        st.sidebar.markdown('<div class="section-label">Manual Column Removal</div>', unsafe_allow_html=True)
        opts.drop_columns = st.sidebar.multiselect(
            "Select columns to remove",
            options=all_cols,
            default=[],
            help="These columns will always be removed regardless of other settings.",
        )
    else:
        opts.drop_columns = []

    return opts


# ── Main UI ────────────────────────────────────────────────────────────────────
def main():
    # Header
    st.markdown("""
    <div class="forge-header">
        <div>
            <div class="forge-logo">⚙ DataForge</div>
            <div class="forge-tagline">Professional Data Cleaning Pipeline</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    opts = sidebar_options()

    # ── Step 1: Upload ─────────────────────────────────────────────────────────
    st.markdown("### 📂 Upload Your Data")

    uploaded = st.file_uploader(
        "Drag & drop or click to upload a CSV or PDF file",
        type=["csv", "pdf"],
        help="CSV files are loaded directly. PDF files will have tables extracted automatically.",
        label_visibility="collapsed",
    )

    if uploaded is not None:
        if uploaded.name != st.session_state.file_name:
            # Reset state on new file
            st.session_state.run_complete = False
            st.session_state.cleaned_df = None
            st.session_state.cleaning_log = []
            st.session_state.file_name = uploaded.name
            st.session_state.pdf_warnings = []

            with st.spinner("Reading file…"):
                try:
                    ext = uploaded.name.rsplit(".", 1)[-1].lower()
                    st.session_state.file_type = ext

                    if ext == "csv":
                        # Try multiple encodings
                        for enc in ["utf-8", "latin-1", "cp1252"]:
                            try:
                                df = pd.read_csv(io.BytesIO(uploaded.read()), encoding=enc)
                                uploaded.seek(0)
                                break
                            except UnicodeDecodeError:
                                uploaded.seek(0)
                                continue
                        if df.empty:
                            st.error("The CSV file appears to be empty.")
                            st.stop()
                        st.session_state.original_df = df

                    elif ext == "pdf":
                        pdf_bytes = uploaded.read()
                        df, warnings = extract_pdf_data(pdf_bytes)
                        st.session_state.pdf_warnings = warnings
                        if df is None or df.empty:
                            st.error("Could not extract any tabular data from the PDF. "
                                     "Try uploading a CSV instead, or ensure the PDF contains tables.")
                            st.stop()
                        st.session_state.original_df = df

                except Exception as e:
                    st.error(f"Failed to read file: {e}")
                    st.stop()

    # ── Preview & Clean ────────────────────────────────────────────────────────
    if st.session_state.original_df is not None:
        df_orig = st.session_state.original_df
        orig_stats = compute_stats(df_orig)

        if st.session_state.pdf_warnings:
            for w in st.session_state.pdf_warnings:
                st.warning(w)

        st.markdown("---")

        # Tabs
        tab_orig, tab_clean, tab_report, tab_charts = st.tabs([
            "📋 Original Data",
            "✨ Cleaned Data",
            "📄 Quality Report",
            "📊 Charts",
        ])

        # ── Tab 1: Original ────────────────────────────────────────────────────
        with tab_orig:
            st.markdown("#### Original Dataset")
            render_stats(orig_stats)

            # dtype breakdown
            dtype_info = {str(k): int(v) for k, v in orig_stats["dtypes"].items()}
            col1, col2 = st.columns([3, 1])
            with col1:
                st.dataframe(df_orig.head(200), use_container_width=True, height=350)
            with col2:
                st.markdown("**Column Types**")
                for dt, cnt in dtype_info.items():
                    st.markdown(f"`{dt}` — **{cnt}** col{'s' if cnt>1 else ''}")

                st.markdown("**Missing per column**")
                miss = df_orig.isnull().sum()
                miss = miss[miss > 0].sort_values(ascending=False).head(10)
                if miss.empty:
                    st.success("No missing values! 🎉")
                else:
                    for col, cnt in miss.items():
                        pct = round(cnt / len(df_orig) * 100, 1)
                        st.markdown(f"`{col}`: {cnt} ({pct}%)")

            # Run button
            st.markdown("---")
            if st.button("🚀  Run Deep Clean", use_container_width=True):
                run_pipeline(df_orig, opts)

        # ── Tab 2: Cleaned ─────────────────────────────────────────────────────
        with tab_clean:
            if not st.session_state.run_complete:
                st.info("Upload a file and click **Run Deep Clean** to see results here.")
            else:
                df_clean = st.session_state.cleaned_df
                clean_stats = compute_stats(df_clean)
                score = st.session_state.quality_score

                label, cls = quality_label(score)
                st.markdown(
                    f"#### Cleaned Dataset &nbsp; "
                    f'<span class="quality-badge {cls}">{label} · {score:.0f}/100</span>',
                    unsafe_allow_html=True,
                )
                render_stats(clean_stats)

                # Before / after comparison
                c1, c2, c3, c4 = st.columns(4)
                with c1:
                    delta = clean_stats["rows"] - orig_stats["rows"]
                    st.metric("Rows", clean_stats["rows"], delta=delta,
                              delta_color="inverse" if delta < 0 else "off")
                with c2:
                    delta = clean_stats["cols"] - orig_stats["cols"]
                    st.metric("Columns", clean_stats["cols"], delta=delta,
                              delta_color="inverse" if delta < 0 else "off")
                with c3:
                    delta = clean_stats["missing"] - orig_stats["missing"]
                    st.metric("Missing Values", clean_stats["missing"], delta=delta,
                              delta_color="inverse" if delta < 0 else "off")
                with c4:
                    delta = clean_stats["duplicates"] - orig_stats["duplicates"]
                    st.metric("Duplicates", clean_stats["duplicates"], delta=delta,
                              delta_color="inverse" if delta < 0 else "off")

                st.dataframe(df_clean.head(200), use_container_width=True, height=380)

                # Changes summary
                if st.session_state.cleaning_log:
                    st.markdown("**What changed:**")
                    for entry in st.session_state.cleaning_log:
                        cls_map = {"info": "", "warning": "warning"}
                        c = cls_map.get(entry.get("level", "info"), "")
                        st.markdown(
                            f'<div class="change-item {c}">▸ {entry["msg"]}</div>',
                            unsafe_allow_html=True,
                        )

                # Downloads
                st.markdown("---")
                st.markdown("#### ⬇️ Download")
                dl1, dl2, dl3 = st.columns(3)
                with dl1:
                    csv_bytes = df_clean.to_csv(index=False).encode()
                    st.download_button(
                        "📥 Download CSV",
                        data=csv_bytes,
                        file_name=f"cleaned_{st.session_state.file_name.rsplit('.',1)[0]}.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
                with dl2:
                    xlsx_buf = io.BytesIO()
                    with pd.ExcelWriter(xlsx_buf, engine="openpyxl") as writer:
                        df_clean.to_excel(writer, index=False, sheet_name="Cleaned Data")
                        df_orig.to_excel(writer, index=False, sheet_name="Original Data")
                    st.download_button(
                        "📥 Download Excel",
                        data=xlsx_buf.getvalue(),
                        file_name=f"cleaned_{st.session_state.file_name.rsplit('.',1)[0]}.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        use_container_width=True,
                    )
                with dl3:
                    report_txt = generate_report(
                        df_orig, df_clean,
                        st.session_state.cleaning_log,
                        score, opts,
                        st.session_state.file_name,
                    )
                    st.download_button(
                        "📥 Download Report",
                        data=report_txt.encode(),
                        file_name=f"report_{st.session_state.file_name.rsplit('.',1)[0]}.txt",
                        mime="text/plain",
                        use_container_width=True,
                    )

        # ── Tab 3: Report ──────────────────────────────────────────────────────
        with tab_report:
            if not st.session_state.run_complete:
                st.info("Run the pipeline first to generate a report.")
            else:
                report_txt = generate_report(
                    df_orig, st.session_state.cleaned_df,
                    st.session_state.cleaning_log,
                    st.session_state.quality_score, opts,
                    st.session_state.file_name,
                )
                st.markdown(
                    f'<div class="report-block">{report_txt}</div>',
                    unsafe_allow_html=True,
                )

        # ── Tab 4: Charts ──────────────────────────────────────────────────────
        with tab_charts:
            if not st.session_state.run_complete:
                st.info("Run the pipeline first to see charts.")
            else:
                charts.render_all(
                    df_orig,
                    st.session_state.cleaned_df,
                    st.session_state.cleaning_log,
                    orig_stats,
                    compute_stats(st.session_state.cleaned_df),
                )

    else:
        # Empty state
        st.markdown("""
        <div style="text-align:center; padding: 4rem 0; color: #7B80A8;">
            <div style="font-size: 4rem; margin-bottom: 1rem;">🗂️</div>
            <div style="font-size: 1.1rem; font-weight: 600; color: #A0A5C8;">No file uploaded yet</div>
            <div style="font-size: 0.85rem; margin-top: 0.5rem;">
                Upload a CSV or PDF above to get started
            </div>
        </div>
        """, unsafe_allow_html=True)


# ── Pipeline runner ────────────────────────────────────────────────────────────
def run_pipeline(df: pd.DataFrame, opts: CleaningOptions):
    steps = [
        "Parsing and validating input",
        "Normalizing column names",
        "Removing empty rows/columns",
        "Trimming text whitespace",
        "Normalizing text case",
        "Detecting URL / email fields",
        "Converting boolean-like values",
        "Inferring numeric types",
        "Inferring datetime types",
        "Handling missing values",
        "Removing sparse columns",
        "Removing duplicate rows",
        "Handling outliers",
        "Removing manually selected columns",
        "Final validation & scoring",
    ]

    progress = st.progress(0)
    status   = st.empty()

    log = []
    cleaner = DataCleaner(df.copy(), opts, log)

    for i, step_name in enumerate(steps):
        status.markdown(
            f'<div class="pipeline-step">⚙ {step_name}…</div>',
            unsafe_allow_html=True,
        )
        progress.progress((i + 1) / len(steps))
        cleaner.run_step(i)

    cleaned_df, score = cleaner.finalize()

    st.session_state.cleaned_df   = cleaned_df
    st.session_state.cleaning_log = log
    st.session_state.quality_score = score
    st.session_state.run_complete  = True

    progress.empty()
    status.markdown(
        '<div class="pipeline-step done">✓ Pipeline complete!</div>',
        unsafe_allow_html=True,
    )
    st.success(f"Deep clean complete! Quality score: **{score:.0f}/100**. Switch to the **Cleaned Data** tab.")


if __name__ == "__main__":
    main()
