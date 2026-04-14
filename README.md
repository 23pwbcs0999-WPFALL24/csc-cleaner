# ⚙ DataForge — Professional Data Cleaning App

A **production-ready** data cleaning pipeline built with Python & Streamlit.

---

## 🚀 Quick Start

### 1. Clone / copy the project files
```
data_cleaner/
├── app.py          # Main Streamlit application
├── cleaner.py      # Core cleaning pipeline logic
├── pdf_parser.py   # PDF table extraction
├── charts.py       # Plotly visualizations
├── reporter.py     # Plain-text report generator
├── requirements.txt
└── README.md
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate        # macOS / Linux
# or
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the app
```bash
streamlit run app.py
```

The app opens automatically at **http://localhost:8501**

---

## 🧠 Architecture

| Layer | Technology | Why |
|---|---|---|
| UI / Framework | **Streamlit** | Rapid, clean Python-native web UI |
| Data engine | **pandas + numpy** | Industry-standard, fast, flexible |
| PDF extraction | **pdfplumber** (+ PyPDF2 fallback) | Best-in-class PDF table parsing |
| Charts | **Plotly** | Interactive, dark-mode-friendly |
| Excel export | **openpyxl** | Multi-sheet Excel support |

---

## ✨ Features

### Upload
- **CSV** — direct read, multi-encoding support (UTF-8, Latin-1, CP1252)
- **PDF** — table extraction via pdfplumber, text fallback, heuristic parsing

### Cleaning Pipeline (15 ordered steps)
1. Input validation
2. Column name normalization (snake_case)
3. Empty row/column removal
4. Whitespace trimming
5. Text case normalization
6. URL/email field detection & preservation
7. Boolean-like value conversion
8. Numeric type inference
9. Datetime type inference
10. Missing value handling (6 strategies)
11. Sparse column removal
12. Duplicate row removal
13. Outlier handling (clip / remove / ignore)
14. Manual column removal
15. Quality scoring

### Output
- Cleaned data preview with before/after comparison
- Quality score (0–100)
- Downloadable: **CSV**, **Excel** (original + cleaned sheets), **text report**
- Interactive charts: missing values, type distribution, completeness, distributions

---

## 📝 Notes

- The pipeline is **non-destructive**: original data is always preserved in session.
- Type inference only applies when confidence ≥ 80%.
- URL/email columns are automatically detected and never corrupted by case normalization or type conversion.
- All cleaning steps emit explanatory log messages visible in the UI and the downloadable report.
