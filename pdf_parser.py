"""
pdf_parser.py — Extract tabular data from PDF files.

Strategy:
1. Try pdfplumber → extract tables (best for structured PDFs).
2. Fallback: extract raw text, attempt to heuristically parse into rows/columns.
3. If all fails, return empty DataFrame with warnings.
"""

import io
import re
import warnings
import numpy as np
import pandas as pd
from typing import Optional


def extract_pdf_data(pdf_bytes: bytes) -> tuple[Optional[pd.DataFrame], list[str]]:
    """
    Main entry point. Returns (DataFrame | None, list of warning strings).
    """
    msgs: list[str] = []

    # Try pdfplumber first
    try:
        import pdfplumber
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            all_tables = []
            for page in pdf.pages:
                tables = page.extract_tables()
                for t in tables:
                    all_tables.append(t)

            if all_tables:
                df = _tables_to_df(all_tables, msgs)
                if df is not None and not df.empty:
                    msgs.append(
                        f"ℹ️ Extracted {len(all_tables)} table(s) from PDF using pdfplumber."
                    )
                    return df, msgs

            # No tables — try raw text
            full_text = "\n".join(
                page.extract_text() or "" for page in pdf.pages
            ).strip()

        if full_text:
            msgs.append("⚠️ No tables detected in PDF. Attempting text-based extraction.")
            df = _text_to_df(full_text, msgs)
            return df, msgs

    except ImportError:
        msgs.append("⚠️ pdfplumber not installed. Trying PyPDF2 fallback.")

    # Fallback: PyPDF2
    try:
        import PyPDF2
        reader = PyPDF2.PdfReader(io.BytesIO(pdf_bytes))
        text_parts = []
        for page in reader.pages:
            t = page.extract_text()
            if t:
                text_parts.append(t)
        full_text = "\n".join(text_parts).strip()
        if full_text:
            msgs.append("⚠️ Used PyPDF2 for text extraction (table quality may be lower).")
            df = _text_to_df(full_text, msgs)
            return df, msgs
    except Exception as e:
        msgs.append(f"❌ PyPDF2 failed: {e}")

    msgs.append("❌ Could not extract any usable data from the PDF.")
    return None, msgs


def _tables_to_df(tables: list, msgs: list) -> Optional[pd.DataFrame]:
    """Merge extracted tables into a single DataFrame."""
    frames = []
    for table in tables:
        if not table or len(table) < 2:
            continue
        try:
            header = [str(h).strip() if h else f"col_{i}" for i, h in enumerate(table[0])]
            rows   = table[1:]
            df = pd.DataFrame(rows, columns=header)
            frames.append(df)
        except Exception:
            continue

    if not frames:
        return None

    # If all frames have same columns, concatenate; else return largest
    if len(set(tuple(f.columns) for f in frames)) == 1:
        result = pd.concat(frames, ignore_index=True)
    else:
        result = max(frames, key=len)
        if len(frames) > 1:
            msgs.append(
                f"⚠️ Found {len(frames)} tables with different structures. "
                "Using the largest one only."
            )

    return result


def _text_to_df(text: str, msgs: list) -> Optional[pd.DataFrame]:
    """
    Heuristic text → DataFrame.
    Handles: TSV, pipe-delimited, CSV-like, and whitespace-aligned columns.
    """
    lines = [l for l in text.splitlines() if l.strip()]

    if not lines:
        return None

    # Detect delimiter
    sample = lines[:min(20, len(lines))]
    delimiters = {'\t': 0, '|': 0, ',': 0, ';': 0}
    for ln in sample:
        for d in delimiters:
            delimiters[d] += ln.count(d)

    best_delim = max(delimiters, key=delimiters.get)
    max_count  = delimiters[best_delim]

    if max_count > len(sample) * 0.3:
        # Use detected delimiter
        rows = [re.split(re.escape(best_delim), ln) for ln in lines]
        rows = [[c.strip() for c in r] for r in rows]
        # Normalize row lengths
        ncols = max(len(r) for r in rows)
        rows  = [r + [''] * (ncols - len(r)) for r in rows]
        header = rows[0]
        data   = rows[1:]
    else:
        # Whitespace-split fallback
        msgs.append("⚠️ No clear delimiter found. Using whitespace splitting (may not be perfect).")
        rows   = [ln.split() for ln in lines]
        ncols  = max(len(r) for r in rows)
        rows   = [r + [''] * (ncols - len(r)) for r in rows]
        header = [f"col_{i+1}" for i in range(ncols)]
        data   = rows

    if not data:
        return None

    df = pd.DataFrame(data, columns=header)
    df.replace('', np.nan, inplace=True)
    # Drop fully-null columns/rows
    df.dropna(how='all', inplace=True)
    df.dropna(axis=1, how='all', inplace=True)

    return df if not df.empty else None
