"""
cleaner.py — Core data cleaning pipeline for DataForge.

Each cleaning step is isolated, safe, and explainable.
The pipeline runs in a fixed order but each step respects the user's options.
"""

import re
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import List


# ── Options dataclass ──────────────────────────────────────────────────────────
@dataclass
class CleaningOptions:
    drop_empty_rows: bool = True
    drop_empty_cols: bool = True
    standardize_names: bool = True
    trim_spaces: bool = True
    normalize_case: str = "none"           # none | lower | upper | title
    remove_emojis: bool = False
    remove_punctuation: bool = False
    remove_stopwords: bool = False
    lemmatize_text: bool = False
    split_email_features: bool = False
    normalize_urls: bool = True
    convert_booleans: bool = True
    infer_numeric: bool = True
    infer_datetime: bool = True
    missing_strategy: str = "none"         # drop_rows | fill_mean | fill_median | fill_zero | fill_mode | fill_unknown | none
    sparse_col_threshold: int = 80         # drop columns with >X% missing
    remove_duplicates: bool = True
    outlier_method: str = "none"           # none | clip | remove
    drop_columns: List[str] = field(default_factory=list)


# ── Regex helpers ──────────────────────────────────────────────────────────────
URL_RE   = re.compile(r'[a-zA-Z]+://\S+|www\.\S+', re.IGNORECASE)
EMAIL_RE = re.compile(r'^[\w._%+\-]+@[\w.\-]+\.[a-zA-Z]{2,}$')

# Broad unicode ranges for emoji and symbol-like pictographs.
EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001F5FF"
    "\U0001F600-\U0001F64F"
    "\U0001F680-\U0001F6FF"
    "\U0001F700-\U0001F77F"
    "\U0001F780-\U0001F7FF"
    "\U0001F800-\U0001F8FF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA00-\U0001FAFF"
    "\U00002700-\U000027BF"
    "\U00002600-\U000026FF"
    "]+",
    flags=re.UNICODE,
)

BOOL_MAP = {
    "true": True, "false": False,
    "yes": True,  "no": False,
    "y": True,    "n": False,
    "1": True,    "0": False,
    "on": True,   "off": False,
}

STOPWORDS_EN = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by", "can", "could",
    "did", "do", "does", "doing", "for", "from", "had", "has", "have", "having", "he", "her",
    "here", "hers", "herself", "him", "himself", "his", "i", "if", "in", "into", "is", "it",
    "its", "itself", "just", "me", "more", "most", "my", "myself", "no", "nor", "not", "of",
    "on", "once", "only", "or", "other", "our", "ours", "ourselves", "out", "over", "own", "s",
    "same", "she", "should", "so", "some", "such", "t", "than", "that", "the", "their", "theirs",
    "them", "themselves", "then", "there", "these", "they", "this", "those", "through", "to", "too",
    "under", "until", "up", "very", "was", "we", "were", "what", "when", "where", "which", "while",
    "who", "whom", "why", "will", "with", "you", "your", "yours", "yourself", "yourselves",
}


def _is_url_col(series: pd.Series) -> bool:
    """Heuristic: majority of non-null values look like URLs."""
    sample = series.dropna().astype(str).head(50)
    if sample.empty:
        return False
    hits = sample.apply(lambda v: bool(URL_RE.search(v))).sum()
    return hits / len(sample) > 0.5


def _is_email_col(series: pd.Series) -> bool:
    sample = series.dropna().astype(str).head(50)
    if sample.empty:
        return False
    hits = sample.apply(lambda v: bool(EMAIL_RE.match(_clean_email_value(v)))).sum()
    return hits / len(sample) > 0.5


def _to_snake(name: str) -> str:
    """Convert any column name to snake_case."""
    name = str(name).strip()
    name = re.sub(r'[\s\-\.]+', '_', name)
    name = re.sub(r'[^a-zA-Z0-9_]', '', name)
    name = re.sub(r'([a-z])([A-Z])', r'\1_\2', name)
    name = re.sub(r'_+', '_', name).strip('_').lower()
    return name or "col"


def _normalize_spaces(value: str) -> str:
    return re.sub(r'\s+', ' ', value).strip()


def _clean_text_value(value: str) -> str:
    return _normalize_spaces(str(value))


def _clean_email_value(value: str) -> str:
    """Normalize email-like text while preserving valid full addresses."""
    value = _normalize_spaces(str(value)).lower()
    value = value.replace('mailto:', '')
    value = re.sub(r'[<>"\'\(\)\[\],;]+', '', value)
    value = value.replace(' ', '')
    return value


def _clean_url_value(value: str, normalize_urls: bool = True) -> str:
    """Normalize URL-like text by removing protocol, www, and trailing punctuation."""
    value = _normalize_spaces(str(value)).lower()
    if normalize_urls:
        value = re.sub(r'^[a-zA-Z]+://', '', value)
        value = re.sub(r'^www\.', '', value)
    value = value.strip(' \t\r\n/.,;!?:')
    return value


def _get_verb_lemmatizer():
    """Load a WordNet verb lemmatizer. Returns None when unavailable."""
    try:
        import nltk
        from nltk.stem import WordNetLemmatizer

        try:
            nltk.data.find('corpora/wordnet')
        except LookupError:
            nltk.download('wordnet', quiet=True)
            nltk.download('omw-1.4', quiet=True)

        lemmatizer = WordNetLemmatizer()
        return lambda token: lemmatizer.lemmatize(token, pos='v')
    except Exception:
        return None


def _clean_text_with_options(
    value: str,
    remove_emojis: bool,
    remove_punctuation: bool,
    remove_stopwords: bool,
    lemmatize_text: bool,
    lemmatize_token=None,
) -> str:
    """Apply configurable NLP-safe text cleanup."""
    value = _clean_text_value(value)

    if remove_emojis:
        value = EMOJI_RE.sub('', value)

    if remove_punctuation:
        value = _strip_punctuation_keep_numeric_separators(value)

    if remove_stopwords or lemmatize_text:
        tokens = re.findall(r"\b\w+\b", value)
        cleaned_tokens = []
        for token in tokens:
            lowered = token.lower()
            if remove_stopwords and lowered in STOPWORDS_EN:
                continue
            if lemmatize_text:
                if lemmatize_token is not None:
                    lowered = lemmatize_token(lowered)
            cleaned_tokens.append(lowered)
        value = ' '.join(cleaned_tokens)

    return _normalize_spaces(value)


def _strip_punctuation_keep_numeric_separators(value: str) -> str:
    """Remove punctuation while preserving dots/commas between digits."""
    # Temporarily protect decimal/thousands separators like 150.00 or 1,250.50.
    protected = re.sub(r'(?<=\d)[\.,](?=\d)', 'NUMSEP', value)
    protected = re.sub(r'[^\w\s]', ' ', protected)
    protected = _normalize_spaces(protected)
    return protected.replace('NUMSEP', '.')


def _normalize_number_string(value: str) -> str:
    """Normalize locale-dependent numeric punctuation into a parseable canonical form."""
    value = str(value).strip()
    value = re.sub(r'[^0-9,\.\-]', '', value)
    if not value:
        return value

    has_dot = '.' in value
    has_comma = ',' in value

    if has_dot and has_comma:
        # Use the last separator as decimal marker; remove the other as thousands marker.
        if value.rfind('.') > value.rfind(','):
            value = value.replace(',', '')
        else:
            value = value.replace('.', '').replace(',', '.')
    elif has_comma:
        # Single comma with 1-2 trailing digits is likely decimal comma.
        if value.count(',') == 1 and len(value.split(',')[-1]) <= 2:
            value = value.replace(',', '.')
        else:
            value = value.replace(',', '')
    elif has_dot:
        # Multiple dots are likely grouped thousands separators with final decimal.
        if value.count('.') > 1:
            last = value.rfind('.')
            int_part = value[:last].replace('.', '')
            frac_part = value[last + 1:]
            value = f"{int_part}.{frac_part}" if frac_part else int_part

    return value


def _try_numeric(series: pd.Series) -> pd.Series | None:
    """Attempt numeric conversion. Returns None if confidence < 80%."""
    cleaned = series.astype(str).map(_normalize_number_string)
    converted = pd.to_numeric(cleaned, errors='coerce')
    non_null = series.notna().sum()
    if non_null == 0:
        return None
    confidence = converted.notna().sum() / max(non_null, 1)
    return converted if confidence >= 0.8 else None


def _try_datetime(series: pd.Series) -> pd.Series | None:
    """Attempt datetime conversion. Returns None if confidence < 80%."""
    try:
        converted = pd.to_datetime(series, infer_datetime_format=True, errors='coerce')
    except Exception:
        return None
    non_null = series.notna().sum()
    if non_null == 0:
        return None
    confidence = converted.notna().sum() / max(non_null, 1)
    return converted if confidence >= 0.8 else None


def _try_boolean(series: pd.Series) -> pd.Series | None:
    """Attempt boolean-like conversion."""
    lowered = series.astype(str).str.lower().str.strip()
    mapped = lowered.map(BOOL_MAP)
    non_null = series.notna().sum()
    if non_null == 0:
        return None
    confidence = mapped.notna().sum() / max(non_null, 1)
    return mapped if confidence >= 0.85 else None


def _clip_outliers_iqr(series: pd.Series) -> pd.Series:
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return series.clip(lower, upper)
# ── Cleaner class ──────────────────────────────────────────────────────────────
class DataCleaner:
    """
    Stateful cleaner that runs one pipeline step at a time.
    Steps are indexed 0–14 to match the UI progress display.
    """

    def __init__(self, df: pd.DataFrame, opts: CleaningOptions, log: list):
        self.df   = df.copy()
        self.opts = opts
        self.log  = log
        self._url_cols: set   = set()
        self._email_cols: set = set()
        self._email_feature_cols: set = set()
        self._original_shape  = df.shape
        self._lemmatizer = None
        self._lemmatizer_checked = False

    def _emit(self, msg: str, level: str = "info"):
        self.log.append({"msg": msg, "level": level})

    # ── Individual steps ────────────────────────────────────────────────────────
    def _step_0_validate(self):
        r, c = self.df.shape
        self._emit(f"Input validated: {r:,} rows × {c} columns.")

    def _step_1_normalize_names(self):
        if not self.opts.standardize_names:
            return
        old_names = list(self.df.columns)
        new_names = [_to_snake(n) for n in old_names]
        # Deduplicate
        seen, deduped = {}, []
        for n in new_names:
            if n in seen:
                seen[n] += 1
                deduped.append(f"{n}_{seen[n]}")
            else:
                seen[n] = 0
                deduped.append(n)
        changed = [(o, n) for o, n in zip(old_names, deduped) if o != n]
        self.df.columns = deduped
        if changed:
            self._emit(f"Renamed {len(changed)} column(s) to snake_case.")

    def _step_2_remove_empty(self):
        r0, c0 = self.df.shape
        if self.opts.drop_empty_rows:
            self.df.dropna(how='all', inplace=True)
        if self.opts.drop_empty_cols:
            self.df.dropna(axis=1, how='all', inplace=True)
        r1, c1 = self.df.shape
        if r0 != r1:
            self._emit(f"Dropped {r0 - r1} fully-empty row(s).")
        if c0 != c1:
            self._emit(f"Dropped {c0 - c1} fully-empty column(s).")

    def _step_3_trim_text(self):
        if not self.opts.trim_spaces:
            return
        if self.opts.lemmatize_text and not self._lemmatizer_checked:
            self._lemmatizer = _get_verb_lemmatizer()
            self._lemmatizer_checked = True
            if self._lemmatizer is None:
                self._emit(
                    "Lemmatization requested, but NLTK WordNet is unavailable. Text was cleaned without lemmatization.",
                    level="warning",
                )

        count = 0
        for col in self.df.select_dtypes(include="object").columns:
            before = self.df[col].copy()
            is_url_col = col in self._url_cols
            is_email_col = col in self._email_cols
            is_email_feature_col = col in self._email_feature_cols

            def _apply(v):
                if pd.isna(v):
                    return np.nan
                if is_url_col:
                    cleaned = _clean_url_value(v, normalize_urls=self.opts.normalize_urls)
                elif is_email_col:
                    cleaned = _clean_email_value(v)
                elif is_email_feature_col:
                    cleaned = _normalize_spaces(str(v)).lower()
                else:
                    cleaned = _clean_text_with_options(
                        v,
                        remove_emojis=self.opts.remove_emojis,
                        remove_punctuation=self.opts.remove_punctuation,
                        remove_stopwords=self.opts.remove_stopwords,
                        lemmatize_text=self.opts.lemmatize_text,
                        lemmatize_token=self._lemmatizer,
                    )
                return cleaned if cleaned else np.nan

            self.df[col] = self.df[col].apply(_apply)
            self.df[col] = self.df[col].replace({'nan': np.nan, 'None': np.nan, '': np.nan})
            if not before.equals(self.df[col]):
                count += 1
        if count:
            actions = ["normalized spaces"]
            if self.opts.remove_emojis:
                actions.append("removed emojis")
            if self.opts.remove_punctuation:
                actions.append("removed punctuation")
            if self.opts.remove_stopwords:
                actions.append("removed stopwords")
            if self.opts.lemmatize_text and self._lemmatizer is not None:
                actions.append("lemmatized words")
            self._emit(f"Cleaned {count} text column(s): " + ", ".join(actions) + ".")

    def _step_4_normalize_case(self):
        mode = self.opts.normalize_case
        if mode == "none":
            return
        skip = self._url_cols | self._email_cols | self._email_feature_cols
        count = 0
        for col in self.df.select_dtypes(include="object").columns:
            if col in skip:
                continue
            if mode == "lower":
                self.df[col] = self.df[col].str.lower()
            elif mode == "upper":
                self.df[col] = self.df[col].str.upper()
            elif mode == "title":
                self.df[col] = self.df[col].str.title()
            count += 1
        if count:
            self._emit(f"Normalized text case to '{mode}' in {count} column(s).")

    def _step_5_detect_url_email(self):
        for col in self.df.select_dtypes(include="object").columns:
            if _is_url_col(self.df[col]):
                self._url_cols.add(col)
                self.df[col] = self.df[col].apply(
                    lambda v: np.nan if pd.isna(v) else (_clean_url_value(v, normalize_urls=self.opts.normalize_urls) or np.nan)
                )
            elif _is_email_col(self.df[col]):
                self._email_cols.add(col)
                self.df[col] = self.df[col].apply(
                    lambda v: np.nan if pd.isna(v) else (_clean_email_value(v) or np.nan)
                )

                if self.opts.split_email_features:
                    user_col = f"{col}_username"
                    domain_col = f"{col}_domain"
                    parts = self.df[col].str.split('@', n=1, expand=True)
                    self.df[user_col] = parts[0]
                    self.df[domain_col] = parts[1]
                    self._email_feature_cols.update({user_col, domain_col})

                invalid_count = self.df[col].notna().sum() - self.df[col].apply(lambda v: bool(EMAIL_RE.match(str(v)))).sum()
                if invalid_count > 0:
                    self._emit(
                        f"Column '{col}' has {invalid_count} value(s) that are not valid email format.",
                        level="warning",
                    )
        if self._url_cols:
            if self.opts.normalize_urls:
                self._emit(
                    f"Detected {len(self._url_cols)} URL column(s) — removed protocol/www and normalized formatting."
                )
            else:
                self._emit(f"Detected {len(self._url_cols)} URL column(s) — preserved full URL format.")
        if self._email_cols:
            msg = f"Detected {len(self._email_cols)} email column(s) — normalized casing/spacing and preserved full addresses."
            if self.opts.split_email_features:
                msg += " Added username/domain feature columns."
            self._emit(msg)

    def _step_6_convert_booleans(self):
        if not self.opts.convert_booleans:
            return
        skip = self._url_cols | self._email_cols | self._email_feature_cols
        count = 0
        for col in self.df.select_dtypes(include="object").columns:
            if col in skip:
                continue
            result = _try_boolean(self.df[col])
            if result is not None:
                self.df[col] = result
                self._emit(f"Converted '{col}' to boolean.")
                count += 1

    def _step_7_infer_numeric(self):
        if not self.opts.infer_numeric:
            return
        skip = self._url_cols | self._email_cols | self._email_feature_cols
        count = 0
        for col in self.df.select_dtypes(include="object").columns:
            if col in skip:
                continue
            result = _try_numeric(self.df[col])
            if result is not None:
                self.df[col] = result
                self._emit(f"Converted '{col}' to numeric.")
                count += 1

    def _step_8_infer_datetime(self):
        if not self.opts.infer_datetime:
            return
        skip = self._url_cols | self._email_cols | self._email_feature_cols
        count = 0
        for col in self.df.select_dtypes(include="object").columns:
            if col in skip:
                continue
            result = _try_datetime(self.df[col])
            if result is not None:
                self.df[col] = result
                self._emit(f"Converted '{col}' to datetime.")
                count += 1

    def _step_9_missing_values(self):
        strategy = self.opts.missing_strategy
        if strategy == "none":
            return

        r0 = len(self.df)
        if strategy == "drop_rows":
            self.df.dropna(inplace=True)
            self._emit(f"Dropped {r0 - len(self.df)} row(s) with missing values.")
            return

        filled_cells = 0

        for col in self.df.columns:
            missing_before = int(self.df[col].isnull().sum())
            if missing_before == 0:
                continue
            dtype = self.df[col].dtype

            if strategy == "fill_mean" and pd.api.types.is_numeric_dtype(dtype):
                val = self.df[col].mean()
                self.df[col] = self.df[col].fillna(round(val, 4))

            elif strategy == "fill_median" and pd.api.types.is_numeric_dtype(dtype):
                val = self.df[col].median()
                self.df[col] = self.df[col].fillna(val)

            elif strategy == "fill_zero" and pd.api.types.is_numeric_dtype(dtype):
                self.df[col] = self.df[col].fillna(0)

            elif strategy == "fill_mode":
                mode_val = self.df[col].mode()
                if not mode_val.empty:
                    self.df[col] = self.df[col].fillna(mode_val[0])

            elif strategy == "fill_unknown" and (
                pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype)
            ):
                self.df[col] = self.df[col].fillna("unknown")

            missing_after = int(self.df[col].isnull().sum())
            filled_cells += max(missing_before - missing_after, 0)

        total_missing = int(self.df.isnull().sum().sum())
        self._emit(
            f"Applied '{strategy}' missing-value strategy. Filled {filled_cells:,} value(s). Remaining missing: {total_missing:,}."
        )

    def _step_10_sparse_cols(self):
        threshold = self.opts.sparse_col_threshold
        if threshold >= 100:
            return
        dropped = []
        for col in list(self.df.columns):
            pct_missing = self.df[col].isnull().sum() / max(len(self.df), 1) * 100
            if pct_missing > threshold:
                self.df.drop(columns=[col], inplace=True)
                dropped.append(col)
        if dropped:
            self._emit(
                f"Dropped {len(dropped)} sparse column(s) with >{threshold}% missing: "
                + ", ".join(dropped[:5]) + ("…" if len(dropped) > 5 else ""),
                level="warning",
            )

    def _step_11_duplicates(self):
        if not self.opts.remove_duplicates:
            return
        r0 = len(self.df)
        self.df.drop_duplicates(inplace=True)
        removed = r0 - len(self.df)
        if removed:
            self._emit(f"Removed {removed:,} duplicate row(s).")

    def _step_12_outliers(self):
        method = self.opts.outlier_method
        if method == "none":
            return
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        if not numeric_cols:
            return

        r0 = len(self.df)
        if method == "clip":
            for col in numeric_cols:
                self.df[col] = _clip_outliers_iqr(self.df[col])
            self._emit(f"Clipped outliers in {len(numeric_cols)} numeric column(s) using IQR.")

        elif method == "remove":
            mask = pd.Series([True] * len(self.df), index=self.df.index)
            for col in numeric_cols:
                q1 = self.df[col].quantile(0.25)
                q3 = self.df[col].quantile(0.75)
                iqr = q3 - q1
                mask &= (self.df[col] >= q1 - 1.5 * iqr) & (self.df[col] <= q3 + 1.5 * iqr)
            self.df = self.df[mask]
            removed = r0 - len(self.df)
            if removed:
                self._emit(f"Removed {removed:,} outlier row(s) using IQR method.", level="warning")

    def _step_13_drop_columns(self):
        to_drop = [c for c in self.opts.drop_columns if c in self.df.columns]
        if to_drop:
            self.df.drop(columns=to_drop, inplace=True)
            self._emit(f"Manually removed {len(to_drop)} column(s): " + ", ".join(to_drop), level="warning")

    def _step_14_validate_score(self):
        r, c = self.df.shape
        self._emit(f"Final dataset: {r:,} rows × {c} columns.")

    # ── Dispatch ────────────────────────────────────────────────────────────────
    _STEPS = [
        _step_0_validate,
        _step_1_normalize_names,
        _step_2_remove_empty,
        _step_5_detect_url_email,
        _step_3_trim_text,
        _step_4_normalize_case,
        _step_6_convert_booleans,
        _step_7_infer_numeric,
        _step_8_infer_datetime,
        _step_9_missing_values,
        _step_10_sparse_cols,
        _step_11_duplicates,
        _step_12_outliers,
        _step_13_drop_columns,
        _step_14_validate_score,
    ]

    def run_step(self, idx: int):
        if 0 <= idx < len(self._STEPS):
            self._STEPS[idx](self)

    def finalize(self) -> tuple[pd.DataFrame, float]:
        score = self._compute_quality_score()
        return self.df, score

    def _compute_quality_score(self) -> float:
        df = self.df
        if df.empty:
            return 0.0

        total_cells = df.shape[0] * df.shape[1]
        missing_pct = df.isnull().sum().sum() / max(total_cells, 1)
        dup_pct     = df.duplicated().sum() / max(len(df), 1)

        completeness_score = (1 - missing_pct) * 40
        uniqueness_score   = (1 - dup_pct)     * 20

        # Type diversity bonus
        n_numeric  = len(df.select_dtypes(include=[float, int]).columns)
        n_datetime = len(df.select_dtypes(include='datetime').columns)
        type_score = min((n_numeric + n_datetime) / max(df.shape[1], 1) * 20, 20)

        # Row retention score
        orig_rows = self._original_shape[0]
        ret_score = min(len(df) / max(orig_rows, 1) * 20, 20)

        return round(completeness_score + uniqueness_score + type_score + ret_score, 1)
