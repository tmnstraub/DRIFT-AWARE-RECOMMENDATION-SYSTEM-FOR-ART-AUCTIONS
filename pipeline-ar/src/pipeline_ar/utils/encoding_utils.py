"""
Shared encoding helpers for TF-Keras model preprocessors.

Single source of truth for the categorical encoding / numeric scaling /
ID mapping helpers reused across `aaneumf_preprocessing`,
`multirec_preprocessing`, and `dssm_preprocessing`. Previously each
file had its own underscore-prefixed copy and DSSM imported them across
module boundaries via private API — see `tasks/audit_review.md` C1.

`resolve_attribute_columns` is intentionally NOT here: AANeuMF and
MultiRec resolve attributes differently (single `label_column` vs
plural `label_columns` + `relations`, plus `text_embedding_prefix`
handling), so each preprocessing file keeps its own.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Tuple

import numpy as np
import pandas as pd


def build_id_map(values: pd.Series) -> Dict[Any, int]:
    """Map distinct non-null values to 1-indexed integers (0 reserved for missing/unknown)."""
    unique = pd.unique(values.dropna())
    return {value: idx + 1 for idx, value in enumerate(unique)}


def dedupe_preserve_order(values: Iterable[str]) -> List[str]:
    """Return the input with duplicates removed, preserving first-occurrence order."""
    seen = set()
    output: List[str] = []
    for val in values:
        if val in seen:
            continue
        seen.add(val)
        output.append(val)
    return output


def resolve_categorical_columns(
    df: pd.DataFrame,
    all_cols: List[str],
    cfg: Dict[str, Any],
    encoders: Mapping[str, Any] | None,
) -> List[str]:
    """Pick the categorical subset of `all_cols`.

    Preference order: explicit `cfg["categorical_columns"]` if not "__AUTO__",
    else any `all_cols` member that already has a frozen encoder, else dtype
    inference (object / string).
    """
    cat_cfg = cfg.get("categorical_columns")
    if cat_cfg and cat_cfg != "__AUTO__":
        return [col for col in cat_cfg if col in all_cols]
    if encoders:
        return [col for col in all_cols if col in encoders]
    return [
        col
        for col in all_cols
        if df[col].dtype == object or str(df[col].dtype).startswith("string")
    ]


def fit_categorical_mappings(
    train_df: pd.DataFrame,
    categorical_cols: List[str],
    *,
    missing_token: str,
    encoders: Mapping[str, Any] | None,
) -> Tuple[Dict[str, Dict[str, int]], Dict[str, int]]:
    """Fit string→int mappings per categorical column.

    Reuses any frozen `encoders` passed in (so val/inference rounds map
    unseen categories to the missing_token at index 0). Otherwise builds
    fresh maps from `train_df`.
    """
    mappings: Dict[str, Dict[str, int]] = {}
    vocab_sizes: Dict[str, int] = {}
    for col in categorical_cols:
        if encoders and col in encoders:
            mapping = {str(key): int(val) for key, val in encoders[col].items()}
        else:
            uniques = pd.unique(train_df[col].fillna(missing_token).astype(str))
            mapping = {missing_token: 0}
            next_idx = 1
            for val in uniques:
                if val == missing_token:
                    continue
                mapping[str(val)] = next_idx
                next_idx += 1
        mappings[col] = mapping
        vocab_sizes[col] = max(mapping.values(), default=0) + 1
    return mappings, vocab_sizes


def coerce_numeric(series: pd.Series) -> pd.Series:
    """Best-effort coercion to float (handles bool / datetime / mixed object dtypes)."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype(float)
    if pd.api.types.is_datetime64_any_dtype(series):
        ts = pd.to_datetime(series, utc=True, errors="coerce")
        return ts.view("int64").astype(float) / 1e9
    return pd.to_numeric(series, errors="coerce")


def fit_numeric_stats(
    train_df: pd.DataFrame,
    numeric_cols: List[str],
    *,
    fill_numeric: float,
) -> Dict[str, Dict[str, float]]:
    """Fit mean/std per numeric column. Zero-std columns get std=1 to avoid div-by-zero."""
    stats: Dict[str, Dict[str, float]] = {}
    for col in numeric_cols:
        series = coerce_numeric(train_df[col]).fillna(fill_numeric)
        mean = float(series.mean())
        std = float(series.std())
        if std == 0 or np.isnan(std):
            std = 1.0
        stats[col] = {"mean": mean, "std": std}
    return stats
