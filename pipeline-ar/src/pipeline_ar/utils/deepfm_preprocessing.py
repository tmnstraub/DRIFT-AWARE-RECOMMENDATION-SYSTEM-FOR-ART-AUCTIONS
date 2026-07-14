"""
Helpers to prepare model_input tables for DeepFM.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


@dataclass
class DeepFMMapping:
    feature_size: int
    field_size: int
    categorical_fields: List[str]
    numeric_fields: List[str]
    cat_start_indices: Dict[str, int]
    cat_vocab_sizes: Dict[str, int]
    numeric_indices: Dict[str, int]
    text_reducer_params: Dict[str, int] | None = None
    numeric_stats: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    cat_label_maps: Dict[str, Dict[str, int]] = field(default_factory=dict)


def reduce_text_embeddings(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    *,
    prefix: str,
    n_components: int,
    random_state: int | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Pipeline | None, int]:
    """
    Reduce text embedding columns (e.g., text_emb_*) with TruncatedSVD.

    Returns (train_df, val_df, reducer_pipeline, actual_components).
    The reducer pipeline chains StandardScaler → TruncatedSVD so that
    downstream callers can call ``pipeline.transform(raw_text)`` directly.
    ``actual_components`` may be less than the requested ``n_components``
    when there are fewer usable columns than requested.
    """
    if not prefix:
        return train_df, val_df, None, 0

    text_cols = sorted([c for c in train_df.columns if c.startswith(prefix)])
    if not text_cols:
        logger.info("No text columns found with prefix '%s'; skipping reduction.", prefix)
        return train_df, val_df, None, 0

    train_text = train_df[text_cols].fillna(0.0)
    val_text = val_df[text_cols].fillna(0.0)

    # Drop zero-variance columns to avoid singular matrix issues in SVD
    variances = train_text.var()
    zero_var_cols = variances[variances < 1e-12].index.tolist()
    if zero_var_cols:
        logger.warning(
            "Dropping %d zero-variance text columns before SVD.", len(zero_var_cols)
        )
        train_text = train_text.drop(columns=zero_var_cols)
        val_text = val_text.drop(columns=zero_var_cols)

    if train_text.shape[1] == 0:
        logger.warning("No text columns remain after dropping zero-variance; skipping reduction.")
        return train_df, val_df, None, 0

    # Clamp n_components to available columns
    actual_components = min(n_components, train_text.shape[1])
    if actual_components < n_components:
        logger.warning(
            "Reducing n_components from %d to %d (available columns).",
            n_components, actual_components,
        )

    # Build a pipeline that chains StandardScaler → TruncatedSVD
    reducer = Pipeline([
        ("scaler", StandardScaler()),
        ("svd", TruncatedSVD(n_components=actual_components, random_state=random_state)),
    ])
    logger.info("Fitting text reducer on %d columns -> %d components.", len(train_text.columns), actual_components)
    reducer.fit(train_text)

    reduced_train = reducer.transform(train_text)
    reduced_val = reducer.transform(val_text)

    # Validate output — replace NaN/Inf with 0.0
    for arr_name, arr in [("train", reduced_train), ("val", reduced_val)]:
        bad_mask = ~np.isfinite(arr)
        n_bad = bad_mask.sum()
        if n_bad > 0:
            logger.warning(
                "Replaced %d NaN/Inf values in %s SVD output.", n_bad, arr_name
            )
            arr[bad_mask] = 0.0

    reduced_cols = [f"{prefix}reduced_{i}" for i in range(actual_components)]
    train_out = train_df.drop(columns=text_cols).copy()
    val_out = val_df.drop(columns=text_cols).copy()
    for i, col in enumerate(reduced_cols):
        train_out[col] = reduced_train[:, i]
        val_out[col] = reduced_val[:, i]

    return train_out, val_out, reducer, actual_components


def compute_numeric_stats(
    train_df: pd.DataFrame,
    numeric_fields: Sequence[str],
) -> Dict[str, Tuple[float, float]]:
    """Compute mean/std from train_df for z-score normalization (leakage-safe)."""
    stats: Dict[str, Tuple[float, float]] = {}
    for col in numeric_fields:
        if col not in train_df.columns:
            continue
        mean = float(train_df[col].mean())
        std = float(train_df[col].std())
        if std < 1e-8:
            std = 1.0
        stats[col] = (mean, std)
    logger.info(
        "Computed normalization stats for %d numeric fields (sample means: %s).",
        len(stats),
        {k: f"{v[0]:.3f}" for k, v in list(stats.items())[:5]},
    )
    return stats


def normalize_numeric_features(
    df: pd.DataFrame,
    stats: Dict[str, Tuple[float, float]],
) -> pd.DataFrame:
    """Apply z-score normalization using precomputed stats."""
    df = df.copy()
    for col, (mean, std) in stats.items():
        if col in df.columns:
            df[col] = (df[col].fillna(mean) - mean) / std
    return df


def build_feature_mapping(
    train_df: pd.DataFrame,
    categorical_fields: Sequence[str],
    numeric_fields: Sequence[str],
    *,
    unknown_token: str = "__UNK__",
) -> DeepFMMapping:
    """
    Assign contiguous feature indices for categorical vocabularies and numeric fields.
    Adds one extra bucket for unseen categorical values.
    """
    cat_start_indices: Dict[str, int] = {}
    cat_vocab_sizes: Dict[str, int] = {}
    numeric_indices: Dict[str, int] = {}

    feature_cursor = 0
    for col in categorical_fields:
        if col not in train_df.columns:
            logger.warning("Categorical field '%s' missing in training data; skipping.", col)
            continue
        max_val = train_df[col].max()
        max_val = int(max_val) if pd.notna(max_val) else -1
        vocab_size = max_val + 2  # include unknown bucket at the end
        cat_start_indices[col] = feature_cursor
        cat_vocab_sizes[col] = vocab_size
        feature_cursor += vocab_size

    for col in numeric_fields:
        if col not in train_df.columns:
            logger.warning("Numeric field '%s' missing in training data; skipping.", col)
            continue
        numeric_indices[col] = feature_cursor
        feature_cursor += 1

    field_size = len(cat_start_indices) + len(numeric_indices)

    mapping = DeepFMMapping(
        feature_size=feature_cursor,
        field_size=field_size,
        categorical_fields=list(cat_start_indices.keys()),
        numeric_fields=list(numeric_indices.keys()),
        cat_start_indices=cat_start_indices,
        cat_vocab_sizes=cat_vocab_sizes,
        numeric_indices=numeric_indices,
    )
    if unknown_token:
        mapping.text_reducer_params = {"unknown_token": unknown_token}
    return mapping


def dataframe_to_deepfm_arrays(
    df: pd.DataFrame,
    mapping: DeepFMMapping,
    label_column: str,
    *,
    fill_numeric: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert a DataFrame to Xi/Xv/y NumPy arrays for DeepFM (vectorized).
    """
    cat_fields = mapping.categorical_fields
    num_fields = mapping.numeric_fields
    cat_starts = mapping.cat_start_indices
    cat_sizes = mapping.cat_vocab_sizes
    num_indices = mapping.numeric_indices
    stats = mapping.numeric_stats

    n_rows = len(df)
    n_cat = len(cat_fields)
    n_num = len(num_fields)
    n_fields = n_cat + n_num

    Xi = np.zeros((n_rows, n_fields), dtype=np.int32)
    Xv = np.zeros((n_rows, n_fields), dtype=np.float32)

    # Categorical fields — vectorized
    for j, col in enumerate(cat_fields):
        start = cat_starts[col]
        size = cat_sizes[col]
        unk_offset = size - 1
        vals = df[col].values
        offsets = np.where(pd.isna(vals), unk_offset, vals)
        offsets = np.asarray(offsets, dtype=np.float64)
        # Clamp: values < 0 or >= size-1 go to unknown bucket
        offsets = np.where(
            (offsets < 0) | (offsets >= size - 1) | np.isnan(offsets),
            unk_offset,
            offsets,
        )
        Xi[:, j] = start + offsets.astype(np.int32)
        Xv[:, j] = 1.0

    # Numeric fields — vectorized with optional normalization
    for j, col in enumerate(num_fields):
        idx = num_indices[col]
        vals = df[col].values.astype(np.float64)
        vals = np.where(np.isnan(vals), fill_numeric, vals)
        if stats and col in stats:
            mean, std = stats[col]
            vals = (vals - mean) / std
        Xi[:, n_cat + j] = idx
        Xv[:, n_cat + j] = vals.astype(np.float32)

    # Labels
    if label_column in df.columns:
        y = df[label_column].values.astype(np.float32)
    else:
        y = np.zeros(n_rows, dtype=np.float32)

    return Xi, Xv, y
