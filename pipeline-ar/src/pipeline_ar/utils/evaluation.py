"""
Evaluation helpers shared across all models (HR/NDCG ranking metrics + MLflow logging).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy.special import expit

logger = logging.getLogger(__name__)


def add_deepfm_scores(
    eval_df: pd.DataFrame,
    dfm_model,
    dfm_mapping,
    label_column: str,
    *,
    Xi_key: str = "Xi",
    Xv_key: str = "Xv",
    fill_numeric: float = 0.0,
) -> pd.DataFrame:
    """
    Score an eval candidate DataFrame with a trained DeepFM model and return DataFrame with logits/probs.
    Assumes eval_df already has encoded categorical columns/numerics aligned with the mapping.
    """
    from pipeline_ar.utils.deepfm_preprocessing import dataframe_to_deepfm_arrays, DeepFMMapping

    if not isinstance(dfm_mapping, DeepFMMapping):
        # mapping loaded from pickle/json
        dfm_mapping = DeepFMMapping(**dfm_mapping)

    # ensure eval_df contains all expected columns
    for col in dfm_mapping.categorical_fields:
        if col not in eval_df.columns:
            eval_df[col] = np.nan
    for col in dfm_mapping.numeric_fields:
        if col not in eval_df.columns:
            eval_df[col] = fill_numeric

    Xi, Xv, _ = dataframe_to_deepfm_arrays(eval_df, dfm_mapping, label_column, fill_numeric=fill_numeric)
    if hasattr(dfm_model, "predict_logits"):
        logits = dfm_model.predict_logits(Xi, Xv)
        probs = expit(logits)  # numerically stable sigmoid
    else:
        probs = dfm_model.predict(Xi, Xv)
        logits = np.log(probs / (1 - probs + 1e-8) + 1e-8)

    out = eval_df.copy()
    out["interaction_probs"] = probs
    out["interaction_logits"] = logits
    return out


DEFAULT_AUXILIARY_LABEL_COLUMNS: List[str] = ["Sold", "Inquiry"]


def filter_eval_frame_by_auxiliary_labels(
    df: pd.DataFrame,
    label_column: str,
    auxiliary_label_columns: List[str],
) -> pd.DataFrame:
    """
    Drop rows where the primary label is 0 but any auxiliary interaction label is positive.

    Removes "soft negatives" — rows where the user did some other interaction with
    the lot (e.g. Sold/Inquiry) but the primary signal is 0. Applied uniformly
    across all models so the eval frame is the same regardless of which model is
    being scored. This was previously applied only by MultiRec
    (`filter_multirec_eval_frame`); pulling it here makes the leaderboard
    apples-to-apples.
    """
    present = [c for c in auxiliary_label_columns if c in df.columns]
    if label_column not in df.columns or not present:
        return df

    any_aux = np.zeros(len(df), dtype=bool)
    for col in present:
        any_aux |= _positive_values(df[col])
    label_positive = _positive_values(df[label_column])
    keep_mask = ~(~label_positive & any_aux)
    return df.loc[keep_mask].reset_index(drop=True)


def _positive_values(series: pd.Series) -> np.ndarray:
    if series.dtype == bool:
        return series.fillna(False).to_numpy()
    numeric = pd.to_numeric(series, errors="coerce").fillna(0)
    return (numeric > 0).to_numpy()


def evaluate_ranking(
    scored_df: pd.DataFrame,
    top_k: int,
    label_column: str,
    text_cols: List[str] | None = None,
    auxiliary_label_columns: List[str] | None = None,
) -> Dict[str, Any]:
    """
    Compute HR/NDCG and related stats on a scored eval set (1 pos + many neg per user-auction).

    Applies a uniform "drop soft negatives" filter (rows where label_column=0 but
    any auxiliary interaction label is positive) so all models share the same
    eval frame. Pass auxiliary_label_columns=[] to disable.
    """
    text_cols = text_cols or []
    if auxiliary_label_columns is None:
        auxiliary_label_columns = DEFAULT_AUXILIARY_LABEL_COLUMNS
    filtered = filter_eval_frame_by_auxiliary_labels(
        scored_df, label_column, auxiliary_label_columns
    )
    return _compute_ranking_metrics_simple(filtered, label_column, top_k, text_cols)


def flatten_for_logging(payload: Dict[str, Any], prefix: str = "") -> Dict[str, float]:
    """Flatten a nested dict of metrics/params into dot-keyed floats for MLflow logging."""
    flat: Dict[str, float] = {}
    for key, value in payload.items():
        full_key = f"{prefix}{key}" if not prefix else f"{prefix}.{key}"
        if isinstance(value, dict):
            flat.update(flatten_for_logging(value, full_key))
        elif isinstance(value, (int, float)):
            flat[full_key] = float(value)
    return flat


def log_model_to_mlflow(
    mlflow_cfg: Dict[str, Any],
    params: Dict[str, Any],
    training_history: Dict[str, Any],
    metrics: Dict[str, Any],
    artifact: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Log model training results to MLflow. Currently a no-op placeholder.
    """
    logger.info("MLflow logging skipped (placeholder).")
    return {}


def _compute_ranking_metrics_simple(
    df: pd.DataFrame,
    label_col: str,
    k: int,
    text_embedding_cols: List[str],
) -> Dict[str, Any]:
    """
    Lightweight HR/NDCG computation without torch dependency.
    Groups by (Customer ID, Auction ID) and uses interaction_logits/probs as scores.
    """
    score_col = "interaction_logits" if "interaction_logits" in df.columns else "interaction_probs"
    if score_col not in df.columns:
        raise KeyError(f"Missing score column '{score_col}' for evaluation.")

    ks = sorted({k, 10, 20, 50})
    stats = _grouped_ranking_stats_simple(df, label_col, score_col, ks, text_embedding_cols)
    metrics: Dict[str, Any] = {}
    for cutoff in ks:
        per_k = stats["by_k"][cutoff]
        metrics[f"hr_at_{cutoff}"] = per_k["hr"]
        metrics[f"ndcg_at_{cutoff}"] = per_k["ndcg"]
    metrics["novelty"] = stats.get("novelty", 0.0)
    metrics["diversity"] = stats.get("diversity", 0.0)
    metrics["total_pairs"] = stats["total_groups"]
    # Primary aliases
    metrics["hr_at_k"] = metrics.get(f"hr_at_{k}", 0.0)
    metrics["ndcg_at_k"] = metrics.get(f"ndcg_at_{k}", 0.0)
    return metrics


def _grouped_ranking_stats_simple(
    df: pd.DataFrame,
    label_col: str,
    score_col: str,
    ks: List[int],
    text_embedding_cols: List[str],
) -> Dict[str, Any]:
    ks_sorted = sorted(set(ks))
    max_k = ks_sorted[-1]
    df = df.copy()
    tie_rng = np.random.RandomState(42)
    df["_tie_breaker"] = tie_rng.random(len(df))
    groups = df.groupby(["Customer ID", "Auction ID"], sort=False)
    total_groups = len(groups)
    if total_groups == 0:
        return {"by_k": {k: {"hr": 0.0, "ndcg": 0.0} for k in ks_sorted}, "total_groups": 0}

    hits = {k: 0 for k in ks_sorted}
    ndcg_totals = {k: 0.0 for k in ks_sorted}
    for _, group in groups:
        ordered = group.sort_values([score_col, "_tie_breaker"], ascending=[False, False])
        labels_full = ordered[label_col].to_numpy()[:max_k]
        for cutoff in ks_sorted:
            labels = labels_full[:cutoff]
            if labels.sum() > 0:
                hits[cutoff] += 1
            ndcg_totals[cutoff] += _ndcg_at_k_simple(labels, cutoff)

    return {
        "by_k": {cutoff: {"hr": hits[cutoff] / total_groups, "ndcg": ndcg_totals[cutoff] / total_groups} for cutoff in ks_sorted},
        "total_groups": total_groups,
    }


def _ndcg_at_k_simple(labels: np.ndarray, k: int) -> float:
    gains = (2 ** labels - 1)
    discounts = 1 / np.log2(np.arange(2, k + 2))
    dcg = (gains * discounts[: len(gains)]).sum()
    ideal = np.sort(labels)[::-1]
    idcg = ((2 ** ideal - 1) * discounts[: len(ideal)]).sum()
    return float(dcg / idcg) if idcg > 0 else 0.0
