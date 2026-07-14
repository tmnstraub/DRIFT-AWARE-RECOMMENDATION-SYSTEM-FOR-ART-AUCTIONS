"""
Shared evaluation utilities for the model comparison pipeline.

Provides data loading, metric computation, statistical tests, error analysis,
coverage/bias analysis, and diversity/novelty functions used by both the
Jupyter notebook and the Streamlit evaluation page.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

GROUP_COLS = ["Customer ID", "Auction ID"]
DEFAULT_K_VALUES = [3, 10, 20, 50]
DEFAULT_EXCLUDE_KEYS: List[str] = ["bert4rec"]
SCORE_COL = "interaction_logits"
LABEL_COL = "Interaction"

MODEL_COLORS = {
    "MultiRec": "#9467bd",
    "DeepFM": "#ff7f0e",
    "AANeuMF": "#2ca02c",
    "BERT4Rec": "#d62728",
    "DSSM": "#ECE133",
    "Baseline": "#949494",
    "TopPopular": "#636363",
}

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class ModelEvalData:
    """Container for one model's evaluation data."""

    name: str
    model_key: str
    val_predictions: Optional[pd.DataFrame] = None
    metrics: Dict[str, Any] = field(default_factory=dict)
    training_history: Optional[Dict[str, Any]] = None
    best_params: Optional[Dict[str, Any]] = None
    has_predictions: bool = False


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------

# Paths are relative to the Kedro project root (pipeline-ar/).
MODEL_REGISTRY: Dict[str, Dict[str, Optional[str]]] = {
    "deepfm": {
        "name": "DeepFM",
        "predictions": "data/08_reporting/predictions/deepfm_val_predictions.parquet",
        "metrics": "data/08_reporting/metrics/deepfm_metrics.json",
        "history": "data/08_reporting/metrics/deepfm_training_history.json",
    },
    "aaneumf": {
        "name": "AANeuMF",
        "predictions": "data/08_reporting/predictions/aaneumf_val_predictions.parquet",
        "metrics": "data/08_reporting/metrics/aaneumf_metrics.json",
        "history": "data/08_reporting/metrics/aaneumf_training_history.json",
    },
    "bert4rec": {
        "name": "BERT4Rec",
        "predictions": "data/08_reporting/predictions/bert4rec_val_predictions.parquet",
        "metrics": "data/08_reporting/metrics/bert4rec_metrics.json",
        "history": "data/08_reporting/metrics/bert4rec_training_history.json",
    },
    "multirec": {
        "name": "MultiRec",
        "predictions": "data/08_reporting/predictions/multirec_val_predictions.parquet",
        "metrics": "data/08_reporting/metrics/multirec_metrics.json",
        "history": "data/08_reporting/metrics/multirec_training_history.json",
    },
    "dssm": {
        "name": "DSSM",
        "predictions": "data/08_reporting/predictions/dssm_val_predictions.parquet",
        "metrics": "data/08_reporting/metrics/dssm_metrics.json",
        "history": "data/08_reporting/metrics/dssm_training_history.json",
    },
    "top_popular": {
        "name": "TopPopular",
        "predictions": "data/08_reporting/predictions/top_popular_val_predictions.parquet",
        "metrics": "data/08_reporting/metrics/top_popular_metrics.json",
        "history": None,
    },
}

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def _resolve_path(project_root: Path, relative: Optional[str]) -> Optional[Path]:
    if relative is None:
        return None
    p = project_root / relative
    return p if p.exists() else None


def load_model_data(
    model_key: str,
    project_root: Path,
    *,
    load_predictions: bool = True,
) -> ModelEvalData:
    """Load all available data for a single model."""
    entry = MODEL_REGISTRY[model_key]
    name = entry["name"]

    # Predictions
    val_predictions = None
    if load_predictions and entry["predictions"]:
        pred_path = _resolve_path(project_root, entry["predictions"])
        if pred_path is not None:
            val_predictions = pd.read_parquet(pred_path)
            # Recover missing Item ID from encoded val input (e.g. DeepFM
            # int-encodes Item ID as a categorical feature, losing string IDs)
            if "Item ID" in val_predictions.columns and val_predictions["Item ID"].isna().mean() > 0.5:
                enc_path = _resolve_path(
                    project_root,
                    "data/05_model_input/val_eval_model_input_encoded.parquet",
                )
                if enc_path is not None:
                    enc_ids = pd.read_parquet(enc_path, columns=["Item ID"])
                    if len(enc_ids) == len(val_predictions):
                        val_predictions["Item ID"] = enc_ids["Item ID"].values

    # Metrics JSON
    metrics: Dict[str, Any] = {}
    if entry["metrics"]:
        metrics_path = _resolve_path(project_root, entry["metrics"])
        if metrics_path is not None:
            with open(metrics_path) as f:
                metrics = json.load(f)

    # Fall back to model_comparison_results.csv for models without JSON
    if not metrics:
        csv_path = _resolve_path(
            project_root,
            "data/08_reporting/metrics/model_comparison_results.csv",
        )
        if csv_path is not None:
            comparison = pd.read_csv(csv_path)
            row = comparison[comparison["model_key"] == model_key]
            if not row.empty:
                row = row.iloc[0]
                metrics = {
                    "hr_at_3": row["hr_at_k"],
                    "ndcg_at_3": row["ndcg_at_k"],
                    "hr_at_k": row["hr_at_k"],
                    "ndcg_at_k": row["ndcg_at_k"],
                }
                if pd.notna(row.get("params")):
                    try:
                        metrics["params"] = eval(row["params"])  # noqa: S307
                    except Exception:
                        pass

    # Training history
    training_history = None
    if entry["history"]:
        hist_path = _resolve_path(project_root, entry["history"])
        if hist_path is not None:
            with open(hist_path) as f:
                training_history = json.load(f)

    return ModelEvalData(
        name=name,
        model_key=model_key,
        val_predictions=val_predictions,
        metrics=metrics,
        training_history=training_history,
        has_predictions=val_predictions is not None,
    )


def load_all_models(
    project_root: Path,
    *,
    load_predictions: bool = True,
    model_keys: Optional[List[str]] = None,
    exclude_keys: Optional[List[str]] = None,
) -> List[ModelEvalData]:
    """Load data for all (or selected) models in the registry.

    Parameters
    ----------
    exclude_keys : list of str, optional
        Model keys to skip.  Defaults to ``DEFAULT_EXCLUDE_KEYS`` when
        *model_keys* is not explicitly provided.  Pass ``exclude_keys=[]``
        to include every model.
    """
    if model_keys is not None:
        keys = model_keys
    else:
        if exclude_keys is None:
            exclude_keys = DEFAULT_EXCLUDE_KEYS
        keys = [k for k in MODEL_REGISTRY if k not in exclude_keys]
    models = []
    for key in keys:
        try:
            m = load_model_data(key, project_root, load_predictions=load_predictions)
            models.append(m)
            logger.info(
                "Loaded %s (predictions=%s)", m.name, m.has_predictions
            )
        except Exception:
            logger.warning("Failed to load model %s", key, exc_info=True)
    return models


def load_best_gridsearch_params(
    project_root: Path,
    model_key: str = "multirec",
) -> Dict[str, Any]:
    """Load best hyperparameters from the per-model gridsearch results parquet."""
    gs_path = (
        project_root
        / f"data/08_reporting/metrics/gridsearch/{model_key}_results.parquet"
    )
    if not gs_path.exists():
        return {}
    df = pd.read_parquet(gs_path)
    model_trials = df[df["model_key"] == model_key] if "model_key" in df.columns else df
    if model_trials.empty:
        return {}
    best_row = model_trials.loc[model_trials["hr_at_k"].idxmax()]
    params = best_row["params"]
    if isinstance(params, str):
        params = json.loads(params)
    return params


def load_val_model_input(project_root: Path) -> pd.DataFrame:
    """Load the validation model input for feature lookups (Category, etc.)."""
    path = project_root / "data/05_model_input/val_model_input.parquet"
    return pd.read_parquet(path)


def load_train_data(project_root: Path) -> pd.DataFrame:
    """Load the training model input for popularity/coverage analysis."""
    path = project_root / "data/05_model_input/train_model_input.parquet"
    cols = [
        "Customer ID", "Auction ID", "Item ID", "Category",
        "Interaction", "Sold", "Inquiry", "PreBid",
    ]
    available = pd.read_parquet(path, columns=None).columns.tolist()
    cols = [c for c in cols if c in available]
    return pd.read_parquet(path, columns=cols)


def load_train_customer_ids(project_root: Path) -> set:
    """Set of Customer IDs present in the train split (used for cold/warm tagging).

    A validation customer absent from this set is "cold" — the model had no
    interaction history for them at train time.
    """
    path = project_root / "data/03_split/train.parquet"
    train = pd.read_parquet(path, columns=["Customer ID"])
    return set(train["Customer ID"].dropna().unique())


def classify_cold_warm(
    predictions: pd.DataFrame,
    train_customer_ids: set,
) -> pd.DataFrame:
    """Return predictions with an added 'segment' column ∈ {'warm','cold'}."""
    out = predictions.copy()
    out["segment"] = np.where(
        out["Customer ID"].isin(train_customer_ids), "warm", "cold"
    )
    return out


def load_cleaned_hist_data(project_root: Path) -> pd.DataFrame:
    """Load item-level lookup (OZL, description) from cleaned interaction history.

    Returns a deduplicated DataFrame keyed on ``(Auction ID, Item ID)`` with
    columns ``['Auction ID', 'Item ID', 'OZL', 'Short Description (DE)']``.
    """
    path = project_root / "data/02_cleaned/cleaned_hist_data.parquet"
    cols = ["Auction ID", "Item ID", "OZL", "Short Description (DE)"]
    df = pd.read_parquet(path, columns=cols)
    return df.drop_duplicates(subset=["Auction ID", "Item ID"], keep="first")


def filter_overlapping_users(
    models: List[ModelEvalData],
) -> List[ModelEvalData]:
    """Restrict val_predictions to users scored by ALL models with predictions.

    Models without predictions are returned unchanged.
    """
    pred_models = [m for m in models if m.has_predictions]
    if len(pred_models) < 2:
        return models

    # Find user groups present in all models
    user_sets = []
    for m in pred_models:
        groups = set(
            m.val_predictions.groupby(GROUP_COLS, sort=False).ngroups
            for _ in [None]
        )
        user_keys = set(
            map(tuple, m.val_predictions[GROUP_COLS].drop_duplicates().values)
        )
        user_sets.append(user_keys)

    overlap = user_sets[0]
    for s in user_sets[1:]:
        overlap = overlap & s

    logger.info(
        "Overlapping user groups: %d (from %s)",
        len(overlap),
        [len(s) for s in user_sets],
    )

    overlap_df = pd.DataFrame(list(overlap), columns=GROUP_COLS)

    result = []
    for m in models:
        if m.has_predictions:
            filtered = m.val_predictions.merge(overlap_df, on=GROUP_COLS, how="inner")
            result.append(
                ModelEvalData(
                    name=m.name,
                    model_key=m.model_key,
                    val_predictions=filtered,
                    metrics=m.metrics,
                    training_history=m.training_history,
                    best_params=m.best_params,
                    has_predictions=True,
                )
            )
        else:
            result.append(m)
    return result


# ---------------------------------------------------------------------------
# Enrichment helpers
# ---------------------------------------------------------------------------


def enrich_predictions_with_features(
    predictions: pd.DataFrame,
    val_model_input: pd.DataFrame,
    columns: Optional[List[str]] = None,
    force_overwrite: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Join feature columns from val_model_input onto predictions where missing.

    By default joins Category if absent.  Uses item-level join keys
    ``(Auction ID, Item ID)`` since the enrichment columns (Category,
    Auction Type, ozl_region, etc.) are item-level properties.

    Parameters
    ----------
    force_overwrite : list of str, optional
        Columns to drop from *predictions* before the join so they are
        replaced with values from *val_model_input*.  Useful when a model
        (e.g. DeepFM) stores an int-encoded version of a column.
    """
    item_keys = ["Auction ID", "Item ID"]
    if columns is None:
        columns = ["Category"]
    if force_overwrite:
        predictions = predictions.drop(
            columns=[c for c in force_overwrite if c in predictions.columns],
        )
    # Only join columns that are missing from predictions and present in source
    cols_to_join = [c for c in columns if c not in predictions.columns and c in val_model_input.columns]
    if not cols_to_join:
        return predictions
    source = val_model_input[item_keys + cols_to_join].drop_duplicates(subset=item_keys)
    # Coerce join key dtypes to match source to avoid merge errors
    for key in item_keys:
        if predictions[key].dtype != source[key].dtype:
            predictions = predictions.copy()
            try:
                predictions[key] = predictions[key].astype(source[key].dtype)
            except (ValueError, TypeError):
                logger.warning("Could not coerce %s dtype for merge", key)
    return predictions.merge(source, on=item_keys, how="left")


def enrich_error_analysis(
    error_df: pd.DataFrame,
    val_model_input: pd.DataFrame,
    feature_cols: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Join item/auction features onto false-negative / false-positive tables."""
    if error_df.empty:
        return error_df
    item_keys = ["Auction ID", "Item ID"]
    if feature_cols is None:
        feature_cols = [
            "Category", "Auction Type", "ozl_region",
            "estimate_midpoint", "estimate_spread",
            "Lower Estimate Price", "dimensions_volume",
            "Number of Bids", "Number of Winning Bids",
            "candidate_sources", "content_score",
        ]
    available = [c for c in feature_cols if c in val_model_input.columns and c not in error_df.columns]
    if not available:
        return error_df
    source = val_model_input[item_keys + available].drop_duplicates(subset=item_keys)
    return error_df.merge(source, on=item_keys, how="left")


def compute_interaction_coverage_baseline(
    val_model_input: pd.DataFrame,
    label_col: str = LABEL_COL,
) -> float:
    """Average fraction of unique lots per auction that received any interaction.

    Baseline for catalog coverage: comparable to compute_item_coverage, which
    also measures unique items per auction. Deduplicates on Item ID so the
    user dimension does not inflate the denominator.
    """
    fractions = []
    for _, g in val_model_input.groupby("Auction ID", sort=False):
        total_items = g["Item ID"].nunique()
        if total_items == 0:
            continue
        interacted_items = g.loc[g[label_col].astype(bool), "Item ID"].nunique()
        fractions.append(interacted_items / total_items)
    return float(np.mean(fractions)) if fractions else 0.0


def compute_fine_grained_curves(
    predictions: pd.DataFrame,
    max_k: int = 100,
    score_col: str = SCORE_COL,
    label_col: str = LABEL_COL,
) -> pd.DataFrame:
    """Compute HR and NDCG for every k from 1 to max_k.

    Returns a DataFrame with columns: k, hr, ndcg.
    """
    k_values = list(range(1, max_k + 1))
    metrics = compute_ranking_metrics(predictions, k_values=k_values, score_col=score_col, label_col=label_col)
    rows = []
    for k in k_values:
        rows.append({
            "k": k,
            "hr": metrics.get(f"hr_at_{k}", 0.0),
            "ndcg": metrics.get(f"ndcg_at_{k}", 0.0),
        })
    return pd.DataFrame(rows)


def compute_random_baseline_curves(
    predictions: pd.DataFrame,
    max_k: int = 100,
) -> pd.DataFrame:
    """Compute theoretical HR@k and NDCG@k for a random recommender.

    Assumes each (Customer ID, Auction ID) group has exactly 1 positive.
    HR@k = k/N, NDCG@k = (1/N) * sum(1/log2(r+1) for r=1..k), averaged over groups.
    """
    group_sizes = predictions.groupby(GROUP_COLS, sort=False).size().to_numpy()

    k_values = np.arange(1, max_k + 1)
    discount = 1.0 / np.log2(np.arange(2, max_k + 2))  # 1/log2(r+1) for r=1..max_k
    cum_discount = np.cumsum(discount)

    # Aggregate by unique group size to avoid redundant computation
    unique_sizes, counts = np.unique(group_sizes, return_counts=True)
    hr = np.zeros(max_k)
    ndcg = np.zeros(max_k)
    for n, count in zip(unique_sizes, counts):
        clipped_k = np.minimum(k_values, n)
        hr += count * (clipped_k / n)
        ndcg += count * (cum_discount[clipped_k - 1] / n)

    hr /= len(group_sizes)
    ndcg /= len(group_sizes)

    return pd.DataFrame({"k": k_values, "hr": hr, "ndcg": ndcg})


# ---------------------------------------------------------------------------
# Core ranking metrics
# ---------------------------------------------------------------------------


def _ndcg_at_k(labels: np.ndarray, k: int) -> float:
    """NDCG@K for a single ranked list."""
    labels = labels[:k]
    if labels.sum() == 0:
        return 0.0
    dcg = np.sum(labels / np.log2(np.arange(2, len(labels) + 2)))
    ideal = np.sort(labels)[::-1]
    idcg = np.sum(ideal / np.log2(np.arange(2, len(ideal) + 2)))
    return float(dcg / idcg) if idcg > 0 else 0.0


def compute_ranking_metrics(
    predictions: pd.DataFrame,
    k_values: List[int] = DEFAULT_K_VALUES,
    score_col: str = SCORE_COL,
    label_col: str = LABEL_COL,
) -> Dict[str, float]:
    """Compute HR@K and NDCG@K at multiple K values.

    Groups by (Customer ID, Auction ID), ranks by score descending.
    """
    ks = sorted(set(k_values))
    max_k = ks[-1]

    groups = predictions.groupby(GROUP_COLS, sort=False)
    total = len(groups)
    if total == 0:
        return {f"hr_at_{k}": 0.0 for k in ks} | {f"ndcg_at_{k}": 0.0 for k in ks}

    hits = {k: 0 for k in ks}
    ndcg_totals = {k: 0.0 for k in ks}

    for _, group in groups:
        ordered = group.sort_values(score_col, ascending=False)
        labels_full = ordered[label_col].to_numpy(dtype=float)[:max_k]
        for cutoff in ks:
            labels = labels_full[:cutoff]
            if labels.sum() > 0:
                hits[cutoff] += 1
            ndcg_totals[cutoff] += _ndcg_at_k(labels, cutoff)

    metrics = {"total_groups": total}
    for k in ks:
        metrics[f"hr_at_{k}"] = hits[k] / total
        metrics[f"ndcg_at_{k}"] = ndcg_totals[k] / total
    return metrics


def compute_precision_at_k(
    predictions: pd.DataFrame,
    k: int = 3,
    score_col: str = SCORE_COL,
    label_col: str = LABEL_COL,
) -> float:
    """Mean Precision@K across all user-auction groups."""
    groups = predictions.groupby(GROUP_COLS, sort=False)
    precisions = []
    for _, group in groups:
        ordered = group.sort_values(score_col, ascending=False)
        labels = ordered[label_col].to_numpy(dtype=float)[:k]
        precisions.append(labels.sum() / k)
    return float(np.mean(precisions)) if precisions else 0.0


def compute_mrr(
    predictions: pd.DataFrame,
    score_col: str = SCORE_COL,
    label_col: str = LABEL_COL,
) -> float:
    """Mean Reciprocal Rank across all user-auction groups."""
    groups = predictions.groupby(GROUP_COLS, sort=False)
    rrs = []
    for _, group in groups:
        ordered = group.sort_values(score_col, ascending=False)
        labels = ordered[label_col].to_numpy(dtype=float)
        positions = np.where(labels > 0)[0]
        rrs.append(1.0 / (positions[0] + 1) if len(positions) > 0 else 0.0)
    return float(np.mean(rrs)) if rrs else 0.0


def compute_map(
    predictions: pd.DataFrame,
    score_col: str = SCORE_COL,
    label_col: str = LABEL_COL,
) -> float:
    """Mean Average Precision across all user-auction groups."""
    groups = predictions.groupby(GROUP_COLS, sort=False)
    aps = []
    for _, group in groups:
        ordered = group.sort_values(score_col, ascending=False)
        labels = ordered[label_col].to_numpy(dtype=float)
        if labels.sum() == 0:
            aps.append(0.0)
            continue
        cumsum = np.cumsum(labels)
        precision_at_i = cumsum / np.arange(1, len(labels) + 1)
        ap = np.sum(precision_at_i * labels) / labels.sum()
        aps.append(float(ap))
    return float(np.mean(aps)) if aps else 0.0


# ---------------------------------------------------------------------------
# Per-user metrics (for significance tests)
# ---------------------------------------------------------------------------


def compute_per_user_metrics(
    predictions: pd.DataFrame,
    k: int = 3,
    score_col: str = SCORE_COL,
    label_col: str = LABEL_COL,
) -> pd.DataFrame:
    """Compute per-group (user-auction) HR, NDCG, and reciprocal rank at K.

    Returns a DataFrame with one row per user-auction group.
    """
    groups = predictions.groupby(GROUP_COLS, sort=False)
    records = []
    for group_keys, group in groups:
        ordered = group.sort_values(score_col, ascending=False)
        labels = ordered[label_col].to_numpy(dtype=float)

        top_k = labels[:k]
        hr = 1.0 if top_k.sum() > 0 else 0.0
        ndcg = _ndcg_at_k(labels, k)
        positions = np.where(labels > 0)[0]
        rr = 1.0 / (positions[0] + 1) if len(positions) > 0 else 0.0

        records.append({
            GROUP_COLS[0]: group_keys[0],
            GROUP_COLS[1]: group_keys[1],
            "hr": hr,
            "ndcg": ndcg,
            "reciprocal_rank": rr,
        })
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Statistical tests
# ---------------------------------------------------------------------------


def bootstrap_confidence_intervals(
    per_user: pd.DataFrame,
    metric_col: str = "hr",
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> Dict[str, float]:
    """Bootstrap 95% CI for a per-user metric."""
    rng = np.random.default_rng(seed)
    values = per_user[metric_col].to_numpy()
    n = len(values)
    means = np.array([
        rng.choice(values, size=n, replace=True).mean()
        for _ in range(n_bootstrap)
    ])
    alpha = (1 - ci) / 2
    lo, hi = np.quantile(means, [alpha, 1 - alpha])
    return {"mean": float(values.mean()), "ci_low": float(lo), "ci_high": float(hi)}


def wilcoxon_pairwise_test(
    per_user_a: pd.DataFrame,
    per_user_b: pd.DataFrame,
    metric_col: str = "hr",
) -> Dict[str, float]:
    """Wilcoxon signed-rank test between two models' per-user metrics."""
    merged = per_user_a[GROUP_COLS + [metric_col]].merge(
        per_user_b[GROUP_COLS + [metric_col]],
        on=GROUP_COLS,
        suffixes=("_a", "_b"),
    )
    a = merged[f"{metric_col}_a"].to_numpy()
    b = merged[f"{metric_col}_b"].to_numpy()
    diff = a - b

    # Wilcoxon requires at least some non-zero differences
    if np.all(diff == 0):
        return {"statistic": 0.0, "p_value": 1.0, "effect_size": 0.0}

    stat, p = scipy_stats.wilcoxon(a, b, alternative="two-sided")

    # Effect size: rank-biserial correlation r = 1 - 2T / (n*(n-1)/2)
    n = len(diff[diff != 0])
    effect_size = 1 - (2 * stat) / (n * (n + 1) / 2) if n > 0 else 0.0

    return {"statistic": float(stat), "p_value": float(p), "effect_size": float(effect_size)}


def significance_matrix(
    models: List[ModelEvalData],
    k: int = 3,
    metric_col: str = "hr",
) -> pd.DataFrame:
    """Compute pairwise Wilcoxon test p-values with Bonferroni correction."""
    pred_models = [m for m in models if m.has_predictions]
    n = len(pred_models)
    names = [m.name for m in pred_models]

    # Precompute per-user metrics
    per_user = {}
    for m in pred_models:
        per_user[m.model_key] = compute_per_user_metrics(m.val_predictions, k=k)

    n_comparisons = n * (n - 1) // 2
    matrix = pd.DataFrame(np.nan, index=names, columns=names)

    for i in range(n):
        for j in range(i + 1, n):
            result = wilcoxon_pairwise_test(
                per_user[pred_models[i].model_key],
                per_user[pred_models[j].model_key],
                metric_col=metric_col,
            )
            corrected_p = min(result["p_value"] * n_comparisons, 1.0)
            matrix.iloc[i, j] = corrected_p
            matrix.iloc[j, i] = corrected_p

    return matrix


# ---------------------------------------------------------------------------
# Error analysis
# ---------------------------------------------------------------------------


def derive_interaction_value(df: pd.DataFrame) -> pd.Series:
    """Derive human-readable interaction type from boolean flag columns."""
    conditions = [
        df.get("Sold", pd.Series(False, index=df.index)).astype(bool),
        df.get("Inquiry", pd.Series(False, index=df.index)).astype(bool),
        df.get("PreBid", pd.Series(False, index=df.index)).astype(bool),
    ]
    choices = ["sold", "inquiry", "pre-bid"]
    return pd.Series(np.select(conditions, choices, default=""), index=df.index)


_ENRICHED_COLUMN_ORDER = [
    "Customer ID", "Customer Region", "Auction ID", "Auction Type",
    "Item ID", "Category", "ozl_region", "ozl", "description",
    "dimensions_volume", "estimate_midpoint", "Number of Winning Bids",
    "Historical interactions", "content_score", "rank", "score",
    "Interaction value",
]

# Columns to keep from predictions before enrichment — prevents model-specific
# feature columns (e.g. text_emb_*) from leaking into error analysis tables.
_ERROR_RECORD_KEEP_COLS = [
    "Customer ID", "Auction ID", "Item ID", "Category",
    "Auction Type", "ozl_region", "candidate_sources",
    "rank", "score",
]


def _enrich_error_records(
    df: pd.DataFrame,
    val_model_input: Optional[pd.DataFrame],
    item_lookup: Optional[pd.DataFrame],
) -> pd.DataFrame:
    """Enrich false-negative / false-positive records with feature columns."""
    if val_model_input is None or df.empty:
        return df

    item_keys = ["Auction ID", "Item ID"]
    user_keys = ["Customer ID", "Auction ID", "Item ID"]

    # Item-level features — join on (Auction ID, Item ID) for ~95% coverage
    item_level_cols = [
        "Category", "Auction Type", "ozl_region", "estimate_midpoint",
        "dimensions_volume", "Number of Winning Bids", "content_score",
    ]
    item_available = [c for c in item_level_cols
                      if c in val_model_input.columns and c not in df.columns]
    if item_available:
        item_src = val_model_input[item_keys + item_available].drop_duplicates(subset=item_keys)
        df = df.merge(item_src, on=item_keys, how="left")

    # User-level features — need full triple
    user_level_cols = [
        "City", "Country", "Sold", "Inquiry", "PreBid",
        "user_prev_interaction_count",
    ]
    user_available = [c for c in user_level_cols
                      if c in val_model_input.columns and c not in df.columns]
    if user_available:
        user_src = val_model_input[user_keys + user_available].drop_duplicates(subset=user_keys)
        df = df.merge(user_src, on=user_keys, how="left")

    if item_lookup is not None:
        df = df.merge(
            item_lookup, on=["Auction ID", "Item ID"], how="left",
        )

    # Derived columns
    if "City" in df.columns and "Country" in df.columns:
        df["Customer Region"] = (
            df["City"].fillna("").astype(str)
            + ", "
            + df["Country"].fillna("").astype(str)
        )
        df.drop(columns=["City", "Country"], inplace=True)

    df["Interaction value"] = derive_interaction_value(df)

    # Rename
    rename_map = {
        "OZL": "ozl",
        "Short Description (DE)": "description",
        "user_prev_interaction_count": "Historical interactions",
    }
    df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns}, inplace=True)

    # Drop boolean flag columns used only for derivation
    df.drop(columns=[c for c in ("Sold", "Inquiry", "PreBid") if c in df.columns], inplace=True)

    # Reorder to canonical order (keep any extras at the end)
    ordered = [c for c in _ENRICHED_COLUMN_ORDER if c in df.columns]
    extras = [c for c in df.columns if c not in ordered]
    df = df[ordered + extras]
    return df


def get_false_negatives(
    predictions: pd.DataFrame,
    k: int = 3,
    n: int = 10,
    score_col: str = SCORE_COL,
    label_col: str = LABEL_COL,
    val_model_input: Optional[pd.DataFrame] = None,
    item_lookup: Optional[pd.DataFrame] = None,
    best_model_hits: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Items the user interacted with but the model ranked outside top-K.

    Parameters
    ----------
    best_model_hits : DataFrame, optional
        Items (Customer ID, Auction ID, Item ID) that the best model ranked
        in top-K with a positive label.  When provided, FN are prioritised:
        items the best model got right but this model missed appear first.
    """
    parts = []
    for _, group in predictions.groupby(GROUP_COLS, sort=False):
        ordered = group.sort_values(score_col, ascending=False).reset_index(drop=True)
        ordered["rank"] = range(1, len(ordered) + 1)
        missed = ordered[(ordered[label_col].astype(bool)) & (ordered["rank"] > k)]
        if not missed.empty:
            parts.append(missed)
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True)
    df = df.rename(columns={score_col: "score"})
    # Keep only core columns to prevent model feature columns leaking through
    keep = [c for c in _ERROR_RECORD_KEEP_COLS if c in df.columns]
    df = df[keep]

    if best_model_hits is not None and not best_model_hits.empty:
        # Flag FN items the best model got right (model-specific failures)
        hit_keys = ["Customer ID", "Auction ID", "Item ID"]
        df = df.merge(
            best_model_hits[hit_keys].drop_duplicates(),
            on=hit_keys, how="left", indicator=True,
        )
        unique_fn = df[df["_merge"] == "both"].drop(columns="_merge")
        shared_fn = df[df["_merge"] == "left_only"].drop(columns="_merge")
        df = pd.concat([
            unique_fn.head(n),
            shared_fn.head(max(0, n - len(unique_fn))),
        ]).head(n)
    else:
        df = df.head(n)

    return _enrich_error_records(df, val_model_input, item_lookup)


def get_false_positives(
    predictions: pd.DataFrame,
    k: int = 3,
    n: int = 10,
    score_col: str = SCORE_COL,
    label_col: str = LABEL_COL,
    val_model_input: Optional[pd.DataFrame] = None,
    item_lookup: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Items ranked in top-K but the user did not interact with."""
    parts = []
    for _, group in predictions.groupby(GROUP_COLS, sort=False):
        ordered = group.sort_values(score_col, ascending=False).reset_index(drop=True)
        ordered["rank"] = range(1, len(ordered) + 1)
        top_k = ordered[ordered["rank"] <= k]
        wrong = top_k[~top_k[label_col].astype(bool)]
        if not wrong.empty:
            parts.append(wrong)
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True)
    df = df.rename(columns={score_col: "score"})
    # Keep only core columns to prevent model feature columns leaking through
    keep = [c for c in _ERROR_RECORD_KEEP_COLS if c in df.columns]
    df = df[keep]
    df = df.head(n)
    return _enrich_error_records(df, val_model_input, item_lookup)


def cross_model_error_comparison(
    best_model_preds: pd.DataFrame,
    other_model_preds: pd.DataFrame,
    k: int = 3,
    score_col: str = SCORE_COL,
    label_col: str = LABEL_COL,
) -> Dict[str, Any]:
    """Compare errors: items best model got right but other model missed."""

    def _get_hits(preds: pd.DataFrame) -> set:
        hits = set()
        for group_keys, group in preds.groupby(GROUP_COLS, sort=False):
            ordered = group.sort_values(score_col, ascending=False)
            top_k = ordered.head(k)
            if top_k[label_col].astype(float).sum() > 0:
                hits.add(group_keys)
        return hits

    best_hits = _get_hits(best_model_preds)
    other_hits = _get_hits(other_model_preds)

    best_only = best_hits - other_hits
    other_only = other_hits - best_hits
    both_hit = best_hits & other_hits
    neither = (
        set(map(tuple, best_model_preds[GROUP_COLS].drop_duplicates().values))
        - best_hits - other_hits
    )

    return {
        "best_only_count": len(best_only),
        "other_only_count": len(other_only),
        "both_hit_count": len(both_hit),
        "neither_count": len(neither),
        "best_only_groups": best_only,
        "other_only_groups": other_only,
    }


# ---------------------------------------------------------------------------
# Coverage & bias
# ---------------------------------------------------------------------------


def compute_user_coverage(
    predictions: pd.DataFrame,
    score_col: str = SCORE_COL,
    threshold: float = -1e6,
) -> float:
    """Fraction of user-auction groups with at least one non-default score."""
    groups = predictions.groupby(GROUP_COLS, sort=False)
    covered = sum(1 for _, g in groups if g[score_col].max() > threshold)
    return covered / len(groups) if len(groups) > 0 else 0.0


def compute_item_coverage(
    predictions: pd.DataFrame,
    total_items: int,
    k: int = 3,
    score_col: str = SCORE_COL,
) -> float:
    """Fraction of unique items appearing in any user's top-K."""
    recommended_items = set()
    for _, group in predictions.groupby(GROUP_COLS, sort=False):
        ordered = group.sort_values(score_col, ascending=False)
        top_k_items = ordered["Item ID"].head(k).tolist()
        recommended_items.update(top_k_items)
    return len(recommended_items) / total_items if total_items > 0 else 0.0


def compute_popularity_bias(
    predictions: pd.DataFrame,
    train_data: pd.DataFrame,
    k: int = 3,
    score_col: str = SCORE_COL,
    label_col: str = LABEL_COL,
) -> Dict[str, float]:
    """Compare popularity of recommended items vs. actual interactions."""
    # Item popularity from training data (positive interactions only)
    positive_train = train_data[train_data["Interaction"].astype(bool)]
    item_pop = positive_train["Item ID"].value_counts()
    max_pop = item_pop.max() if len(item_pop) > 0 else 1

    # Recommended items popularity
    rec_items = []
    actual_items = []
    for _, group in predictions.groupby(GROUP_COLS, sort=False):
        ordered = group.sort_values(score_col, ascending=False)
        top_k = ordered.head(k)
        rec_items.extend(top_k["Item ID"].tolist())
        # Actual interactions
        actual = ordered[ordered[label_col].astype(bool)]
        actual_items.extend(actual["Item ID"].tolist())

    rec_pop = np.array([item_pop.get(i, 0) for i in rec_items])
    actual_pop = np.array([item_pop.get(i, 0) for i in actual_items])

    # Long-tail: fraction from top-10% most popular
    top_10_pct_threshold = item_pop.quantile(0.9) if len(item_pop) > 0 else 0
    longtail_frac = float(np.mean(rec_pop >= top_10_pct_threshold)) if len(rec_pop) > 0 else 0.0

    return {
        "avg_rec_popularity": float(rec_pop.mean()) if len(rec_pop) > 0 else 0.0,
        "avg_actual_popularity": float(actual_pop.mean()) if len(actual_pop) > 0 else 0.0,
        "longtail_fraction_top10pct": longtail_frac,
        "median_rec_popularity": float(np.median(rec_pop)) if len(rec_pop) > 0 else 0.0,
    }


def popularity_stratified_performance(
    predictions: pd.DataFrame,
    train_data: pd.DataFrame,
    k: int = 3,
    n_quantiles: int = 4,
    score_col: str = SCORE_COL,
    label_col: str = LABEL_COL,
) -> pd.DataFrame:
    """HR@K broken down by item popularity quartile."""
    positive_train = train_data[train_data["Interaction"].astype(bool)]
    item_pop = positive_train["Item ID"].value_counts()

    # Assign quartile to each item
    boundaries = [item_pop.quantile(q / n_quantiles) for q in range(n_quantiles + 1)]

    def _get_quartile(item_id: Any) -> int:
        pop = item_pop.get(item_id, 0)
        for q in range(n_quantiles):
            if pop <= boundaries[q + 1]:
                return q
        return n_quantiles - 1

    results = []
    for _, group in predictions.groupby(GROUP_COLS, sort=False):
        ordered = group.sort_values(score_col, ascending=False)
        top_k = ordered.head(k)
        labels = top_k[label_col].to_numpy(dtype=float)
        hr = 1.0 if labels.sum() > 0 else 0.0

        # Assign group to quartile of the relevant item (if any)
        actual = ordered[ordered[label_col].astype(bool)]
        if not actual.empty:
            q = _get_quartile(actual.iloc[0]["Item ID"])
            results.append({"quartile": q, "hr": hr})

    if not results:
        return pd.DataFrame(columns=["quartile", "hr_mean", "count"])

    df = pd.DataFrame(results)
    return df.groupby("quartile").agg(hr_mean=("hr", "mean"), count=("hr", "count")).reset_index()


# ---------------------------------------------------------------------------
# Diversity & novelty
# ---------------------------------------------------------------------------


def compute_intra_list_diversity(
    predictions: pd.DataFrame,
    k: int = 3,
    category_col: str = "Category",
    score_col: str = SCORE_COL,
) -> float:
    """Intra-List Diversity: fraction of distinct categories in top-K per group."""
    if category_col not in predictions.columns:
        logger.warning("Column '%s' not found — returning 0.0 for ILD.", category_col)
        return 0.0
    diversities = []
    for _, group in predictions.groupby(GROUP_COLS, sort=False):
        ordered = group.sort_values(score_col, ascending=False)
        top_k = ordered.head(k)
        n_unique = top_k[category_col].nunique()
        diversities.append(n_unique / k)
    return float(np.mean(diversities)) if diversities else 0.0


def compute_novelty(
    predictions: pd.DataFrame,
    train_data: pd.DataFrame,
    k: int = 3,
    score_col: str = SCORE_COL,
) -> float:
    """Novelty: average negative log-popularity of recommended items."""
    positive_train = train_data[train_data["Interaction"].astype(bool)]
    item_pop = positive_train["Item ID"].value_counts()
    total = item_pop.sum()
    if total == 0:
        return 0.0

    novelties = []
    for _, group in predictions.groupby(GROUP_COLS, sort=False):
        ordered = group.sort_values(score_col, ascending=False)
        top_k = ordered["Item ID"].head(k).tolist()
        for item in top_k:
            p = item_pop.get(item, 1) / total  # smoothed with 1
            novelties.append(-np.log2(p))
    return float(np.mean(novelties)) if novelties else 0.0


def compute_rank_distribution(
    predictions: pd.DataFrame,
    score_col: str = SCORE_COL,
    label_col: str = LABEL_COL,
) -> pd.Series:
    """Distribution of ranks of relevant (Interaction=True) items."""
    ranks = []
    for _, group in predictions.groupby(GROUP_COLS, sort=False):
        ordered = group.sort_values(score_col, ascending=False).reset_index(drop=True)
        relevant = ordered[ordered[label_col].astype(bool)]
        ranks.extend((relevant.index + 1).tolist())
    return pd.Series(ranks, name="rank")


# ---------------------------------------------------------------------------
# Per-category metrics
# ---------------------------------------------------------------------------


def compute_per_category_metrics(
    predictions: pd.DataFrame,
    k: int = 3,
    score_col: str = SCORE_COL,
    label_col: str = LABEL_COL,
    category_col: str = "Category",
) -> pd.DataFrame:
    """Compute HR@K and NDCG@K per category.

    A group's category is determined by the majority category in its candidates.
    Returns an empty DataFrame if category_col is missing from predictions.
    """
    if category_col not in predictions.columns:
        logger.warning("Column '%s' not found in predictions — skipping per-category metrics.", category_col)
        return pd.DataFrame(columns=["category", "hr_mean", "ndcg_mean", "count"])

    records = []
    for _, group in predictions.groupby(GROUP_COLS, sort=False):
        ordered = group.sort_values(score_col, ascending=False)
        # Majority category for this group
        cat = ordered[category_col].mode()
        cat = cat.iloc[0] if not cat.empty else "Unknown"

        labels = ordered[label_col].to_numpy(dtype=float)
        top_k = labels[:k]
        hr = 1.0 if top_k.sum() > 0 else 0.0
        ndcg = _ndcg_at_k(labels, k)
        records.append({"category": cat, "hr": hr, "ndcg": ndcg})

    df = pd.DataFrame(records)
    return (
        df.groupby("category")
        .agg(
            hr_mean=("hr", "mean"),
            ndcg_mean=("ndcg", "mean"),
            count=("hr", "count"),
        )
        .reset_index()
        .sort_values("hr_mean", ascending=False)
    )


# ---------------------------------------------------------------------------
# Summary builders
# ---------------------------------------------------------------------------


def build_performance_table(
    models: List[ModelEvalData],
    k_values: List[int] = DEFAULT_K_VALUES,
) -> pd.DataFrame:
    """Build a summary table of all models' metrics at various K values.

    For models with val_predictions, recomputes metrics.
    For metrics-only models, uses stored metrics.
    """
    rows = []
    for m in models:
        row = {"Model": m.name}

        if m.has_predictions:
            metrics = compute_ranking_metrics(m.val_predictions, k_values=k_values)
            row["MRR"] = compute_mrr(m.val_predictions)
            row["MAP"] = compute_map(m.val_predictions)
        else:
            metrics = m.metrics
            row["MRR"] = np.nan
            row["MAP"] = np.nan

        for k in k_values:
            row[f"HR@{k}"] = metrics.get(f"hr_at_{k}", np.nan)
            row[f"NDCG@{k}"] = metrics.get(f"ndcg_at_{k}", np.nan)

        rows.append(row)

    return pd.DataFrame(rows).set_index("Model")


def build_performance_table_by_segment(
    models: List[ModelEvalData],
    train_customer_ids: set,
    k_values: List[int] = DEFAULT_K_VALUES,
) -> pd.DataFrame:
    """Leaderboard split into Overall / Warm / Cold rows per model.

    Warm = Customer ID present in training split; Cold = absent. Only models
    with materialised predictions are stratified — metrics-only models can't
    be split after the fact.
    """
    rows = []
    for m in models:
        if not m.has_predictions:
            continue
        tagged = classify_cold_warm(m.val_predictions, train_customer_ids)
        segments = {
            "Overall": tagged,
            "Warm": tagged[tagged["segment"] == "warm"],
            "Cold": tagged[tagged["segment"] == "cold"],
        }
        for seg_name, seg_df in segments.items():
            n_users = seg_df["Customer ID"].nunique()
            n_groups = seg_df.groupby(GROUP_COLS, sort=False).ngroups
            row = {
                "Model": m.name,
                "Segment": seg_name,
                "N_users": n_users,
                "N_user_auctions": n_groups,
            }
            if n_groups == 0:
                row["MRR"] = np.nan
                row["MAP"] = np.nan
                for k in k_values:
                    row[f"HR@{k}"] = np.nan
                    row[f"NDCG@{k}"] = np.nan
            else:
                metrics = compute_ranking_metrics(seg_df, k_values=k_values)
                row["MRR"] = compute_mrr(seg_df)
                row["MAP"] = compute_map(seg_df)
                for k in k_values:
                    row[f"HR@{k}"] = metrics.get(f"hr_at_{k}", np.nan)
                    row[f"NDCG@{k}"] = metrics.get(f"ndcg_at_{k}", np.nan)
            rows.append(row)
    return pd.DataFrame(rows).set_index(["Model", "Segment"])


def build_cold_warm_gap_table(
    models: List[ModelEvalData],
    train_customer_ids: set,
    k: int = 3,
) -> pd.DataFrame:
    """Compact Warm vs Cold gap table at a single K.

    One row per model, sorted by Warm HR@k descending. Columns:
    Warm HR@k, Cold HR@k, Gap (×), Warm NDCG@k, Cold NDCG@k.

    The 'Gap' column expresses how much harder cold users are for the model
    (Warm / Cold ratio on HR@k). Smaller = more robust to cold-start.
    """
    rows = []
    for m in models:
        if not m.has_predictions:
            continue
        tagged = classify_cold_warm(m.val_predictions, train_customer_ids)
        warm_df = tagged[tagged["segment"] == "warm"]
        cold_df = tagged[tagged["segment"] == "cold"]

        warm_m = compute_ranking_metrics(warm_df, k_values=[k]) if len(warm_df) else {}
        cold_m = compute_ranking_metrics(cold_df, k_values=[k]) if len(cold_df) else {}

        warm_hr = warm_m.get(f"hr_at_{k}", np.nan)
        cold_hr = cold_m.get(f"hr_at_{k}", np.nan)
        gap = warm_hr / cold_hr if cold_hr and cold_hr > 0 else np.nan

        rows.append({
            "Model": m.name,
            f"Warm HR@{k}": warm_hr,
            f"Cold HR@{k}": cold_hr,
            "Gap (×)": gap,
            f"Warm NDCG@{k}": warm_m.get(f"ndcg_at_{k}", np.nan),
            f"Cold NDCG@{k}": cold_m.get(f"ndcg_at_{k}", np.nan),
        })

    df = pd.DataFrame(rows).set_index("Model")
    return df.sort_values(f"Warm HR@{k}", ascending=False)


def build_bootstrap_table(
    models: List[ModelEvalData],
    k: int = 3,
    metrics: Sequence[str] = ("hr", "ndcg"),
    n_bootstrap: int = 1000,
) -> pd.DataFrame:
    """Build a table with bootstrap confidence intervals for all models."""
    rows = []
    for m in models:
        if not m.has_predictions:
            continue
        per_user = compute_per_user_metrics(m.val_predictions, k=k)
        row = {"Model": m.name}
        for metric in metrics:
            ci = bootstrap_confidence_intervals(per_user, metric_col=metric, n_bootstrap=n_bootstrap)
            row[f"{metric}_mean"] = ci["mean"]
            row[f"{metric}_ci_low"] = ci["ci_low"]
            row[f"{metric}_ci_high"] = ci["ci_high"]
        rows.append(row)
    return pd.DataFrame(rows).set_index("Model")
