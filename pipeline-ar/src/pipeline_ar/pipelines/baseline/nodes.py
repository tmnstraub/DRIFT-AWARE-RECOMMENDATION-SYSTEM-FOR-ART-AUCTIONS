"""Node functions for baseline recommendation models."""

from __future__ import annotations

import logging
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

from pipeline_ar.utils.evaluation import evaluate_ranking, log_model_to_mlflow

logger = logging.getLogger(__name__)


def compute_category_popularity(
    train_model_input: pd.DataFrame,
    params: Dict[str, Any],
) -> Dict[str, int]:
    """Count positive interactions per Category in training data."""
    label_col = params.get("label_column", "Interaction")
    positives = train_model_input[train_model_input[label_col].astype(bool)]
    counts = positives["Category"].value_counts().to_dict()
    logger.info(
        "Category popularity: %d categories, max count=%d",
        len(counts),
        max(counts.values()) if counts else 0,
    )
    return counts


def score_top_popular(
    val_eval_model_input: pd.DataFrame,
    category_popularity: Dict[str, int],
    params: Dict[str, Any],
) -> pd.DataFrame:
    """Score candidates by their category's popularity count.

    Adds small random noise to break ties within the same category,
    preventing the stable-sort artifact where the positive item
    (always first in the eval set) would rank first among tied items.
    """
    seed = params.get("random_seed", 42)
    rng = np.random.RandomState(seed)

    scored = val_eval_model_input.copy()
    base_scores = scored["Category"].map(category_popularity).fillna(0).astype(float)
    # Noise is small relative to the gap between any two distinct popularity counts (≥1)
    noise = rng.uniform(0, 0.01, size=len(scored))
    scored["interaction_logits"] = base_scores + noise
    logger.info(
        "TopPopular scoring: %d rows, %d unique categories mapped",
        len(scored),
        scored["Category"].nunique(),
    )
    return scored


def evaluate_baseline(
    scored_df: pd.DataFrame,
    params: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Compute ranking metrics and optionally log to MLflow."""
    eval_cfg = params.get("evaluation", {})
    top_k = eval_cfg.get("top_k", 3)
    if isinstance(top_k, (list, tuple)):
        primary_k = int(top_k[0]) if top_k else 3
    else:
        primary_k = int(top_k)

    label_col = params.get("label_column", "Interaction")
    metrics = evaluate_ranking(scored_df, primary_k, label_col, text_cols=[])
    logger.info("Baseline evaluation metrics: %s", metrics)

    mlflow_cfg = params.get("mlflow", {})
    mlflow_info = log_model_to_mlflow(
        mlflow_cfg,
        params,
        {},
        metrics,
        {},
    )
    return metrics, mlflow_info
