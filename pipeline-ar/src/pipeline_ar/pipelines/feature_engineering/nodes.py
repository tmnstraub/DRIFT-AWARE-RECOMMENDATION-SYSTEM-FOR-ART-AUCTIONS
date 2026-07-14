"""
Nodes for feature engineering pipeline.
"""

from __future__ import annotations

import logging
from typing import Dict, Tuple

import pandas as pd

from pipeline_ar.utils import run_validation, summarize_validation_failure
from pipeline_ar.utils.feature_builders import (
    StructuredFeatureResult,
    build_structured_feature_set,
    generate_text_embeddings,
)

logger = logging.getLogger(__name__)


def build_structured_features(
    train: pd.DataFrame,
    val: pd.DataFrame,
    params: Dict,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """
    Create leakage-safe structured features for train and validation splits.
    """
    if "structured" not in params:
        raise ValueError("Feature engineering parameters must include a 'structured' section.")
    result: StructuredFeatureResult = build_structured_feature_set(
        train=train,
        val=val,
        config=params["structured"],
    )
    metadata = {
        "user_feature_columns": result.user_feature_columns,
        "item_feature_columns": result.item_feature_columns,
        "global_feature_columns": result.global_feature_columns,
    }
    return result.train_features, result.val_features, metadata


def enrich_with_text_embeddings(
    train_structured: pd.DataFrame,
    val_structured: pd.DataFrame,
    params: Dict,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """
    Add text embeddings to the structured feature tables.
    """
    if "text_embeddings" not in params:
        raise ValueError("Feature engineering parameters must include a 'text_embeddings' section.")
    embedding_result = generate_text_embeddings(
        train=train_structured,
        val=val_structured,
        config=params["text_embeddings"],
    )
    return (
        embedding_result.train_features,
        embedding_result.val_features,
        embedding_result.model_artifacts,
    )


def _validate_feature_frame(
    df: pd.DataFrame,
    schema_definition,
    split_name: str,
) -> pd.DataFrame:
    validation_result, validation_df = run_validation(df, schema_definition)
    success = getattr(validation_result, "success", False)
    if not success:
        summary = summarize_validation_failure(validation_df)
        logger.warning(
            "Great Expectations validation reported failures for %s. First issues:\n%s",
            split_name,
            summary,
        )
    else:
        logger.info(
            "Great Expectations validation succeeded for %s with %d expectations.",
            split_name,
            len(validation_df),
        )
    validation_df = validation_df.copy()
    validation_df.insert(0, "split", split_name)
    return validation_df


def validate_train_final_features(
    train_features: pd.DataFrame,
    schema_definition,
) -> pd.DataFrame:
    """Validate final train feature set (with text embeddings)."""
    return _validate_feature_frame(train_features, schema_definition, "train_features")


def validate_val_final_features(
    val_features: pd.DataFrame,
    schema_definition,
) -> pd.DataFrame:
    """Validate final validation feature set (with text embeddings)."""
    return _validate_feature_frame(val_features, schema_definition, "val_features")
