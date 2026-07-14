"""
Kedro nodes for the Phase-2 drift data-prep pipeline.

These wrappers stay thin — the heavy lifting lives in
``pipeline_ar.utils.drift_data_prep`` and in the already-battle-tested
utilities under ``pipeline_ar.utils`` (cleaning, feature builders,
candidate builders, multirec scoring).

The fresh-batch raw data is read directly from the catalog
(``fresh_hist_data``) — see the published-repo README for instructions on
where to drop the parquet/CSV file.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Mapping, Tuple

import pandas as pd

# Register custom Keras layers (e.g. ReduceSumKeepdims) before the
# TensorFlowModelDataset catalog load tries to deserialize the MultiRec
# SavedModel — otherwise Keras can't locate `multirec>ReduceSumKeepdims`.
import pipeline_ar.models.multirec  # noqa: F401

from pipeline_ar.utils.candidate_builders import (
    CandidateResources,
    generate_candidates_for_split,
)
from pipeline_ar.utils.cleaning_utils import CleaningService
from pipeline_ar.utils.drift_data_prep import (
    assemble_fresh_model_input_frame,
    transform_fresh_text_embeddings,
)
from pipeline_ar.utils.multirec_training import score_multirec

logger = logging.getLogger(__name__)


def clean_fresh(
    fresh_hist_data: pd.DataFrame,
    cleaning_params: Dict[str, Any],
) -> pd.DataFrame:
    """Apply the same CleaningService used in the training cleaning pipeline."""
    return CleaningService(cleaning_params).apply(fresh_hist_data)


def transform_fresh_features(
    fresh_cleaned: pd.DataFrame,
    hist_combined: pd.DataFrame,
    text_embedding_model: Mapping[str, Any],
    fe_params: Dict[str, Any],
) -> pd.DataFrame:
    """Build structured features + text embeddings for the fresh slice.

    ``hist_combined`` (train + val of the training era) is passed as the
    historical context for user-history lag features so returning
    customers' tenure / prior-count features are computed against their
    full real history rather than within-fresh-batch only.
    """
    structured_cfg = fe_params.get("structured") or {}
    return transform_fresh_text_embeddings(
        fresh_cleaned, text_embedding_model, structured_cfg,
        historical_df=hist_combined,
    )


def generate_fresh_candidates(
    fresh_features: pd.DataFrame,
    candidate_resources: CandidateResources,
    candidates_params: Dict[str, Any],
) -> pd.DataFrame:
    """Generate candidate lots for the fresh split using frozen resources."""
    candidates, _ = generate_candidates_for_split(
        split_structured=fresh_features,
        split_features=fresh_features,
        candidate_resources=candidate_resources,
        top_k_category=candidates_params["category"]["top_k"],
        top_k_covisitation=candidates_params["co_visitation"]["top_k"],
        top_k_content=candidates_params["content"]["top_k"],
        max_candidates=candidates_params["combine"]["max_candidates"],
        weights=candidates_params["combine"]["weights"],
    )
    return candidates


def assemble_fresh_model_input(
    fresh_candidates: pd.DataFrame,
    fresh_features: pd.DataFrame,
    feature_metadata: Mapping[str, Any],
    model_input_encoders: Mapping[str, Mapping[str, int]],
    model_input_params: Dict[str, Any],
    drift_prep_params: Dict[str, Any],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build fresh 1+99 eval frames using frozen encoders."""
    eval_sampling = drift_prep_params.get(
        "eval_sampling", {"neg_per_pos": 99, "seed": 1999}
    )
    return assemble_fresh_model_input_frame(
        fresh_candidates=fresh_candidates,
        fresh_features=fresh_features,
        feature_metadata=feature_metadata,
        encoders=model_input_encoders,
        model_input_params=model_input_params,
        eval_sampling=eval_sampling,
    )


def score_fresh_academic(
    multirec_model_instance: Any,
    multirec_preprocessor: Any,
    fresh_eval_model_input_encoded: pd.DataFrame,
    params: Dict[str, Any],
) -> pd.DataFrame:
    """Score the fresh 1+99 eval set with the frozen MultiRec model."""
    batch_size = int(params.get("training", {}).get("batch_size", 1024))
    return score_multirec(
        multirec_model_instance,
        fresh_eval_model_input_encoded,
        multirec_preprocessor,
        batch_size=batch_size,
    )


def concat_train_val(train: pd.DataFrame, val: pd.DataFrame) -> pd.DataFrame:
    """Concatenate the two training-era splits into a single hist frame."""
    combined = pd.concat([train, val], ignore_index=True, sort=False)
    logger.info(
        "concat_train_val: train=%d + val=%d -> hist_combined=%d rows.",
        len(train),
        len(val),
        len(combined),
    )
    return combined
