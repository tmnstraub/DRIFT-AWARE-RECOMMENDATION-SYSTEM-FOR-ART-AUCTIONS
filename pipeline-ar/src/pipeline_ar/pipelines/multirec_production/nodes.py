"""Nodes for the MultiRec production-training pipeline.

Trains MultiRec on the *combined* train+val cohort to produce a single
production-grade model used to score fresh data going forward. Reuses
``prepare_multirec_package`` and ``train_multirec`` unchanged — the only
substantive difference is the input frame is concatenated and the val
frame is empty (early stopping is disabled, so the empty val never
affects training).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Mapping, Tuple

import pandas as pd

from pipeline_ar.models.multirec import build_multirec_model
from pipeline_ar.utils.multirec_preprocessing import (
    MultiRecPackage,
    prepare_multirec_package,
)
from pipeline_ar.utils.multirec_training import set_global_seed, train_multirec

logger = logging.getLogger(__name__)


def prepare_multirec_production_data(
    train_model_input: pd.DataFrame,
    val_model_input: pd.DataFrame,
    train_candidates: pd.DataFrame,
    feature_metadata: Mapping[str, Any] | None,
    model_input_encoders: Mapping[str, Any] | None,
    params: Dict[str, Any],
    model_input_params: Mapping[str, Any] | None = None,
) -> MultiRecPackage:
    """Concat train + val into a single training cohort and build the
    MultiRec package.

    Early stopping must be off (the val frame passed to
    ``prepare_multirec_package`` is empty by construction here). A
    defensive runtime check confirms this and warns loudly if not.
    """

    early_stopping_enabled = bool(
        (params.get("early_stopping", {}) or {}).get("enabled", False)
    )
    if early_stopping_enabled:
        logger.warning(
            "multirec_production: early_stopping.enabled=true but no val "
            "frame is available (training on train+val combined). Forcing "
            "early stopping OFF for this run."
        )
        params = {**params, "early_stopping": {**params["early_stopping"], "enabled": False}}

    combined = pd.concat([train_model_input, val_model_input], ignore_index=True)
    logger.info(
        "multirec_production: combined train (%d) + val (%d) = %d rows.",
        len(train_model_input), len(val_model_input), len(combined),
    )

    # Empty val_df — prepare_multirec_package only uses val_df to build
    # the candidate-set lookup; the actual train loop's val_df reference
    # is only touched when early stopping is on (we forced it off above).
    empty_val = val_model_input.iloc[0:0].copy()

    return prepare_multirec_package(
        train_df=combined,
        val_df=empty_val,
        candidate_df=train_candidates,
        feature_metadata=feature_metadata,
        model_input_params=model_input_params,
        model_input_encoders=model_input_encoders,
        cfg=params,
    )


def train_multirec_production_model(
    multirec_production_package: MultiRecPackage,
    params: Dict[str, Any],
) -> Tuple[Any, Any, Dict[str, Any]]:
    """Train the production MultiRec on the combined cohort.

    Returns ``(model_instance, preprocessor, history_dict)``. No
    ``val_df`` is persisted — the production model has no held-out val
    by design; the drift reference comes from the original ``multirec``
    pipeline's ``multirec_val_predictions``.
    """
    seed = int(params.get("training", {}).get("seed", 42))
    set_global_seed(seed)
    model = build_multirec_model(multirec_production_package.preprocessor, params)
    history = train_multirec(model, multirec_production_package, params)
    return model, multirec_production_package.preprocessor, {"history": history}
