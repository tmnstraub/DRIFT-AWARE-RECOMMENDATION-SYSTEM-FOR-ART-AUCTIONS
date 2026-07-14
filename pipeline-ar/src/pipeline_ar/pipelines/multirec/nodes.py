"""
Nodes for the MultiRec (paper-faithful) pipeline.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Tuple

import pandas as pd

from pipeline_ar.models.multirec import build_multirec_model
from pipeline_ar.utils.multirec_preprocessing import (
    MultiRecPackage,
    prepare_multirec_package,
)
from pipeline_ar.utils.multirec_training import (
    filter_multirec_eval_frame,
    score_multirec,
    set_global_seed,
    train_multirec,
)
from pipeline_ar.utils.evaluation import evaluate_ranking, log_model_to_mlflow


def prepare_multirec_training_data(
    train_model_input: pd.DataFrame,
    val_model_input: pd.DataFrame,
    train_candidates: pd.DataFrame,
    feature_metadata: Mapping[str, Any] | None,
    model_input_encoders: Mapping[str, Any] | None,
    params: Dict[str, Any],
    model_input_params: Mapping[str, Any] | None = None,
) -> MultiRecPackage:
    return prepare_multirec_package(
        train_df=train_model_input,
        val_df=val_model_input,
        candidate_df=train_candidates,
        feature_metadata=feature_metadata,
        model_input_params=model_input_params,
        model_input_encoders=model_input_encoders,
        cfg=params,
    )


def train_multirec_model(
    multirec_package: MultiRecPackage,
    params: Dict[str, Any],
) -> Tuple[Any, Any, pd.DataFrame, Dict[str, Any]]:
    """
    Train MultiRec and return persistable components.

    Returns a 4-tuple:
      - model_instance: the trained ``tf.keras.Model`` (persisted via
        ``TensorFlowModelDataset``).
      - preprocessor: the fitted ``MultiRecPreprocessor`` (persisted via
        ``PickleDataset``).
      - val_df: the validation frame cached at training time (persisted
        as parquet — needed by downstream ``evaluate_multirec_model``
        and for standalone fresh scoring in Phase 2 drift detection).
      - history: training history dict for MLflow logging.

    ``assemble_multirec_artifact`` adapts these back into the dict
    shape expected by the existing scoring / evaluation nodes.
    """
    # Seed BEFORE building the model so Keras kernel initializers
    # draw from a reproducible RNG state.
    seed = int(params.get("training", {}).get("seed", 42))
    set_global_seed(seed)
    model = build_multirec_model(multirec_package.preprocessor, params)
    history = train_multirec(model, multirec_package, params)
    return (
        model,
        multirec_package.preprocessor,
        multirec_package.val_df,
        {"history": history},
    )


def assemble_multirec_artifact(
    model_instance: Any,
    preprocessor: Any,
    val_df: pd.DataFrame,
) -> Dict[str, Any]:
    """Rebuild the legacy dict-shaped artifact from persisted components."""
    return {
        "model_type": "multirec_tf",
        "model_instance": model_instance,
        "preprocessor": preprocessor,
        "val_df": val_df,
    }


def score_multirec_academic(
    multirec_model_artifact: Dict[str, Any],
    eval_data: pd.DataFrame,
    params: Dict[str, Any],
) -> pd.DataFrame:
    """Score the academic evaluation set (1+99 random negatives) with MultiRec."""
    model = multirec_model_artifact.get("model_instance")
    preprocessor = multirec_model_artifact.get("preprocessor")
    if model is None or preprocessor is None:
        raise ValueError("MultiRec artifact missing model_instance or preprocessor.")
    batch_size = int(params.get("training", {}).get("batch_size", 1024))
    return score_multirec(model, eval_data, preprocessor, batch_size=batch_size)


def evaluate_multirec_model(
    multirec_model_artifact: Dict[str, Any],
    multirec_training_history: Dict[str, Any],
    multirec_val_predictions: pd.DataFrame,
    params: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    eval_cfg = params.get("evaluation", {})
    top_k = eval_cfg.get("top_k", 3)
    if isinstance(top_k, (list, tuple)):
        primary_k = int(top_k[0]) if top_k else 3
    else:
        primary_k = int(top_k)
    label_col = params.get("label_column", "Interaction")

    filtered = filter_multirec_eval_frame(
        multirec_val_predictions,
        params,
        label_col,
    )
    metrics = evaluate_ranking(
        filtered,
        primary_k,
        label_col,
        text_cols=[],
    )
    mlflow_cfg = params.get("mlflow", {})
    mlflow_info = log_model_to_mlflow(
        mlflow_cfg,
        params,
        multirec_training_history,
        metrics,
        multirec_model_artifact,
    )
    return metrics, mlflow_info
