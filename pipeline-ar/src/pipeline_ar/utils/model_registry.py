"""Registry of available models and their training/evaluation hooks."""

from __future__ import annotations

from typing import Any, Dict
import logging
import numpy as np


ModelEntry = Dict[str, Any]


def _deepfm_build_package(train_df, val_df, params):
    from pipeline_ar.pipelines.deepfm.nodes import reduce_text_for_deepfm, build_deepfm_datasets

    train_red, val_red, reducer = reduce_text_for_deepfm(train_df, val_df, params)
    train_data, val_data, mapping = build_deepfm_datasets(train_red, val_red, params)
    return {
        "train_data": train_data,
        "val_data": val_data,
        "mapping": mapping,
        "reducer": reducer,
        "val_df": val_red,
    }


def _deepfm_train(package, params):
    from pipeline_ar.pipelines.deepfm.nodes import train_deepfm_model

    # Ensure dropout_deep length matches deep_layers + 1
    train_cfg = params.get("training", {})
    deep_layers = train_cfg.get("deep_layers", [128, 64])
    dropout_deep = train_cfg.get("dropout_deep", [0.5, 0.5, 0.5])
    required_len = len(deep_layers) + 1
    if len(dropout_deep) != required_len:
        adjusted = dropout_deep[:required_len] if len(dropout_deep) > required_len else (
            dropout_deep + [dropout_deep[-1]] * (required_len - len(dropout_deep))
        )
        params = {**params, "training": {**train_cfg, "dropout_deep": adjusted}}

    artifact, history = train_deepfm_model(
        package["train_data"],
        package["val_data"],
        package["mapping"],
        params,
    )
    artifact["feature_mapping"] = package["mapping"]
    artifact["text_reducer"] = package.get("reducer")
    artifact["val_df"] = package.get("val_df")
    return artifact, history, None


def _deepfm_eval_adapter(artifact, history, val_preds_unused, params, eval_fn_unused):
    from pipeline_ar.utils.evaluation import add_deepfm_scores, evaluate_ranking

    val_df = artifact.get("val_df")
    model = artifact.get("model_instance")
    mapping = artifact.get("feature_mapping")
    if val_df is None or model is None or mapping is None:
        raise ValueError("DeepFM adapter requires val_df, model_instance, and feature_mapping in artifact.")
    label_col = params.get("label_column", "Interaction")
    eval_cfg = params.get("evaluation", {})
    top_k = eval_cfg.get("top_k", 3)
    if isinstance(top_k, (list, tuple)):
        primary_k = int(top_k[0]) if top_k else 3
    else:
        primary_k = int(top_k)
    text_cols = [c for c in val_df.columns if c.startswith("text_emb_")]
    scored = add_deepfm_scores(
        val_df,
        model,
        mapping,
        label_col,
        fill_numeric=float(params.get("fill_numeric", 0.0)),
    )
    metrics = evaluate_ranking(
        scored,
        primary_k,
        label_col,
        text_cols,
    )
    return metrics


def _deepfm_entry() -> ModelEntry:
    return {
        "build_package": _deepfm_build_package,
        "train": _deepfm_train,
        "evaluate": None,
        "eval_adapter": _deepfm_eval_adapter,
        "primary_metric": "hr_at_k",
        "secondary_metric": "ndcg_at_k",
    }


def _aaneumf_build_package(train_df, val_df, params):
    from pipeline_ar.pipelines.aaneumf.nodes import prepare_aaneumf_training_data

    return prepare_aaneumf_training_data(
        train_df,
        val_df,
        feature_metadata=None,
        model_input_encoders=None,
        params=params,
        model_input_params=None,
    )


def _aaneumf_train(package, params):
    from pipeline_ar.pipelines.aaneumf.nodes import train_aaneumf_model

    artifact, history = train_aaneumf_model(package, params)
    return artifact, history, None


def _aaneumf_eval_adapter(artifact, history, val_preds_unused, params, eval_fn_unused):
    from pipeline_ar.utils.aaneumf_preprocessing import predict_aaneumf_logits
    from pipeline_ar.utils.evaluation import evaluate_ranking

    model = artifact.get("model_instance")
    preprocessor = artifact.get("preprocessor")
    val_frame = artifact.get("val_frame")
    if model is None or preprocessor is None or val_frame is None:
        raise ValueError("AANeuMF adapter requires model_instance, preprocessor, and val_frame in artifact.")
    logits = predict_aaneumf_logits(
        model,
        val_frame,
        preprocessor,
        batch_size=int(params.get("training", {}).get("batch_size", 1024)),
    )
    scored = val_frame.copy()
    scored["interaction_logits"] = logits
    probs = np.where(
        logits >= 0,
        1.0 / (1.0 + np.exp(-logits)),
        np.exp(logits) / (1.0 + np.exp(logits)),
    )
    scored["interaction_probs"] = probs

    label_col = params.get("label_column", "Interaction")
    eval_cfg = params.get("evaluation", {})
    top_k = eval_cfg.get("top_k", 3)
    if isinstance(top_k, (list, tuple)):
        primary_k = int(top_k[0]) if top_k else 3
    else:
        primary_k = int(top_k)
    metrics = evaluate_ranking(scored, primary_k, label_col, text_cols=[])
    return metrics


def _aaneumf_entry() -> ModelEntry:
    return {
        "build_package": _aaneumf_build_package,
        "train": _aaneumf_train,
        "evaluate": None,
        "eval_adapter": _aaneumf_eval_adapter,
        "primary_metric": "hr_at_k",
        "secondary_metric": "ndcg_at_k",
    }


def _multirec_build_package(train_df, val_df, params):
    from pipeline_ar.utils.multirec_preprocessing import prepare_multirec_package

    return prepare_multirec_package(
        train_df=train_df,
        val_df=val_df,
        candidate_df=train_df,
        feature_metadata=None,
        model_input_params=None,
        model_input_encoders=None,
        cfg=params,
    )


def _multirec_train(package, params):
    from pipeline_ar.models.multirec import build_multirec_model
    from pipeline_ar.utils.multirec_training import train_multirec

    model = build_multirec_model(package.preprocessor, params)
    history = train_multirec(model, package, params)
    artifact = {
        "model_type": "multirec_tf",
        "model_instance": model,
        "preprocessor": package.preprocessor,
        "val_df": package.val_df,
    }
    return artifact, {"history": history}, None


def _multirec_eval_adapter(artifact, history, val_preds_unused, params, eval_fn_unused):
    from pipeline_ar.utils.multirec_training import (
        filter_multirec_eval_frame,
        score_multirec,
    )
    from pipeline_ar.utils.evaluation import evaluate_ranking

    model = artifact.get("model_instance")
    preprocessor = artifact.get("preprocessor")
    val_df = artifact.get("val_df")
    if model is None or preprocessor is None or val_df is None:
        raise ValueError("MultiRec adapter requires model_instance, preprocessor, and val_df in artifact.")
    scored = score_multirec(
        model,
        val_df,
        preprocessor,
        batch_size=int(params.get("training", {}).get("batch_size", 1024)),
    )
    label_col = params.get("label_column", "Interaction")
    eval_cfg = params.get("evaluation", {})
    top_k = eval_cfg.get("top_k", 3)
    primary_k = int(top_k[0]) if isinstance(top_k, (list, tuple)) else int(top_k)
    filtered = filter_multirec_eval_frame(scored, params, label_col)
    metrics = evaluate_ranking(
        filtered, primary_k, label_col, text_cols=[], auxiliary_label_columns=[]
    )
    return metrics


def _multirec_entry() -> ModelEntry:
    return {
        "build_package": _multirec_build_package,
        "train": _multirec_train,
        "evaluate": None,
        "eval_adapter": _multirec_eval_adapter,
        "primary_metric": "hr_at_k",
        "secondary_metric": "ndcg_at_k",
    }



def _dssm_build_package(train_df, val_df, params):
    from pipeline_ar.pipelines.dssm.nodes import prepare_dssm_training_data

    return prepare_dssm_training_data(
        train_df,
        val_df,
        feature_metadata=None,
        model_input_encoders=None,
        params=params,
        model_input_params=None,
    )


def _dssm_train(package, params):
    from pipeline_ar.pipelines.dssm.nodes import train_dssm_model

    artifact, history = train_dssm_model(package, params)
    return artifact, history, None


def _dssm_eval_adapter(artifact, history, val_preds_unused, params, eval_fn_unused):
    from pipeline_ar.utils.dssm_preprocessing import predict_dssm_scores
    from pipeline_ar.utils.evaluation import evaluate_ranking

    model = artifact.get("model_instance")
    preprocessor = artifact.get("preprocessor")
    val_frame = artifact.get("val_frame")
    if model is None or preprocessor is None or val_frame is None:
        raise ValueError("DSSM adapter requires model_instance, preprocessor, and val_frame in artifact.")
    scores = predict_dssm_scores(
        model,
        val_frame,
        preprocessor,
        batch_size=int(params.get("training", {}).get("batch_size", 1024)),
    )
    scored = val_frame.copy()
    scored["interaction_logits"] = scores
    probs = np.where(
        scores >= 0,
        1.0 / (1.0 + np.exp(-scores)),
        np.exp(scores) / (1.0 + np.exp(scores)),
    )
    scored["interaction_probs"] = probs

    label_col = params.get("label_column", "Interaction")
    eval_cfg = params.get("evaluation", {})
    top_k = eval_cfg.get("top_k", 3)
    if isinstance(top_k, (list, tuple)):
        primary_k = int(top_k[0]) if top_k else 3
    else:
        primary_k = int(top_k)
    metrics = evaluate_ranking(scored, primary_k, label_col, text_cols=[])
    return metrics


def _dssm_entry() -> ModelEntry:
    return {
        "build_package": _dssm_build_package,
        "train": _dssm_train,
        "evaluate": None,
        "eval_adapter": _dssm_eval_adapter,
        "primary_metric": "hr_at_k",
        "secondary_metric": "ndcg_at_k",
    }


def get_model_registry() -> Dict[str, ModelEntry]:
    """Return mapping of model keys to their handlers."""
    registry: Dict[str, ModelEntry] = {}
    try:
        registry["deepfm"] = _deepfm_entry()
    except Exception as exc:
        logging.getLogger(__name__).warning("Skipping deepfm registry: %s", exc)
    try:
        registry["aaneumf"] = _aaneumf_entry()
    except Exception as exc:
        logging.getLogger(__name__).warning("Skipping aaneumf registry: %s", exc)
    try:
        registry["multirec"] = _multirec_entry()
    except Exception as exc:
        logging.getLogger(__name__).warning("Skipping multirec registry: %s", exc)
    try:
        registry["dssm"] = _dssm_entry()
    except Exception as exc:
        logging.getLogger(__name__).warning("Skipping dssm registry: %s", exc)
    return registry


def get_model_entry(model_key: str) -> ModelEntry:
    registry = get_model_registry()
    if model_key not in registry:
        raise KeyError(f"Unknown model_key '{model_key}'. Available: {list(registry.keys())}")
    return registry[model_key]
