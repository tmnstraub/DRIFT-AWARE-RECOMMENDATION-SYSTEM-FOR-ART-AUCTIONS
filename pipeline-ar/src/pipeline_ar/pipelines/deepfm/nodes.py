"""
Nodes for the DeepFM pipeline.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, Tuple, List
import numpy as np
import pandas as pd

# Set TF env vars before importing TensorFlow to avoid noisy logging/locks
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
# NOTE: PYTHONHASHSEED must be set in the shell BEFORE the interpreter starts
# (CPython reads it during initialization). Setting it here is a no-op.
# To get hash-randomization-free runs: `PYTHONHASHSEED=0 kedro run --pipeline deepfm`.

import tensorflow as tf
from sklearn.metrics import roc_auc_score

from pipeline_ar.utils import (
    DeepFMMapping,
    build_feature_mapping,
    dataframe_to_deepfm_arrays,
    reduce_text_embeddings,
    add_deepfm_scores,
    evaluate_ranking,
    log_model_to_mlflow,
    compute_numeric_stats,
)

logger = logging.getLogger(__name__)


def _safe_roc_auc(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if not np.all(mask):
        dropped = int(len(y_true) - mask.sum())
        logger.warning("DeepFM eval metric dropped %d samples with NaN/inf predictions.", dropped)
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    if y_true.size == 0 or len(np.unique(y_true)) < 2:
        logger.warning("DeepFM eval metric fallback triggered due to insufficient valid targets.")
        return float("nan")
    return roc_auc_score(y_true, y_pred)


def _encode_string_categories(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    categorical_cols: List[str],
    *,
    missing_token: str = "__DEEPFM_MISSING__",
) -> Dict[str, Dict[str, int]]:
    """
    Convert string/object categorical columns to integer codes so downstream DeepFM utilities
    can assign contiguous feature IDs. Validation columns receive NaN for unseen categories
    to leverage the unknown bucket.

    Returns a dict of {col_name: {string_value: int_code}} for each encoded column.
    """
    label_maps: Dict[str, Dict[str, int]] = {}
    encoded_cols = []
    for col in categorical_cols:
        if col not in train_df.columns:
            continue
        if pd.api.types.is_numeric_dtype(train_df[col]):
            continue
        series = train_df[col].fillna(missing_token).astype(str)
        uniques = pd.Index(series).unique().tolist()
        mapping = {val: idx for idx, val in enumerate(uniques)}
        train_df[col] = series.map(mapping).astype("int64")

        if col in val_df.columns:
            val_series = val_df[col].fillna(missing_token).astype(str)
            val_df[col] = val_series.map(mapping).astype("float64")
        label_maps[col] = mapping
        encoded_cols.append(col)

    if encoded_cols:
        logger.info("DeepFM: encoded string categorical columns: %s", encoded_cols)
    return label_maps


def reduce_text_for_deepfm(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    params: Dict[str, Any],
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Reduce text embedding columns (e.g., text_emb_*) to a smaller dimension for DeepFM.
    """
    text_cfg = params.get("text_reduction", {})
    prefix = text_cfg.get("prefix", "text_emb_")
    n_components = int(text_cfg.get("n_components", 16))
    random_state = text_cfg.get("random_state")

    logger.info(
        "DeepFM: reducing text embeddings (prefix='%s', components=%d).",
        prefix,
        n_components,
    )
    reduced_train, reduced_val, reducer, actual_components = reduce_text_embeddings(
        train_df,
        val_df,
        prefix=prefix,
        n_components=n_components,
        random_state=random_state,
    )
    if reducer is None:
        logger.info("DeepFM: no text columns matched prefix '%s'; skipping reduction.", prefix)
    else:
        logger.info(
            "DeepFM: text embeddings reduced and appended with prefix '%sreduced_'.",
            prefix,
        )

    return reduced_train, reduced_val, reducer


def build_deepfm_datasets(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    params: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any], DeepFMMapping]:
    """
    Build Xi/Xv/y arrays and feature mapping for DeepFM from encoded model input tables.
    """
    train_df = train_df.copy()
    val_df = val_df.copy()

    cfg = params
    label_col = cfg["label_column"]
    categorical_cols = cfg.get("categorical_columns", [])
    numeric_cols = cfg.get("numeric_columns", [])
    text_cfg = cfg.get("text_reduction", {})
    text_prefix = text_cfg.get("prefix", "text_emb_")
    reduced_prefix = f"{text_prefix}reduced_"
    reduced_cols = [c for c in train_df.columns if c.startswith(reduced_prefix)]
    if reduced_cols:
        numeric_cols = list(numeric_cols) + reduced_cols

    # Keep only columns that exist
    cat_present = [c for c in categorical_cols if c in train_df.columns]
    num_present = [c for c in numeric_cols if c in train_df.columns]
    missing_cats = set(categorical_cols) - set(cat_present)
    missing_nums = set(numeric_cols) - set(num_present)
    if missing_cats:
        logger.warning("DeepFM categorical columns missing and skipped: %s", sorted(missing_cats))
    if missing_nums:
        logger.warning("DeepFM numeric columns missing and skipped: %s", sorted(missing_nums))

    label_maps = _encode_string_categories(train_df, val_df, cat_present)

    numeric_stats = compute_numeric_stats(train_df, num_present)

    mapping = build_feature_mapping(train_df, cat_present, num_present)
    mapping.numeric_stats = numeric_stats
    mapping.cat_label_maps = label_maps

    Xi_train, Xv_train, y_train = dataframe_to_deepfm_arrays(
        train_df, mapping, label_col, fill_numeric=float(cfg.get("fill_numeric", 0.0))
    )
    Xi_val, Xv_val, y_val = dataframe_to_deepfm_arrays(
        val_df, mapping, label_col, fill_numeric=float(cfg.get("fill_numeric", 0.0))
    )

    train_payload = {"Xi": Xi_train, "Xv": Xv_train, "y": y_train}
    val_payload = {"Xi": Xi_val, "Xv": Xv_val, "y": y_val}
    logger.info(
        "DeepFM datasets built: train_rows=%d, val_rows=%d, categorical_fields=%d, numeric_fields=%d.",
        len(Xi_train),
        len(Xi_val),
        len(mapping.categorical_fields),
        len(mapping.numeric_fields),
    )
    return train_payload, val_payload, mapping


def train_deepfm_model(
    train_data: Dict[str, Any],
    val_data: Dict[str, Any],
    mapping: DeepFMMapping,
    params: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Train the DeepFM model using prepared Xi/Xv/y payloads.
    """
    from pipeline_ar.models.deepfm import DeepFM

    try:
        tf.config.threading.set_intra_op_parallelism_threads(1)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    except Exception:
        # TensorFlow 1.x compat or already set; ignore
        pass
    train_cfg = params.get("training", {})
    activation_name = str(train_cfg.get("activation", "relu")).lower()
    if activation_name == "tanh":
        activation_fn = tf.nn.tanh
    else:
        activation_fn = tf.nn.relu

    logger.info(
        "Starting DeepFM training: train_rows=%d, val_rows=%d, epochs=%d, batch_size=%d.",
        len(train_data["y"]),
        len(val_data["y"]),
        int(train_cfg.get("epoch", 10)),
        int(train_cfg.get("batch_size", 1024)),
    )

    deep_layers = train_cfg.get("deep_layers", [128, 64])
    dropout_deep = train_cfg.get("dropout_deep", [0.5, 0.5, 0.5])
    # Ensure dropout_deep length = len(deep_layers) + 1
    required_len = len(deep_layers) + 1
    if len(dropout_deep) < required_len:
        dropout_deep = dropout_deep + [dropout_deep[-1]] * (required_len - len(dropout_deep))
    elif len(dropout_deep) > required_len:
        dropout_deep = dropout_deep[:required_len]

    model = DeepFM(
        feature_size=mapping.feature_size,
        field_size=mapping.field_size,
        embedding_size=int(train_cfg.get("embedding_size", 8)),
        dropout_fm=train_cfg.get("dropout_fm", [1.0, 1.0]),
        deep_layers=deep_layers,
        dropout_deep=dropout_deep,
        deep_layers_activation=activation_fn,
        epoch=int(train_cfg.get("epoch", 10)),
        batch_size=int(train_cfg.get("batch_size", 1024)),
        learning_rate=float(train_cfg.get("learning_rate", 0.001)),
        optimizer_type=train_cfg.get("optimizer_type", "adam"),
        batch_norm=int(train_cfg.get("batch_norm", 0)),
        batch_norm_decay=float(train_cfg.get("batch_norm_decay", 0.995)),
        verbose=train_cfg.get("verbose", False),
        random_seed=int(train_cfg.get("random_seed", 2016)),
        use_fm=bool(train_cfg.get("use_fm", True)),
        use_deep=bool(train_cfg.get("use_deep", True)),
        loss_type=train_cfg.get("loss_type", "logloss"),
        l2_reg=float(train_cfg.get("l2_reg", 0.0)),
        use_gpu_if_available=bool(train_cfg.get("use_gpu_if_available", True)),
        eval_metric=_safe_roc_auc,
        diagnose_nans=bool(train_cfg.get("diagnose_nans", False)),
        early_stopping_patience=int(train_cfg.get("early_stopping_patience", 5)),
        head_mode=str(train_cfg.get("head_mode", "additive")).lower(),
    )

    Xi_train, Xv_train, y_train = train_data["Xi"], train_data["Xv"], train_data["y"]
    Xi_val, Xv_val, y_val = val_data["Xi"], val_data["Xv"], val_data["y"]

    model.fit(
        Xi_train,
        Xv_train,
        y_train,
        Xi_val,
        Xv_val,
        y_val,
        early_stopping=train_cfg.get("early_stopping", False),
    )

    ckpt_path = train_cfg.get("checkpoint_path", "data/06_models/deepfm_model.ckpt")
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    model.saver.save(model.sess, ckpt_path)

    artifact = {
        "model_type": "deepfm_tf1",
        "feature_mapping": mapping.__dict__,
        "model_instance": model,
        "checkpoint_path": ckpt_path,
    }
    history = {"train_metric": model.train_result, "val_metric": model.valid_result}
    last_train = model.train_result[-1] if model.train_result else None
    last_val = model.valid_result[-1] if model.valid_result else None
    logger.info(
        "DeepFM training finished. head_mode=%s. Last metrics -> train: %s, val: %s. "
        "Checkpoint saved to %s (note: checkpoints are not interchangeable across head_modes).",
        model.head_mode,
        f"{last_train:.4f}" if last_train is not None else "n/a",
        f"{last_val:.4f}" if last_val is not None else "n/a",
        ckpt_path,
    )
    return artifact, history


def score_deepfm_eval(
    model_artifact: Dict[str, Any],
    feature_mapping,
    eval_df: pd.DataFrame,
    text_reducer,
    params: Dict[str, Any],
) -> pd.DataFrame:
    """
    Score evaluation candidates with DeepFM and attach logits/probs.
    """
    fill_numeric = float(params.get("fill_numeric", 0.0))
    text_cfg = params.get("text_reduction", {})
    prefix = text_cfg.get("prefix", "text_emb_")
    n_components = int(text_cfg.get("n_components", 16))

    logger.info("Scoring DeepFM on %d evaluation rows.", len(eval_df))
    eval_processed = eval_df.copy()
    if text_reducer is not None:
        text_cols = sorted([c for c in eval_processed.columns if c.startswith(prefix)])
        if text_cols:
            text_values = eval_processed[text_cols].fillna(0.0)
            reduced = text_reducer.transform(text_values)
            actual_components = reduced.shape[1]
            reduced_cols = [f"{prefix}reduced_{i}" for i in range(actual_components)]
            eval_processed = eval_processed.drop(columns=text_cols)
            for i, col in enumerate(reduced_cols):
                eval_processed[col] = reduced[:, i]
            logger.info("Applied text reducer to %d evaluation text columns.", len(text_cols))

    # Apply string→int label encoding using the saved mappings from training
    if not isinstance(feature_mapping, DeepFMMapping):
        feature_mapping = DeepFMMapping(**feature_mapping)
    missing_token = "__DEEPFM_MISSING__"
    for col, label_map in feature_mapping.cat_label_maps.items():
        if col in eval_processed.columns and not pd.api.types.is_numeric_dtype(eval_processed[col]):
            series = eval_processed[col].fillna(missing_token).astype(str)
            eval_processed[col] = series.map(label_map).astype("float64")
            logger.info("Encoded eval categorical '%s' using saved label map.", col)

    model = model_artifact.get("model_instance")
    if model is None:
        raise ValueError("DeepFM model instance not available in artifact. Train and pass live model.")
    scored = add_deepfm_scores(
        eval_processed,
        model,
        feature_mapping,
        label_column=params.get("label_column", "Interaction"),
        fill_numeric=fill_numeric,
    )
    logger.info("DeepFM scoring complete for %d rows.", len(scored))
    return scored


def evaluate_deepfm_model(
    model_artifact: Dict[str, Any],
    training_history: Dict[str, Any],
    val_predictions: pd.DataFrame,
    params: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Compute HR/NDCG and log to MLflow similar to the PyTorch ranker.
    """
    eval_cfg = params.get("evaluation", {})
    top_k = eval_cfg.get("top_k", 3)
    if isinstance(top_k, (list, tuple)):
        primary_k = int(top_k[0]) if top_k else 3
    else:
        primary_k = int(top_k)
    label_col = params.get("label_column", "Interaction")
    text_cols = [c for c in val_predictions.columns if c.startswith("text_emb_")]  # after reduction none expected

    logger.info(
        "Evaluating DeepFM model on %d validation candidates (top_k=%d).",
        len(val_predictions),
        primary_k,
    )
    metrics = evaluate_ranking(
        val_predictions,
        primary_k,
        label_col,
        text_cols,
    )
    logger.info("DeepFM evaluation metrics: %s", metrics)

    mlflow_cfg = params.get("mlflow", {})
    artifact = {
        "model_type": "deepfm_tf1",
        "label_columns": {"interaction": label_col},
        "objective_weights": {"interaction": 1.0},
    }
    mlflow_info = log_model_to_mlflow(
        mlflow_cfg,
        params,
        training_history,
        metrics,
        artifact,
    )
    return metrics, mlflow_info
