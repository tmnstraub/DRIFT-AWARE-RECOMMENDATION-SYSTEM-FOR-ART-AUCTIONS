"""
Nodes for the DSSM (Deep Structured Semantic Model) pipeline.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Mapping, Tuple

import numpy as np
import pandas as pd
import tensorflow as tf

from pipeline_ar.models.dssm import build_dssm_model
from pipeline_ar.utils.dssm_preprocessing import (
    DSSMTrainingPackage,
    predict_dssm_scores,
    prepare_dssm_training_package,
)
from pipeline_ar.utils.evaluation import evaluate_ranking, log_model_to_mlflow

logger = logging.getLogger(__name__)


def _make_softmax_loss(group_size: int):
    """Create a grouped softmax cross-entropy loss for DSSM.

    Assumes rows are organized in contiguous groups of ``group_size``,
    where the first row in each group is the positive.
    """

    def _loss(y_true, y_pred):
        # y_pred: (batch_size, 1) — gamma-scaled cosine similarities
        logits = tf.reshape(y_pred, (-1, group_size))  # (num_groups, group_size)
        # Label is always 0: positive is first in each group
        labels = tf.zeros(tf.shape(logits)[0], dtype=tf.int32)
        return tf.keras.losses.sparse_categorical_crossentropy(
            labels, logits, from_logits=True,
        )

    _loss.__name__ = "softmax_loss"
    return _loss


class _GroupAccuracy(tf.keras.metrics.Metric):
    """Fraction of groups where the positive (index 0) has the highest logit."""

    def __init__(self, group_size: int, name: str = "group_acc", **kwargs):
        super().__init__(name=name, **kwargs)
        self._group_size = group_size
        self.correct = self.add_weight(name="correct", initializer="zeros")
        self.total = self.add_weight(name="total", initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        logits = tf.reshape(y_pred, (-1, self._group_size))
        top_idx = tf.argmax(logits, axis=1, output_type=tf.int32)
        correct = tf.reduce_sum(tf.cast(tf.equal(top_idx, 0), tf.float32))
        self.correct.assign_add(correct)
        self.total.assign_add(tf.cast(tf.shape(logits)[0], tf.float32))

    def result(self):
        return tf.math.divide_no_nan(self.correct, self.total)

    def reset_state(self):
        self.correct.assign(0.0)
        self.total.assign(0.0)


def _build_grouped_dataset(
    inputs: Dict[str, np.ndarray],
    labels: np.ndarray,
    group_size: int,
    batch_size: int,
    shuffle: bool = True,
) -> tf.data.Dataset:
    """Build a ``tf.data.Dataset`` that preserves group contiguity.

    Groups are shuffled each epoch (if *shuffle* is True), but rows
    within each group stay in order (positive first). Both ``usable``
    and ``batch_size`` are multiples of ``group_size``, so any final
    short batch is also a multiple of ``group_size`` and the
    ``tf.reshape(y_pred, (-1, group_size))`` in the loss handles it
    fine — keep the trailing batch (drop_remainder=False) so the last
    few groups are not silently discarded.
    """
    n_samples = len(labels)
    usable = (n_samples // group_size) * group_size
    trimmed_inputs = {k: v[:usable] for k, v in inputs.items()}
    trimmed_labels = labels[:usable]

    ds = tf.data.Dataset.from_tensor_slices((trimmed_inputs, trimmed_labels))
    ds = ds.batch(group_size)
    if shuffle:
        n_groups = usable // group_size
        ds = ds.shuffle(buffer_size=n_groups)
    ds = ds.unbatch()
    ds = ds.batch(batch_size, drop_remainder=False)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


def prepare_dssm_training_data(
    train_model_input: pd.DataFrame,
    val_model_input: pd.DataFrame,
    feature_metadata: Mapping[str, Any] | None,
    model_input_encoders: Mapping[str, Any] | None,
    params: Dict[str, Any],
    model_input_params: Mapping[str, Any] | None = None,
) -> DSSMTrainingPackage:
    """Build encoded arrays, mappings, and metadata for DSSM training."""
    package = prepare_dssm_training_package(
        train_model_input,
        val_model_input,
        feature_metadata,
        model_input_params,
        model_input_encoders,
        params,
    )
    return package


def train_dssm_model(
    dssm_training_package: DSSMTrainingPackage,
    params: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Train the DSSM model using prepared inputs."""
    training_cfg = params.get("training", {})
    seed = int(training_cfg.get("seed", 42))
    tf.keras.utils.set_random_seed(seed)
    logger.info("DSSM training seed=%d", seed)

    model = build_dssm_model(dssm_training_package.preprocessor, params)

    learning_rate = float(training_cfg.get("learning_rate", 1.0e-4))
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

    loss_cfg = params.get("loss", {})
    loss_type = loss_cfg.get("type", "bce")
    group_size = dssm_training_package.group_size

    if loss_type == "softmax" and group_size is not None:
        loss_fn = _make_softmax_loss(group_size)
        metrics = [_GroupAccuracy(group_size)]
        logger.info("Using softmax loss with group_size=%d", group_size)
    else:
        loss_fn = tf.keras.losses.BinaryCrossentropy(from_logits=True)
        metrics = [tf.keras.metrics.AUC(name="auc")]
        logger.info("Using BCE loss")

    model.compile(optimizer=optimizer, loss=loss_fn, metrics=metrics)

    callbacks = []
    early_cfg = training_cfg.get("early_stopping", {})
    if early_cfg.get("enabled", True):
        # Auto-select monitor based on the active loss when the config
        # leaves it as "auto" (or unset). val_auc is the ranking-aligned
        # proxy for BCE; val_group_acc is the natural proxy for softmax.
        # Either correlates with HR@K far better than raw val_loss.
        monitor_cfg = early_cfg.get("monitor", "auto")
        if monitor_cfg == "auto":
            monitor = "val_group_acc" if loss_type == "softmax" else "val_auc"
        else:
            monitor = monitor_cfg
        mode = early_cfg.get("mode", "max" if monitor != "val_loss" else "min")
        callbacks.append(
            tf.keras.callbacks.EarlyStopping(
                monitor=monitor,
                mode=mode,
                patience=int(early_cfg.get("patience", 10)),
                min_delta=float(early_cfg.get("min_delta", 0.0)),
                restore_best_weights=True,
            )
        )

    batch_size = int(training_cfg.get("batch_size", 1024))
    epochs = int(training_cfg.get("epochs", 50))
    verbose = int(training_cfg.get("verbose", 1))

    # For softmax loss, batch_size must be a multiple of group_size
    if group_size is not None and batch_size % group_size != 0:
        adjusted = max(group_size, (batch_size // group_size) * group_size)
        logger.info("Adjusted batch_size %d -> %d (multiple of group_size=%d)", batch_size, adjusted, group_size)
        batch_size = adjusted

    logger.info(
        "Training DSSM: train_rows=%d, val_rows=%d, epochs=%d, batch_size=%d.",
        len(dssm_training_package.train_labels),
        len(dssm_training_package.val_labels),
        epochs,
        batch_size,
    )

    if loss_type == "softmax" and group_size is not None:
        # Use tf.data.Dataset to shuffle at the group level (not row level)
        # and drop partial batches that would break tf.reshape in the loss
        train_ds = _build_grouped_dataset(
            dssm_training_package.train_inputs,
            dssm_training_package.train_labels,
            group_size, batch_size, shuffle=True,
        )
        val_ds = _build_grouped_dataset(
            dssm_training_package.val_inputs,
            dssm_training_package.val_labels,
            group_size, batch_size, shuffle=False,
        )
        history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=epochs,
            callbacks=callbacks,
            verbose=verbose,
        )
    else:
        history = model.fit(
            dssm_training_package.train_inputs,
            dssm_training_package.train_labels,
            validation_data=(
                dssm_training_package.val_inputs,
                dssm_training_package.val_labels,
            ),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=verbose,
        )

    artifact = {
        "model_type": "dssm_tf",
        "model_instance": model,
        "preprocessor": dssm_training_package.preprocessor,
        "val_frame": dssm_training_package.val_frame,
    }
    history_payload = {"history": history.history}
    return artifact, history_payload


def _stable_sigmoid(scores: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid that won't overflow for large negative scores."""
    return np.where(
        scores >= 0,
        1.0 / (1.0 + np.exp(-scores)),
        np.exp(scores) / (1.0 + np.exp(scores)),
    )


def score_dssm_eval(
    model_artifact: Dict[str, Any],
    eval_data: pd.DataFrame,
    params: Dict[str, Any],
) -> pd.DataFrame:
    """Score the academic evaluation set (1+99 random negatives) with DSSM."""
    model = model_artifact.get("model_instance")
    preprocessor = model_artifact.get("preprocessor")
    if model is None or preprocessor is None:
        raise ValueError("DSSM artifact missing model_instance or preprocessor.")

    batch_size = int(params.get("training", {}).get("batch_size", 1024))
    scores = predict_dssm_scores(model, eval_data, preprocessor, batch_size=batch_size)

    scored = eval_data.copy()
    scored["interaction_logits"] = scores
    scored["interaction_probs"] = _stable_sigmoid(scores)
    return scored


def evaluate_dssm_model(
    model_artifact: Dict[str, Any],
    training_history: Dict[str, Any],
    val_predictions: pd.DataFrame,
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
    metrics = evaluate_ranking(val_predictions, primary_k, label_col, text_cols=[])
    logger.info("DSSM evaluation metrics: %s", metrics)

    mlflow_cfg = params.get("mlflow", {})
    mlflow_info = log_model_to_mlflow(
        mlflow_cfg,
        params,
        training_history,
        metrics,
        model_artifact,
    )
    return metrics, mlflow_info
