"""
Nodes for the AANeuMF (attribute-aware NeuMF) pipeline.
"""

from __future__ import annotations

import logging
import random
from typing import Any, Dict, Mapping, Tuple

import numpy as np
import pandas as pd
import tensorflow as tf

from pipeline_ar.models.aaneumf import build_aaneumf_model
from pipeline_ar.utils.aaneumf_negatives import (
    DynamicNegativesSequence,
    hash_first_batch_indices,
)
from pipeline_ar.utils.aaneumf_preprocessing import (
    AANeuMFTrainingPackage,
    prepare_aaneumf_training_package,
    predict_aaneumf_logits,
)
from pipeline_ar.utils.evaluation import evaluate_ranking, log_model_to_mlflow

logger = logging.getLogger(__name__)


def prepare_aaneumf_training_data(
    train_model_input: pd.DataFrame,
    val_model_input: pd.DataFrame,
    feature_metadata: Mapping[str, Any] | None,
    model_input_encoders: Mapping[str, Any] | None,
    params: Dict[str, Any],
    model_input_params: Mapping[str, Any] | None = None,
) -> AANeuMFTrainingPackage:
    """
    Build encoded arrays, mappings, and metadata required for AANeuMF training.
    """
    package = prepare_aaneumf_training_package(
        train_model_input,
        val_model_input,
        feature_metadata,
        model_input_params,
        model_input_encoders,
        params,
    )
    return package


def _build_callbacks(training_cfg: Dict[str, Any]) -> list:
    callbacks = []
    early_cfg = training_cfg.get("early_stopping", {})
    # Default monitor=val_auc (ranking-aligned) over val_loss (BCE) — see
    # docs/MODEL_TRAINING.md "Early-stopping monitor convention".
    monitor = early_cfg.get("monitor", "val_auc")
    mode = early_cfg.get("mode", "max" if "auc" in monitor else "auto")
    if early_cfg.get("enabled", True):
        callbacks.append(
            tf.keras.callbacks.EarlyStopping(
                monitor=monitor,
                mode=mode,
                patience=int(early_cfg.get("patience", 5)),
                min_delta=float(early_cfg.get("min_delta", 0.0)),
                restore_best_weights=True,
            )
        )
    lr_cfg = training_cfg.get("lr_scheduler", {})
    if lr_cfg.get("enabled", False):
        callbacks.append(
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor=monitor,
                factor=float(lr_cfg.get("factor", 0.5)),
                patience=int(lr_cfg.get("patience", 2)),
                min_lr=float(lr_cfg.get("min_lr", 1e-6)),
                verbose=1,
            )
        )
    return callbacks


def _compile_aaneumf(model, training_cfg: Dict[str, Any]) -> None:
    learning_rate = float(training_cfg.get("learning_rate", 0.001))
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss=tf.keras.losses.BinaryCrossentropy(from_logits=True),
        metrics=[tf.keras.metrics.AUC(name="auc")],
    )


def train_aaneumf_model(
    aaneumf_training_package: AANeuMFTrainingPackage,
    params: Dict[str, Any],
    train_model_input: pd.DataFrame | None = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Train AANeuMF. If ``training.use_dynamic_negatives`` is true, switches to
    per-epoch resampled uniform-random negatives drawn from the same auction's
    pool (NCF Stage 1).
    """
    # Seed all three RNGs to match autoresearch/aaneumf/train.py — the
    # dynamic-negatives sampler uses Python's random module internally,
    # so omitting random.seed leaves that sampler non-deterministic.
    random.seed(42)
    np.random.seed(42)
    tf.keras.utils.set_random_seed(42)

    model = build_aaneumf_model(aaneumf_training_package.preprocessor, params)
    training_cfg = params.get("training", {})
    _compile_aaneumf(model, training_cfg)

    callbacks = _build_callbacks(training_cfg)
    batch_size = int(training_cfg.get("batch_size", 1024))
    epochs = int(training_cfg.get("epochs", 20))
    verbose = int(training_cfg.get("verbose", 1))

    use_dynneg = bool(training_cfg.get("use_dynamic_negatives", False))
    use_pretraining = bool(training_cfg.get("use_pretraining", False))
    dynneg_diagnostics: Dict[str, Any] = {}
    pretrain_diagnostics: Dict[str, Any] = {}

    def _fit_with_pretraining(fit_kwargs: Dict[str, Any]):
        """Adam warmup → SGD+momentum finetune (NCF's optimizer-switch claim)."""
        pre_cfg = training_cfg.get("pretraining", {}) or {}
        pretrain_epochs = int(pre_cfg.get("pretrain_epochs", 10))
        finetune_epochs = int(pre_cfg.get("finetune_epochs", max(1, epochs - pretrain_epochs)))
        finetune_lr = float(pre_cfg.get("finetune_lr", 1.0e-3))
        finetune_momentum = float(pre_cfg.get("finetune_momentum", 0.9))

        # Phase 1: warmup with Adam (already compiled), no early stopping, no LR schedule
        warmup_kwargs = dict(fit_kwargs)
        warmup_kwargs.pop("callbacks", None)
        warmup_kwargs["epochs"] = pretrain_epochs
        warm_history = model.fit(**warmup_kwargs)

        # Phase 2: recompile with SGD+momentum, finetune with full callbacks
        finetune_optimizer = tf.keras.optimizers.SGD(
            learning_rate=finetune_lr, momentum=finetune_momentum
        )
        model.compile(
            optimizer=finetune_optimizer,
            loss=tf.keras.losses.BinaryCrossentropy(from_logits=True),
            metrics=[tf.keras.metrics.AUC(name="auc")],
        )
        pretrain_diagnostics["finetune_optimizer"] = type(model.optimizer).__name__
        finetune_kwargs = dict(fit_kwargs)
        finetune_kwargs["epochs"] = finetune_epochs
        fine_history = model.fit(**finetune_kwargs)

        # Stitch histories so MLflow logs see the full curve
        merged: Dict[str, list] = {}
        for key in set(warm_history.history) | set(fine_history.history):
            merged[key] = list(warm_history.history.get(key, [])) + list(
                fine_history.history.get(key, [])
            )

        class _Stub:
            pass

        h = _Stub()
        h.history = merged
        return h

    if use_dynneg:
        if train_model_input is None:
            raise ValueError(
                "train_aaneumf_model: dynamic negatives enabled but train_model_input not provided."
            )
        dyn_cfg = training_cfg.get("dynamic_negatives", {}) or {}
        ratio = int(dyn_cfg.get("ratio", 4))
        seed = int(dyn_cfg.get("seed", 42))
        mode = str(dyn_cfg.get("mode", "uniform"))
        temperature = float(dyn_cfg.get("hard_temperature", 1.0))
        refresh_every = int(dyn_cfg.get("hard_refresh_every", 3))
        id_cols = params.get("id_columns", {})
        auction_col = id_cols.get("auction", "Auction ID")
        user_col = id_cols.get("user", "Customer ID")
        item_col = id_cols.get("item", "Item ID")
        # Align with the training-package row order: train_model_input is
        # passed positionally, so we trust its index ordering matches train_inputs.
        seq = DynamicNegativesSequence(
            aaneumf_training_package.train_inputs,
            aaneumf_training_package.train_labels,
            auction_ids=train_model_input[auction_col].to_numpy(),
            customer_ids=train_model_input[user_col].to_numpy(),
            item_ids=train_model_input[item_col].to_numpy(),
            ratio=ratio,
            batch_size=batch_size,
            seed=seed,
            mode=mode,
            temperature=temperature,
        )

        if mode == "hard":
            class _HardRefresh(tf.keras.callbacks.Callback):
                def __init__(inner, sequence, train_inputs, refresh_every, batch_size):
                    super().__init__()
                    inner.sequence = sequence
                    inner.train_inputs = train_inputs
                    inner.refresh_every = refresh_every
                    inner.batch_size = batch_size
                    inner._refreshed_initial = False

                def _refresh(inner):
                    preds = inner.model.predict(
                        inner.train_inputs,
                        batch_size=inner.batch_size,
                        verbose=0,
                    ).reshape(-1)
                    inner.sequence.update_negative_logits(preds)

                def on_train_begin(inner, logs=None):
                    inner._refresh()
                    inner._refreshed_initial = True

                def on_epoch_end(inner, epoch, logs=None):
                    if (epoch + 1) % inner.refresh_every == 0:
                        inner._refresh()

            callbacks.append(
                _HardRefresh(
                    seq,
                    aaneumf_training_package.train_inputs,
                    refresh_every=refresh_every,
                    batch_size=batch_size,
                )
            )
        # Leakage audit on the initial epoch
        audit = seq.leakage_audit(max_samples=1000)
        dynneg_diagnostics["leakage_audit_epoch0"] = audit
        if audit["violations"] > 0:
            raise RuntimeError(
                f"Dynamic-negatives leakage check failed: {audit['violations']} of "
                f"{audit['checked']} sampled negatives are user-positive items."
            )
        # Per-epoch reshuffle check: capture batch-0 hash, advance, confirm change,
        # then rewind RNG + indices to leave the sequence in epoch-0 state for training.
        saved_indices = seq._epoch_indices.copy()  # noqa: SLF001
        saved_rng = seq._rng.bit_generator.state  # noqa: SLF001
        h0 = hash_first_batch_indices(seq)
        seq.on_epoch_end()
        h1 = hash_first_batch_indices(seq)
        seq._epoch_indices = saved_indices  # noqa: SLF001
        seq._rng.bit_generator.state = saved_rng  # noqa: SLF001
        if h0 == h1:
            raise RuntimeError("Dynamic-negatives sequence did not reshuffle between epochs.")

        n_pos = int((aaneumf_training_package.train_labels == 1).sum())
        logger.info(
            "Training AANeuMF (dynamic negatives): n_pos=%d, ratio=%d, val_rows=%d, epochs=%d.",
            n_pos,
            ratio,
            len(aaneumf_training_package.val_labels),
            epochs,
        )
        fit_kwargs = dict(
            x=seq,
            validation_data=(
                aaneumf_training_package.val_inputs,
                aaneumf_training_package.val_labels,
            ),
            epochs=epochs,
            callbacks=callbacks,
            verbose=verbose,
        )
        if use_pretraining:
            history = _fit_with_pretraining(fit_kwargs)
        else:
            history = model.fit(**fit_kwargs)
    else:
        logger.info(
            "Training AANeuMF: train_rows=%d, val_rows=%d, epochs=%d, batch_size=%d.",
            len(aaneumf_training_package.train_labels),
            len(aaneumf_training_package.val_labels),
            epochs,
            batch_size,
        )
        fit_kwargs = dict(
            x=aaneumf_training_package.train_inputs,
            y=aaneumf_training_package.train_labels,
            validation_data=(
                aaneumf_training_package.val_inputs,
                aaneumf_training_package.val_labels,
            ),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=verbose,
        )
        if use_pretraining:
            history = _fit_with_pretraining(fit_kwargs)
        else:
            history = model.fit(**fit_kwargs)

    artifact = {
        "model_type": "aaneumf_tf",
        "model_instance": model,
        "preprocessor": aaneumf_training_package.preprocessor,
        "val_frame": aaneumf_training_package.val_frame,
    }
    history_payload = {"history": history.history, **dynneg_diagnostics, **pretrain_diagnostics}
    return artifact, history_payload


def score_aaneumf_eval(
    model_artifact: Dict[str, Any],
    eval_data: pd.DataFrame,
    params: Dict[str, Any],
) -> pd.DataFrame:
    """Score the academic evaluation set (1+99 random negatives) with AANeuMF."""
    model = model_artifact.get("model_instance")
    preprocessor = model_artifact.get("preprocessor")
    if model is None or preprocessor is None:
        raise ValueError("AANeuMF artifact missing model_instance or preprocessor.")

    batch_size = int(params.get("training", {}).get("batch_size", 1024))
    logits = predict_aaneumf_logits(model, eval_data, preprocessor, batch_size=batch_size)
    probs = 1.0 / (1.0 + np.exp(-logits))
    scored = eval_data.copy()
    scored["interaction_logits"] = logits
    scored["interaction_probs"] = probs
    return scored


def evaluate_aaneumf_model(
    model_artifact: Dict[str, Any],
    training_history: Dict[str, Any],
    val_predictions: pd.DataFrame,
    params: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Compute ranking metrics on validation predictions and optionally log
    the results and model artifacts to MLflow.
    """
    eval_cfg = params.get("evaluation", {})
    top_k = eval_cfg.get("top_k", 3)
    if isinstance(top_k, (list, tuple)):
        primary_k = int(top_k[0]) if top_k else 3
    else:
        primary_k = int(top_k)

    label_col = params.get("label_column", "Interaction")
    metrics = evaluate_ranking(val_predictions, primary_k, label_col, text_cols=[])
    logger.info("AANeuMF evaluation metrics: %s", metrics)

    mlflow_cfg = params.get("mlflow", {})
    mlflow_info = log_model_to_mlflow(
        mlflow_cfg,
        params,
        training_history,
        metrics,
        model_artifact,
    )
    return metrics, mlflow_info
