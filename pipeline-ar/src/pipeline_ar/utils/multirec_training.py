"""
Training utilities for MultiRec.
"""

from __future__ import annotations

import random
import logging
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import tensorflow as tf
from scipy.special import expit

from pipeline_ar.utils.multirec_preprocessing import (
    MultiRecPackage,
    MultiRecPreprocessor,
    transform_multirec_frame,
)

logger = logging.getLogger(__name__)


@dataclass
class MultiRecSampler:
    preprocessor: MultiRecPreprocessor
    purchase_pos: Dict[Tuple[int, int], List[int]]
    inquiry_pos: Dict[Tuple[int, int], List[int]]
    candidate_items: Dict[Tuple[int, int], List[int]]
    any_interactions: Dict[Tuple[int, int], set]
    price_samples: List[Tuple[int, int, float]]
    neg_per_pos: int
    inquiry_neg_pools: Dict[Tuple[int, int], List[int]]

    @property
    def purchase_keys(self) -> List[Tuple[int, int]]:
        return [k for k, v in self.purchase_pos.items() if v]

    @property
    def inquiry_keys(self) -> List[Tuple[int, int]]:
        return [k for k, v in self.inquiry_pos.items() if v]

    def sample_binary_relation(
        self,
        relation: str,
        batch_size: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if relation == "purchase":
            pos_map = self.purchase_pos
            keys = self.purchase_keys
        else:
            pos_map = self.inquiry_pos
            keys = self.inquiry_keys

        if not keys:
            return np.array([], dtype=int), np.array([], dtype=int), np.array([], dtype=float)

        num_users = max(1, int(batch_size / (self.neg_per_pos + 1)))
        user_indices: List[int] = []
        item_indices: List[int] = []
        labels: List[float] = []

        for _ in range(num_users):
            key = random.choice(keys)
            pos_items = pos_map.get(key, [])
            if not pos_items:
                continue

            if relation == "purchase":
                # Negatives from candidates, excluding all interactions
                candidates = self.candidate_items.get(key, [])
                if not candidates:
                    continue
                exclude = self.any_interactions.get(key, set())
                neg_pool = [it for it in candidates if it not in exclude]
            else:
                # Inquiry negatives: use precomputed pool (full item set
                # minus inquiry-positives).  Inquiry users often interact
                # with ALL candidates, so candidate-only sampling yields
                # no negatives.
                neg_pool = self.inquiry_neg_pools.get(key, [])

            if not neg_pool:
                continue
            pos_item = random.choice(pos_items)
            neg_sample = random.sample(
                neg_pool, min(self.neg_per_pos, len(neg_pool))
            )
            all_items = [pos_item] + neg_sample
            user_idx = self.preprocessor.user_key_index.get(key)
            if user_idx is None:
                continue
            user_indices.extend([user_idx] * len(all_items))
            item_indices.extend(all_items)
            labels.extend([1.0] + [0.0] * len(neg_sample))

        return (
            np.asarray(user_indices, dtype=int),
            np.asarray(item_indices, dtype=int),
            np.asarray(labels, dtype=np.float32),
        )

    def sample_price_relation(
        self,
        batch_size: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self.price_samples:
            return np.array([], dtype=int), np.array([], dtype=int), np.array([], dtype=float)
        samples = random.sample(self.price_samples, min(batch_size, len(self.price_samples)))
        user_indices: List[int] = []
        item_indices: List[int] = []
        targets: List[float] = []
        for user_key_idx, item_key_idx, price in samples:
            user_indices.append(user_key_idx)
            item_indices.append(item_key_idx)
            targets.append(price)
        return (
            np.asarray(user_indices, dtype=int),
            np.asarray(item_indices, dtype=int),
            np.asarray(targets, dtype=np.float32),
        )


def build_sampler(
    package: MultiRecPackage,
    params: Dict,
) -> MultiRecSampler:
    cfg = params
    id_cols = cfg.get("id_columns", {})
    user_col = id_cols.get("user", "Customer ID")
    auction_col = id_cols.get("auction", "Auction ID")
    item_col = id_cols.get("item", "Item ID")

    rel_cfg = cfg.get("relations", {})
    purchase_label = rel_cfg.get("purchase", {}).get("label", "Sold")
    inquiry_label = rel_cfg.get("inquiry", {}).get("label", "Inquiry")
    price_label = rel_cfg.get("price", {}).get("label", "Hammer Price")
    interaction_labels = _extract_interaction_labels(cfg)

    candidate_df = package.candidate_df
    candidate_map: Dict[Tuple[int, int], List[int]] = {}

    for _, row in candidate_df[[user_col, auction_col, item_col]].iterrows():
        key = (int(row[user_col]), int(row[auction_col]))
        item_key = (int(row[auction_col]), row[item_col])
        item_idx = package.preprocessor.item_key_index.get(item_key)
        if item_idx is None:
            continue
        candidate_map.setdefault(key, []).append(item_idx)

    purchase_pos: Dict[Tuple[int, int], List[int]] = {}
    inquiry_pos: Dict[Tuple[int, int], List[int]] = {}
    any_interactions: Dict[Tuple[int, int], set] = {}
    price_samples: List[Tuple[int, int, float]] = []

    price_log1p = bool(rel_cfg.get("price", {}).get("log1p", True))

    for _, row in package.train_df.iterrows():
        user_id = row[user_col]
        auction_id = row[auction_col]
        item_id = row[item_col]
        if pd.isna(user_id) or pd.isna(auction_id) or pd.isna(item_id):
            continue
        key = (int(user_id), int(auction_id))
        item_key = (int(auction_id), item_id)
        item_idx = package.preprocessor.item_key_index.get(item_key)
        if item_idx is None:
            continue
        if _is_positive(row.get(purchase_label)):
            purchase_pos.setdefault(key, []).append(item_idx)
            price_val = row.get(price_label)
            if pd.notna(price_val):
                price = float(price_val)
                if price_log1p:
                    price = float(np.log1p(max(price, 0.0)))
                user_key_idx = package.preprocessor.user_key_index.get(key)
                if user_key_idx is not None:
                    price_samples.append((user_key_idx, item_idx, price))
        if _is_positive(row.get(inquiry_label)):
            inquiry_pos.setdefault(key, []).append(item_idx)
        if interaction_labels:
            any_pos = any(_is_positive(row.get(label)) for label in interaction_labels)
            if any_pos:
                any_interactions.setdefault(key, set()).add(item_idx)

    neg_per_pos = int(cfg.get("sampling", {}).get("neg_per_pos", 1))

    # Build auction-level item index: all items belonging to each auction.
    auction_items: Dict[int, List[int]] = {}
    for (auction_id, _item_id), item_idx in package.preprocessor.item_key_index.items():
        auction_items.setdefault(int(auction_id), []).append(item_idx)

    # Precompute inquiry negative pools: same-auction items minus
    # inquiry-positives.  Inquiry users often interact with ALL candidates
    # in an auction, so candidate-only sampling yields zero negatives.
    # Using same-auction items (not just candidates) gives a broader pool
    # while keeping negatives semantically meaningful.
    inquiry_neg_pools: Dict[Tuple[int, int], List[int]] = {}
    for key, pos_items in inquiry_pos.items():
        _user_id, auction_id = key
        auction_pool = auction_items.get(auction_id, [])
        pos_set = set(pos_items)
        neg = [it for it in auction_pool if it not in pos_set]
        if neg:
            inquiry_neg_pools[key] = neg

    logger.info(
        "Sampler stats — purchase_pos keys: %d, inquiry_pos keys: %d, "
        "price_samples: %d, candidate keys: %d, inquiry_neg_pool keys: %d",
        len(purchase_pos),
        len(inquiry_pos),
        len(price_samples),
        len(candidate_map),
        len(inquiry_neg_pools),
    )

    return MultiRecSampler(
        preprocessor=package.preprocessor,
        purchase_pos=purchase_pos,
        inquiry_pos=inquiry_pos,
        candidate_items=candidate_map,
        any_interactions=any_interactions,
        price_samples=price_samples,
        neg_per_pos=neg_per_pos,
        inquiry_neg_pools=inquiry_neg_pools,
    )


def _gather_inputs(
    preprocessor: MultiRecPreprocessor,
    user_indices: np.ndarray,
    item_indices: np.ndarray,
) -> Dict[str, np.ndarray]:
    inputs: Dict[str, np.ndarray] = {}
    for name, arr in preprocessor.user_inputs_by_index.items():
        inputs[name] = arr[user_indices]
    for name, arr in preprocessor.item_inputs_by_index.items():
        inputs[name] = arr[item_indices]
    return inputs


def set_global_seed(seed: int) -> None:
    """Set random seeds for reproducibility across Python, NumPy, and TensorFlow.

    Must be called *before* model construction so Keras initializers
    pick up the seeded RNG state.
    """
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def train_multirec(
    model: tf.keras.Model,
    package: MultiRecPackage,
    params: Dict,
) -> Dict[str, List[float]]:
    train_cfg = params.get("training", {})
    seed = int(train_cfg.get("seed", 42))
    # Seed is also (re-)applied here for any downstream per-epoch RNG
    # consumers, but `train_multirec_model` should call set_global_seed
    # before building the model — see CRIT review I1 in audit_review.md.
    set_global_seed(seed)
    logger.info("Set global random seed to %d.", seed)
    epochs = int(train_cfg.get("epochs", 20))
    batch_size = int(train_cfg.get("batch_size", 1024))
    steps_per_epoch = int(train_cfg.get("steps_per_epoch", 100))
    learning_rate = float(train_cfg.get("learning_rate", 1.0e-3))
    weight_decay = float(train_cfg.get("weight_decay", 1.0e-5))
    val_batch_size = int(train_cfg.get("validation_batch_size", batch_size))

    es_cfg = params.get("early_stopping", {"enabled": False, "patience": 5})
    es_enabled = bool(es_cfg.get("enabled", False))
    es_patience = int(es_cfg.get("patience", 5))
    es_min_delta = float(es_cfg.get("min_delta", 1.0e-6))
    best_val_loss = float("inf")
    epochs_no_improve = 0
    best_weights = None

    optimizer = tf.keras.optimizers.AdamW(
        learning_rate=learning_rate, weight_decay=weight_decay
    )

    weights_cfg = params.get("relations", {}).get("weights", {})
    alpha_purchase = float(weights_cfg.get("purchase", 1.0))
    alpha_inquiry = float(weights_cfg.get("inquiry", 0.5))
    alpha_price = float(weights_cfg.get("price", 0.01))

    sampler = build_sampler(package, params)

    history: Dict[str, List[float]] = {
        "loss": [],
        "purchase_loss": [],
        "inquiry_loss": [],
        "price_loss": [],
        "val_loss": [],
        "val_purchase_loss": [],
        "val_inquiry_loss": [],
        "val_price_loss": [],
    }

    bce = tf.keras.losses.BinaryCrossentropy(from_logits=True)
    mse = tf.keras.losses.MeanSquaredError()

    for epoch in range(epochs):
        epoch_losses = []
        purchase_losses = []
        inquiry_losses = []
        price_losses = []
        for _ in range(steps_per_epoch):
            user_idx_p, item_idx_p, labels_p = sampler.sample_binary_relation("purchase", batch_size)
            user_idx_b, item_idx_b, labels_b = sampler.sample_binary_relation("inquiry", batch_size)
            user_idx_s, item_idx_s, price_targets = sampler.sample_price_relation(batch_size)

            with tf.GradientTape() as tape:
                total_loss = 0.0
                loss_p = 0.0
                loss_b = 0.0
                loss_s = 0.0
                has_loss = False

                if len(labels_p):
                    inputs_p = _gather_inputs(package.preprocessor, user_idx_p, item_idx_p)
                    outputs_p = model(inputs_p, training=True)
                    logits_p = tf.reshape(outputs_p["purchase"], (-1,))
                    loss_p = bce(labels_p, logits_p)
                    total_loss += alpha_purchase * loss_p
                    has_loss = True

                if len(labels_b):
                    inputs_b = _gather_inputs(package.preprocessor, user_idx_b, item_idx_b)
                    outputs_b = model(inputs_b, training=True)
                    logits_b = tf.reshape(outputs_b["inquiry"], (-1,))
                    loss_b = bce(labels_b, logits_b)
                    total_loss += alpha_inquiry * loss_b
                    has_loss = True

                if len(price_targets):
                    inputs_s = _gather_inputs(package.preprocessor, user_idx_s, item_idx_s)
                    outputs_s = model(inputs_s, training=True)
                    preds_s = tf.reshape(outputs_s["price"], (-1,))
                    loss_s = mse(price_targets, preds_s)
                    total_loss += alpha_price * loss_s
                    has_loss = True

            if not has_loss:
                continue

            grads = tape.gradient(total_loss, model.trainable_variables)
            filtered = [
                (g, v)
                for g, v in zip(grads, model.trainable_variables)
                if g is not None
            ]
            if filtered:
                optimizer.apply_gradients(filtered)

            epoch_losses.append(float(total_loss))
            purchase_losses.append(float(loss_p))
            inquiry_losses.append(float(loss_b))
            price_losses.append(float(loss_s))

        history["loss"].append(float(np.mean(epoch_losses)) if epoch_losses else 0.0)
        history["purchase_loss"].append(float(np.mean(purchase_losses)) if purchase_losses else 0.0)
        history["inquiry_loss"].append(float(np.mean(inquiry_losses)) if inquiry_losses else 0.0)
        history["price_loss"].append(float(np.mean(price_losses)) if price_losses else 0.0)

        if es_enabled:
            val_total, val_p, val_b, val_s = _compute_validation_losses(
                model,
                package,
                params,
                batch_size=val_batch_size,
            )
            history["val_loss"].append(val_total)
            history["val_purchase_loss"].append(val_p)
            history["val_inquiry_loss"].append(val_b)
            history["val_price_loss"].append(val_s)

            if val_total + es_min_delta < best_val_loss:
                best_val_loss = val_total
                epochs_no_improve = 0
                best_weights = model.get_weights()
            else:
                epochs_no_improve += 1
            if epochs_no_improve >= es_patience:
                logger.info(
                    "MultiRec early stopping triggered after %d epochs without val_loss improvement.",
                    es_patience,
                )
                break

    if es_enabled and best_weights is not None:
        model.set_weights(best_weights)
        logger.info("Restored model weights from best epoch.")

    return history


def _compute_validation_losses(
    model: tf.keras.Model,
    package: MultiRecPackage,
    params: Dict,
    *,
    batch_size: int,
) -> Tuple[float, float, float, float]:
    """Per-relation BCE/MSE on val for early-stopping signal.

    NOTE on filter mismatch (audit_review.md I2): each per-relation loss
    is computed only over rows where ``keep = ~(~label_mask & any_interaction)``
    — i.e., positives for that relation OR rows with no interaction at all.
    This is intentional: we don't want to penalize the purchase head for
    failing to predict purchase=1 on a row whose only positive signal is
    an inquiry. The downside is that early-stopping minimises this filtered
    loss, not loss on the full val set, so the restored "best" weights
    optimise a slightly different population than the academic-protocol
    ranking metric. In practice the filtered population is dominated by
    the same rows that drive ranking metrics, so the discrepancy is
    small. Documented here so it isn't quietly mistaken for a bug.
    """
    df = package.val_df
    if df is None or df.empty:
        return 0.0, 0.0, 0.0, 0.0

    rel_cfg = params.get("relations", {})
    purchase_label = rel_cfg.get("purchase", {}).get("label", "Sold")
    inquiry_label = rel_cfg.get("inquiry", {}).get("label", "Inquiry")
    price_label = rel_cfg.get("price", {}).get("label", "Hammer Price")

    interaction_labels = _extract_interaction_labels(params)
    any_interaction = np.zeros(len(df), dtype=bool)
    for label in interaction_labels:
        if label in df.columns:
            any_interaction |= _positive_mask(df[label]).to_numpy()

    inputs = transform_multirec_frame(df, package.preprocessor)
    outputs = model.predict(inputs, batch_size=batch_size, verbose=0)

    weights_cfg = rel_cfg.get("weights", {})
    alpha_purchase = float(weights_cfg.get("purchase", 1.0))
    alpha_inquiry = float(weights_cfg.get("inquiry", 0.5))
    alpha_price = float(weights_cfg.get("price", 0.01))

    total_loss = 0.0
    loss_p = 0.0
    loss_b = 0.0
    loss_s = 0.0

    bce = tf.keras.losses.BinaryCrossentropy(from_logits=True)
    mse = tf.keras.losses.MeanSquaredError()

    if purchase_label in df.columns:
        label_mask = _positive_mask(df[purchase_label]).to_numpy()
        keep = ~(~label_mask & any_interaction)
        if keep.any():
            y_true = label_mask[keep].astype(np.float32)
            logits = outputs["purchase"].reshape(-1)[keep]
            loss_p = float(bce(y_true, logits))
            total_loss += alpha_purchase * loss_p

    if inquiry_label in df.columns:
        label_mask = _positive_mask(df[inquiry_label]).to_numpy()
        keep = ~(~label_mask & any_interaction)
        if keep.any():
            y_true = label_mask[keep].astype(np.float32)
            logits = outputs["inquiry"].reshape(-1)[keep]
            loss_b = float(bce(y_true, logits))
            total_loss += alpha_inquiry * loss_b

    if price_label in df.columns:
        price_mask = df[price_label].notna().to_numpy()
        if price_mask.any():
            price_vals = df.loc[price_mask, price_label].astype(float).to_numpy()
            if rel_cfg.get("price", {}).get("log1p", True):
                price_vals = np.log1p(np.clip(price_vals, a_min=0.0, a_max=None))
            preds = outputs["price"].reshape(-1)[price_mask]
            loss_s = float(mse(price_vals, preds))
            total_loss += alpha_price * loss_s

    return float(total_loss), float(loss_p), float(loss_b), float(loss_s)


def score_multirec(
    model: tf.keras.Model,
    df: pd.DataFrame,
    preprocessor: MultiRecPreprocessor,
    *,
    batch_size: int = 2048,
) -> pd.DataFrame:
    inputs = transform_multirec_frame(df, preprocessor)
    outputs = model.predict(inputs, batch_size=batch_size, verbose=0)
    purchase_logits = outputs["purchase"].reshape(-1)
    inquiry_logits = outputs["inquiry"].reshape(-1)
    # Combined score for ranking against Interaction (Sold ∪ Inquiry ∪ PreBid).
    # Deviates from MultiRec paper (purchase-only inference) for cross-model parity.
    combined_logits = purchase_logits + inquiry_logits
    scored = df.copy()
    scored["interaction_logits"] = combined_logits
    scored["interaction_probs"] = expit(combined_logits)
    scored["purchase_logits"] = purchase_logits
    scored["inquiry_logits"] = inquiry_logits
    return scored


def filter_multirec_eval_frame(
    df: pd.DataFrame,
    params: Dict,
    label_col: str,
) -> pd.DataFrame:
    """Filter out rows where target label is 0 but any interaction label is positive."""
    interaction_labels = _extract_interaction_labels(params)
    if not interaction_labels or label_col not in df.columns:
        return df

    any_interaction = np.zeros(len(df), dtype=bool)
    for label in interaction_labels:
        if label not in df.columns:
            continue
        any_interaction |= _positive_mask(df[label]).to_numpy()

    label_positive = _positive_mask(df[label_col]).to_numpy()
    keep_mask = ~(~label_positive & any_interaction)
    return df.loc[keep_mask].reset_index(drop=True)


def _extract_interaction_labels(cfg: Dict) -> List[str]:
    labels: List[str] = []
    relations = cfg.get("relations", {})
    for rel_name, rel_cfg in relations.items():
        if rel_name == "price":
            continue
        if isinstance(rel_cfg, dict):
            label = rel_cfg.get("label")
            if label:
                labels.append(label)
    return labels


def _is_positive(value) -> bool:
    if pd.isna(value):
        return False
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    try:
        return float(value) > 0
    except (TypeError, ValueError):
        return str(value).strip().lower() in {"y", "yes", "true", "1"}


def _positive_mask(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series.fillna(False)
    numeric = pd.to_numeric(series, errors="coerce")
    mask = numeric.fillna(0) > 0
    if series.dtype == object or str(series.dtype).startswith("string"):
        str_mask = (
            series.fillna("")
            .astype(str)
            .str.strip()
            .str.lower()
            .isin({"y", "yes", "true", "1"})
        )
        mask = mask | str_mask
    return mask
