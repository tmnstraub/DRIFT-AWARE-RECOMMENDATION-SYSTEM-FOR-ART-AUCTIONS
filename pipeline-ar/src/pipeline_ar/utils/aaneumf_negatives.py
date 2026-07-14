"""
Per-epoch dynamic negative sampling for AANeuMF (Stage 1 of the NCF rollout).

The default training flow uses the static negatives baked into
``train_model_input``. This module provides a Keras ``Sequence`` that, at every
epoch, resamples K uniform-random negatives per positive from the same auction's
available negative rows, mirroring the NCF training-time recipe.

Important: this implementation samples from the negatives ALREADY present in
``train_model_input`` (so it preserves the candidate-generator's pool and
existing leakage guards). Per-epoch resampling alone is the NCF-key property; a
broader pool is a follow-up.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import tensorflow as tf

logger = logging.getLogger(__name__)


@dataclass
class _AuctionPool:
    pos_indices: np.ndarray
    neg_indices: np.ndarray


def _build_pools_by_auction(
    auction_ids: np.ndarray,
    labels: np.ndarray,
) -> Dict[object, _AuctionPool]:
    pools: Dict[object, _AuctionPool] = {}
    skipped_no_pos = 0
    dropped_no_neg = 0
    dropped_positives = 0
    for auc in np.unique(auction_ids):
        mask = auction_ids == auc
        idx = np.where(mask)[0]
        sub_labels = labels[idx]
        pos = idx[sub_labels == 1]
        neg = idx[sub_labels == 0]
        if pos.size == 0:
            skipped_no_pos += 1
            continue
        if neg.size == 0:
            dropped_no_neg += 1
            dropped_positives += int(pos.size)
            continue
        pools[auc] = _AuctionPool(pos_indices=pos, neg_indices=neg)

    if not pools:
        raise RuntimeError(
            "DynamicNegativesSequence: no auctions have both positive and negative "
            f"rows (auctions skipped because no positives: {skipped_no_pos}; "
            f"auctions dropped because no negatives: {dropped_no_neg}). The training "
            "set would be empty."
        )
    if dropped_no_neg > 0:
        logger.warning(
            "DynamicNegativesSequence: %d auction(s) had positives but no negatives; "
            "%d positive row(s) were excluded from training. Other auctions: %d kept.",
            dropped_no_neg,
            dropped_positives,
            len(pools),
        )
    return pools


class DynamicNegativesSequence(tf.keras.utils.Sequence):
    """Yields batches of (inputs, labels) with K negatives resampled per epoch.

    Parameters
    ----------
    train_inputs : Dict[str, np.ndarray]
        Pre-encoded model inputs (output of ``transform_aaneumf_frame``).
    train_labels : np.ndarray
        Aligned label array (1.0 for positive, 0.0 for negative).
    auction_ids : np.ndarray
        Per-row auction identifier (object array).
    customer_ids : np.ndarray
        Per-row customer identifier — used for the per-user observed-set guard.
    item_ids : np.ndarray
        Per-row item identifier — used for the leakage check.
    ratio : int
        Number of negatives sampled per positive each epoch.
    batch_size : int
        Mini-batch size in (positive + negatives) rows.
    seed : int
        RNG seed (different epoch each time but reproducible across full runs).
    """

    def __init__(
        self,
        train_inputs: Dict[str, np.ndarray],
        train_labels: np.ndarray,
        *,
        auction_ids: np.ndarray,
        customer_ids: np.ndarray,
        item_ids: np.ndarray,
        ratio: int,
        batch_size: int,
        seed: int,
        mode: str = "uniform",
        temperature: float = 1.0,
    ) -> None:
        super().__init__()
        if ratio < 1:
            raise ValueError(f"ratio must be >= 1, got {ratio}")
        if mode not in {"uniform", "hard"}:
            raise ValueError(f"mode must be 'uniform' or 'hard', got {mode}")
        self._inputs = train_inputs
        self._labels = train_labels.astype("float32")
        self._auction_ids = auction_ids
        self._customer_ids = customer_ids
        self._item_ids = item_ids
        self._ratio = int(ratio)
        self._batch_size = int(batch_size)
        self._rng = np.random.default_rng(seed)
        self._mode = mode
        self._temperature = float(temperature)
        self._neg_logits: np.ndarray | None = None  # length N, only neg indices populated

        self._pools = _build_pools_by_auction(auction_ids, train_labels)
        self._user_positive_items: Dict[Tuple[object], set] = {}
        pos_mask = train_labels == 1
        for cust, item in zip(customer_ids[pos_mask], item_ids[pos_mask]):
            self._user_positive_items.setdefault(cust, set()).add(item)

        # row indices = ordered positives, then negatives placeholders refilled per epoch
        self._pos_index_list: List[int] = []
        for pool in self._pools.values():
            self._pos_index_list.extend(pool.pos_indices.tolist())
        self._pos_index_array = np.array(self._pos_index_list, dtype=np.int64)

        self._epoch_indices: np.ndarray = np.empty(0, dtype=np.int64)
        self._resample()

    def update_negative_logits(self, neg_logits: np.ndarray) -> None:
        """Hard-mode hook: pass per-row logits (full length N), only neg rows used."""
        if neg_logits.shape[0] != self._labels.shape[0]:
            raise ValueError(
                f"neg_logits length {neg_logits.shape[0]} != n_rows {self._labels.shape[0]}"
            )
        self._neg_logits = neg_logits.astype("float32")

    # ------------------------------------------------------------------ helpers
    def _resample(self) -> None:
        per_pos_neg: List[np.ndarray] = []
        use_hard = self._mode == "hard" and self._neg_logits is not None
        for auc, pool in self._pools.items():
            n_pos = pool.pos_indices.size
            if n_pos == 0:
                continue
            if use_hard:
                pool_logits = self._neg_logits[pool.neg_indices] / max(self._temperature, 1e-3)
                # numerically stable softmax
                pool_logits = pool_logits - pool_logits.max()
                weights = np.exp(pool_logits)
                weights_sum = weights.sum()
                if weights_sum <= 0 or not np.isfinite(weights_sum):
                    p = None
                else:
                    p = weights / weights_sum
                sampled = self._rng.choice(
                    pool.neg_indices,
                    size=(n_pos, self._ratio),
                    replace=True,
                    p=p,
                )
                per_pos_neg.append(sampled)
                continue
            sampled = self._rng.choice(
                pool.neg_indices,
                size=(n_pos, self._ratio),
                replace=True,
            )
            per_pos_neg.append(sampled)
        if per_pos_neg:
            neg_block = np.concatenate(per_pos_neg, axis=0)
        else:
            neg_block = np.empty((0, self._ratio), dtype=np.int64)

        # interleave: [pos_0, neg_0_0..neg_0_K-1, pos_1, neg_1_0..., ...]
        n_pos = self._pos_index_array.size
        block = np.empty((n_pos, 1 + self._ratio), dtype=np.int64)
        block[:, 0] = self._pos_index_array
        block[:, 1:] = neg_block
        epoch_indices = block.reshape(-1)

        # Final shuffle so positives and negatives are not strictly clustered.
        self._rng.shuffle(epoch_indices)
        self._epoch_indices = epoch_indices

    def leakage_audit(self, max_samples: int = 1000) -> Dict[str, int]:
        """Return diagnostics asserting sampled negatives are not user-positives."""
        idx = self._epoch_indices
        sample = idx[: min(max_samples, idx.size)]
        violations = 0
        checked = 0
        for ridx in sample:
            label = self._labels[ridx]
            if label != 0.0:
                continue
            cust = self._customer_ids[ridx]
            item = self._item_ids[ridx]
            if item in self._user_positive_items.get(cust, set()):
                violations += 1
            checked += 1
        return {"checked": checked, "violations": int(violations)}

    # ------------------------------------------------------------------ keras
    def __len__(self) -> int:
        return int(np.ceil(self._epoch_indices.size / self._batch_size))

    def __getitem__(self, index: int):
        start = index * self._batch_size
        end = min(start + self._batch_size, self._epoch_indices.size)
        batch_idx = self._epoch_indices[start:end]
        inputs = {key: arr[batch_idx] for key, arr in self._inputs.items()}
        labels = self._labels[batch_idx]
        return inputs, labels

    def on_epoch_end(self) -> None:
        self._resample()


def hash_first_batch_indices(seq: DynamicNegativesSequence) -> str:
    """Hex hash of the first batch's row indices, for the per-epoch reshuffle check.

    Uses a content hash (not sum) to avoid collisions where different index sets
    sum to the same value and would falsely trip the reshuffle assertion.
    """
    n = min(seq._batch_size, seq._epoch_indices.size)  # noqa: SLF001
    head = seq._epoch_indices[:n]  # noqa: SLF001
    return hashlib.blake2b(head.tobytes(), digest_size=16).hexdigest()
