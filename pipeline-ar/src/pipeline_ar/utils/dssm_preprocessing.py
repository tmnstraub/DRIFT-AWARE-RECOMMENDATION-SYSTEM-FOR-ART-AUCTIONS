"""
Preprocessing utilities for DSSM (Deep Structured Semantic Model) training and evaluation.

Reuses feature encoding infrastructure from AANeuMF preprocessing.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Tuple

import numpy as np
import pandas as pd

from pipeline_ar.utils.aaneumf_preprocessing import (
    AANeuMFPreprocessor,
    _resolve_attribute_columns,
)
from pipeline_ar.utils.deepfm_preprocessing import reduce_text_embeddings
from pipeline_ar.utils.encoding_utils import (
    build_id_map,
    dedupe_preserve_order,
    fit_categorical_mappings,
    fit_numeric_stats,
    resolve_categorical_columns,
)

logger = logging.getLogger(__name__)


@dataclass
class DSSMPreprocessor:
    """Holds fitted mappings and metadata for DSSM feature encoding."""

    user_id_map: Dict[Any, int]
    item_id_map: Dict[Any, int]
    use_user_id: bool
    use_item_id: bool
    user_numeric_cols: List[str]
    user_categorical_cols: List[str]
    item_numeric_cols: List[str]
    item_categorical_cols: List[str]
    categorical_mappings: Dict[str, Dict[str, int]]
    categorical_vocab_sizes: Dict[str, int]
    numeric_stats: Dict[str, Dict[str, float]]
    missing_token: str
    fill_numeric: float
    label_column: str
    id_columns: Dict[str, str]
    text_reducer: Any | None
    text_reduction_prefix: str | None
    text_reduction_components: int | None
    num_negatives: int
    item_text_cols: List[str]

    @property
    def num_users(self) -> int:
        return max(self.user_id_map.values(), default=0) + 1

    @property
    def num_items(self) -> int:
        return max(self.item_id_map.values(), default=0) + 1

    def _as_aaneumf_preprocessor(self) -> AANeuMFPreprocessor:
        """Convert to AANeuMFPreprocessor for reuse of transform logic."""
        return AANeuMFPreprocessor(
            user_id_map=self.user_id_map,
            item_id_map=self.item_id_map,
            use_user_id=self.use_user_id,
            use_item_id=self.use_item_id,
            user_numeric_cols=self.user_numeric_cols,
            user_categorical_cols=self.user_categorical_cols,
            item_numeric_cols=self.item_numeric_cols,
            item_categorical_cols=self.item_categorical_cols,
            categorical_mappings=self.categorical_mappings,
            categorical_vocab_sizes=self.categorical_vocab_sizes,
            numeric_stats=self.numeric_stats,
            missing_token=self.missing_token,
            fill_numeric=self.fill_numeric,
            label_column=self.label_column,
            id_columns=self.id_columns,
            text_reducer=self.text_reducer,
            text_reduction_prefix=self.text_reduction_prefix,
            text_reduction_components=self.text_reduction_components,
        )


@dataclass
class DSSMTrainingPackage:
    """Holds encoded training/validation arrays for DSSM."""

    train_inputs: Dict[str, np.ndarray]
    train_labels: np.ndarray
    val_inputs: Dict[str, np.ndarray]
    val_labels: np.ndarray
    val_frame: pd.DataFrame
    preprocessor: DSSMPreprocessor
    group_size: int | None = None


def _sample_negatives(
    train_df: pd.DataFrame,
    id_columns: Dict[str, str],
    label_column: str,
    num_negatives: int,
    source: str = "mixed",
    random_state: int | None = None,
) -> pd.DataFrame:
    """Sample negative items per positive interaction (vectorized).

    Modes (Huang et al. 2013 §3.3 uses uniform random from the full corpus):
        - ``"random_corpus"``: sample uniformly from the train-wide item pool.
          Paper-faithful.
        - ``"mixed"``: split ``num_negatives`` across same-auction (hard) and
          full-corpus (random) sources.
        - ``"in_batch"``: no resampling; pass ``train_df`` through unchanged.

    For each sampled negative, item-side columns on the positive row are
    overwritten with the sampled item's values via a vectorized merge.
    Each row's own positive item id is rejection-sampled out of both the
    same-auction and corpus pools so a positive cannot be drawn as its own
    negative (which would generate contradictory `[item_id, label=0]` rows
    that conflict with the `[item_id, label=1]` positive).
    """
    if source == "in_batch":
        return train_df
    if source not in ("random_corpus", "mixed"):
        raise ValueError(
            f"Unknown negative_source {source!r}; expected one of "
            "'in_batch', 'random_corpus', 'mixed'."
        )
    if num_negatives <= 0:
        raise ValueError(
            f"negative_sampling.num_negatives must be > 0 when source={source!r}; "
            "got 0. Set source='in_batch' to disable resampling, or set a positive "
            "num_negatives."
        )

    rng = np.random.RandomState(random_state)

    user_id_col = id_columns.get("user", "Customer ID")
    item_id_col = id_columns.get("item", "Item ID")
    auction_id_col = id_columns.get("auction", "Auction ID")

    positives = train_df[train_df[label_column] == 1].copy().reset_index(drop=True)
    if positives.empty:
        logger.warning("No positive interactions found for negative sampling.")
        return train_df

    n_pos = len(positives)

    # Per-auction item pools (arrays of item ids)
    auction_pools: Dict[Any, np.ndarray] = {}
    for auc_id, auc_group in train_df.groupby(auction_id_col):
        auction_pools[auc_id] = auc_group[item_id_col].drop_duplicates().values

    # Corpus pool: one row per unique item, indexed by item id (used for feature lookup)
    corpus_pool = train_df.drop_duplicates(subset=[item_id_col]).set_index(item_id_col)
    corpus_item_ids = corpus_pool.index.values

    if source == "random_corpus":
        n_random = num_negatives
        n_hard = 0
    else:  # "mixed"
        n_random = num_negatives // 2
        n_hard = num_negatives - n_random

    logger.info(
        "Negative sampling (source=%s): %d positives x %d negatives "
        "(%d hard same-auction + %d random corpus), corpus_size=%d, auctions=%d",
        source, n_pos, num_negatives, n_hard, n_random,
        len(corpus_item_ids), len(auction_pools),
    )

    pos_item_ids = positives[item_id_col].values
    pos_auc_ids = positives[auction_id_col].values

    # ---- Vectorized random-corpus sampling (rejection-resample collisions) ----
    if n_random > 0:
        rand_idx = rng.randint(0, corpus_item_ids.size, size=(n_pos, n_random))
        rand_ids = corpus_item_ids[rand_idx]
        # Reject any pick that equals the row's own positive; resample until clean.
        # With ~30k corpus items and rare collisions, 1-2 passes suffice.
        for _ in range(20):
            collide = rand_ids == pos_item_ids[:, None]
            n_collide = int(collide.sum())
            if n_collide == 0:
                break
            replacement_idx = rng.randint(0, corpus_item_ids.size, size=n_collide)
            rand_ids[collide] = corpus_item_ids[replacement_idx]
        else:  # pragma: no cover — only fires if corpus is nearly all positives
            logger.warning(
                "Random-corpus rejection sampling did not converge after 20 passes; "
                "%d collisions remain (corpus_size=%d, n_pos=%d).",
                int((rand_ids == pos_item_ids[:, None]).sum()),
                corpus_item_ids.size, n_pos,
            )
    else:
        rand_ids = np.empty((n_pos, 0), dtype=corpus_item_ids.dtype)

    # ---- Vectorized same-auction sampling (per-auction batches, exclude positive) ----
    if n_hard > 0:
        hard_ids = np.empty((n_pos, n_hard), dtype=corpus_item_ids.dtype)
        for auc_id, auc_pool in auction_pools.items():
            mask = pos_auc_ids == auc_id
            n_in_auc = int(mask.sum())
            if n_in_auc == 0:
                continue
            if auc_pool.size == 0:
                hard_ids[mask] = corpus_item_ids[
                    rng.randint(0, corpus_item_ids.size, size=(n_in_auc, n_hard))
                ]
                continue
            picks = np.empty((n_in_auc, n_hard), dtype=auc_pool.dtype)
            row_indices = np.where(mask)[0]
            for j, row_i in enumerate(row_indices):
                # Exclude this row's own positive item from its candidate pool.
                pos_item = pos_item_ids[row_i]
                cand = auc_pool[auc_pool != pos_item]
                if cand.size == 0:
                    # Auction has only this positive; fall back to corpus (excluding pos).
                    corpus_cand = corpus_item_ids[corpus_item_ids != pos_item]
                    picks[j] = corpus_cand[
                        rng.randint(0, corpus_cand.size, size=n_hard)
                    ]
                    continue
                replace = cand.size < n_hard
                picks[j] = rng.choice(cand, size=n_hard, replace=replace)
            hard_ids[mask] = picks
    else:
        hard_ids = np.empty((n_pos, 0), dtype=corpus_item_ids.dtype)

    # Flatten: shape (n_pos * num_negatives,) — order is [hard_0..hard_{n_hard-1}, rand_0..rand_{n_random-1}] per positive
    sampled_iids = np.concatenate([hard_ids, rand_ids], axis=1).reshape(-1)

    # ---- Build neg_df by vectorized join on item id ----
    neg_df = positives.loc[positives.index.repeat(num_negatives)].reset_index(drop=True)
    item_feature_cols = [
        col for col in train_df.columns
        if col not in {user_id_col, auction_id_col, label_column}
        and not col.startswith("user_")
        and col not in {"City", "Country", "Portal"}
        and col != item_id_col
    ]
    # Look up negative item feature rows in one shot
    available_cols = [c for c in item_feature_cols if c in corpus_pool.columns]
    neg_features = corpus_pool.loc[sampled_iids, available_cols].reset_index(drop=True)
    neg_df[item_id_col] = sampled_iids
    for col in available_cols:
        neg_df[col] = neg_features[col].values
    neg_df[label_column] = 0

    combined = pd.concat([positives, neg_df], ignore_index=True)
    combined = combined.sample(frac=1.0, random_state=random_state).reset_index(drop=True)

    logger.info(
        "After negative sampling: %d total rows (%d pos, %d neg)",
        len(combined), len(positives), len(neg_df),
    )
    return combined


def _auto_detect_group_size(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    id_columns: Dict[str, str],
    label_column: str,
) -> int:
    """Pick a group_size that works for both train and val datasets.

    Uses the 25th-percentile of negative counts per dataset, then takes
    the minimum to ensure at least 75% of groups are retained in each.
    """
    user_col = id_columns.get("user", "Customer ID")
    auction_col = id_columns.get("auction", "Auction ID")
    group_key = [user_col, auction_col]

    per_dataset_p25: List[int] = []
    for df, name in [(train_df, "train"), (val_df, "val")]:
        neg_counts = []
        for _, grp in df.groupby(group_key):
            n_pos = (grp[label_column] == 1).sum()
            n_neg = (grp[label_column] == 0).sum()
            if n_pos >= 1 and n_neg >= 1:
                neg_counts.append(n_neg)
        if neg_counts:
            p25 = int(np.percentile(neg_counts, 25))
            per_dataset_p25.append(p25)
            logger.info("  %s: %d valid groups, 25th-pctl negatives=%d", name, len(neg_counts), p25)

    if not per_dataset_p25:
        raise ValueError("No valid groups found in train or val data for auto-detection.")

    min_p25 = min(per_dataset_p25)
    group_size = 1 + max(min_p25, 1)
    logger.info("Auto-detected softmax group_size=%d (min 25th-pctl=%d)", group_size, min_p25)
    return group_size


def _build_softmax_groups(
    df: pd.DataFrame,
    id_columns: Dict[str, str],
    label_column: str,
    target_group_size: int | None = None,
    random_state: int | None = None,
) -> Tuple[pd.DataFrame, int]:
    """Organize rows into fixed-size groups for softmax loss.

    Each group contains exactly 1 positive followed by (group_size - 1)
    negatives from the same (user, auction).  Groups that lack a positive
    or have too few negatives are dropped.

    Returns:
        Reorganized DataFrame (positive first in each contiguous group)
        and the determined group_size.
    """
    rng = np.random.RandomState(random_state)
    user_col = id_columns.get("user", "Customer ID")
    auction_col = id_columns.get("auction", "Auction ID")

    # Determine group sizes from data
    group_key = [user_col, auction_col]
    raw_groups: List[Tuple[pd.DataFrame, pd.DataFrame]] = []
    for _, grp in df.groupby(group_key):
        positives = grp[grp[label_column] == 1]
        negatives = grp[grp[label_column] == 0]
        if positives.empty or negatives.empty:
            continue
        raw_groups.append((positives, negatives))

    if not raw_groups:
        raise ValueError("No valid softmax groups found (need at least 1 positive + 1 negative per group).")

    if target_group_size is None:
        # In the configured pipeline, _auto_detect_group_size is always called
        # before this function, so target_group_size is always populated. The
        # fallback path here only runs if a caller (e.g. a notebook) bypasses
        # the standard wiring; mirror the p25 heuristic for consistency.
        neg_counts = [len(neg) for _, neg in raw_groups]
        p25_negs = int(np.percentile(neg_counts, 25))
        target_group_size = 1 + max(p25_negs, 1)
        logger.info("Fallback softmax group_size=%d (p25 negatives=%d)", target_group_size, p25_negs)

    n_negatives = target_group_size - 1
    ordered_rows: List[pd.DataFrame] = []

    for positives, negatives in raw_groups:
        neg_indices = negatives.index.values
        if len(neg_indices) < n_negatives:
            continue  # skip groups that are too small for any positive

        # Distribute negatives across positives via a rolling shuffled pool
        # so different positives in the same (user, auction) group don't
        # share the same negatives — sharing introduces within-group
        # correlation in the softmax loss (audit_review.md C3).
        pool: list = []
        for _, pos_row in positives.iterrows():
            if len(pool) < n_negatives:
                # Refill: shuffle the full neg pool. If a group has fewer
                # negatives than positives × n_negatives, refills repeat
                # (acceptable — only happens when the pool genuinely can't
                # supply unique negatives for every positive).
                pool.extend(rng.permutation(neg_indices).tolist())
            chosen = pool[:n_negatives]
            pool = pool[n_negatives:]
            group = pd.concat(
                [pos_row.to_frame().T, negatives.loc[chosen]],
                ignore_index=True,
            )
            ordered_rows.append(group)

    if not ordered_rows:
        raise ValueError(
            f"No complete softmax groups with group_size={target_group_size}. "
            "Try reducing group_size or check data."
        )

    result = pd.concat(ordered_rows, ignore_index=True)
    # Shuffle groups (not within groups)
    n_groups = len(result) // target_group_size
    group_indices = rng.permutation(n_groups)
    shuffled_row_indices = np.concatenate(
        [np.arange(i * target_group_size, (i + 1) * target_group_size) for i in group_indices]
    )
    result = result.iloc[shuffled_row_indices].reset_index(drop=True)

    logger.info(
        "Built %d softmax groups of size %d (%d total rows from %d raw (user, auction) pairs)",
        n_groups,
        target_group_size,
        len(result),
        len(raw_groups),
    )
    return result, target_group_size


def transform_dssm_frame(
    df: pd.DataFrame,
    preprocessor: DSSMPreprocessor,
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Encode a DataFrame into DSSM model inputs.

    Delegates user/item numeric and categorical encoding to AANeuMF's
    transform logic, then adds the dedicated ``item_text`` input (raw shared
    TF-IDF/SVD columns) when configured.
    """
    from pipeline_ar.utils.aaneumf_preprocessing import transform_aaneumf_frame

    aaneumf_pp = preprocessor._as_aaneumf_preprocessor()
    inputs, labels = transform_aaneumf_frame(df, aaneumf_pp)
    if preprocessor.item_text_cols:
        text_arr = (
            df[preprocessor.item_text_cols]
            .astype(np.float32)
            .fillna(preprocessor.fill_numeric)
            .to_numpy()
        )
        inputs["item_text"] = text_arr
    return inputs, labels


def prepare_dssm_training_package(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_metadata: Mapping[str, Any] | None,
    model_input_params: Mapping[str, Any] | None,
    model_input_encoders: Mapping[str, Any] | None,
    cfg: Dict[str, Any],
) -> DSSMTrainingPackage:
    """Build encoded arrays, mappings, and metadata for DSSM training."""
    label_col = cfg.get("label_column", "Interaction")
    missing_token = cfg.get("missing_token", "__MISSING__")
    fill_numeric = float(cfg.get("fill_numeric", 0.0))

    # ---- Feature resolution (reuse AANeuMF helpers) ----
    user_cols, item_cols = _resolve_attribute_columns(
        train_df, feature_metadata, model_input_params, cfg,
    )
    all_attr_cols = dedupe_preserve_order(user_cols + item_cols)

    cat_cols = resolve_categorical_columns(train_df, all_attr_cols, cfg, model_input_encoders)
    user_cat = [col for col in user_cols if col in cat_cols]
    item_cat = [col for col in item_cols if col in cat_cols]
    user_num = [col for col in user_cols if col not in cat_cols]
    item_num = [col for col in item_cols if col not in cat_cols]

    # ---- Text reduction ----
    text_cfg = cfg.get("text_reduction", {})
    text_reducer = None
    text_prefix = text_cfg.get("prefix", cfg.get("text_embedding_prefix"))
    text_components = None
    if text_cfg:
        enabled_flag = text_cfg.get("enabled")
        enabled = bool(enabled_flag) if enabled_flag is not None else True
        if enabled and text_prefix:
            text_components = int(text_cfg.get("n_components", 16))
            train_df, val_df, text_reducer, text_components = reduce_text_embeddings(
                train_df, val_df,
                prefix=text_prefix,
                n_components=text_components,
                random_state=text_cfg.get("random_state"),
            )
            if text_reducer is not None:
                reduced_prefix = f"{text_prefix}reduced_"
                reduced_cols = [col for col in train_df.columns if col.startswith(reduced_prefix)]
                item_num = [col for col in item_num if not col.startswith(text_prefix)]
                item_num.extend(reduced_cols)

    # ---- Text sub-network routing ----
    # When the DSSM-only PCA reduction is OFF, route raw shared TF-IDF/SVD text
    # columns out of item_numeric and into a dedicated "item_text" input so the
    # item tower can give text its own learned non-linear sub-projection
    # (Huang et al. 2013 §3.1 treats text as the primary item-side signal).
    item_text_cols: List[str] = []
    if text_prefix and text_reducer is None:
        item_text_cols = [col for col in item_num if col.startswith(text_prefix)]
        if item_text_cols:
            text_set = set(item_text_cols)
            item_num = [col for col in item_num if col not in text_set]
            logger.info(
                "Routing %d text columns (prefix=%s) into dedicated item_text input.",
                len(item_text_cols), text_prefix,
            )

    # ---- Fit categorical and numeric encoders ----
    cat_maps, vocab_sizes = fit_categorical_mappings(
        train_df, cat_cols, missing_token=missing_token, encoders=model_input_encoders,
    )
    num_stats = fit_numeric_stats(
        train_df, user_num + item_num, fill_numeric=fill_numeric,
    )

    # ---- ID maps ----
    id_cols = cfg.get("id_columns", {})
    user_id_col = id_cols.get("user", "Customer ID")
    item_id_col = id_cols.get("item", "Item ID")
    user_id_map = build_id_map(train_df[user_id_col])
    item_id_map = build_id_map(train_df[item_id_col])
    model_cfg = cfg.get("model", {})
    use_user_id = bool(model_cfg.get("use_user_id_embedding", False))
    use_item_id = bool(model_cfg.get("use_item_id_embedding", False))

    # ---- Negative sampling config ----
    neg_cfg = cfg.get("negative_sampling", {})
    num_negatives = int(neg_cfg.get("num_negatives", 0))
    neg_source = str(neg_cfg.get("source", "in_batch"))
    neg_random_state = neg_cfg.get("random_state", 42)
    if neg_source != "in_batch" and num_negatives <= 0:
        raise ValueError(
            f"negative_sampling.source={neg_source!r} requires "
            f"num_negatives > 0, got {num_negatives}. Set source='in_batch' "
            "to disable resampling, or raise num_negatives."
        )

    preprocessor = DSSMPreprocessor(
        user_id_map=user_id_map,
        item_id_map=item_id_map,
        use_user_id=use_user_id,
        use_item_id=use_item_id,
        user_numeric_cols=user_num,
        user_categorical_cols=user_cat,
        item_numeric_cols=item_num,
        item_categorical_cols=item_cat,
        categorical_mappings=cat_maps,
        categorical_vocab_sizes=vocab_sizes,
        numeric_stats=num_stats,
        missing_token=missing_token,
        fill_numeric=fill_numeric,
        label_column=label_col,
        id_columns=id_cols,
        text_reducer=text_reducer,
        text_reduction_prefix=text_prefix,
        text_reduction_components=text_components,
        num_negatives=num_negatives,
        item_text_cols=item_text_cols,
    )

    # ---- Negative sampling on training data ----
    sampled_negatives = neg_source != "in_batch" and num_negatives > 0
    if sampled_negatives:
        train_sampled = _sample_negatives(
            train_df, id_cols, label_col, num_negatives,
            source=neg_source, random_state=neg_random_state,
        )
    else:
        train_sampled = train_df

    # ---- Softmax grouping ----
    loss_cfg = cfg.get("loss", {})
    loss_type = loss_cfg.get("type", "bce")
    group_size = None

    if loss_type == "softmax":
        if sampled_negatives:
            # Deterministic: every group is exactly [pos, neg_1, ..., neg_N]
            # (paper §3.3 fixes the softmax denominator size at 1 + N).
            target_gs = num_negatives + 1
            logger.info(
                "Deterministic softmax group_size=%d (1 pos + %d sampled negatives)",
                target_gs, num_negatives,
            )
        else:
            target_gs = loss_cfg.get("group_size")
            if target_gs is None:
                target_gs = _auto_detect_group_size(
                    train_sampled, val_df, id_cols, label_col,
                )
        train_sampled, group_size = _build_softmax_groups(
            train_sampled, id_cols, label_col,
            target_group_size=target_gs,
            random_state=neg_random_state,
        )
        # Group validation data with the same group_size for loss/metric monitoring
        val_grouped, _ = _build_softmax_groups(
            val_df, id_cols, label_col,
            target_group_size=group_size,
            random_state=neg_random_state,
        )
        logger.info("Softmax loss enabled: group_size=%d", group_size)
    else:
        val_grouped = val_df

    # ---- Encode to arrays ----
    train_inputs, train_labels = transform_dssm_frame(train_sampled, preprocessor)
    val_inputs, val_labels = transform_dssm_frame(val_grouped, preprocessor)

    # Keep the original ungrouped val_frame for evaluation scoring
    val_frame = val_df.copy()
    return DSSMTrainingPackage(
        train_inputs=train_inputs,
        train_labels=train_labels,
        val_inputs=val_inputs,
        val_labels=val_labels,
        val_frame=val_frame,
        preprocessor=preprocessor,
        group_size=group_size,
    )


def predict_dssm_scores(
    model,
    df: pd.DataFrame,
    preprocessor: DSSMPreprocessor,
    *,
    batch_size: int = 2048,
) -> np.ndarray:
    """Score all rows in *df* using the trained DSSM model.

    Returns gamma-scaled cosine similarity scores as a 1-D array.
    """
    inputs, _ = transform_dssm_frame(df, preprocessor)
    preds = model.predict(inputs, batch_size=batch_size, verbose=0)
    return preds.reshape(-1)
