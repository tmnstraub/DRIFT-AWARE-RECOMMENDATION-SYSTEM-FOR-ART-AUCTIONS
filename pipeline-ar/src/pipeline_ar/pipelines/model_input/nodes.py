"""
Nodes for the model-input pipeline.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


logger = logging.getLogger(__name__)


IDENTITY_COLS = ["Customer ID", "Auction ID", "Item ID"]
CANDIDATE_SCORE_COLS = [
    "category_score",
    "covisitation_score",
    "content_score",
    "combined_score",
    "candidate_sources",
]


def assemble_model_input(
    train_candidates: pd.DataFrame,
    val_candidates: pd.DataFrame,
    train_features: pd.DataFrame,
    val_features: pd.DataFrame,
    feature_metadata: Dict,
    params: Dict,
) -> Tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame,
    pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame,
    Dict, Dict,
]:
    """
    Merge candidate lists with user/item features, attach labels, and emit encoded copies.
    """
    meta_dict = _coerce_metadata(feature_metadata)
    user_cols = set(meta_dict.get("user_feature_columns", []))
    item_cols = set(meta_dict.get("item_feature_columns", []))
    global_cols = set(meta_dict.get("global_feature_columns", []))

    user_cols.update(params.get("user_base_columns", []))
    item_cols.update(params.get("item_base_columns", []))
    item_cols.update(global_cols)

    text_embedding_cols = [
        col for col in train_features.columns if col.startswith("text_emb_")
    ]
    item_cols.update(text_embedding_cols)

    label_columns = params["labels"]

    use_candidates = params.get("use_candidates", True)

    neg_cfg = params.get("negative_sampling", {"enabled": False})

    train_tables = _prepare_feature_tables(
        train_features, user_cols, item_cols, label_columns, include_candidate_scores=use_candidates
    )
    val_tables = _prepare_feature_tables(
        val_features, user_cols, item_cols, label_columns, include_candidate_scores=use_candidates
    )

    fill_settings = params.get("fill_values", {})
    drop_dupes = params.get("drop_duplicates", True)
    missing_token = params.get("encoding_missing_token", "__MISSING__")

    if use_candidates and neg_cfg.get("enabled", False):
        neg_per_pos = int(neg_cfg.get("per_positive", 1))
        base_seed = int(neg_cfg.get("seed", 42))
        # max_candidates=None: sample negatives from full auction inventory without capping
        train_candidates = _augment_with_negatives(
            train_candidates, train_tables["labels"], train_tables["item"],
            label_columns["interaction"],
            neg_per_pos=neg_per_pos, seed=base_seed, max_candidates=None,
        )
        val_candidates = _augment_with_negatives(
            val_candidates, val_tables["labels"], val_tables["item"],
            label_columns["interaction"],
            neg_per_pos=neg_per_pos, seed=base_seed + 1, max_candidates=None,
        )

    train = _build_split_model_input(
        train_candidates, train_tables, label_columns, fill_settings,
        split_name="train", drop_duplicates=drop_dupes, use_candidates=use_candidates,
    )
    val = _build_split_model_input(
        val_candidates, val_tables, label_columns, fill_settings,
        split_name="val", drop_duplicates=drop_dupes, use_candidates=use_candidates,
    )

    categorical_cols = params.get("categorical_columns")
    if categorical_cols:
        missing_categorical_cols = [col for col in categorical_cols if col not in train.columns]
        if missing_categorical_cols:
            logger.warning(
                "The following categorical columns were specified but are missing from the train DataFrame and will be ignored: %s",
                missing_categorical_cols,
            )
        categorical_cols = [col for col in categorical_cols if col in train.columns]
    encoded_train, encoders = _encode_categorical_features(
        train, categorical_cols=categorical_cols, missing_token=missing_token,
    )
    encoded_val, _ = _encode_categorical_features(
        val, categorical_cols=categorical_cols, missing_token=missing_token, encoders=encoders,
    )

    metadata = _summarize_model_input(
        train,
        val,
        label_columns,
        feature_columns=train_tables["feature_columns"],
    )

    # Build the val eval set: 1 pos + eval_neg_per_pos negatives from same auction
    # inventory. Featured + encoded versions feed academic-protocol evaluation
    # (1+99 random negatives) for all TF model pipelines.
    eval_cfg = params.get("eval_sampling", {"neg_per_pos": 99, "seed": 999})
    eval_neg = int(eval_cfg.get("neg_per_pos", 99))
    eval_seed = int(eval_cfg.get("seed", 999))
    val_eval = _build_eval_set(
        val_tables["labels"], val_tables["item"], label_columns["interaction"], eval_neg, eval_seed + 1
    )

    # Drop Interaction/label cols before join — _build_split_model_input re-adds
    # them from the labels table to avoid _x/_y suffix conflicts.
    label_cols_to_drop = [
        v for v in label_columns.values() if v in val_eval.columns
    ]
    val_eval_for_join = val_eval.drop(columns=label_cols_to_drop)
    val_eval_featured = _build_split_model_input(
        val_eval_for_join, val_tables, label_columns, fill_settings,
        split_name="val_eval", drop_duplicates=True, use_candidates=True,
    )
    encoded_val_eval, _ = _encode_categorical_features(
        val_eval_featured, categorical_cols=categorical_cols,
        missing_token=missing_token, encoders=encoders,
    )

    metadata["eval_sets"] = {
        "val_eval_rows": float(len(val_eval)),
        "val_eval_featured_rows": float(len(val_eval_featured)),
        "eval_neg_per_pos": float(eval_neg),
    }

    logger.info(
        "Model input assembled: train rows=%d, val rows=%d, encoded train rows=%d, "
        "val_eval_featured rows=%d.",
        len(train),
        len(val),
        len(encoded_train),
        len(val_eval_featured),
    )

    return (
        train, val,
        encoded_train, encoded_val,
        val_eval_featured, encoded_val_eval,
        metadata, encoders,
    )


def _coerce_metadata(payload: Dict) -> Dict:
    if isinstance(payload, dict) and "user_feature_columns" in payload:
        return payload
    # Great Expectations JSONDataset may wrap data under 'data'
    if isinstance(payload, dict) and "data" in payload:
        return payload["data"]
    return {}


def _prepare_feature_tables(
    features: pd.DataFrame,
    user_cols: set,
    item_cols: set,
    label_columns: Dict[str, str],
    include_candidate_scores: bool = True,
) -> Dict[str, pd.DataFrame]:
    available_user_cols = [col for col in user_cols if col in features.columns]
    available_item_cols = [col for col in item_cols if col in features.columns]
    label_cols = [v for v in label_columns.values() if v in features.columns]

    user_base_cols = ["Customer ID", "Auction ID"]
    if "Auction Date" in features.columns:
        user_base_cols.append("Auction Date")
    user_table = features[user_base_cols + available_user_cols].copy()
    if "Auction Date" in features.columns:
        user_table = user_table.sort_values("Auction Date")
        user_table = user_table.drop_duplicates(["Customer ID", "Auction Date"], keep="last")
    user_table = user_table.drop_duplicates(["Customer ID", "Auction ID"], keep="last")

    item_table = (
        features[["Auction ID", "Item ID"] + available_item_cols]
        .drop_duplicates(["Auction ID", "Item ID"], keep="last")
    )

    label_table = (
        features[IDENTITY_COLS + label_cols]
        .drop_duplicates(IDENTITY_COLS, keep="last")
    )

    feature_columns = available_user_cols + available_item_cols
    if include_candidate_scores:
        feature_columns += CANDIDATE_SCORE_COLS

    return {
        "user": user_table,
        "item": item_table,
        "labels": label_table,
        "feature_columns": feature_columns,
    }


def _build_split_model_input(
    candidates: pd.DataFrame,
    tables: Dict[str, pd.DataFrame],
    label_columns: Dict[str, str],
    fill_settings: Dict,
    split_name: str,
    *,
    drop_duplicates: bool,
    use_candidates: bool,
) -> pd.DataFrame:
    merge_keys = IDENTITY_COLS
    if use_candidates:
        required_cols = set(IDENTITY_COLS)
        missing = required_cols - set(candidates.columns)
        if missing:
            raise KeyError(f"Candidate dataset missing columns: {missing}")
        base = candidates.copy()
        if drop_duplicates:
            before = len(base)
            base = base.drop_duplicates(subset=merge_keys, keep="first")
            logger.info(
                "model_input[%s]: removed %d duplicate candidate rows.",
                split_name,
                before - len(base),
            )
    else:
        base = _build_full_combinations(
            tables["user"],
            tables["item"],
            drop_duplicates=drop_duplicates,
            split_name=split_name,
        )

    base = (
        base.merge(
            tables["user"],
            on=["Customer ID", "Auction ID"],
            how="left",
        )
        .merge(
            tables["item"],
            on=["Auction ID", "Item ID"],
            how="left",
        )
        .merge(
            tables["labels"],
            on=merge_keys,
            how="left",
        )
    )

    for label_col in label_columns.values():
        if label_col not in base.columns:
            base[label_col] = 0.0
        else:
            base[label_col] = base[label_col].fillna(0.0)

    base = _fill_missing_features(base, fill_settings, split_name=split_name)
    return base


def _build_full_combinations(
    user_table: pd.DataFrame,
    item_table: pd.DataFrame,
    *,
    drop_duplicates: bool,
    split_name: str,
) -> pd.DataFrame:
    user_subset = user_table.copy()
    item_subset = item_table.copy()
    overlapping = (set(user_subset.columns) & set(item_subset.columns)) - {"Auction ID"}
    if overlapping:
        user_subset = user_subset.drop(columns=list(overlapping))

    base = user_subset.merge(item_subset, on="Auction ID", how="inner")
    if drop_duplicates:
        before = len(base)
        base = base.drop_duplicates(subset=IDENTITY_COLS, keep="first")
        logger.info(
            "model_input[%s]: full-combo removed %d duplicate rows.",
            split_name,
            before - len(base),
        )
    return base


def _augment_with_negatives(
    candidates: pd.DataFrame,
    label_table: pd.DataFrame,
    item_table: pd.DataFrame,
    interaction_col: str,
    *,
    neg_per_pos: int,
    seed: int,
    max_candidates: int | None = None,
) -> pd.DataFrame:
    """Sample negatives from auction inventory for each user–auction with positives."""
    if neg_per_pos <= 0:
        return candidates

    # auction -> list of items
    auction_items = (
        item_table.groupby("Auction ID")["Item ID"]
        .apply(lambda s: list(dict.fromkeys(s.tolist())))
        .to_dict()
    )

    # user-auction -> set of positive items
    pos_mask = label_table[interaction_col] == 1
    pos_rows = label_table.loc[pos_mask, ["Customer ID", "Auction ID", "Item ID"]]
    user_auc_pos: Dict[Tuple[int, int], set] = {
        (int(uid), int(aid)): set(group["Item ID"])
        for (uid, aid), group in pos_rows.groupby(["Customer ID", "Auction ID"], sort=False)
    }

    # auction-level item frequencies for optional hard negatives
    auc_item_counts = (
        pos_rows.groupby(["Auction ID", "Item ID"]).size().to_dict()
    )

    neg_rows = []
    for (user_id, auc_id), pos_items in user_auc_pos.items():
        items = auction_items.get(auc_id, [])
        if not items:
            continue
        pool = [it for it in items if it not in pos_items]
        if not pool:
            continue
        # order pool by popularity within auction (hard negatives first)
        pool_sorted = sorted(
            pool,
            key=lambda it: auc_item_counts.get((auc_id, it), 0),
            reverse=True,
        )
        sample_size = min(neg_per_pos * max(1, len(pos_items)), len(pool_sorted))
        sampled = pool_sorted[:sample_size]
        for item_id in sampled:
            neg_rows.append(
                {
                    "Customer ID": user_id,
                    "Auction ID": auc_id,
                    "Item ID": item_id,
                    "category_score": 0.0,
                    "covisitation_score": 0.0,
                    "content_score": 0.0,
                    "combined_score": 0.0,
                    "candidate_sources": "neg_sample",
                }
            )

    if not neg_rows:
        return candidates

    neg_df = pd.DataFrame(neg_rows)
    if max_candidates is not None:
        # cap per user-auction
        def _cap(group: pd.DataFrame) -> pd.DataFrame:
            return group.head(max_candidates)

        base = pd.concat([candidates, neg_df], ignore_index=True)
        capped = (
            base.groupby(["Customer ID", "Auction ID"], group_keys=False)
            .apply(_cap)
            .reset_index(drop=True)
        )
        return capped

    return pd.concat([candidates, neg_df], ignore_index=True)


def _build_eval_set(
    label_table: pd.DataFrame,
    item_table: pd.DataFrame,
    interaction_col: str,
    neg_per_pos: int,
    seed: int,
) -> pd.DataFrame:
    """Build eval set with 1 positive + neg_per_pos negatives per user–auction."""
    rng = np.random.default_rng(seed)
    auction_items = (
        item_table.groupby("Auction ID")["Item ID"]
        .apply(lambda s: list(dict.fromkeys(s.tolist())))
        .to_dict()
    )

    pos_mask = label_table[interaction_col] == 1
    pos_rows = label_table.loc[pos_mask, ["Customer ID", "Auction ID", "Item ID"]]

    eval_rows = []
    for (user_id, auc_id), group in pos_rows.groupby(["Customer ID", "Auction ID"]):
        pos_items = group["Item ID"].tolist()
        if not pos_items:
            continue
        # pick one positive (last in time already baked into tables)
        pos_item = pos_items[-1]
        eval_rows.append(
            {
                "Customer ID": user_id,
                "Auction ID": auc_id,
                "Item ID": pos_item,
                "Interaction": 1.0,
                "candidate_sources": "eval_pos",
            }
        )
        pool = [it for it in auction_items.get(auc_id, []) if it not in pos_items]
        if not pool:
            continue
        sample_size = min(neg_per_pos, len(pool))
        sampled = rng.choice(pool, size=sample_size, replace=False)
        for item_id in sampled:
            eval_rows.append(
                {
                    "Customer ID": user_id,
                    "Auction ID": auc_id,
                    "Item ID": item_id,
                    "Interaction": 0.0,
                    "candidate_sources": "eval_neg",
                }
            )

    if not eval_rows:
        return pd.DataFrame(columns=["Customer ID", "Auction ID", "Item ID", "Interaction", "candidate_sources"])

    return pd.DataFrame(eval_rows)


def _fill_missing_features(
    df: pd.DataFrame, fill_settings: Dict, *, split_name: str
) -> pd.DataFrame:
    categorical_fill = fill_settings.get("categorical", "Unknown")
    numeric_fill = fill_settings.get("numeric", 0.0)
    expected_bool_cols = set(fill_settings.get("boolean_columns", []))

    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    bool_cols = df.select_dtypes(include=["bool"]).columns.tolist()

    # Handle columns that should be boolean but are typed as object due to merges
    for col in expected_bool_cols:
        if col in df.columns and df[col].dtype == object:
            df[col] = (
                df[col]
                .replace({"True": True, "False": False})
                .map(lambda x: bool(x) if pd.notna(x) else np.nan)
            )
            bool_cols.append(col)
    bool_cols = list(dict.fromkeys(bool_cols))

    categorical_cols = df.select_dtypes(include=["object", "string", "category"]).columns.tolist()

    # avoid overwriting identity columns
    categorical_cols = [col for col in categorical_cols if col not in IDENTITY_COLS]

    _log_missing_stats(split_name, "numeric", df, numeric_cols)
    numeric_missing = float(sum(df[col].isna().sum() for col in numeric_cols))
    df[numeric_cols] = df[numeric_cols].fillna(numeric_fill)
    if bool_cols:
        _log_missing_stats(split_name, "boolean", df, bool_cols)
        bool_missing = float(sum(df[col].isna().sum() for col in bool_cols))
        df[bool_cols] = df[bool_cols].fillna(False).astype(bool)
    else:
        bool_missing = 0.0
    if categorical_cols:
        _log_missing_stats(split_name, "categorical", df, categorical_cols)
        cat_missing = float(sum(df[col].isna().sum() for col in categorical_cols))
        df[categorical_cols] = df[categorical_cols].fillna(categorical_fill)
    else:
        cat_missing = 0.0

    logger.info(
        "model_input[%s]: filled %.0f numeric, %.0f boolean, %.0f categorical values.",
        split_name,
        numeric_missing,
        bool_missing,
        cat_missing,
    )
    return df


def _log_missing_stats(
    split_name: str, kind: str, df: pd.DataFrame, columns: List[str]
) -> None:
    if not columns:
        return
    ratios = df[columns].isna().mean().sort_values(ascending=False).head(10)
    formatted = ", ".join(f"{col}:{ratio:.3f}" for col, ratio in ratios.items())
    logger.info(
        "model_input[%s]: top missing %s columns -> %s",
        split_name,
        kind,
        formatted if formatted else "none",
    )


def _encode_categorical_features(
    df: pd.DataFrame,
    *,
    categorical_cols: List[str] | None,
    missing_token: str,
    encoders: Dict[str, Dict[str, int]] | None = None,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, int]]]:
    encoded = df.copy()
    encoders = encoders or {}

    if not categorical_cols:
        categorical_cols = [
            col
            for col in encoded.columns
            if encoded[col].dtype == object and col not in IDENTITY_COLS
        ]

    for col in categorical_cols:
        series = encoded[col].fillna(missing_token).astype(str)
        if col not in encoders:
            unique_vals = pd.unique(series)
            mapping = {missing_token: 0}
            next_idx = 1
            for val in unique_vals:
                if val == missing_token:
                    continue
                mapping[val] = next_idx
                next_idx += 1
            encoders[col] = mapping
        mapping = encoders[col]
        encoded[col] = (
            series.map(mapping).fillna(0).astype("int32")
        )
    return encoded, encoders


def _summarize_model_input(
    train: pd.DataFrame,
    val: pd.DataFrame,
    label_columns: Dict[str, str],
    feature_columns: List[str],
) -> Dict:
    summary = {
        "train_rows": float(len(train)),
        "val_rows": float(len(val)),
    }
    for split_name, data in (("train", train), ("val", val)):
        summary[f"{split_name}_positive_ratio"] = float(
            data[label_columns["interaction"]].mean()
        )
        split_missing = {
            col: float(data[col].isna().mean()) for col in feature_columns if col in data
        }
        summary[f"{split_name}_missing_ratio"] = split_missing

    numeric_cols = train.select_dtypes(include=["number"]).columns
    numeric_summary = {}
    for col in numeric_cols:
        numeric_summary[col] = {
            "train_mean": float(train[col].mean()),
            "train_std": float(train[col].std()),
            "val_mean": float(val[col].mean()),
        }
    summary["numeric_summary"] = numeric_summary
    summary["feature_columns"] = feature_columns
    return summary
