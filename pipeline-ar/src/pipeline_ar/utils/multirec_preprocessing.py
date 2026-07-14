"""
Preprocessing utilities for MultiRec.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Tuple

import numpy as np
import pandas as pd

from pipeline_ar.utils.aaneumf_preprocessing import make_aaneumf_input_name
from pipeline_ar.utils.encoding_utils import (
    build_id_map,
    coerce_numeric,
    dedupe_preserve_order,
    fit_categorical_mappings,
    fit_numeric_stats,
    resolve_categorical_columns,
)


@dataclass
class MultiRecPreprocessor:
    user_id_map: Dict[Any, int]
    user_numeric_cols: List[str]
    user_categorical_cols: List[str]
    item_numeric_cols: List[str]
    item_categorical_cols: List[str]
    categorical_mappings: Dict[str, Dict[str, int]]
    categorical_vocab_sizes: Dict[str, int]
    numeric_stats: Dict[str, Dict[str, float]]
    missing_token: str
    fill_numeric: float
    id_columns: Dict[str, str]
    user_key_index: Dict[Tuple[Any, Any], int]
    item_key_index: Dict[Tuple[Any, Any], int]
    user_inputs_by_index: Dict[str, np.ndarray]
    item_inputs_by_index: Dict[str, np.ndarray]

    @property
    def num_users(self) -> int:
        return max(self.user_id_map.values(), default=0) + 1


@dataclass
class MultiRecPackage:
    preprocessor: MultiRecPreprocessor
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    candidate_df: pd.DataFrame


def _coerce_metadata(payload: Mapping[str, Any] | None) -> Dict[str, Any]:
    if not payload:
        return {}
    if isinstance(payload, dict) and "data" in payload:
        return payload["data"]
    return dict(payload)


def _resolve_attribute_columns(
    df: pd.DataFrame,
    feature_metadata: Mapping[str, Any] | None,
    model_input_params: Mapping[str, Any] | None,
    cfg: Dict[str, Any],
) -> Tuple[List[str], List[str]]:
    meta = _coerce_metadata(feature_metadata)
    user_cols_cfg = cfg.get("user_attribute_columns")
    item_cols_cfg = cfg.get("item_attribute_columns")

    user_base = cfg.get("user_base_columns")
    if user_base is None and model_input_params:
        user_base = model_input_params.get("user_base_columns", [])
    user_base = user_base or []

    item_base = cfg.get("item_base_columns")
    if item_base is None and model_input_params:
        item_base = model_input_params.get("item_base_columns", [])
    item_base = item_base or []

    if user_cols_cfg and user_cols_cfg != "__AUTO__":
        user_cols = list(user_cols_cfg)
    else:
        user_cols = list(meta.get("user_feature_columns", []))
        user_cols.extend(user_base)
        if not user_cols:
            user_cols = [col for col in df.columns if col.startswith("user_")]

    if item_cols_cfg and item_cols_cfg != "__AUTO__":
        item_cols = list(item_cols_cfg)
    else:
        item_cols = list(meta.get("item_feature_columns", []))
        item_cols.extend(meta.get("global_feature_columns", []))
        item_cols.extend(item_base)
        if not item_cols:
            item_cols = [col for col in df.columns if not col.startswith("user_")]

    text_prefix = cfg.get("text_embedding_prefix")
    if text_prefix:
        reduced_prefix = f"{text_prefix}reduced_"
        item_cols.extend(
            [
                col
                for col in df.columns
                if col.startswith(text_prefix) and not col.startswith(reduced_prefix)
            ]
        )

    id_cols = cfg.get("id_columns", {})
    exclude = set(cfg.get("exclude_columns", []))
    label_cols = cfg.get("label_columns", {})
    exclude.update(label_cols.values())
    relations = cfg.get("relations", {})
    for rel_cfg in relations.values():
        if isinstance(rel_cfg, dict):
            label = rel_cfg.get("label")
            if label:
                exclude.add(label)
    exclude.update(id_cols.values())

    user_cols = [col for col in user_cols if col in df.columns and col not in exclude]
    item_cols = [col for col in item_cols if col in df.columns and col not in exclude]

    return dedupe_preserve_order(user_cols), dedupe_preserve_order(item_cols)


def _build_feature_arrays(
    df: pd.DataFrame,
    preprocessor: MultiRecPreprocessor,
    *,
    entity: str,
) -> Dict[str, np.ndarray]:
    inputs: Dict[str, np.ndarray] = {}
    if entity == "user":
        if preprocessor.user_numeric_cols:
            numeric = np.column_stack(
                [
                    (coerce_numeric(df[col]).fillna(preprocessor.fill_numeric) - preprocessor.numeric_stats[col]["mean"])
                    / preprocessor.numeric_stats[col]["std"]
                    for col in preprocessor.user_numeric_cols
                ]
            ).astype("float32")
            inputs["user_numeric"] = numeric
        inputs["user_id"] = (
            df[preprocessor.id_columns["user"]]
            .map(preprocessor.user_id_map)
            .fillna(0)
            .astype("int32")
            .to_numpy()
        )
        for col in preprocessor.user_categorical_cols:
            mapping = preprocessor.categorical_mappings[col]
            encoded = (
                df[col]
                .fillna(preprocessor.missing_token)
                .astype(str)
                .map(mapping)
                .fillna(0)
                .astype("int32")
                .to_numpy()
            )
            inputs[make_aaneumf_input_name("user_cat__", col)] = encoded
    else:
        if preprocessor.item_numeric_cols:
            numeric = np.column_stack(
                [
                    (coerce_numeric(df[col]).fillna(preprocessor.fill_numeric) - preprocessor.numeric_stats[col]["mean"])
                    / preprocessor.numeric_stats[col]["std"]
                    for col in preprocessor.item_numeric_cols
                ]
            ).astype("float32")
            inputs["item_numeric"] = numeric
        for col in preprocessor.item_categorical_cols:
            mapping = preprocessor.categorical_mappings[col]
            encoded = (
                df[col]
                .fillna(preprocessor.missing_token)
                .astype(str)
                .map(mapping)
                .fillna(0)
                .astype("int32")
                .to_numpy()
            )
            inputs[make_aaneumf_input_name("item_cat__", col)] = encoded
    return inputs


def prepare_multirec_package(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    candidate_df: pd.DataFrame,
    feature_metadata: Mapping[str, Any] | None,
    model_input_params: Mapping[str, Any] | None,
    model_input_encoders: Mapping[str, Any] | None,
    cfg: Dict[str, Any],
) -> MultiRecPackage:
    missing_token = cfg.get("missing_token", "__MISSING__")
    fill_numeric = float(cfg.get("fill_numeric", 0.0))

    user_cols, item_cols = _resolve_attribute_columns(
        train_df,
        feature_metadata,
        model_input_params,
        cfg,
    )
    all_cols = dedupe_preserve_order(user_cols + item_cols)
    cat_cols = resolve_categorical_columns(train_df, all_cols, cfg, model_input_encoders)
    user_cat = [col for col in user_cols if col in cat_cols]
    item_cat = [col for col in item_cols if col in cat_cols]
    user_num = [col for col in user_cols if col not in cat_cols]
    item_num = [col for col in item_cols if col not in cat_cols]

    cat_maps, vocab_sizes = fit_categorical_mappings(
        train_df,
        cat_cols,
        missing_token=missing_token,
        encoders=model_input_encoders,
    )
    num_stats = fit_numeric_stats(train_df, user_num + item_num, fill_numeric=fill_numeric)

    id_cols = cfg.get("id_columns", {})
    user_id_map = build_id_map(train_df[id_cols["user"]])

    user_keys = (
        train_df[[id_cols["user"], id_cols["auction"]] + user_cols]
        .drop_duplicates([id_cols["user"], id_cols["auction"]])
        .reset_index(drop=True)
    )
    item_keys = (
        train_df[[id_cols["auction"], id_cols["item"]] + item_cols]
        .drop_duplicates([id_cols["auction"], id_cols["item"]])
        .reset_index(drop=True)
    )
    user_key_index = {
        (row[id_cols["user"]], row[id_cols["auction"]]): idx for idx, row in user_keys.iterrows()
    }
    item_key_index = {
        (row[id_cols["auction"]], row[id_cols["item"]]): idx for idx, row in item_keys.iterrows()
    }

    preprocessor = MultiRecPreprocessor(
        user_id_map=user_id_map,
        user_numeric_cols=user_num,
        user_categorical_cols=user_cat,
        item_numeric_cols=item_num,
        item_categorical_cols=item_cat,
        categorical_mappings=cat_maps,
        categorical_vocab_sizes=vocab_sizes,
        numeric_stats=num_stats,
        missing_token=missing_token,
        fill_numeric=fill_numeric,
        id_columns=id_cols,
        user_key_index=user_key_index,
        item_key_index=item_key_index,
        user_inputs_by_index={},
        item_inputs_by_index={},
    )

    preprocessor.user_inputs_by_index = _build_feature_arrays(user_keys, preprocessor, entity="user")
    preprocessor.item_inputs_by_index = _build_feature_arrays(item_keys, preprocessor, entity="item")

    return MultiRecPackage(
        preprocessor=preprocessor,
        train_df=train_df,
        val_df=val_df,
        candidate_df=candidate_df,
    )


def transform_multirec_frame(
    df: pd.DataFrame,
    preprocessor: MultiRecPreprocessor,
) -> Dict[str, np.ndarray]:
    inputs: Dict[str, np.ndarray] = {}
    if preprocessor.user_numeric_cols:
        numeric = np.column_stack(
            [
                (coerce_numeric(df[col]).fillna(preprocessor.fill_numeric) - preprocessor.numeric_stats[col]["mean"])
                / preprocessor.numeric_stats[col]["std"]
                for col in preprocessor.user_numeric_cols
            ]
        ).astype("float32")
        inputs["user_numeric"] = numeric
    if preprocessor.item_numeric_cols:
        numeric = np.column_stack(
            [
                (coerce_numeric(df[col]).fillna(preprocessor.fill_numeric) - preprocessor.numeric_stats[col]["mean"])
                / preprocessor.numeric_stats[col]["std"]
                for col in preprocessor.item_numeric_cols
            ]
        ).astype("float32")
        inputs["item_numeric"] = numeric
    inputs["user_id"] = (
        df[preprocessor.id_columns["user"]]
        .map(preprocessor.user_id_map)
        .fillna(0)
        .astype("int32")
        .to_numpy()
    )
    for col in preprocessor.user_categorical_cols:
        mapping = preprocessor.categorical_mappings[col]
        encoded = (
            df[col]
            .fillna(preprocessor.missing_token)
            .astype(str)
            .map(mapping)
            .fillna(0)
            .astype("int32")
            .to_numpy()
        )
        inputs[make_aaneumf_input_name("user_cat__", col)] = encoded
    for col in preprocessor.item_categorical_cols:
        mapping = preprocessor.categorical_mappings[col]
        encoded = (
            df[col]
            .fillna(preprocessor.missing_token)
            .astype(str)
            .map(mapping)
            .fillna(0)
            .astype("int32")
            .to_numpy()
        )
        inputs[make_aaneumf_input_name("item_cat__", col)] = encoded
    return inputs
