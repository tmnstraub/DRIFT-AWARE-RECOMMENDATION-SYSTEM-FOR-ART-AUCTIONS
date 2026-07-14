"""
Preprocessing utilities for AANeuMF training and evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Dict, List, Mapping, Tuple

import numpy as np
import pandas as pd

from pipeline_ar.utils.deepfm_preprocessing import reduce_text_embeddings
from pipeline_ar.utils.encoding_utils import (
    build_id_map,
    coerce_numeric,
    dedupe_preserve_order,
    fit_categorical_mappings,
    fit_numeric_stats,
    resolve_categorical_columns,
)

_VALID_ROOT_SCOPE = re.compile(r"^[A-Za-z0-9.][A-Za-z0-9_.\\/>-]*$")


def make_aaneumf_input_name(prefix: str, column: str) -> str:
    """Create a TensorFlow-safe input name from a prefix and column label."""
    raw = f"{prefix}{column}"
    sanitized = "".join(ch if re.match(r"[A-Za-z0-9_.\\/>-]", ch) else "_" for ch in raw)
    if not sanitized or not re.match(r"[A-Za-z0-9.]", sanitized[0]):
        sanitized = f"f_{sanitized}"
    if not _VALID_ROOT_SCOPE.match(sanitized):
        sanitized = re.sub(r"[^A-Za-z0-9_.\\/>-]", "_", sanitized)
        if not re.match(r"[A-Za-z0-9.]", sanitized[0]):
            sanitized = f"f_{sanitized}"
    return sanitized


@dataclass
class AANeuMFPreprocessor:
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

    @property
    def num_users(self) -> int:
        return max(self.user_id_map.values(), default=0) + 1

    @property
    def num_items(self) -> int:
        return max(self.item_id_map.values(), default=0) + 1


@dataclass
class AANeuMFTrainingPackage:
    train_inputs: Dict[str, np.ndarray]
    train_labels: np.ndarray
    val_inputs: Dict[str, np.ndarray]
    val_labels: np.ndarray
    val_frame: pd.DataFrame
    preprocessor: AANeuMFPreprocessor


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

    user_cols: List[str] = []
    item_cols: List[str] = []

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
            item_cols = [
                col
                for col in df.columns
                if not col.startswith("user_")
            ]

    text_prefix = cfg.get("text_embedding_prefix")
    if text_prefix:
        text_cols = [col for col in df.columns if col.startswith(text_prefix)]
        item_cols.extend(text_cols)

    id_cols = cfg.get("id_columns", {})
    exclude = set(cfg.get("exclude_columns", []))
    label_col = cfg.get("label_column", "Interaction")
    exclude.update([label_col])
    exclude.update(id_cols.values())

    user_cols = [col for col in user_cols if col in df.columns and col not in exclude]
    item_cols = [col for col in item_cols if col in df.columns and col not in exclude]

    return dedupe_preserve_order(user_cols), dedupe_preserve_order(item_cols)


def _apply_text_reducer(df: pd.DataFrame, preprocessor: AANeuMFPreprocessor) -> pd.DataFrame:
    if preprocessor.text_reducer is None or not preprocessor.text_reduction_prefix:
        return df
    prefix = preprocessor.text_reduction_prefix
    if preprocessor.text_reduction_components is None:
        return df
    n_components = preprocessor.text_reduction_components
    reduced_prefix = f"{prefix}reduced_"
    text_cols = sorted(
        [
            col
            for col in df.columns
            if col.startswith(prefix) and not col.startswith(reduced_prefix)
        ]
    )
    if not text_cols:
        return df
    fitted_cols = list(preprocessor.text_reducer.feature_names_in_)
    values = df[fitted_cols].fillna(0.0)
    reduced = preprocessor.text_reducer.transform(values)
    reduced_cols = [f"{prefix}reduced_{i}" for i in range(n_components)]
    reduced_df = df.drop(columns=text_cols).copy()
    for idx, col in enumerate(reduced_cols):
        reduced_df[col] = reduced[:, idx]
    return reduced_df


def prepare_aaneumf_training_package(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_metadata: Mapping[str, Any] | None,
    model_input_params: Mapping[str, Any] | None,
    model_input_encoders: Mapping[str, Any] | None,
    cfg: Dict[str, Any],
) -> AANeuMFTrainingPackage:
    label_col = cfg.get("label_column", "Interaction")
    missing_token = cfg.get("missing_token", "__MISSING__")
    fill_numeric = float(cfg.get("fill_numeric", 0.0))

    user_cols, item_cols = _resolve_attribute_columns(
        train_df,
        feature_metadata,
        model_input_params,
        cfg,
    )
    all_attr_cols = dedupe_preserve_order(user_cols + item_cols)

    cat_cols = resolve_categorical_columns(train_df, all_attr_cols, cfg, model_input_encoders)
    user_cat = [col for col in user_cols if col in cat_cols]
    item_cat = [col for col in item_cols if col in cat_cols]
    user_num = [col for col in user_cols if col not in cat_cols]
    item_num = [col for col in item_cols if col not in cat_cols]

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
                train_df,
                val_df,
                prefix=text_prefix,
                n_components=text_components,
                random_state=text_cfg.get("random_state"),
            )
            if text_reducer is not None:
                reduced_prefix = f"{text_prefix}reduced_"
                reduced_cols = [col for col in train_df.columns if col.startswith(reduced_prefix)]
                item_num = [col for col in item_num if not col.startswith(text_prefix)]
                item_num.extend(reduced_cols)

    cat_maps, vocab_sizes = fit_categorical_mappings(
        train_df,
        cat_cols,
        missing_token=missing_token,
        encoders=model_input_encoders,
    )
    num_stats = fit_numeric_stats(
        train_df,
        user_num + item_num,
        fill_numeric=fill_numeric,
    )

    id_cols = cfg.get("id_columns", {})
    user_id_col = id_cols.get("user", "Customer ID")
    item_id_col = id_cols.get("item", "Item ID")
    user_id_map = build_id_map(train_df[user_id_col])
    item_id_map = build_id_map(train_df[item_id_col])
    model_cfg = cfg.get("model", {})
    use_user_id = bool(model_cfg.get("use_user_id_embedding", True))
    use_item_id = bool(model_cfg.get("use_item_id_embedding", False))

    preprocessor = AANeuMFPreprocessor(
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
    )

    train_inputs, train_labels = transform_aaneumf_frame(train_df, preprocessor)
    val_inputs, val_labels = transform_aaneumf_frame(val_df, preprocessor)

    val_frame = val_df.copy()
    return AANeuMFTrainingPackage(
        train_inputs=train_inputs,
        train_labels=train_labels,
        val_inputs=val_inputs,
        val_labels=val_labels,
        val_frame=val_frame,
        preprocessor=preprocessor,
    )


def transform_aaneumf_frame(
    df: pd.DataFrame,
    preprocessor: AANeuMFPreprocessor,
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    frame = _apply_text_reducer(df, preprocessor)

    id_cols = preprocessor.id_columns
    user_id_col = id_cols.get("user", "Customer ID")
    item_id_col = id_cols.get("item", "Item ID")

    inputs: Dict[str, np.ndarray] = {}
    if preprocessor.use_user_id:
        user_ids = (
            frame[user_id_col]
            .map(preprocessor.user_id_map)
            .fillna(0)
            .astype("int32")
            .to_numpy()
        )
        inputs["user_id"] = user_ids
    if preprocessor.use_item_id:
        item_ids = (
            frame[item_id_col]
            .map(preprocessor.item_id_map)
            .fillna(0)
            .astype("int32")
            .to_numpy()
        )
        inputs["item_id"] = item_ids

    if preprocessor.user_numeric_cols:
        user_numeric = np.column_stack(
            [
                (coerce_numeric(frame[col]).fillna(preprocessor.fill_numeric) - preprocessor.numeric_stats[col]["mean"])
                / preprocessor.numeric_stats[col]["std"]
                for col in preprocessor.user_numeric_cols
            ]
        ).astype("float32")
        inputs["user_numeric"] = user_numeric

    if preprocessor.item_numeric_cols:
        item_numeric = np.column_stack(
            [
                (coerce_numeric(frame[col]).fillna(preprocessor.fill_numeric) - preprocessor.numeric_stats[col]["mean"])
                / preprocessor.numeric_stats[col]["std"]
                for col in preprocessor.item_numeric_cols
            ]
        ).astype("float32")
        inputs["item_numeric"] = item_numeric

    for col in preprocessor.user_categorical_cols:
        mapping = preprocessor.categorical_mappings[col]
        encoded = (
            frame[col]
            .fillna(preprocessor.missing_token)
            .astype(str)
            .map(mapping)
            .fillna(0)
            .astype("int32")
            .to_numpy()
        )
        input_name = make_aaneumf_input_name("user_cat__", col)
        inputs[input_name] = encoded

    for col in preprocessor.item_categorical_cols:
        mapping = preprocessor.categorical_mappings[col]
        encoded = (
            frame[col]
            .fillna(preprocessor.missing_token)
            .astype(str)
            .map(mapping)
            .fillna(0)
            .astype("int32")
            .to_numpy()
        )
        input_name = make_aaneumf_input_name("item_cat__", col)
        inputs[input_name] = encoded

    if preprocessor.label_column in frame.columns:
        labels = frame[preprocessor.label_column].fillna(0.0).astype("float32").to_numpy()
    else:
        labels = np.zeros(len(frame), dtype="float32")

    return inputs, labels


def predict_aaneumf_logits(
    model,
    df: pd.DataFrame,
    preprocessor: AANeuMFPreprocessor,
    *,
    batch_size: int = 2048,
) -> np.ndarray:
    inputs, _ = transform_aaneumf_frame(df, preprocessor)
    preds = model.predict(inputs, batch_size=batch_size, verbose=0)
    return preds.reshape(-1)
