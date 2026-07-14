"""
TensorFlow/Keras implementation of Attribute-Aware NeuMF (AANeuMF).
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import tensorflow as tf

from pipeline_ar.models.aaneumf_attention import AttributeAttention
from pipeline_ar.utils.aaneumf_preprocessing import AANeuMFPreprocessor, make_aaneumf_input_name


def _embedding_from_input(
    input_layer: tf.keras.layers.Input,
    name: str,
    vocab_size: int,
    embed_dim: int,
    l2_reg: float,
) -> tf.keras.layers.Layer:
    """Create an embedding layer from an existing scalar input."""
    embedding = tf.keras.layers.Embedding(
        input_dim=vocab_size,
        output_dim=embed_dim,
        embeddings_regularizer=tf.keras.regularizers.l2(l2_reg),
        name=f"{name}_emb",
    )(input_layer)
    return tf.keras.layers.Flatten(name=f"{name}_flat")(embedding)


def _categorical_input(
    name: str,
    vocab_size: int,
    embed_dim: int,
    l2_reg: float,
) -> Tuple[tf.keras.layers.Input, tf.keras.layers.Layer]:
    input_layer = tf.keras.Input(shape=(), name=name, dtype=tf.int32)
    embedding = _embedding_from_input(input_layer, name, vocab_size, embed_dim, l2_reg)
    return input_layer, embedding


def _resolve_embedding_dim(config: Dict, col: str) -> int:
    per_col = config.get("categorical_embedding_dims", {})
    if col in per_col:
        return int(per_col[col])
    return int(config.get("categorical_embedding_dim", 8))


def build_aaneumf_model(
    preprocessor: AANeuMFPreprocessor,
    config: Dict,
) -> tf.keras.Model:
    """Build the AANeuMF model using precomputed vocab sizes and feature lists."""
    model_cfg = config.get("model", {})
    gmf_dim = int(model_cfg.get("gmf_dim", 16))
    mlp_dim = int(model_cfg.get("mlp_dim", 32))
    mlp_layers = model_cfg.get("mlp_layers", [64, 32, 16])
    dropout = float(model_cfg.get("dropout", 0.1))
    l2_reg = float(model_cfg.get("l2_reg", 1.0e-6))
    gmf_activation = model_cfg.get("gmf_activation", None)
    use_user_id = bool(model_cfg.get("use_user_id_embedding", True))
    use_item_id = bool(model_cfg.get("use_item_id_embedding", False))
    use_attribute_attention = bool(model_cfg.get("use_attribute_attention", False))
    attention_cfg = model_cfg.get("attention", {}) or {}
    attn_dim = int(attention_cfg.get("attn_dim", 16))
    attn_hidden_dim = int(attention_cfg.get("hidden_dim", 16))
    attn_dropout = float(attention_cfg.get("dropout", 0.0))
    attn_apply_gmf = bool(attention_cfg.get("apply_to_gmf", True))
    attn_apply_mlp = bool(attention_cfg.get("apply_to_mlp", True))

    inputs: Dict[str, tf.keras.layers.Input] = {}
    user_attr_parts: List[tf.keras.layers.Layer] = []
    item_attr_parts: List[tf.keras.layers.Layer] = []

    if use_user_id:
        user_id_input = tf.keras.Input(shape=(), name="user_id", dtype=tf.int32)
        user_id_gmf = _embedding_from_input(
            user_id_input,
            "user_id_gmf",
            preprocessor.num_users,
            gmf_dim,
            l2_reg,
        )
        user_id_mlp = _embedding_from_input(
            user_id_input,
            "user_id_mlp",
            preprocessor.num_users,
            mlp_dim,
            l2_reg,
        )
        inputs[user_id_input.name] = user_id_input
    else:
        user_id_gmf = None
        user_id_mlp = None

    if use_item_id:
        item_id_input = tf.keras.Input(shape=(), name="item_id", dtype=tf.int32)
        item_id_gmf = _embedding_from_input(
            item_id_input,
            "item_id_gmf",
            preprocessor.num_items,
            gmf_dim,
            l2_reg,
        )
        item_id_mlp = _embedding_from_input(
            item_id_input,
            "item_id_mlp",
            preprocessor.num_items,
            mlp_dim,
            l2_reg,
        )
        inputs[item_id_input.name] = item_id_input
    else:
        item_id_gmf = None
        item_id_mlp = None

    if preprocessor.user_numeric_cols:
        user_numeric_input = tf.keras.Input(
            shape=(len(preprocessor.user_numeric_cols),),
            dtype=tf.float32,
            name="user_numeric",
        )
        inputs[user_numeric_input.name] = user_numeric_input
        user_attr_parts.append(user_numeric_input)

    if preprocessor.item_numeric_cols:
        item_numeric_input = tf.keras.Input(
            shape=(len(preprocessor.item_numeric_cols),),
            dtype=tf.float32,
            name="item_numeric",
        )
        inputs[item_numeric_input.name] = item_numeric_input
        item_attr_parts.append(item_numeric_input)

    for col in preprocessor.user_categorical_cols:
        vocab_size = preprocessor.categorical_vocab_sizes[col]
        embed_dim = _resolve_embedding_dim(model_cfg, col)
        cat_input_name = make_aaneumf_input_name("user_cat__", col)
        cat_input, cat_emb = _categorical_input(
            cat_input_name,
            vocab_size,
            embed_dim,
            l2_reg,
        )
        inputs[cat_input.name] = cat_input
        user_attr_parts.append(cat_emb)

    for col in preprocessor.item_categorical_cols:
        vocab_size = preprocessor.categorical_vocab_sizes[col]
        embed_dim = _resolve_embedding_dim(model_cfg, col)
        cat_input_name = make_aaneumf_input_name("item_cat__", col)
        cat_input, cat_emb = _categorical_input(
            cat_input_name,
            vocab_size,
            embed_dim,
            l2_reg,
        )
        inputs[cat_input.name] = cat_input
        item_attr_parts.append(cat_emb)

    # --- Build shared attribute vectors ---
    user_attr = None
    if user_attr_parts:
        user_attr = (
            tf.keras.layers.Concatenate(name="user_attr_concat")(user_attr_parts)
            if len(user_attr_parts) > 1
            else user_attr_parts[0]
        )
        if dropout > 0:
            user_attr = tf.keras.layers.Dropout(dropout, name="user_attr_dropout")(user_attr)

    item_attr = None
    if item_attr_parts:
        item_attr = (
            tf.keras.layers.Concatenate(name="item_attr_concat")(item_attr_parts)
            if len(item_attr_parts) > 1
            else item_attr_parts[0]
        )
        if dropout > 0:
            item_attr = tf.keras.layers.Dropout(dropout, name="item_attr_dropout")(item_attr)

    item_attn_gmf = None
    item_attn_mlp = None
    if use_attribute_attention and item_attr_parts and user_attr is not None:
        if attn_apply_gmf:
            attn_gmf = AttributeAttention(
                attn_dim=attn_dim,
                hidden_dim=attn_hidden_dim,
                dropout=attn_dropout,
                l2_reg=l2_reg,
                name="item_attn_gmf",
            )
            item_attn_gmf = attn_gmf((user_attr, item_attr_parts))
        if attn_apply_mlp:
            attn_mlp = AttributeAttention(
                attn_dim=attn_dim,
                hidden_dim=attn_hidden_dim,
                dropout=attn_dropout,
                l2_reg=l2_reg,
                name="item_attn_mlp",
            )
            item_attn_mlp = attn_mlp((user_attr, item_attr_parts))

    # --- GMF branch ---
    if user_id_gmf is not None and user_attr is not None:
        user_gmf_input = tf.keras.layers.Concatenate(name="user_gmf_input")(
            [user_id_gmf, user_attr]
        )
    elif user_id_gmf is not None:
        user_gmf_input = user_id_gmf
    else:
        user_gmf_input = user_attr

    item_gmf_attr = item_attn_gmf if item_attn_gmf is not None else item_attr
    if item_id_gmf is not None and item_gmf_attr is not None:
        item_gmf_input = tf.keras.layers.Concatenate(name="item_gmf_input")(
            [item_id_gmf, item_gmf_attr]
        )
    elif item_id_gmf is not None:
        item_gmf_input = item_id_gmf
    else:
        item_gmf_input = item_gmf_attr

    if user_gmf_input is None:
        raise ValueError("AANeuMF requires user id or user attributes for GMF branch.")
    if item_gmf_input is None:
        raise ValueError("AANeuMF requires item attributes for GMF branch.")

    user_gmf = tf.keras.layers.Dense(
        gmf_dim,
        activation=gmf_activation,
        kernel_regularizer=tf.keras.regularizers.l2(l2_reg),
        name="user_gmf_dense",
    )(user_gmf_input)
    item_gmf = tf.keras.layers.Dense(
        gmf_dim,
        activation=gmf_activation,
        kernel_regularizer=tf.keras.regularizers.l2(l2_reg),
        name="item_gmf_dense",
    )(item_gmf_input)
    gmf_vec = tf.keras.layers.Multiply(name="gmf_vec")([user_gmf, item_gmf])

    # --- MLP branch ---
    if user_id_mlp is not None and user_attr is not None:
        user_mlp_input = tf.keras.layers.Concatenate(name="user_mlp_input")(
            [user_id_mlp, user_attr]
        )
    elif user_id_mlp is not None:
        user_mlp_input = user_id_mlp
    else:
        user_mlp_input = user_attr

    item_mlp_attr = item_attn_mlp if item_attn_mlp is not None else item_attr
    if item_id_mlp is not None and item_mlp_attr is not None:
        item_mlp_input = tf.keras.layers.Concatenate(name="item_mlp_input")(
            [item_id_mlp, item_mlp_attr]
        )
    elif item_id_mlp is not None:
        item_mlp_input = item_id_mlp
    else:
        item_mlp_input = item_mlp_attr

    if user_mlp_input is None:
        raise ValueError("AANeuMF requires user id or user attributes for MLP branch.")
    if item_mlp_input is None:
        raise ValueError("AANeuMF requires item attributes for MLP branch.")

    mlp_vec = tf.keras.layers.Concatenate(name="mlp_concat")([user_mlp_input, item_mlp_input])
    for idx, units in enumerate(mlp_layers):
        mlp_vec = tf.keras.layers.Dense(
            int(units),
            activation="relu",
            kernel_regularizer=tf.keras.regularizers.l2(l2_reg),
            name=f"mlp_dense_{idx}",
        )(mlp_vec)
        if dropout > 0:
            mlp_vec = tf.keras.layers.Dropout(dropout, name=f"mlp_dropout_{idx}")(mlp_vec)

    final_vec = tf.keras.layers.Concatenate(name="neumf_concat")([gmf_vec, mlp_vec])
    logits = tf.keras.layers.Dense(
        1,
        activation=None,
        kernel_regularizer=tf.keras.regularizers.l2(l2_reg),
        name="interaction_logits",
    )(final_vec)

    model = tf.keras.Model(inputs=list(inputs.values()), outputs=logits, name="aaneumf")
    return model
