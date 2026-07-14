"""
TensorFlow/Keras implementation of DSSM (Deep Structured Semantic Model).

Two-tower architecture that maps users and items into a shared embedding space,
scoring via temperature-scaled cosine similarity.

Reference: Huang et al. 2013 -- "Learning Deep Structured Semantic Models for
Web Search using Clickthrough Data"
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import tensorflow as tf

from pipeline_ar.utils.aaneumf_preprocessing import make_aaneumf_input_name
from pipeline_ar.utils.dssm_preprocessing import DSSMPreprocessor


@tf.keras.utils.register_keras_serializable(package="dssm")
class ScalarMultiply(tf.keras.layers.Layer):
    """Serialization-safe multiplication by a fixed scalar (temperature)."""

    def __init__(self, scale: float, **kwargs):
        super().__init__(**kwargs)
        self.scale = float(scale)

    def call(self, inputs):
        return inputs * self.scale

    def get_config(self):
        config = super().get_config()
        config.update({"scale": self.scale})
        return config


def _resolve_embedding_dim(config: Dict, col: str) -> int:
    per_col = config.get("categorical_embedding_dims", {})
    if col in per_col:
        return int(per_col[col])
    return int(config.get("categorical_embedding_dim", 8))


def _categorical_input(
    name: str,
    vocab_size: int,
    embed_dim: int,
    l2_reg: float,
) -> Tuple[tf.keras.layers.Input, tf.keras.layers.Layer]:
    input_layer = tf.keras.Input(shape=(), name=name, dtype=tf.int32)
    embedding = tf.keras.layers.Embedding(
        input_dim=vocab_size,
        output_dim=embed_dim,
        embeddings_regularizer=tf.keras.regularizers.l2(l2_reg),
        name=f"{name}_emb",
    )(input_layer)
    flat = tf.keras.layers.Flatten(name=f"{name}_flat")(embedding)
    return input_layer, flat


def _build_tower(
    concat_input: tf.keras.layers.Layer,
    hidden_dims: List[int],
    embedding_dim: int,
    dropout: float,
    l2_reg: float,
    name_prefix: str,
    activation: str = "tanh",
) -> tf.keras.layers.Layer:
    """Build a tower: hidden layers + tanh embedding output (paper §3.1).

    Cosine normalization happens in the Dot(normalize=True) layer in
    build_dssm_model, matching paper Eq. 5.
    """
    x = concat_input
    for idx, units in enumerate(hidden_dims):
        x = tf.keras.layers.Dense(
            int(units),
            activation=activation,
            kernel_initializer="glorot_uniform",
            kernel_regularizer=tf.keras.regularizers.l2(l2_reg),
            name=f"{name_prefix}_dense_{idx}",
        )(x)
        if dropout > 0:
            x = tf.keras.layers.Dropout(dropout, name=f"{name_prefix}_dropout_{idx}")(x)

    x = tf.keras.layers.Dense(
        embedding_dim,
        activation=activation,
        kernel_initializer="glorot_uniform",
        kernel_regularizer=tf.keras.regularizers.l2(l2_reg),
        name=f"{name_prefix}_embedding",
    )(x)
    return x


def build_dssm_model(
    preprocessor: DSSMPreprocessor,
    config: Dict,
) -> tf.keras.Model:
    """Build a two-tower DSSM model.

    User tower and item tower independently encode their features into
    L2-normalized embeddings. The output is ``gamma * dot(user_emb, item_emb)``
    which equals ``gamma * cosine_similarity``.
    """
    model_cfg = config.get("model", {})
    embedding_dim = int(model_cfg.get("embedding_dim", 64))
    user_hidden_dims = model_cfg.get("user_hidden_dims", [256, 128])
    item_hidden_dims = model_cfg.get("item_hidden_dims", [256, 128])
    dropout = float(model_cfg.get("dropout", 0.2))
    l2_reg = float(model_cfg.get("l2_reg", 1.0e-6))
    gamma = float(model_cfg.get("gamma", 10.0))
    activation = str(model_cfg.get("activation", "tanh"))
    use_user_id = bool(model_cfg.get("use_user_id_embedding", False))
    use_item_id = bool(model_cfg.get("use_item_id_embedding", False))

    inputs: Dict[str, tf.keras.layers.Input] = {}
    user_parts: List[tf.keras.layers.Layer] = []
    item_parts: List[tf.keras.layers.Layer] = []

    # ---- Optional ID embeddings ----
    if use_user_id:
        user_id_input = tf.keras.Input(shape=(), name="user_id", dtype=tf.int32)
        user_id_emb = tf.keras.layers.Embedding(
            input_dim=preprocessor.num_users,
            output_dim=embedding_dim,
            embeddings_regularizer=tf.keras.regularizers.l2(l2_reg),
            name="user_id_emb",
        )(user_id_input)
        user_id_flat = tf.keras.layers.Flatten(name="user_id_flat")(user_id_emb)
        inputs[user_id_input.name] = user_id_input
        user_parts.append(user_id_flat)

    if use_item_id:
        item_id_input = tf.keras.Input(shape=(), name="item_id", dtype=tf.int32)
        item_id_emb = tf.keras.layers.Embedding(
            input_dim=preprocessor.num_items,
            output_dim=embedding_dim,
            embeddings_regularizer=tf.keras.regularizers.l2(l2_reg),
            name="item_id_emb",
        )(item_id_input)
        item_id_flat = tf.keras.layers.Flatten(name="item_id_flat")(item_id_emb)
        inputs[item_id_input.name] = item_id_input
        item_parts.append(item_id_flat)

    # ---- Numeric inputs ----
    if preprocessor.user_numeric_cols:
        user_numeric_input = tf.keras.Input(
            shape=(len(preprocessor.user_numeric_cols),),
            dtype=tf.float32,
            name="user_numeric",
        )
        inputs[user_numeric_input.name] = user_numeric_input
        user_parts.append(user_numeric_input)

    if preprocessor.item_numeric_cols:
        item_numeric_input = tf.keras.Input(
            shape=(len(preprocessor.item_numeric_cols),),
            dtype=tf.float32,
            name="item_numeric",
        )
        inputs[item_numeric_input.name] = item_numeric_input
        item_parts.append(item_numeric_input)

    # ---- Text sub-network on item tower ----
    # Paper §3.1 makes text the primary item-side input. Here we keep our
    # categorical / structured features (one-shot lots need them) but give text
    # a learned non-linear projection of its own rather than flattening it
    # alongside other numerics.
    if preprocessor.item_text_cols:
        item_text_input = tf.keras.Input(
            shape=(len(preprocessor.item_text_cols),),
            dtype=tf.float32,
            name="item_text",
        )
        inputs[item_text_input.name] = item_text_input
        text_branch = tf.keras.layers.Dense(
            64,
            activation="tanh",
            kernel_initializer="glorot_uniform",
            kernel_regularizer=tf.keras.regularizers.l2(l2_reg),
            name="item_text_dense_0",
        )(item_text_input)
        if dropout > 0:
            text_branch = tf.keras.layers.Dropout(dropout, name="item_text_dropout")(text_branch)
        text_branch = tf.keras.layers.Dense(
            32,
            activation="tanh",
            kernel_initializer="glorot_uniform",
            kernel_regularizer=tf.keras.regularizers.l2(l2_reg),
            name="item_text_dense_1",
        )(text_branch)
        item_parts.append(text_branch)

    # ---- Categorical embeddings ----
    for col in preprocessor.user_categorical_cols:
        vocab_size = preprocessor.categorical_vocab_sizes[col]
        embed_dim = _resolve_embedding_dim(model_cfg, col)
        cat_name = make_aaneumf_input_name("user_cat__", col)
        cat_input, cat_emb = _categorical_input(cat_name, vocab_size, embed_dim, l2_reg)
        inputs[cat_input.name] = cat_input
        user_parts.append(cat_emb)

    for col in preprocessor.item_categorical_cols:
        vocab_size = preprocessor.categorical_vocab_sizes[col]
        embed_dim = _resolve_embedding_dim(model_cfg, col)
        cat_name = make_aaneumf_input_name("item_cat__", col)
        cat_input, cat_emb = _categorical_input(cat_name, vocab_size, embed_dim, l2_reg)
        inputs[cat_input.name] = cat_input
        item_parts.append(cat_emb)

    # ---- Concatenate tower inputs ----
    if not user_parts:
        raise ValueError("DSSM requires at least one user feature (numeric, categorical, or ID embedding).")
    if not item_parts:
        raise ValueError("DSSM requires at least one item feature (numeric, categorical, or ID embedding).")

    user_concat = (
        tf.keras.layers.Concatenate(name="user_concat")(user_parts)
        if len(user_parts) > 1
        else user_parts[0]
    )
    if dropout > 0:
        user_concat = tf.keras.layers.Dropout(dropout, name="user_input_dropout")(user_concat)

    item_concat = (
        tf.keras.layers.Concatenate(name="item_concat")(item_parts)
        if len(item_parts) > 1
        else item_parts[0]
    )
    if dropout > 0:
        item_concat = tf.keras.layers.Dropout(dropout, name="item_input_dropout")(item_concat)

    # ---- Towers ----
    user_emb = _build_tower(user_concat, user_hidden_dims, embedding_dim, dropout, l2_reg, "user_tower", activation)
    item_emb = _build_tower(item_concat, item_hidden_dims, embedding_dim, dropout, l2_reg, "item_tower", activation)

    # ---- Cosine similarity ---- (paper Eq. 5: cosine of tanh-activated tower outputs)
    cosine_sim = tf.keras.layers.Dot(axes=1, normalize=True, name="cosine_sim")([user_emb, item_emb])

    # ---- Temperature scaling ----
    scaled = ScalarMultiply(scale=gamma, name="gamma_scale")(cosine_sim)

    model = tf.keras.Model(inputs=list(inputs.values()), outputs=scaled, name="dssm")
    return model
