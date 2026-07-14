"""
TensorFlow/Keras implementation of MultiRec (paper-faithful variant).
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import tensorflow as tf

from pipeline_ar.utils.aaneumf_preprocessing import make_aaneumf_input_name
from pipeline_ar.utils.multirec_preprocessing import MultiRecPreprocessor


@tf.keras.utils.register_keras_serializable(package="multirec")
class ReduceSumKeepdims(tf.keras.layers.Layer):
    """Serialization-safe replacement for Lambda(lambda t: tf.reduce_sum(...))."""

    def __init__(self, axis: int = 1, keepdims: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.axis = axis
        self.keepdims = keepdims

    def call(self, inputs):
        return tf.reduce_sum(inputs, axis=self.axis, keepdims=self.keepdims)

    def get_config(self):
        config = super().get_config()
        config.update({"axis": self.axis, "keepdims": self.keepdims})
        return config


def _embedding_from_input(
    input_layer: tf.keras.layers.Input,
    name: str,
    vocab_size: int,
    embed_dim: int,
    l2_reg: float,
) -> tf.keras.layers.Layer:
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


def _get_activation(name: str):
    if name == "leaky_relu":
        return tf.keras.layers.LeakyReLU()
    return name


def _build_tower(
    inputs: tf.keras.layers.Layer,
    hidden_dims: List[int],
    *,
    dropout: float,
    l2_reg: float,
    name_prefix: str,
    activation: str = "relu",
) -> tf.keras.layers.Layer:
    x = inputs
    for idx, units in enumerate(hidden_dims):
        x = tf.keras.layers.Dense(
            int(units),
            kernel_regularizer=tf.keras.regularizers.l2(l2_reg),
            name=f"{name_prefix}_dense_{idx}",
        )(x)
        x = tf.keras.layers.Activation(
            _get_activation(activation), name=f"{name_prefix}_act_{idx}"
        )(x)
        if dropout > 0:
            x = tf.keras.layers.Dropout(dropout, name=f"{name_prefix}_dropout_{idx}")(x)
    return x


def _score_head(
    h: tf.keras.layers.Layer,
    cfg: Dict,
    *,
    l2_reg: float,
    name: str,
    activation: str = "relu",
) -> tf.keras.layers.Layer:
    head_type = cfg.get("type", "dot")
    if head_type == "dot":
        return ReduceSumKeepdims(axis=1, keepdims=True, name=f"{name}_dot")(h)
    hidden_dims = cfg.get("hidden_dims", [])
    x = h
    for idx, units in enumerate(hidden_dims):
        x = tf.keras.layers.Dense(
            int(units),
            kernel_regularizer=tf.keras.regularizers.l2(l2_reg),
            name=f"{name}_mlp_{idx}",
        )(x)
        x = tf.keras.layers.Activation(
            _get_activation(activation), name=f"{name}_mlp_act_{idx}"
        )(x)
    return tf.keras.layers.Dense(
        1,
        activation=None,
        kernel_regularizer=tf.keras.regularizers.l2(l2_reg),
        name=f"{name}_logit",
    )(x)


def build_multirec_model(
    preprocessor: MultiRecPreprocessor,
    config: Dict,
) -> tf.keras.Model:
    """Build MultiRec model."""
    model_cfg = config.get("model", {})
    embedding_dim = int(model_cfg.get("embedding_dim", 64))
    user_hidden_dims = model_cfg.get("user_hidden_dims", [128, 64])
    item_hidden_dims = model_cfg.get("item_hidden_dims", [128, 64])
    dropout = float(model_cfg.get("dropout", 0.1))
    activation = str(model_cfg.get("activation", "leaky_relu"))
    l2_reg = float(model_cfg.get("l2_reg", 1.0e-6))
    use_user_id = bool(model_cfg.get("use_user_id_embedding", True))

    inputs: Dict[str, tf.keras.layers.Input] = {}
    user_parts: List[tf.keras.layers.Layer] = []
    item_parts: List[tf.keras.layers.Layer] = []

    if use_user_id:
        user_id_input = tf.keras.Input(shape=(), name="user_id", dtype=tf.int32)
        user_id_emb = _embedding_from_input(
            user_id_input,
            "user_id",
            preprocessor.num_users,
            embedding_dim,
            l2_reg,
        )
        inputs[user_id_input.name] = user_id_input
        user_parts.append(user_id_emb)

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

    if not user_parts:
        raise ValueError("MultiRec requires user id or user attributes.")
    if not item_parts:
        raise ValueError("MultiRec requires item attributes.")

    user_input = (
        tf.keras.layers.Concatenate(name="user_input_concat")(user_parts)
        if len(user_parts) > 1
        else user_parts[0]
    )
    item_input = (
        tf.keras.layers.Concatenate(name="item_input_concat")(item_parts)
        if len(item_parts) > 1
        else item_parts[0]
    )

    if dropout > 0:
        user_input = tf.keras.layers.Dropout(dropout, name="user_input_dropout")(user_input)
        item_input = tf.keras.layers.Dropout(dropout, name="item_input_dropout")(item_input)

    z_u = _build_tower(
        user_input,
        user_hidden_dims + [embedding_dim],
        dropout=dropout,
        l2_reg=l2_reg,
        name_prefix="user_tower",
        activation=activation,
    )
    z_i = _build_tower(
        item_input,
        item_hidden_dims + [embedding_dim],
        dropout=dropout,
        l2_reg=l2_reg,
        name_prefix="item_tower",
        activation=activation,
    )

    h = tf.keras.layers.Multiply(name="elementwise_product")([z_u, z_i])

    purchase_cfg = model_cfg.get("purchase_head", {"type": "dot"})
    inquiry_cfg = model_cfg.get("inquiry_head", {"type": "dot"})
    price_cfg = model_cfg.get("price_head", {"type": "mlp", "hidden_dims": [5]})

    purchase_logit = _score_head(h, purchase_cfg, l2_reg=l2_reg, name="purchase", activation=activation)
    inquiry_logit = _score_head(h, inquiry_cfg, l2_reg=l2_reg, name="inquiry", activation=activation)
    price_pred = _score_head(h, price_cfg, l2_reg=l2_reg, name="price", activation=activation)

    model = tf.keras.Model(
        inputs=list(inputs.values()),
        outputs={
            "purchase": purchase_logit,
            "inquiry": inquiry_logit,
            "price": price_pred,
        },
        name="multirec",
    )
    return model
