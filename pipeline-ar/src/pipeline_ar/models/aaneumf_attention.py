"""
Per-user attention over item-attribute embeddings.

Given a list of per-attribute item embeddings (each `[B, d_i]`, d_i may differ)
and a user query vector `[B, d_user]`, this layer:

1. Projects each attribute to a shared dim via per-attribute Dense layers.
2. Stacks along an "attribute" axis -> `[B, A, attn_dim]`.
3. Computes per-attribute scores `e_i = w^T tanh(W_u u + W_a a_i)`.
4. Softmaxes scores across attributes, returns weighted sum `[B, attn_dim]`.

The motivation in the auction-lot domain: lots are highly unique, so a single
concat-of-attributes treats every attribute equally for every user. Attention
learns each user's per-attribute weighting (e.g. one user keys on Category,
another on price band).
"""

from __future__ import annotations

from typing import List

import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package="aaneumf")
class AttributeAttention(tf.keras.layers.Layer):
    def __init__(
        self,
        attn_dim: int,
        hidden_dim: int = 16,
        dropout: float = 0.0,
        l2_reg: float = 0.0,
        name: str = "attribute_attention",
        **kwargs,
    ):
        super().__init__(name=name, **kwargs)
        self.attn_dim = int(attn_dim)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.l2_reg = float(l2_reg)

        self._proj_layers: List[tf.keras.layers.Dense] = []
        self._u_dense = tf.keras.layers.Dense(
            self.hidden_dim,
            activation=None,
            kernel_regularizer=tf.keras.regularizers.l2(self.l2_reg),
            name=f"{name}_u_dense",
        )
        self._a_dense = tf.keras.layers.Dense(
            self.hidden_dim,
            activation=None,
            kernel_regularizer=tf.keras.regularizers.l2(self.l2_reg),
            name=f"{name}_a_dense",
        )
        self._score_dense = tf.keras.layers.Dense(
            1,
            activation=None,
            kernel_regularizer=tf.keras.regularizers.l2(self.l2_reg),
            name=f"{name}_score_dense",
        )
        self._dropout_layer = (
            tf.keras.layers.Dropout(self.dropout, name=f"{name}_dropout")
            if self.dropout > 0
            else None
        )

    def build(self, input_shape):
        # input_shape: ([user_dim], [(attr1_dim,), (attr2_dim,), ...])
        _, attr_shapes = input_shape
        self._proj_layers = [
            tf.keras.layers.Dense(
                self.attn_dim,
                activation=None,
                kernel_regularizer=tf.keras.regularizers.l2(self.l2_reg),
                name=f"{self.name}_proj_{i}",
            )
            for i in range(len(attr_shapes))
        ]
        super().build(input_shape)

    def call(self, inputs, training=None, return_weights: bool = False):
        user_vec, attr_vecs = inputs
        projected = [proj(a) for proj, a in zip(self._proj_layers, attr_vecs)]
        # stack -> [B, A, attn_dim]
        stacked = tf.stack(projected, axis=1)

        # broadcast user query: [B, 1, hidden]
        u_h = tf.expand_dims(self._u_dense(user_vec), axis=1)
        a_h = self._a_dense(stacked)
        scores = self._score_dense(tf.nn.tanh(u_h + a_h))  # [B, A, 1]
        scores = tf.squeeze(scores, axis=-1)  # [B, A]
        weights = tf.nn.softmax(scores, axis=-1)  # [B, A]

        weighted = tf.reduce_sum(stacked * tf.expand_dims(weights, -1), axis=1)
        if self._dropout_layer is not None:
            weighted = self._dropout_layer(weighted, training=training)

        if return_weights:
            return weighted, weights
        return weighted

    def get_config(self):
        cfg = super().get_config()
        cfg.update(
            {
                "attn_dim": self.attn_dim,
                "hidden_dim": self.hidden_dim,
                "dropout": self.dropout,
                "l2_reg": self.l2_reg,
            }
        )
        return cfg
