"""
Pure-function helpers for Phase-2 concept drift data preparation.

These functions are the glue that lets a fresh (post-cutoff) Neo4j pull
flow through the same feature-engineering → candidates → model-input
chain that training uses, while **reusing the frozen fitted artifacts**
from training (TF-IDF/SVD, candidate resources, categorical encoders).

No Kedro imports here — the Kedro nodes in
``pipeline_ar.pipelines.drift_data_prep`` wrap these.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Mapping, Tuple

import numpy as np
import pandas as pd

from pipeline_ar.utils.feature_builders import build_structured_feature_set

# Private helpers from the existing model_input pipeline. Importing across
# the module boundary is deliberate — the plan explicitly calls for it to
# avoid duplicating ~200 lines of merge / encode / eval-set logic.
from pipeline_ar.pipelines.model_input.nodes import (  # noqa: WPS436
    _build_eval_set,
    _build_split_model_input,
    _encode_categorical_features,
    _prepare_feature_tables,
)

logger = logging.getLogger(__name__)


def transform_fresh_text_embeddings(
    df: pd.DataFrame,
    artifacts: Mapping[str, Any],
    structured_cfg: Mapping[str, Any],
    historical_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Apply the frozen TF-IDF/SVD pipeline to a fresh cleaned frame and
    rebuild structured features, so the output matches the ``train_features``
    / ``val_features`` schema from training.

    Parameters
    ----------
    df : cleaned fresh frame (post-cutoff Neo4j pull after
        ``CleaningService``).
    artifacts : contents of ``text_embedding_model.pkl`` (the fitted
        sklearn pipeline + metadata).
    structured_cfg : the ``structured`` section of
        ``params:feature_engineering``. Used for structured-feature rebuild.
    historical_df : training-era cleaned interactions (typically the
        concat of `train` + `val` splits, i.e. `hist_combined`). The fresh
        frame's user-history aggregates (``user_prev_sold_count``,
        ``user_days_since_first_interaction``, …) are computed against
        this combined stream so a returning customer's tenure and prior
        counts reflect their *full* real history, not just their
        appearance inside the fresh batch.

        If ``None`` (legacy behaviour), the fresh batch is its own
        history — which makes every returning customer look like a
        brand-new user with ~0 prior interactions. This was the source
        of a large false-positive Layer-2/3 alarm pattern; see
        ``docs/stream_exploration.md`` §3 Q4-precursor for the full
        diagnosis.
    """

    pipeline = artifacts.get("sklearn_pipeline")
    if pipeline is None:
        raise ValueError("text_embedding_model.pkl missing 'sklearn_pipeline' key.")
    text_column = artifacts.get("text_column")
    fallback_column = artifacts.get("fallback_text_column")
    column_names: List[str] = list(artifacts.get("column_names") or [])
    if not column_names:
        raise ValueError("text_embedding_model.pkl missing 'column_names'.")

    # ---- 1. Structured features.
    #
    # `build_structured_feature_set` concatenates `train` + `val`, sorts
    # by Auction Date, and computes user-history aggregates with
    # `groupby(customer).cumsum()`. For a returning customer's fresh
    # row, that means "all earlier rows for this customer in the
    # combined stream". If we pass `train=fresh_df, val=<empty>` (the
    # pre-fix behaviour), the earlier-rows pool is the fresh batch
    # itself — so a customer with years of training-era history looks
    # like they just signed up.
    #
    # The fix: pass `train=historical_df, val=fresh_df`. The combined
    # stream is then `hist + fresh` in chronological order; a fresh
    # row's history correctly sums over the customer's training-era
    # interactions. We then keep only the val-slice rows (the fresh
    # batch).
    if historical_df is not None and not historical_df.empty:
        structured = build_structured_feature_set(
            train=historical_df, val=df, config=structured_cfg
        )
        fresh_structured = structured.val_features.reset_index(drop=True)
        logger.info(
            "drift_data_prep: structured features computed against "
            "historical_df (%d rows) + fresh (%d rows) — user-history "
            "lag features include real training-era tenure.",
            len(historical_df), len(df),
        )
    else:
        # Legacy fallback for callers that don't pass historical_df.
        # Logged loudly because this gives the broken-tenure features.
        logger.warning(
            "drift_data_prep: transform_fresh_text_embeddings called "
            "without historical_df. User-history lag features will be "
            "computed against the fresh batch only — returning customers "
            "will appear as brand-new. Pass historical_df=hist_combined "
            "to fix."
        )
        empty_val = df.iloc[0:0].copy()
        structured = build_structured_feature_set(
            train=df, val=empty_val, config=structured_cfg
        )
        fresh_structured = structured.train_features.reset_index(drop=True)

    # ---- 2. Text embeddings: transform only.
    primary = fresh_structured.get(
        text_column, pd.Series(index=fresh_structured.index, dtype=object)
    ).fillna("")
    if fallback_column and fallback_column in fresh_structured.columns:
        fallback = fresh_structured[fallback_column].fillna("")
        empty_mask = primary.str.len() == 0
        primary.loc[empty_mask] = fallback.loc[empty_mask]
    text = primary.astype(str)

    embeddings = pipeline.transform(text)
    embeddings = np.asarray(embeddings, dtype=np.float64)

    if embeddings.shape[1] != len(column_names):
        # Tolerate SVD n_components truncation edge cases by slicing.
        n = min(embeddings.shape[1], len(column_names))
        embeddings = embeddings[:, :n]
        column_names = column_names[:n]

    embedding_df = pd.DataFrame(
        embeddings, columns=column_names, index=fresh_structured.index
    )
    fresh_features = pd.concat([fresh_structured, embedding_df], axis=1)

    logger.info(
        "drift_data_prep: transformed fresh frame -> %d rows, %d text_emb cols.",
        len(fresh_features),
        len(column_names),
    )
    return fresh_features


def assemble_fresh_model_input_frame(
    fresh_candidates: pd.DataFrame,
    fresh_features: pd.DataFrame,
    feature_metadata: Mapping[str, Any],
    encoders: Mapping[str, Mapping[str, int]],
    model_input_params: Mapping[str, Any],
    eval_sampling: Mapping[str, Any],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build the academic 1+99 eval-set frames for a fresh split,
    **reusing the frozen categorical encoders** from training.

    Mirrors the relevant subset of ``assemble_model_input`` in
    ``pipelines/model_input/nodes.py``, but restricted to a single split
    and only the eval frames (the non-eval fresh model_input frames are
    no longer consumed by drift_detection).

    Returns
    -------
    (fresh_eval_model_input, fresh_eval_model_input_encoded)
    """

    meta = feature_metadata or {}
    if isinstance(meta, dict) and "user_feature_columns" not in meta and "data" in meta:
        meta = meta["data"]

    user_cols = set(meta.get("user_feature_columns", []))
    item_cols = set(meta.get("item_feature_columns", []))
    global_cols = set(meta.get("global_feature_columns", []))

    user_cols.update(model_input_params.get("user_base_columns", []))
    item_cols.update(model_input_params.get("item_base_columns", []))
    item_cols.update(global_cols)

    text_embedding_cols = [
        col for col in fresh_features.columns if col.startswith("text_emb_")
    ]
    item_cols.update(text_embedding_cols)

    label_columns = model_input_params["labels"]
    use_candidates = model_input_params.get("use_candidates", True)

    tables = _prepare_feature_tables(
        fresh_features,
        user_cols,
        item_cols,
        label_columns,
        include_candidate_scores=use_candidates,
    )

    fill_settings = model_input_params.get("fill_values", {})
    missing_token = model_input_params.get("encoding_missing_token", "__MISSING__")

    # ---- Academic 1+99 eval format. Seed is distinct from training (999)
    # so we don't accidentally reuse the same negatives sampled during
    # training's val_eval construction.
    neg_per_pos = int(eval_sampling.get("neg_per_pos", 99))
    seed = int(eval_sampling.get("seed", 1999))
    fresh_eval = _build_eval_set(
        tables["labels"],
        tables["item"],
        label_columns["interaction"],
        neg_per_pos,
        seed,
    )

    # Join eval candidates with user/item feature tables (same as training).
    label_cols_to_drop = [
        v for v in label_columns.values() if v in fresh_eval.columns
    ]
    fresh_eval_for_join = fresh_eval.drop(columns=label_cols_to_drop)
    fresh_eval_featured = _build_split_model_input(
        fresh_eval_for_join,
        tables,
        label_columns,
        fill_settings,
        split_name="fresh_eval",
        drop_duplicates=True,
        use_candidates=True,
    )

    categorical_cols = model_input_params.get("categorical_columns") or []
    categorical_cols = [
        c for c in categorical_cols if c in fresh_eval_featured.columns
    ]

    # IMPORTANT: pass the frozen encoders from training so unseen categories
    # are mapped to the __MISSING__ token (index 0).
    fresh_eval_featured_encoded, _ = _encode_categorical_features(
        fresh_eval_featured,
        categorical_cols=categorical_cols,
        missing_token=missing_token,
        encoders=dict(encoders or {}),
    )

    logger.info(
        "drift_data_prep: fresh eval rows=%d.",
        len(fresh_eval_featured),
    )

    return (fresh_eval_featured, fresh_eval_featured_encoded)
