"""
Kedro nodes for the drift_profiling pipeline.

Thin wrappers around the pure functions in
``pipeline_ar.utils.drift_profiling_utils`` (legacy KS/χ²/PCA-CD/BH
helpers) and ``pipeline_ar.utils.drift_profiling`` (Webb 2018 estimators
+ Webb 2016 formal pattern classifier). The Kedro graph in
``pipeline.py`` wires them up.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Mapping, Tuple

import numpy as np
import pandas as pd

from pipeline_ar.utils.drift_detection import bootstrap_stepd_hr1_null
from pipeline_ar.utils.drift_profiling import (
    class_conditional_covariate_magnitude,
    classify_drift_pattern,
    concept_drift_magnitude,
    concept_drift_magnitude_multiclass,
    covariate_drift_magnitude,
    prior_drift_magnitude,
)
from pipeline_ar.utils.drift_profiling_utils import (
    _slide_windows,
    apply_bh_correction,
    pca_cd_embedding_drift,
    profiling_composition_drift,
    profiling_feature_drift,
    profiling_label_drift,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _resolve_columns(
    df: pd.DataFrame,
    params: Dict[str, Any],
) -> tuple[list[str], list[str]]:
    """
    Decide which columns to test, split into numeric and categorical.

    Respects ``params["exclude_columns"]``, ``params["date_column"]``,
    and ``params["label_columns"]``.
    """
    date_col = params.get("date_column", "Auction Date")
    label_cols = params.get("label_columns", ["Sold"])
    exclude = set(params.get("exclude_columns", []))
    exclude.add(date_col)
    exclude.update(label_cols)
    exclude.add("_split")

    numeric_cols: list[str] = []
    cat_cols: list[str] = []

    for col in df.columns:
        if col in exclude:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            numeric_cols.append(col)
        else:
            cat_cols.append(col)

    return numeric_cols, cat_cols


def _resolve_engineered_columns(
    df: pd.DataFrame,
    feature_metadata: Mapping[str, Any] | None,
    multirec_params: Mapping[str, Any] | None,
    params: Dict[str, Any],
) -> tuple[list[str], list[str]]:
    """Restrict the σ_PX scope to features MultiRec consumes.

    Scope = ``feature_metadata.{user,item,global}_feature_columns``
    (engineered outputs of feature_engineering)
    ∪ ``multirec.{user,item}_base_columns`` (raw inputs MultiRec
    passes through as-is, e.g. City / Country / Portal / Auction
    Type / Category / Number of Pieces / Lower/Upper Estimate Price).
    Intersected with ``df``'s columns; dropping label/date/explicit
    excludes and columns matching ``exclude_column_prefixes``
    (default removes ``text_emb_*`` — embeddings are profiled
    separately by PCA-CD).

    Calibration JSON keys (and therefore the L1a per-feature
    threshold lookup) come straight out of the names returned here.
    """
    meta = feature_metadata or {}
    mr_params = multirec_params or {}
    date_col = params.get("date_column", "Auction Date")
    label_cols = params.get("label_columns", ["Sold"])
    exclude = set(params.get("exclude_columns", []) or [])
    exclude.update(label_cols)
    exclude.add(date_col)
    exclude.add("_split")
    exclude_prefixes = tuple(params.get("exclude_column_prefixes", ["text_emb_"]) or [])

    candidate_cols: list[str] = []
    # Engineered features (from feature_engineering metadata).
    for key in ("user_feature_columns", "item_feature_columns", "global_feature_columns"):
        for c in (meta.get(key) or []):
            if c not in candidate_cols:
                candidate_cols.append(c)
    # Raw MultiRec base inputs (not in feature_metadata; consumed
    # as-is by MultiRec at train + score time).
    for key in ("user_base_columns", "item_base_columns"):
        for c in (mr_params.get(key) or []):
            if c not in candidate_cols:
                candidate_cols.append(c)

    if not candidate_cols:
        logger.warning(
            "_resolve_engineered_columns: no feature_metadata and no "
            "multirec base columns — falling back to all df columns."
        )
        candidate_cols = list(df.columns)

    numeric_cols: list[str] = []
    cat_cols: list[str] = []
    for col in candidate_cols:
        if col in exclude or col not in df.columns:
            continue
        if exclude_prefixes and col.startswith(exclude_prefixes):
            continue
        if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]):
            numeric_cols.append(col)
        else:
            cat_cols.append(col)
    return numeric_cols, cat_cols


# ---------------------------------------------------------------------------
# Node 1: Prepare combined data
# ---------------------------------------------------------------------------


def prepare_combined_data(
    train: pd.DataFrame,
    val: pd.DataFrame,
    train_features: pd.DataFrame,
    val_features: pd.DataFrame,
    params: Dict[str, Any],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Concatenate train + val from ``03_split`` with a ``_split`` marker,
    and separately concatenate structured features from ``04_feature``
    (different row count due to feature engineering dropping rows).

    Embedding-space invariant: ``train_features`` and ``val_features``
    come from a single fitted text-embedding pipeline — TF-IDF and
    TruncatedSVD are fit on train only in
    ``utils/feature_builders.generate_text_embeddings`` and val is
    transformed through the same fitted models. The embedding columns
    therefore share a basis and can be concatenated directly without
    injecting methodology drift into the PCA-CD signal
    (clarification for #15 in the post-merge review).

    Returns ``(combined_structured, combined_features)``.
    """
    # Sanity-check the invariant above: if a future change starts feeding
    # us train/val features fit on different bases, embedding column
    # cardinalities would diverge. Raise loudly so the PCA-CD signal
    # never silently regresses to methodology drift.
    train_emb_cols = [c for c in train_features.columns if c.startswith("text_emb_")]
    val_emb_cols = [c for c in val_features.columns if c.startswith("text_emb_")]
    if set(train_emb_cols) != set(val_emb_cols):
        raise ValueError(
            "train_features and val_features have non-matching text_emb_* "
            "columns — embeddings appear to be from different fitted spaces. "
            "drift_profiling assumes a single shared TF-IDF/SVD basis."
        )
    train_copy = train.copy()
    val_copy = val.copy()
    train_copy["_split"] = "train"
    val_copy["_split"] = "val"
    combined_structured = pd.concat(
        [train_copy, val_copy], ignore_index=True
    )

    train_feat_copy = train_features.copy()
    val_feat_copy = val_features.copy()
    train_feat_copy["_split"] = "train"
    val_feat_copy["_split"] = "val"
    combined_features = pd.concat(
        [train_feat_copy, val_feat_copy], ignore_index=True
    )

    date_col = params.get("date_column", "Auction Date")
    n_dates_struct = combined_structured[date_col].nunique()
    n_dates_feat = combined_features[date_col].nunique()
    logger.info(
        "Combined structured: %d rows, %d dates. "
        "Combined features: %d rows, %d dates.",
        len(combined_structured),
        n_dates_struct,
        len(combined_features),
        n_dates_feat,
    )

    return combined_structured, combined_features


# ---------------------------------------------------------------------------
# Node 2: Per-feature significance drift (KS / χ² + Hellinger column)
# ---------------------------------------------------------------------------


def compute_profiling_feature_drift(
    combined_features: pd.DataFrame,
    feature_metadata: Mapping[str, Any] | None,
    multirec_params: Mapping[str, Any] | None,
    params: Dict[str, Any],
) -> pd.DataFrame:
    """KS / chi-squared per feature across sliding windows.

    Operates on the engineered (04_feature) frame, scoped to MultiRec's
    full non-embedding input set (engineered features + raw base inputs)
    via ``feature_metadata`` + ``multirec_params``. Same scope L1a
    monitors at detection time, so per-feature significance results are
    directly comparable with the live signal.
    """
    date_col = params.get("date_column", "Auction Date")
    alpha = float(params.get("alpha", 0.01))
    ref_w = int(params.get("ref_window_dates", 8))
    test_w = int(params.get("test_window_dates", 3))
    step = int(params.get("step_dates", 1))

    numeric_cols, cat_cols = _resolve_engineered_columns(
        combined_features, feature_metadata, multirec_params, params
    )
    logger.info(
        "Profiling feature drift (engineered scope): %d numeric + %d "
        "categorical features, ref=%d, test=%d, step=%d.",
        len(numeric_cols),
        len(cat_cols),
        ref_w,
        test_w,
        step,
    )

    return profiling_feature_drift(
        combined_features,
        date_col=date_col,
        numeric_cols=numeric_cols,
        cat_cols=cat_cols,
        ref_window_dates=ref_w,
        test_window_dates=test_w,
        step_dates=step,
        alpha=alpha,
    )


# ---------------------------------------------------------------------------
# Node 3: BH correction
# ---------------------------------------------------------------------------


def apply_feature_bh_correction(
    profiling_feature_drift_timeline: pd.DataFrame,
    params: Dict[str, Any],
) -> pd.DataFrame:
    """Apply Benjamini–Hochberg FDR correction to feature drift results."""
    bh_alpha = float(params.get("bh_alpha", 0.05))
    result = apply_bh_correction(profiling_feature_drift_timeline, alpha=bh_alpha)
    # Compare uncorrected at bh_alpha vs BH-corrected at bh_alpha
    n_uncorrected = int(
        (profiling_feature_drift_timeline["p_value"] < bh_alpha).sum()
    ) if "p_value" in profiling_feature_drift_timeline.columns else 0
    n_bh = int(result.get("drift_detected_bh", pd.Series(dtype=bool)).sum())
    logger.info(
        "BH correction (alpha=%.3f): %d uncorrected → %d after FDR control.",
        bh_alpha,
        n_uncorrected,
        n_bh,
    )
    return result


# ---------------------------------------------------------------------------
# Node 4: Per-window label drift
# ---------------------------------------------------------------------------


def compute_profiling_label_drift(
    combined_structured: pd.DataFrame,
    params: Dict[str, Any],
) -> pd.DataFrame:
    """Test label drift for each label column (Sold, Interaction)."""
    date_col = params.get("date_column", "Auction Date")
    label_cols = params.get("label_columns", ["Sold"])
    alpha = float(params.get("alpha", 0.01))
    ref_w = int(params.get("ref_window_dates", 8))
    test_w = int(params.get("test_window_dates", 3))
    step = int(params.get("step_dates", 1))

    frames: list[pd.DataFrame] = []
    for label_col in label_cols:
        result = profiling_label_drift(
            combined_structured,
            date_col=date_col,
            label_col=label_col,
            ref_window_dates=ref_w,
            test_window_dates=test_w,
            step_dates=step,
            alpha=alpha,
        )
        frames.append(result)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Node 4b: Composition drift (Sold/Inquiry/PreBid mix within Interaction)
# ---------------------------------------------------------------------------


def compute_profiling_composition_drift(
    combined_structured: pd.DataFrame,
    params: Dict[str, Any],
) -> pd.DataFrame:
    """
    Per-window χ² on the mix of Sold/Inquiry/PreBid among interactions.
    Catches composition drift that marginal Interaction χ² misses.
    """
    date_col = params.get("date_column", "Auction Date")
    comp_cfg = params.get("composition_drift", {}) or {}
    components = list(comp_cfg.get("components", ["Sold", "Inquiry", "PreBid"]))
    interaction_col = str(comp_cfg.get("interaction_column", "Interaction"))
    alpha = float(comp_cfg.get("alpha", params.get("alpha", 0.01)))
    ref_w = int(params.get("ref_window_dates", 8))
    test_w = int(params.get("test_window_dates", 3))
    step = int(params.get("step_dates", 1))

    logger.info(
        "Profiling composition drift on %s components=%s within %s.",
        interaction_col,
        components,
        interaction_col,
    )
    return profiling_composition_drift(
        combined_structured,
        date_col=date_col,
        components=components,
        interaction_col=interaction_col,
        ref_window_dates=ref_w,
        test_window_dates=test_w,
        step_dates=step,
        alpha=alpha,
    )


# ---------------------------------------------------------------------------
# Node 5: Embedding drift (PCA-CD)
# ---------------------------------------------------------------------------


def compute_profiling_embedding_drift(
    combined_features: pd.DataFrame,
    params: Dict[str, Any],
) -> pd.DataFrame:
    """PCA Change Detection on text embeddings."""
    date_col = params.get("date_column", "Auction Date")
    pca_cfg = params.get("pca_cd", {}) or {}
    n_components = int(pca_cfg.get("n_components", 20))
    prefix = pca_cfg.get("embedding_prefix", "text_emb_")
    ref_w = int(params.get("ref_window_dates", 8))
    test_w = int(params.get("test_window_dates", 3))
    step = int(params.get("step_dates", 1))

    embedding_cols = sorted(
        [c for c in combined_features.columns if c.startswith(prefix)]
    )
    logger.info(
        "PCA-CD: %d embedding columns (prefix='%s'), n_components=%d.",
        len(embedding_cols),
        prefix,
        n_components,
    )

    return pca_cd_embedding_drift(
        combined_features,
        date_col=date_col,
        embedding_cols=embedding_cols,
        ref_window_dates=ref_w,
        test_window_dates=test_w,
        step_dates=step,
        n_components=n_components,
        alpha=float(params.get("alpha", 0.05)),
    )


# ---------------------------------------------------------------------------
# Webb 2018 magnitude nodes — σ_PX, σ_PY, σ_PYgivenX
# ---------------------------------------------------------------------------


def _window_iter(combined_structured: pd.DataFrame, params: Dict[str, Any]):
    """Yield (window_end_date, ref_df, test_df) using the shared slider."""
    date_col = params.get("date_column", "Auction Date")
    ref_w = int(params.get("ref_window_dates", 8))
    test_w = int(params.get("test_window_dates", 3))
    step = int(params.get("step_dates", 1))
    return _slide_windows(combined_structured, date_col, ref_w, test_w, step)


def compute_covariate_drift_magnitude(
    combined_features: pd.DataFrame,
    feature_metadata: Mapping[str, Any] | None,
    multirec_params: Mapping[str, Any] | None,
    params: Dict[str, Any],
) -> pd.DataFrame:
    """
    σ_PX over the sliding timeline (Webb 2018 eq. 6).

    Operates on the engineered (04_feature) frame, scoped to MultiRec's
    full non-embedding input set (engineered features + raw base inputs)
    via ``feature_metadata`` + ``multirec_params`` — same scope L1a
    monitors at detection time. Keeps calibration JSON ``per_feature``
    keys aligned with the live signal so per-feature p95/p99/seasonal
    thresholds apply instead of the static fallback.

    Emits one row per (window_end_date, feature) carrying the Hellinger
    distance, plus one aggregate row per window with feature=``"__all__"``
    holding the mean and max across features.
    """
    webb_cfg = params.get("webb", {}) or {}
    n_bins = int(webb_cfg.get("n_bins", 5))
    numeric_cols, cat_cols = _resolve_engineered_columns(
        combined_features, feature_metadata, multirec_params, params
    )
    logger.info(
        "Covariate magnitude (engineered scope): %d numeric + %d categorical features.",
        len(numeric_cols), len(cat_cols),
    )

    rows: list[dict] = []
    for window_end, ref_df, test_df in _window_iter(combined_features, params):
        out = covariate_drift_magnitude(
            ref_df, test_df, numeric_cols=numeric_cols, cat_cols=cat_cols, n_bins=n_bins
        )
        for feat, h in out["per_feature"].items():
            rows.append(
                {
                    "window_end_date": window_end,
                    "feature": feat,
                    "hellinger": float(h) if np.isfinite(h) else float("nan"),
                }
            )
        rows.append(
            {
                "window_end_date": window_end,
                "feature": "__all__",
                "hellinger_mean": out["mean"],
                "hellinger_max": out["max"],
                "hellinger": out["mean"],
            }
        )

    if not rows:
        return pd.DataFrame(
            columns=["window_end_date", "feature", "hellinger", "hellinger_mean", "hellinger_max"]
        )
    return pd.DataFrame(rows)


def compute_prior_drift_magnitude(
    combined_structured: pd.DataFrame,
    params: Dict[str, Any],
) -> pd.DataFrame:
    """
    σ_PY over the sliding timeline (Webb 2018, binary specialization).

    One row per window: positive-rate of `Interaction` in ref vs test
    plus the closed-form binary Hellinger distance.
    """
    # Default consistent with `_resolve_columns`: first entry of
    # `label_columns`, with no hardcoded fallback. If params lacks
    # `label_columns` entirely we fall through to `_resolve_columns`'s
    # `["Sold"]` default so all label-handling code agrees on the same
    # column name.
    label_col = (params.get("label_columns") or ["Sold"])[0]
    rows: list[dict] = []
    for window_end, ref_df, test_df in _window_iter(combined_structured, params):
        out = prior_drift_magnitude(ref_df, test_df, label_col=label_col)
        rows.append(
            {
                "window_end_date": window_end,
                "label_col": label_col,
                "p_ref": out["p_ref"],
                "p_test": out["p_test"],
                "hellinger": out["hellinger"],
            }
        )

    if not rows:
        return pd.DataFrame(
            columns=["window_end_date", "label_col", "p_ref", "p_test", "hellinger"]
        )
    return pd.DataFrame(rows)


def compute_class_conditional_covariate_magnitude(
    combined_structured: pd.DataFrame,
    params: Dict[str, Any],
) -> pd.DataFrame:
    """
    σ_PXgivenY over the sliding timeline (Webb 2018 eq. 9).

    Class is the interaction *type* — first-match priority across
    `composition_drift.components` (Sold / Inquiry / PreBid by default).
    For each window we compute the within-class covariate Hellinger and
    weight by ``(P_ref(y) + P_test(y))/2``.

    Reading: if σ_PX is large but σ_PXgivenY is small, the drift is
    purely compositional (class mix shifted, within-class populations
    stable). If they are comparable, the populations within each
    interaction type are drifting too — a structural change beyond mix.
    """
    webb_cfg = params.get("webb", {}) or {}
    n_bins = int(webb_cfg.get("n_bins", 5))
    min_class_n = int(webb_cfg.get("min_class_n", 30))
    comp_cfg = params.get("composition_drift", {}) or {}
    class_cols = list(comp_cfg.get("components", ["Sold", "Inquiry", "PreBid"]))
    numeric_cols, cat_cols = _resolve_columns(combined_structured, params)

    rows: list[dict] = []
    for window_end, ref_df, test_df in _window_iter(combined_structured, params):
        out = class_conditional_covariate_magnitude(
            ref_df,
            test_df,
            class_cols=class_cols,
            numeric_cols=numeric_cols,
            cat_cols=cat_cols,
            n_bins=n_bins,
            min_class_n=min_class_n,
        )
        # Aggregate row.
        rows.append(
            {
                "window_end_date": window_end,
                "scope": "__weighted__",
                "hellinger": out["hellinger"],
                "n_active_classes": out["n_active_classes"],
                "n_dropped_classes": out["n_dropped_classes"],
                "coverage": out["coverage"],
                "n_ref": None,
                "n_test": None,
                "active": None,
            }
        )
        for cname, cstats in out["per_class"].items():
            rows.append(
                {
                    "window_end_date": window_end,
                    "scope": cname,
                    "hellinger": cstats["hellinger"],
                    "n_active_classes": None,
                    "n_dropped_classes": None,
                    "coverage": None,
                    "n_ref": cstats["n_ref"],
                    "n_test": cstats["n_test"],
                    "active": cstats["active"],
                }
            )

    if not rows:
        return pd.DataFrame(
            columns=[
                "window_end_date",
                "scope",
                "hellinger",
                "n_active_classes",
                "n_dropped_classes",
                "coverage",
                "n_ref",
                "n_test",
                "active",
            ]
        )
    return pd.DataFrame(rows)


def compute_forward_class_conditional_calibration(
    combined_structured: pd.DataFrame,
    params: Dict[str, Any],
) -> pd.DataFrame:
    """
    σ_PXgivenY estimated under the **forward-detector geometry**.

    The legacy ``compute_class_conditional_covariate_magnitude`` runs an
    8-date ref vs 3-date test sliding window for descriptive profiling.
    Its p95 is the right alarm threshold *only* when the forward detector
    uses the same geometry. The forward detector in ``drift_stream``
    instead runs a trailing-N-date ref vs **single K-auction test
    window** — much smaller per-class test cohort → higher empirical
    Hellinger noise floor. Using the descriptive p95 against this
    geometry mis-calibrates by ~5 σ-points (val-vs-val-subset alone
    produces Sold σ_PXgivenY ≈ 0.22 against a descriptive p95 of 0.244).

    This node mirrors the forward geometry over the historical timeline:
    for each auction position ``i`` in chronological order, take the
    most-recent K auctions ending at ``i`` as the test window and the
    trailing N dates ending *before* the test window's first auction as
    the ref window. Compute per-class σ_PXgivenY. The resulting
    distribution's p95 reflects the true noise floor the forward
    detector experiences and is the threshold ``drift_stream`` should
    actually use.

    Output: one row per (auction position, class) with ``window_end_date``,
    ``window_end_auction_id``, ``scope`` (class name), ``hellinger``,
    ``n_ref``, ``n_test``, ``active``. The ``__weighted__`` aggregate
    row is preserved per auction position.
    """
    webb_cfg = params.get("webb", {}) or {}
    n_bins = int(webb_cfg.get("n_bins", 5))
    min_class_n = int(webb_cfg.get("min_class_n", 30))
    comp_cfg = params.get("composition_drift", {}) or {}
    class_cols = list(comp_cfg.get("components", ["Sold", "Inquiry", "PreBid"]))
    numeric_cols, cat_cols = _resolve_columns(combined_structured, params)

    fwd_cfg = params.get("forward_geometry", {}) or {}
    ref_window_dates = int(fwd_cfg.get("ref_window_dates", 8))
    test_window_auctions = int(fwd_cfg.get("test_window_auctions", 3))

    date_col = params.get("date_column", "Auction Date")
    auction_id_col = "Auction ID"
    if date_col not in combined_structured.columns or auction_id_col not in combined_structured.columns:
        logger.warning(
            "compute_forward_class_conditional_calibration: %s or %s missing — "
            "skipping forward-geometry calibration.",
            date_col, auction_id_col,
        )
        return pd.DataFrame(
            columns=["window_end_date", "window_end_auction_id", "scope",
                      "hellinger", "n_ref", "n_test", "active",
                      "n_active_classes", "n_dropped_classes", "coverage"]
        )

    df = combined_structured.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    # Chronological order over (date, auction). Same auction can repeat
    # across rows; collapse to a sorted unique list of (date, auction_id).
    auctions = (
        df[[date_col, auction_id_col]]
        .drop_duplicates()
        .sort_values([date_col, auction_id_col])
        .reset_index(drop=True)
    )
    n_auctions = len(auctions)
    if n_auctions < test_window_auctions:
        return pd.DataFrame(
            columns=["window_end_date", "window_end_auction_id", "scope",
                      "hellinger", "n_ref", "n_test", "active",
                      "n_active_classes", "n_dropped_classes", "coverage"]
        )

    df_norm_date = df[date_col].dt.normalize()
    rows: list[dict] = []
    for i in range(test_window_auctions - 1, n_auctions):
        test_auctions = auctions.iloc[i - test_window_auctions + 1 : i + 1]
        test_aid_set = set(test_auctions[auction_id_col].tolist())
        test_first_date = test_auctions[date_col].iloc[0].normalize()

        # Ref window: trailing N distinct dates strictly before the test
        # window's first date.
        unique_dates_before = sorted(d for d in df_norm_date.unique() if d < test_first_date)
        if len(unique_dates_before) < ref_window_dates:
            continue
        ref_dates = set(unique_dates_before[-ref_window_dates:])

        ref_mask = df_norm_date.isin(ref_dates)
        test_mask = df[auction_id_col].isin(test_aid_set)
        ref_df = df.loc[ref_mask]
        test_df = df.loc[test_mask]
        if len(ref_df) == 0 or len(test_df) == 0:
            continue

        out = class_conditional_covariate_magnitude(
            ref_df, test_df,
            class_cols=class_cols,
            numeric_cols=numeric_cols,
            cat_cols=cat_cols,
            n_bins=n_bins,
            min_class_n=min_class_n,
        )
        window_end_date = test_auctions[date_col].iloc[-1]
        window_end_aid = test_auctions[auction_id_col].iloc[-1]
        rows.append({
            "window_end_date": window_end_date,
            "window_end_auction_id": window_end_aid,
            "scope": "__weighted__",
            "hellinger": out["hellinger"],
            "n_active_classes": out["n_active_classes"],
            "n_dropped_classes": out["n_dropped_classes"],
            "coverage": out["coverage"],
            "n_ref": None,
            "n_test": None,
            "active": None,
        })
        for cname, cstats in out["per_class"].items():
            rows.append({
                "window_end_date": window_end_date,
                "window_end_auction_id": window_end_aid,
                "scope": cname,
                "hellinger": cstats["hellinger"],
                "n_active_classes": None,
                "n_dropped_classes": None,
                "coverage": None,
                "n_ref": cstats["n_ref"],
                "n_test": cstats["n_test"],
                "active": cstats["active"],
            })

    logger.info(
        "compute_forward_class_conditional_calibration: %d auction positions "
        "(ref_window_dates=%d, test_window_auctions=%d).",
        n_auctions - test_window_auctions + 1,
        ref_window_dates,
        test_window_auctions,
    )

    if not rows:
        return pd.DataFrame(
            columns=["window_end_date", "window_end_auction_id", "scope",
                      "hellinger", "n_ref", "n_test", "active",
                      "n_active_classes", "n_dropped_classes", "coverage"]
        )
    return pd.DataFrame(rows)


def compute_concept_drift_magnitude(
    combined_structured: pd.DataFrame,
    params: Dict[str, Any],
) -> pd.DataFrame:
    """
    σ_PYgivenX over the sliding timeline (Webb 2018 eq. 8).

    The literal Webb headline magnitude is ``scope="__weighted__"`` —
    weighted-stratified Hellinger over the joint cell
    ``Category × Auction Type × Portal × City``, with Y redefined onto
    the multinomial interaction-type axis (Sold / Inquiry / PreBid) per
    Webb 2018 § 3 because the binary ``Interaction`` label is constant
    by labelling protocol on this dataset.

    Per-class rows (``scope=<class name>``) carry the one-vs-rest binary
    eq. 8 magnitude for each class — diagnostic, mirroring the per-class
    decomposition of σ_PXgivenY.

    The ``scope="Interaction"`` audit row is the original binary eq. 8
    on the constant label — kept so the degeneracy stays visible in the
    parquet output and the notebook can plot it as a sanity check.

    Cells with fewer than ``webb.min_cell_n`` rows in either window are
    dropped; the result is a coverage-weighted lower bound on the
    population magnitude (Webb 2018 eq. 8 convention).
    """
    webb_cfg = params.get("webb", {}) or {}
    strata_cols = list(
        webb_cfg.get(
            "strata_cols", ["Category", "Auction Type", "Portal", "City"]
        )
    )
    min_cell_n = int(webb_cfg.get("min_cell_n", 30))
    comp_cfg = params.get("composition_drift", {}) or {}
    class_cols = list(comp_cfg.get("components", ["Sold", "Inquiry", "PreBid"]))
    label_col = (params.get("label_columns") or ["Interaction"])[0]

    rows: list[dict] = []
    for window_end, ref_df, test_df in _window_iter(combined_structured, params):
        out = concept_drift_magnitude_multiclass(
            ref_df,
            test_df,
            strata_cols=strata_cols,
            class_cols=class_cols,
            min_cell_n=min_cell_n,
        )
        rows.append(
            {
                "window_end_date": window_end,
                "scope": "__weighted__",
                "hellinger": out["hellinger"],
                "n_active_strata": out["n_active_strata"],
                "n_dropped_strata": out["n_dropped_strata"],
                "coverage": out["coverage"],
                "active": None,
            }
        )
        for cname, cstats in out["per_class"].items():
            rows.append(
                {
                    "window_end_date": window_end,
                    "scope": cname,
                    "hellinger": cstats["hellinger"],
                    "n_active_strata": cstats["n_active_strata"],
                    "n_dropped_strata": cstats["n_dropped_strata"],
                    "coverage": cstats["coverage"],
                    "active": cstats["active"],
                }
            )

        # Binary Interaction audit row — degenerate by construction, kept
        # so the notebook can show the zero-line alongside the multiclass
        # timeline and so future relabelling regressions are visible.
        bin_out = concept_drift_magnitude(
            ref_df,
            test_df,
            strata_cols=strata_cols,
            label_col=label_col,
            min_cell_n=min_cell_n,
        )
        rows.append(
            {
                "window_end_date": window_end,
                "scope": label_col,
                "hellinger": bin_out["hellinger"],
                "n_active_strata": bin_out["n_active_strata"],
                "n_dropped_strata": bin_out["n_dropped_strata"],
                "coverage": bin_out["coverage"],
                "active": None,
            }
        )

    if not rows:
        return pd.DataFrame(
            columns=[
                "window_end_date",
                "scope",
                "hellinger",
                "n_active_strata",
                "n_dropped_strata",
                "coverage",
                "active",
            ]
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Node: Classify drift types (Webb 2016 formal classifier)
# ---------------------------------------------------------------------------


def classify_all_drift_types(
    profiling_feature_drift_bh: pd.DataFrame,
    profiling_label_drift_timeline: pd.DataFrame,
    profiling_composition_drift_timeline: pd.DataFrame,
    profiling_covariate_magnitudes: pd.DataFrame,
    profiling_prior_magnitudes: pd.DataFrame,
    profiling_concept_magnitudes: pd.DataFrame,
    profiling_class_conditional_magnitudes: pd.DataFrame,
    params: Dict[str, Any],
) -> pd.DataFrame:
    """
    Apply the Webb 2016 formal pattern classifier (eqs. 23–29) to each
    drift magnitude timeline.

    Emits one row per timeline with columns ``scope``, ``name``,
    ``drift_type`` where scope is one of:

    - ``"feature"``  — per-feature σ_PX Hellinger timeline.
    - ``"covariate_agg"`` — aggregate σ_PX mean.
    - ``"prior"`` — σ_PY (binary) timeline from
      ``profiling_prior_magnitudes``. Constant by construction on our
      data (all rows have Interaction=True) — surfaced for completeness.
    - ``"prior_type"`` — σ_PY redefined over interaction *type*
      (Sold / Inquiry / PreBid) via ``profiling_composition_drift_timeline``
      `hellinger` column. This is the Webb-faithful prior-drift magnitude
      that actually carries signal on our data.
    - ``"concept"`` — σ_PYgivenX timeline.
    - ``"class_conditional"`` — σ_PXgivenY (Webb 2018 eq. 9) per class
      and aggregated, from ``profiling_class_conditional_magnitudes``.

    Thresholds come from ``drift_type_classifier:`` in the parameters file.
    """
    cfg = params.get("drift_type_classifier") or {}
    rows: list[dict] = []

    # Per-feature σ_PX.
    if not profiling_feature_drift_bh.empty:
        magnitude_col = (
            "hellinger"
            if "hellinger" in profiling_feature_drift_bh.columns
            else "js_distance"
        )
        for feature, group in profiling_feature_drift_bh.groupby("feature"):
            series = group.sort_values("window_end_date")[magnitude_col]
            rows.append(
                {
                    "scope": "feature",
                    "name": str(feature),
                    "drift_type": classify_drift_pattern(series, cfg),
                }
            )

    # Aggregate σ_PX (mean across features per window).
    if not profiling_covariate_magnitudes.empty:
        agg = profiling_covariate_magnitudes[
            profiling_covariate_magnitudes["feature"] == "__all__"
        ].sort_values("window_end_date")
        if not agg.empty:
            rows.append(
                {
                    "scope": "covariate_agg",
                    "name": "sigma_PX_mean",
                    "drift_type": classify_drift_pattern(agg["hellinger"], cfg),
                }
            )

    # σ_PY (per label column).
    if not profiling_prior_magnitudes.empty:
        for label_col, group in profiling_prior_magnitudes.groupby("label_col"):
            series = group.sort_values("window_end_date")["hellinger"]
            rows.append(
                {
                    "scope": "prior",
                    "name": str(label_col),
                    "drift_type": classify_drift_pattern(series, cfg),
                }
            )
    elif not profiling_label_drift_timeline.empty:
        # Fall back to the legacy label-drift hellinger column if the new
        # profiling node hasn't been wired yet.
        for label_col, group in profiling_label_drift_timeline.groupby("label_col"):
            magnitude_col = "hellinger" if "hellinger" in group.columns else "js_distance"
            series = group.sort_values("window_end_date")[magnitude_col]
            rows.append(
                {
                    "scope": "prior",
                    "name": str(label_col),
                    "drift_type": classify_drift_pattern(series, cfg),
                }
            )

    # σ_PYgivenX. Aggregate (multiclass) on the __weighted__ row;
    # per-class one-vs-rest rows are classified separately.
    if not profiling_concept_magnitudes.empty and "scope" in profiling_concept_magnitudes.columns:
        agg = profiling_concept_magnitudes[
            profiling_concept_magnitudes["scope"] == "__weighted__"
        ].sort_values("window_end_date")
        if not agg.empty:
            rows.append(
                {
                    "scope": "concept",
                    "name": "sigma_PYgivenX",
                    "drift_type": classify_drift_pattern(agg["hellinger"], cfg),
                }
            )
        per_class_scopes = set(profiling_concept_magnitudes["scope"].unique()) - {
            "__weighted__"
        }
        for class_name in sorted(per_class_scopes):
            group = profiling_concept_magnitudes[
                profiling_concept_magnitudes["scope"] == class_name
            ].sort_values("window_end_date")
            series = group["hellinger"].dropna()
            if series.empty:
                continue
            rows.append(
                {
                    "scope": "concept",
                    "name": f"sigma_PYgivenX|Y={class_name}",
                    "drift_type": classify_drift_pattern(series, cfg),
                }
            )

    # σ_PY over interaction type (multinomial Y) — the Webb-faithful
    # prior-drift signal for our data (the binary one is constant).
    if (
        not profiling_composition_drift_timeline.empty
        and "hellinger" in profiling_composition_drift_timeline.columns
    ):
        series = profiling_composition_drift_timeline.sort_values(
            "window_end_date"
        )["hellinger"].dropna()
        if not series.empty:
            rows.append(
                {
                    "scope": "prior_type",
                    "name": "sigma_PY_type",
                    "drift_type": classify_drift_pattern(series, cfg),
                }
            )

    # σ_PXgivenY (class-conditional covariate drift, Webb 2018 eq. 9).
    if not profiling_class_conditional_magnitudes.empty:
        agg = profiling_class_conditional_magnitudes[
            profiling_class_conditional_magnitudes["scope"] == "__weighted__"
        ].sort_values("window_end_date")
        if not agg.empty:
            rows.append(
                {
                    "scope": "class_conditional",
                    "name": "sigma_PXgivenY",
                    "drift_type": classify_drift_pattern(agg["hellinger"], cfg),
                }
            )
        for class_name, group in profiling_class_conditional_magnitudes[
            profiling_class_conditional_magnitudes["scope"] != "__weighted__"
        ].groupby("scope"):
            ordered = group.sort_values("window_end_date")
            series = ordered["hellinger"].dropna()
            if series.empty:
                continue
            rows.append(
                {
                    "scope": "class_conditional",
                    "name": f"sigma_PX|Y={class_name}",
                    "drift_type": classify_drift_pattern(series, cfg),
                }
            )

    if not rows:
        return pd.DataFrame(columns=["scope", "name", "drift_type"])
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Node: Drift profile summary
# ---------------------------------------------------------------------------


def _summarise_magnitude(series: pd.Series, dates: pd.Series) -> Dict[str, Any]:
    """Mean / max / argmax-window block shared by every Webb section.

    `series` and `dates` are assumed to share a pandas Index (typically
    both originate from the same `ordered = group.sort_values(...)` frame).
    The argmax-date lookup goes through the shared label so that
    NaN-filtered series remain aligned with the un-filtered date column.
    """
    if series.empty:
        return {"mean": 0.0, "max": 0.0, "argmax_window": None}
    label_max = series.idxmax()
    argmax_window: Any = None
    if label_max in dates.index:
        argmax_window = str(dates.loc[label_max])
    elif 0 <= int(series.values.argmax()) < len(dates):
        # Fallback: positional alignment when indices don't match (rare —
        # only when the caller has fully reset_index'd one side).
        argmax_window = str(dates.iloc[int(series.values.argmax())])
    return {
        "mean": round(float(series.mean()), 4),
        "max": round(float(series.max()), 4),
        "argmax_window": argmax_window,
    }


def summarise_drift_profile(
    profiling_feature_drift_bh: pd.DataFrame,
    profiling_label_drift_timeline: pd.DataFrame,
    profiling_composition_drift_timeline: pd.DataFrame,
    profiling_embedding_drift_timeline: pd.DataFrame,
    profiling_covariate_magnitudes: pd.DataFrame,
    profiling_prior_magnitudes: pd.DataFrame,
    profiling_concept_magnitudes: pd.DataFrame,
    profiling_class_conditional_magnitudes: pd.DataFrame,
    profiling_drift_types: pd.DataFrame,
    params: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Aggregate the drift_profiling signals into a single YAML summary.

    The four Webb 2018 magnitudes (σ_PX, σ_PY, σ_PYgivenX, σ_PXgivenY)
    lead; the legacy KS / χ² / composition / embedding signals remain
    underneath as supplementary evidence.
    """
    # --- Data section ---
    feat_df = profiling_feature_drift_bh
    if not feat_df.empty:
        n_window_positions = int(feat_df["window_end_date"].nunique())
    else:
        n_window_positions = 0
    data_section: Dict[str, Any] = {
        "n_window_positions": n_window_positions,
        "ref_window_dates": int(params.get("ref_window_dates", 8)),
        "test_window_dates": int(params.get("test_window_dates", 3)),
    }

    # --- Lookup helper for Webb 2016 verdicts produced by classify_all_drift_types ---
    def _verdict(scope: str, name: str) -> str:
        if profiling_drift_types.empty:
            return "none"
        match = profiling_drift_types[
            (profiling_drift_types["scope"] == scope)
            & (profiling_drift_types["name"] == name)
        ]
        return str(match["drift_type"].iloc[0]) if not match.empty else "none"

    # --- σ_PX (covariate) — primary Webb magnitude ---
    covariate: Dict[str, Any] = {}
    if not profiling_covariate_magnitudes.empty:
        agg = profiling_covariate_magnitudes[
            profiling_covariate_magnitudes["feature"] == "__all__"
        ].sort_values("window_end_date")
        if not agg.empty:
            covariate["sigma_PX_mean"] = _summarise_magnitude(
                agg["hellinger"], agg["window_end_date"]
            )
            covariate["pattern"] = _verdict("covariate_agg", "sigma_PX_mean")
        per_feature = profiling_covariate_magnitudes[
            profiling_covariate_magnitudes["feature"] != "__all__"
        ]
        if not per_feature.empty:
            top = (
                per_feature.groupby("feature")["hellinger"]
                .max()
                .sort_values(ascending=False)
                .head(10)
            )
            covariate["top_features"] = [
                {
                    "feature": str(feature),
                    "max_hellinger": round(float(val), 4),
                    "pattern": _verdict("feature", str(feature)),
                }
                for feature, val in top.items()
            ]

    # --- σ_PY (prior) ---
    # On `cleaned_hist_data` post-2026-05 fix, every row carries
    # Interaction=True by construction; the binary σ_PY is therefore
    # structurally 0. Surfaced for completeness (it is a publishable
    # Webb result: all prior-drift lives on the interaction-type axis,
    # not the engaged-or-not axis). The Webb-faithful prior-drift signal
    # for this data is `sigma_PY_type` below.
    prior: Dict[str, Any] = {}
    if not profiling_prior_magnitudes.empty:
        for label_col, group in profiling_prior_magnitudes.groupby("label_col"):
            ordered = group.sort_values("window_end_date")
            prior[str(label_col).lower()] = {
                **_summarise_magnitude(ordered["hellinger"], ordered["window_end_date"]),
                "mean_rate_ref": round(float(ordered["p_ref"].mean()), 3),
                "mean_rate_test": round(float(ordered["p_test"].mean()), 3),
                "pattern": _verdict("prior", str(label_col)),
                "note": (
                    "binary σ_PY is constant by labelling protocol "
                    "(cleaned_hist_data is 100% interactions). See "
                    "sigma_PY_type for the Webb-faithful prior signal."
                ),
            }

    # σ_PY redefined over interaction *type* (Sold / Inquiry / PreBid).
    if (
        not profiling_composition_drift_timeline.empty
        and "hellinger" in profiling_composition_drift_timeline.columns
    ):
        ordered = profiling_composition_drift_timeline.sort_values(
            "window_end_date"
        )
        h_series = ordered["hellinger"].dropna()
        if not h_series.empty:
            prior["sigma_PY_type"] = {
                **_summarise_magnitude(
                    ordered["hellinger"].fillna(0.0), ordered["window_end_date"]
                ),
                "pattern": _verdict("prior_type", "sigma_PY_type"),
                "components": list(
                    (params.get("composition_drift", {}) or {}).get(
                        "components", ["Sold", "Inquiry", "PreBid"]
                    )
                ),
                "note": (
                    "Webb 2018 σ_PY redefined over interaction type. "
                    "Replaces the binary σ_PY for prior-drift reporting "
                    "given our labelling protocol."
                ),
            }

    # --- σ_PYgivenX (concept) — primary Webb magnitude ---
    concept: Dict[str, Any] = {}
    if not profiling_concept_magnitudes.empty:
        if "scope" in profiling_concept_magnitudes.columns:
            ordered = profiling_concept_magnitudes[
                profiling_concept_magnitudes["scope"] == "__weighted__"
            ].sort_values("window_end_date")
        else:
            ordered = profiling_concept_magnitudes.sort_values("window_end_date")
        if not ordered.empty:
            concept["sigma_PYgivenX"] = _summarise_magnitude(
                ordered["hellinger"], ordered["window_end_date"]
            )
            concept["pattern"] = _verdict("concept", "sigma_PYgivenX")
            concept["mean_active_strata"] = round(
                float(ordered["n_active_strata"].mean()), 1
            )
            concept["mean_dropped_strata"] = round(
                float(ordered["n_dropped_strata"].mean()), 1
            )
            concept["mean_coverage"] = round(float(ordered["coverage"].mean()), 3)

    # --- σ_PXgivenY (class-conditional covariate) — Webb 2018 eq. 9 ---
    class_conditional: Dict[str, Any] = {}
    if not profiling_class_conditional_magnitudes.empty:
        agg = profiling_class_conditional_magnitudes[
            profiling_class_conditional_magnitudes["scope"] == "__weighted__"
        ].sort_values("window_end_date")
        if not agg.empty:
            class_conditional["sigma_PXgivenY"] = _summarise_magnitude(
                agg["hellinger"], agg["window_end_date"]
            )
            class_conditional["pattern"] = _verdict(
                "class_conditional", "sigma_PXgivenY"
            )
            class_conditional["mean_active_classes"] = round(
                float(agg["n_active_classes"].mean()), 2
            )
            class_conditional["mean_coverage"] = round(
                float(agg["coverage"].mean()), 3
            )
        per_class_rows = profiling_class_conditional_magnitudes[
            profiling_class_conditional_magnitudes["scope"] != "__weighted__"
        ]
        if not per_class_rows.empty:
            per_class_summary = []
            for class_name, group in per_class_rows.groupby("scope"):
                ordered = group.sort_values("window_end_date")
                series = ordered["hellinger"].dropna()
                if series.empty:
                    continue
                block = _summarise_magnitude(series, ordered["window_end_date"])
                block["class"] = str(class_name)
                block["pattern"] = _verdict(
                    "class_conditional", f"sigma_PX|Y={class_name}"
                )
                block["mean_n_ref"] = round(
                    float(ordered["n_ref"].dropna().mean() or 0.0), 1
                )
                block["mean_n_test"] = round(
                    float(ordered["n_test"].dropna().mean() or 0.0), 1
                )
                per_class_summary.append(block)
            if per_class_summary:
                class_conditional["per_class"] = per_class_summary

    # --- Supplementary: legacy per-feature KS/χ² with BH correction ---
    feature_significance: Dict[str, Any] = {}
    if not feat_df.empty:
        features_tested = int(feat_df["feature"].nunique())
        drifted_bh = int(
            feat_df.groupby("feature")["drift_detected_bh"].any().sum()
        )
        feature_significance = {
            "n_features_tested": features_tested,
            "n_drifted_bh_corrected": drifted_bh,
            "drift_ratio_bh_corrected": round(
                drifted_bh / features_tested if features_tested else 0.0, 3
            ),
        }

    # --- Supplementary: composition χ² ---
    composition_section: Dict[str, Any] = {}
    if not profiling_composition_drift_timeline.empty:
        comp_df = profiling_composition_drift_timeline
        comp_cfg = params.get("composition_drift", {}) or {}
        components = list(comp_cfg.get("components", ["Sold", "Inquiry", "PreBid"]))
        composition_section = {
            "n_windows": int(len(comp_df)),
            "n_windows_with_composition_drift": int(
                comp_df.get("drift_detected", pd.Series(dtype=bool)).sum()
            ),
            "components": components,
        }

    # --- Supplementary: PCA-CD embedding drift ---
    embedding_section: Dict[str, Any] = {}
    if not profiling_embedding_drift_timeline.empty:
        emb_df = profiling_embedding_drift_timeline
        embedding_section = {
            "max_change_score": round(float(emb_df["change_score"].max()), 4),
            "drift_detected": bool(emb_df["drift_detected"].any()),
        }
        first = emb_df[emb_df["drift_detected"]]["window_end_date"]
        embedding_section["first_drift_date"] = (
            str(first.min()) if not first.empty else None
        )

    summary: Dict[str, Any] = {
        "drift_profile": {
            "data": data_section,
            "covariate_magnitude": covariate,
            "prior_magnitude": prior,
            "concept_magnitude": concept,
            "class_conditional_magnitude": class_conditional,
            "supplementary": {
                "feature_significance": feature_significance,
                "composition_drift": composition_section,
                "embedding_drift": embedding_section,
            },
        }
    }

    logger.info(
        "Drift profile — σ_PX=%.4f  σ_PY_type=%.4f  σ_PYgivenX=%.4f  σ_PXgivenY=%.4f",
        covariate.get("sigma_PX_mean", {}).get("mean", 0.0),
        prior.get("sigma_PY_type", {}).get("mean", 0.0),
        concept.get("sigma_PYgivenX", {}).get("mean", 0.0),
        class_conditional.get("sigma_PXgivenY", {}).get("mean", 0.0),
    )

    return summary


# ---------------------------------------------------------------------------
# Calibration artefact for the forward drift_detection pipeline
# ---------------------------------------------------------------------------

# Classes excluded from per-class forward detectors. PreBid carries
# ~195 ref / 97 test rows in profiling — too small for meaningful
# per-class STEPD or σ_PXgivenY thresholding. Aggregate signals still
# include PreBid; only the per-class detectors drop it.
_FORWARD_PER_CLASS_EXCLUDE = {"PreBid"}


def _quantiles(series: pd.Series) -> Dict[str, float]:
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return {"p50": 0.0, "p95": 0.0, "p99": 0.0, "mean": 0.0, "std": 0.0, "n": 0}
    return {
        "p50": round(float(s.quantile(0.50)), 6),
        "p95": round(float(s.quantile(0.95)), 6),
        "p99": round(float(s.quantile(0.99)), 6),
        "mean": round(float(s.mean()), 6),
        "std": round(float(s.std(ddof=0)), 6),
        "n": int(s.shape[0]),
    }


def compute_stepd_hr1_null_calibration(
    multirec_val_predictions: pd.DataFrame,
    params: Dict[str, Any],
) -> Dict[str, Any]:
    """Bootstrap the STEPD `|z|` null on HR@1 for Layer 3c (Conde et al. 2022, Eq. 3).

    Produces the ``stepd_hr1_null`` calibration block that the forward
    detector reads at inference time: per-sub-test sorted `|z|` arrays
    under the empirical null + headline quantiles. The forward L3c
    verdict computes empirical p-values from these arrays and applies
    Holm-Bonferroni across the family (Eq. 4) at the configured
    family-wise alpha.

    Configuration lives under ``drift_profiling.stepd_hr1_null:`` with
    defaults that match the paper: ``K_window_auctions = 3`` (matches
    drift_stream's K), ``B = 5000`` (paper Eq. 2 budget for N=3,
    γ=0.01, ᾱ=0.0033), ``min_per_class = 30``, ``seed = 42``.
    """
    cfg = (params.get("stepd_hr1_null", {}) or {})
    if not cfg.get("enabled", True):
        logger.info("stepd_hr1_null bootstrap disabled by config.")
        return {"status": "disabled"}

    block = bootstrap_stepd_hr1_null(
        multirec_val_predictions,
        label_col=str(cfg.get("label_col", "Interaction")),
        score_col=str(cfg.get("score_col", "interaction_logits")),
        class_col=str(cfg.get("class_column", "Interaction Type")),
        classes=tuple(cfg.get("classes", ("Sold", "Inquiry"))),
        indicator_cols_fallback=tuple(
            cfg.get("indicator_cols_fallback", ("Sold", "Inquiry", "PreBid"))
        ),
        K_window_auctions=int(cfg.get("K_window_auctions", 3)),
        B=int(cfg.get("B", 5000)),
        min_per_class=int(cfg.get("min_per_class", 30)),
        seed=int(cfg.get("seed", 42)),
        round_decimals=int(cfg.get("round_decimals", 4)),
    )
    if block.get("status") == "tested":
        logger.info(
            "stepd_hr1_null bootstrap — B=%d, K=%d, aggregate p99|z|=%.3f, "
            "Sold p99|z|=%s, Inquiry status=%s",
            block["B"], block["K_window_auctions"],
            block["aggregate"]["p99_abs_z"],
            block["per_class"]["Sold"].get("p99_abs_z", block["per_class"]["Sold"].get("status")),
            block["per_class"]["Inquiry"].get("status", "tested"),
        )
    else:
        logger.warning("stepd_hr1_null bootstrap status=%s", block.get("status"))
    return block


def compute_drift_calibration(
    profiling_covariate_magnitudes: pd.DataFrame,
    profiling_class_conditional_magnitudes: pd.DataFrame,
    profiling_class_conditional_forward_magnitudes: pd.DataFrame,
    profiling_embedding_drift_timeline: pd.DataFrame,
    profiling_drift_types: pd.DataFrame,
    stepd_hr1_null_calibration: Dict[str, Any],
    params: Dict[str, Any],
) -> Dict[str, Any]:
    """Emit the per-feature / per-class / embedding calibration thresholds
    consumed by the forward ``drift_detection`` pipeline.

    Detection thresholds in the layered framework are *not* fixed
    α-levels — they are profile-derived per-feature historical quantiles,
    gated by the Webb 2016 pattern verdict for that feature. This node
    persists those quantiles so detection runs do not have to re-scan
    the full 28-window history every invocation.

    The output is a JSON document with three top-level sections:

    - ``per_feature``: σ_PX p50/p95/p99/mean/std + Webb pattern per
      feature. Layer-1 of detection picks the alarm threshold from
      (pattern, quantile).
    - ``per_class_pxgiveny``: σ_PXgivenY p50/p95/p99 per class, for
      Sold and Inquiry. PreBid excluded (small-n).
    - ``embedding_pca_cd``: PCA-CD change-score p50/p95/p99 over the
      historical timeline.

    A ``build_metadata`` block carries the window count and the list of
    features with pattern ``abrupt``, which Layer-0 of detection uses
    to decide which categorical vocabularies to hard-fail on (an unseen
    Auction Type category is a max-severity event because Auction Type
    is historically ``abrupt`` with max σ_PX = 1.0).
    """

    def _verdict(scope: str, name: str) -> str:
        if profiling_drift_types.empty:
            return "none"
        match = profiling_drift_types[
            (profiling_drift_types["scope"] == scope)
            & (profiling_drift_types["name"] == name)
        ]
        return str(match["drift_type"].iloc[0]) if not match.empty else "none"

    per_feature: Dict[str, Dict[str, Any]] = {}
    if not profiling_covariate_magnitudes.empty:
        per_feat_rows = profiling_covariate_magnitudes[
            profiling_covariate_magnitudes["feature"] != "__all__"
        ]
        for feature, group in per_feat_rows.groupby("feature"):
            q = _quantiles(group["hellinger"])
            per_feature[str(feature)] = {
                "pattern": _verdict("feature", str(feature)),
                "p50_sigma_PX": q["p50"],
                "p95_sigma_PX": q["p95"],
                "p99_sigma_PX": q["p99"],
                "mean_sigma_PX": q["mean"],
                "std_sigma_PX": q["std"],
                "n_windows": q["n"],
            }

    covariate_aggregate: Dict[str, Any] = {}
    if not profiling_covariate_magnitudes.empty:
        agg = profiling_covariate_magnitudes[
            profiling_covariate_magnitudes["feature"] == "__all__"
        ]
        if not agg.empty:
            q = _quantiles(agg["hellinger"])
            covariate_aggregate = {
                "pattern": _verdict("covariate_agg", "sigma_PX_mean"),
                "p50_sigma_PX_mean": q["p50"],
                "p95_sigma_PX_mean": q["p95"],
                "p99_sigma_PX_mean": q["p99"],
                "n_windows": q["n"],
            }

    # σ_PXgivenY calibration uses the **forward-detection geometry**
    # (trailing N-date ref vs single K-auction test window) so the p95
    # is a valid alarm threshold for drift_stream. The descriptive
    # window-vs-window magnitudes are retained as `_descriptive` so the
    # profiling notebook can still report mean/p95 of that lens.
    per_class_pxgiveny: Dict[str, Dict[str, Any]] = {}
    fwd_source = profiling_class_conditional_forward_magnitudes
    use_forward = fwd_source is not None and not fwd_source.empty
    if use_forward:
        fwd_per_class_rows = fwd_source[fwd_source["scope"] != "__weighted__"]
        # Only count auction positions where the class was active
        # (sufficient n in both ref and test); inactive positions emit
        # NaN which would otherwise drag the quantiles toward 0.
        if "active" in fwd_per_class_rows.columns:
            fwd_per_class_rows = fwd_per_class_rows[fwd_per_class_rows["active"] == True]  # noqa: E712
        for class_name, group in fwd_per_class_rows.groupby("scope"):
            if str(class_name) in _FORWARD_PER_CLASS_EXCLUDE:
                continue
            q = _quantiles(group["hellinger"])
            per_class_pxgiveny[str(class_name)] = {
                "pattern": _verdict(
                    "class_conditional", f"sigma_PX|Y={class_name}"
                ),
                "p50": q["p50"],
                "p95": q["p95"],
                "p99": q["p99"],
                "mean": q["mean"],
                "std": q["std"],
                "n_windows": q["n"],
                "calibration_geometry": "forward",
            }
    elif not profiling_class_conditional_magnitudes.empty:
        # Fallback: descriptive geometry. Kept for backward compatibility
        # if the forward-magnitudes parquet is missing.
        per_class_rows = profiling_class_conditional_magnitudes[
            profiling_class_conditional_magnitudes["scope"] != "__weighted__"
        ]
        for class_name, group in per_class_rows.groupby("scope"):
            if str(class_name) in _FORWARD_PER_CLASS_EXCLUDE:
                continue
            q = _quantiles(group["hellinger"])
            per_class_pxgiveny[str(class_name)] = {
                "pattern": _verdict(
                    "class_conditional", f"sigma_PX|Y={class_name}"
                ),
                "p50": q["p50"],
                "p95": q["p95"],
                "p99": q["p99"],
                "mean": q["mean"],
                "std": q["std"],
                "n_windows": q["n"],
                "calibration_geometry": "descriptive_fallback",
            }

    embedding_pca_cd: Dict[str, Any] = {}
    if (
        not profiling_embedding_drift_timeline.empty
        and "change_score" in profiling_embedding_drift_timeline.columns
    ):
        q = _quantiles(profiling_embedding_drift_timeline["change_score"])
        embedding_pca_cd = {
            "p50_change_score": q["p50"],
            "p95_change_score": q["p95"],
            "p99_change_score": q["p99"],
            "mean_change_score": q["mean"],
            "std_change_score": q["std"],
            "n_windows": q["n"],
        }

    abrupt_features = sorted(
        feature
        for feature, info in per_feature.items()
        if info["pattern"] == "abrupt"
    )
    recurring_features = sorted(
        feature
        for feature, info in per_feature.items()
        if info["pattern"] == "recurring"
    )

    n_window_positions = 0
    if not profiling_covariate_magnitudes.empty and (
        "window_end_date" in profiling_covariate_magnitudes.columns
    ):
        n_window_positions = int(
            profiling_covariate_magnitudes["window_end_date"].nunique()
        )

    calibration: Dict[str, Any] = {
        "per_feature": per_feature,
        "covariate_aggregate": covariate_aggregate,
        "per_class_pxgiveny": per_class_pxgiveny,
        "embedding_pca_cd": embedding_pca_cd,
        "stepd_hr1_null": stepd_hr1_null_calibration or {"status": "missing"},
        "build_metadata": {
            "n_window_positions": n_window_positions,
            "abrupt_features": abrupt_features,
            "recurring_features": recurring_features,
            "per_class_excluded": sorted(_FORWARD_PER_CLASS_EXCLUDE),
            "webb_params": dict(params.get("webb", {}) or {}),
        },
    }

    logger.info(
        "Drift calibration — %d features (abrupt=%d, recurring=%d), "
        "%d classes tracked (excluded: %s), embedding p95=%.3f",
        len(per_feature),
        len(abrupt_features),
        len(recurring_features),
        len(per_class_pxgiveny),
        ", ".join(sorted(_FORWARD_PER_CLASS_EXCLUDE)) or "-",
        embedding_pca_cd.get("p95_change_score", 0.0),
    )

    return calibration
