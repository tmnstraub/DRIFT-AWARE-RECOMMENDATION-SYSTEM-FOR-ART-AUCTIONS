"""Nodes for the production-realistic auction-by-auction drift detector.

The pipeline has three nodes:

- :func:`load_reference_cohort` — builds the frozen reference state
  once per run from ``multirec_val_predictions``, the cleaned val
  frame, and ``feature_drift_calibration``.
- :func:`iterate_auctions` — pure-python loop over
  ``fresh_auction_stream`` that runs the layered detector per auction
  and accumulates state in-memory.
- :func:`summarise_stream` — writes the per-auction verdict timeline
  and a consolidated run summary.

All layer primitives are imported from
``pipeline_ar.utils.drift_detection`` and ``utils.drift_profiling`` —
this module only orchestrates them.
"""

from __future__ import annotations

import json
import logging
from collections import deque
from typing import Any, Deque, Dict, List, Mapping, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from pipeline_ar.utils.drift_detection import (
    bootstrap_jsd_null,
    compute_roc_validation,
    compute_validation_curve,
    decide_layer1_verdict,
    decide_overall_verdict,
    feature_calibration_verdict,
    load_feature_calibration,
    mic_time_correlation,
    per_class_sigma_pxgiveny,
    per_class_stepd,
    per_feature_sigma_px,
    schema_vocabulary_guard,
    score_distribution_jsd,
    stepd_two_proportion,
    stratified_score_jsd,
    train_explanation_gbdt,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Feature-column resolution (copied from drift_detection.nodes; pure helper)
# ---------------------------------------------------------------------------


def _resolve_feature_columns(
    ref_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_metadata: Mapping[str, Any] | None,
    params: Mapping[str, Any],
) -> tuple[list[str], list[str]]:
    """Decide numeric / categorical columns to test (intersection of both
    frames, minus label/date/exclude). Same semantics as the helper used
    in the legacy drift_detection pipeline."""

    features_cfg = params.get("features", {}) or {}
    explicit_numeric = features_cfg.get("numeric", "__AUTO__")
    explicit_cat = features_cfg.get("categorical", "__AUTO__")

    if isinstance(explicit_numeric, list) and isinstance(explicit_cat, list):
        return (
            [c for c in explicit_numeric if c in ref_df.columns and c in test_df.columns],
            [c for c in explicit_cat if c in ref_df.columns and c in test_df.columns],
        )

    candidate_cols: list[str] = []
    if feature_metadata:
        for key in ("user_feature_columns", "item_feature_columns", "global_feature_columns"):
            cols = feature_metadata.get(key) or []
            for c in cols:
                if c not in candidate_cols:
                    candidate_cols.append(c)
    intersect = [c for c in candidate_cols if c in ref_df.columns and c in test_df.columns]
    if not intersect:
        if candidate_cols:
            # Metadata was provided but none of its columns are in the
            # frames — log loudly and refuse to silently fall back to
            # every column (that would re-introduce raw cleaned columns,
            # logits, etc. into the drift test).
            logger.warning(
                "_resolve_feature_columns: feature_metadata listed %d columns but "
                "none are present in the supplied frames — returning empty.",
                len(candidate_cols),
            )
            return [], []
        candidate_cols = list(ref_df.columns)

    forced_cat: set[str] = set(explicit_cat) if isinstance(explicit_cat, list) else set()
    label_col = params.get("label_column")
    date_col = params.get("date_column")
    exclude_cols = params.get("exclude_columns") or []
    exclude_prefixes = tuple(params.get("exclude_column_prefixes") or [])
    skip = {label_col, date_col, None, *exclude_cols}

    numeric_cols: list[str] = []
    cat_cols: list[str] = []
    for col in candidate_cols:
        if col in skip or col not in ref_df.columns or col not in test_df.columns:
            continue
        if exclude_prefixes and col.startswith(exclude_prefixes):
            continue
        if col in forced_cat:
            cat_cols.append(col)
        elif pd.api.types.is_numeric_dtype(ref_df[col]) and pd.api.types.is_numeric_dtype(test_df[col]):
            numeric_cols.append(col)
        else:
            cat_cols.append(col)
    return numeric_cols, cat_cols


def partition_fresh_by_auction(
    fresh_cleaned: pd.DataFrame,
    multirec_fresh_predictions: pd.DataFrame,
    params: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Split the fresh batch into per-auction chunks in chronological
    order. Head node of the ``drift_stream`` pipeline.

    Each element of the returned list is::

        {
            "auction_id": int,
            "auction_date": str,
            "n_lots": int,
            "n_scored": int,
            "cleaned": <DataFrame subset of fresh_cleaned>,
            "scored":  <DataFrame subset of multirec_fresh_predictions>,
        }

    Sorted by ``Auction Date`` ascending (ties broken by ``Auction ID``)
    — matching production arrival order.
    """
    auction_col = "Auction ID"
    date_col = (params or {}).get("date_column", "Auction Date")

    if auction_col not in fresh_cleaned.columns:
        raise ValueError(
            f"partition_fresh_by_auction: required column {auction_col!r} "
            f"missing from fresh_cleaned."
        )
    if auction_col not in multirec_fresh_predictions.columns:
        raise ValueError(
            f"partition_fresh_by_auction: required column {auction_col!r} "
            f"missing from multirec_fresh_predictions."
        )

    auction_dates = (
        fresh_cleaned[[auction_col, date_col]]
        .dropna()
        .drop_duplicates(auction_col)
        .set_index(auction_col)[date_col]
    )
    ordered = (
        auction_dates.reset_index()
        .sort_values([date_col, auction_col], kind="mergesort")
    )

    stream: List[Dict[str, Any]] = []
    for _, row in ordered.iterrows():
        aid = row[auction_col]
        adate = row[date_col]
        cleaned_subset = fresh_cleaned[fresh_cleaned[auction_col] == aid].reset_index(drop=True)
        scored_subset = multirec_fresh_predictions[
            multirec_fresh_predictions[auction_col] == aid
        ].reset_index(drop=True)
        if cleaned_subset.empty and scored_subset.empty:
            continue
        stream.append(
            {
                "auction_id": int(aid) if pd.notna(aid) else None,
                "auction_date": str(adate),
                "n_lots": int(len(cleaned_subset)),
                "n_scored": int(len(scored_subset)),
                "cleaned": cleaned_subset,
                "scored": scored_subset,
            }
        )

    logger.info(
        "partition_fresh_by_auction: emitted %d auctions; date range %s → %s.",
        len(stream),
        stream[0]["auction_date"] if stream else "n/a",
        stream[-1]["auction_date"] if stream else "n/a",
    )
    return stream


def _per_group_hr1(
    df: pd.DataFrame,
    label_col: str,
    score_col: str,
) -> Tuple[pd.Series, pd.Series]:
    """Return (per_group_hit, is_pos) indexed/aligned to ``df``.

    A (Customer, Auction) group "hits" iff its positive row's score is
    tied for or above the group max — equivalent to the positive being
    in the top-1 ranked position. Used as the ranking-aware Layer-3
    metric (previous threshold-based error rate was misleading on the
    imbalanced 1+99 eval; see docs/stream_exploration.md §4.9).
    """
    gb = df.groupby(["Customer ID", "Auction ID"], sort=False)
    per_group_max = gb[score_col].transform("max")
    is_pos = pd.to_numeric(df[label_col], errors="coerce").fillna(0) > 0
    positive_at_top = (df[score_col] >= per_group_max) & is_pos
    per_group_hit = positive_at_top.groupby(
        [df["Customer ID"], df["Auction ID"]], sort=False
    ).any()
    return per_group_hit, is_pos


def _per_class_hr1(
    df: pd.DataFrame,
    per_group_hit: pd.Series,
    is_pos: pd.Series,
    class_col: str,
    classes: List[str],
) -> Dict[str, Dict[str, int]]:
    """Aggregate per-group HR@1 hits by the positive row's class."""
    pos_class_per_group = (
        df.loc[is_pos, [class_col, "Customer ID", "Auction ID"]]
        .drop_duplicates(["Customer ID", "Auction ID"])
        .set_index(["Customer ID", "Auction ID"])[class_col]
        .astype(str)
    )
    out: Dict[str, Dict[str, int]] = {}
    for cls in classes:
        cls_groups = pos_class_per_group[pos_class_per_group == str(cls)].index
        if len(cls_groups) == 0:
            continue
        cls_hits = per_group_hit.reindex(cls_groups, fill_value=False)
        out[cls] = {"n": int(len(cls_hits)), "hits": int(cls_hits.sum())}
    return out


def _per_row_loss(
    df: pd.DataFrame,
    label_col: str,
    score_col: str = "interaction_probs",
) -> np.ndarray:
    """Binary cross-entropy per row, robust to logits vs probs."""
    if score_col not in df.columns:
        if "interaction_logits" in df.columns:
            score_col = "interaction_logits"
        else:
            return np.zeros(len(df), dtype=float)
    raw = df[score_col].astype(float).to_numpy()
    if score_col == "interaction_logits" or (raw.size and (raw.min() < 0.0 or raw.max() > 1.0)):
        probs = 1.0 / (1.0 + np.exp(-raw))
    else:
        probs = raw
    eps = 1e-7
    probs = np.clip(probs, eps, 1.0 - eps)
    labels = (pd.to_numeric(df[label_col], errors="coerce").fillna(0).to_numpy() > 0).astype(float)
    return -(labels * np.log(probs) + (1.0 - labels) * np.log(1.0 - probs))


# ---------------------------------------------------------------------------
# Node: load_reference_cohort
# ---------------------------------------------------------------------------


def load_reference_cohort(
    multirec_val_predictions: pd.DataFrame,
    val: pd.DataFrame,
    feature_drift_calibration: Mapping[str, Any],
    feature_metadata: Mapping[str, Any] | None,
    params: Dict[str, Any],
    multirec_params: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    """Build the frozen reference state once per run.

    The reference is the train-only MultiRec's scored predictions on
    val (leak-free — val was not in training). The cleaned val frame
    provides the reference structured-feature distribution used by
    Layer-1a (σ_PX) and Layer-1c (σ_PXgivenY). The calibration JSON
    supplies the per-feature historical p95/p99 thresholds.

    Returns a dict the orchestrator can read repeatedly without
    re-loading IO.
    """

    cal = load_feature_calibration(feature_drift_calibration)
    label_col = params.get("label_column", "Interaction")
    score_col = params.get("score_column", "interaction_probs")
    bin_method = str((params.get("score_signal", {}) or {}).get("bin_method", "quantile"))
    bins = int((params.get("score_signal", {}) or {}).get("bins", 50))
    bootstrap_n = int((params.get("score_signal", {}) or {}).get("bootstrap_n", 200))
    bootstrap_seed = int((params.get("score_signal", {}) or {}).get("bootstrap_seed", 1729))
    stepd_threshold = float((params.get("stepd", {}) or {}).get("threshold", 0.5))

    # Resolve feature columns from MultiRec's scored frame. Scope =
    # feature_metadata (engineered user_*/global_* outputs) ∪
    # multirec.user_base_columns + item_base_columns (raw inputs
    # MultiRec passes through as-is — City, Country, Portal, Auction
    # Type, Category, Number of Pieces, Lower/Upper Estimate Price).
    # text_emb_* embeddings stay excluded via
    # params.exclude_column_prefixes and are handled by L1b PCA-CD.
    # Matches the drift_profiling scope so calibration JSON keys align
    # exactly with what the detector tests.
    mr_params = multirec_params or {}
    extended_metadata = dict(feature_metadata or {})
    user_extra = list(mr_params.get("user_base_columns", []) or [])
    item_extra = list(mr_params.get("item_base_columns", []) or [])
    if user_extra:
        existing_user = list(extended_metadata.get("user_feature_columns", []) or [])
        extended_metadata["user_feature_columns"] = list(dict.fromkeys(existing_user + user_extra))
    if item_extra:
        existing_item = list(extended_metadata.get("item_feature_columns", []) or [])
        extended_metadata["item_feature_columns"] = list(dict.fromkeys(existing_item + item_extra))

    numeric_cols, cat_cols = _resolve_feature_columns(
        multirec_val_predictions, multirec_val_predictions, extended_metadata, params,
    )
    logger.info(
        "load_reference_cohort: %d numeric + %d categorical features in scope "
        "(includes %d MultiRec raw base inputs).",
        len(numeric_cols), len(cat_cols), len(user_extra) + len(item_extra),
    )

    # SAMM bootstrap null on the reference score distribution.
    ref_scores = multirec_val_predictions[score_col].dropna() if score_col in multirec_val_predictions.columns else pd.Series(dtype=float)
    sample_size = max(50, min(len(ref_scores) // 2, 5000))
    bootstrap_null = bootstrap_jsd_null(
        ref_scores,
        sample_size=sample_size,
        n_bootstrap=bootstrap_n,
        bins=bins,
        bin_method=bin_method,
        seed=bootstrap_seed,
    ) if not ref_scores.empty else {"p95": float("nan"), "p99": float("nan"), "n_bootstrap": 0}

    ref_hr1_hits = 0
    ref_hr1_total = 0
    required_cols = {score_col, label_col, "Customer ID", "Auction ID"}
    if required_cols.issubset(multirec_val_predictions.columns):
        per_group_hit, _ = _per_group_hr1(multirec_val_predictions, label_col, score_col)
        ref_hr1_hits = int(per_group_hit.sum())
        ref_hr1_total = int(len(per_group_hit))

    logger.info(
        "load_reference_cohort: SAMM bootstrap p95=%.4f (n=%d); "
        "STEPD ref HR@1=%.4f (%d/%d groups).",
        bootstrap_null.get("p95", float("nan")), bootstrap_null.get("n_bootstrap", 0),
        ref_hr1_hits / max(ref_hr1_total, 1), ref_hr1_hits, ref_hr1_total,
    )

    # L3b (σ_PXgivenY) operates on the *raw* cleaned frame, not the
    # scored candidate frame: the candidate frame collapses each
    # (Customer, Auction) group to a single positive row and biases
    # which class wins (Sold dominates), shrinking Inquiry positives
    # from ~6.7k → 11 and making per-class Hellinger uncomputable. The
    # raw frame preserves the true class balance and matches the
    # feature space used by profiling to compute the calibration p95.
    label_cols_for_raw = {label_col, "Interaction", "Sold", "Inquiry", "PreBid"}
    id_excludes = {"Auction ID", "Item ID", "Customer ID", "Auction Date",
                    "Short Description (EN)", "Short Description (DE)", "OZL"}
    raw_excludes = label_cols_for_raw | id_excludes
    raw_numeric_cols: List[str] = []
    raw_categorical_cols: List[str] = []
    for col in val.columns:
        if col in raw_excludes:
            continue
        if pd.api.types.is_numeric_dtype(val[col]) and not pd.api.types.is_bool_dtype(val[col]):
            raw_numeric_cols.append(col)
        else:
            raw_categorical_cols.append(col)

    # Trailing-N-date ref window for L3b — matches profiling's
    # ref_window_dates geometry so the calibration p95 threshold is
    # valid. Comparing full val (months of data) against a 3-auction
    # fresh window introduces small-sample bias (val-vs-subset-of-val
    # already produces Hellinger ~0.22 for Sold — essentially at the
    # 0.244 p95). Slicing val to the same window size eliminates that.
    l3b_cfg = params.get("layer3_conditional", {}) or {}
    ref_window_dates = int(l3b_cfg.get("ref_window_dates", 8))
    date_col = params.get("date_column", "Auction Date")
    if date_col in val.columns and ref_window_dates > 0:
        val_dates_sorted = sorted(pd.to_datetime(val[date_col]).dt.normalize().unique())
        trailing_dates = set(val_dates_sorted[-ref_window_dates:])
        val_dt_norm = pd.to_datetime(val[date_col]).dt.normalize()
        ref_raw_l3b = val.loc[val_dt_norm.isin(trailing_dates)].copy()
        logger.info(
            "load_reference_cohort: L3b ref window = trailing %d dates of val "
            "→ %d rows (Sold=%d, Inquiry=%d, PreBid=%d).",
            ref_window_dates,
            len(ref_raw_l3b),
            int(ref_raw_l3b.get("Sold", pd.Series(dtype=bool)).sum()),
            int(ref_raw_l3b.get("Inquiry", pd.Series(dtype=bool)).sum()),
            int(ref_raw_l3b.get("PreBid", pd.Series(dtype=bool)).sum()),
        )
    else:
        ref_raw_l3b = val
        logger.warning(
            "load_reference_cohort: date column %r missing — L3b falls back "
            "to full val ref (geometry-mismatched against calibration p95).",
            date_col,
        )

    return {
        "calibration": cal,
        "feature_metadata": dict(feature_metadata) if feature_metadata else {},
        "params": dict(params),
        "numeric_cols": numeric_cols,
        "categorical_cols": cat_cols,
        # Raw-frame feature columns used by L3b only — see comment above.
        "raw_numeric_cols": raw_numeric_cols,
        "raw_categorical_cols": raw_categorical_cols,
        # Trailing N-date window of val used as the L3b reference, to
        # match profiling's window-vs-window geometry.
        "ref_raw_l3b": ref_raw_l3b,
        # Reference for L1/L3-data-side tests is the scored frame, which
        # carries MultiRec's engineered feature set. The raw cleaned val
        # frame is kept for Layer 0 schema vocabulary checks only.
        "ref_cleaned": multirec_val_predictions,
        "ref_raw_cleaned": val,
        "ref_scored": multirec_val_predictions,
        "ref_scores": ref_scores,
        "bootstrap_null": bootstrap_null,
        # Ranking-aware HR@1 baseline (current Layer-3 metric).
        "ref_hr1": (ref_hr1_hits / ref_hr1_total) if ref_hr1_total else float("nan"),
        "ref_hr1_hits": ref_hr1_hits,
        "ref_hr1_total": ref_hr1_total,
        # Threshold-based error-rate baseline (kept for backward
        # compatibility / dashboards; not used by the alarm).
        "ref_error_rate": float("nan"),
        "label_col": label_col,
        "score_col": score_col,
    }


# ---------------------------------------------------------------------------
# Node: iterate_auctions (orchestrator)
# ---------------------------------------------------------------------------


def _run_layer0(ref: Dict[str, Any], cleaned: pd.DataFrame, params: Mapping[str, Any]) -> Dict[str, Any]:
    cal = ref["calibration"]
    abrupt = list(cal.get("build_metadata", {}).get("abrupt_features", []))
    layer0_cfg = params.get("layer0", {}) or {}
    extra = list(layer0_cfg.get("extra_primary_features", []) or [])
    excluded = set(layer0_cfg.get("exclude_features", []) or [])
    primary = sorted(set(abrupt + extra) - excluded)
    # Layer 0 stays on the raw cleaned frame — primary features here are
    # the *raw* abrupt-pattern categoricals (e.g. Category, City) for
    # unseen-value detection, not the engineered MultiRec features.
    ref_for_schema = ref.get("ref_raw_cleaned", ref["ref_cleaned"])
    out = schema_vocabulary_guard(
        ref_for_schema, cleaned,
        primary_features=primary,
        min_rows=int(layer0_cfg.get("min_rows", 1)),
    )
    out["primary_features_checked"] = primary
    # Surface the total number of newly seen categorical values across all
    # primary features — the heatmap renders this number directly so the
    # operator sees scope at a glance ("warn (3)") rather than just on/off.
    unseen = out.get("unseen_categories") or {}
    out["n_unseen_values"] = int(sum(len(v) for v in unseen.values()))
    # In streaming context unseen categories are *informational* — they
    # don't block downstream layers (we want to see how the rest of the
    # stack reacts). Surfaced as `warning` if present.
    if not out["ok"] and unseen:
        out["warning"] = out.get("reason")
        out["reason"] = None
        out["ok"] = True
    return out


def _run_layer1a_window(
    ref: Dict[str, Any],
    window_cleaned: pd.DataFrame,
    params: Mapping[str, Any],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Per-feature σ_PX on the sliding K-auction window."""
    cal = ref["calibration"]
    n_bins = int((params.get("webb", {}) or {}).get("n_bins", 5))
    layer1_cfg = params.get("layer1", {}) or {}
    seasonal_k = float(layer1_cfg.get("seasonal_k", 2.0))
    fallback_threshold = float(layer1_cfg.get("fallback_threshold", 0.10))

    sigma_df = per_feature_sigma_px(
        ref_df=ref["ref_cleaned"],
        test_df=window_cleaned,
        numeric_cols=ref["numeric_cols"],
        categorical_cols=ref["categorical_cols"],
        n_bins=n_bins,
    )
    rows: List[Dict[str, Any]] = []
    for _, srow in sigma_df.iterrows():
        feature = str(srow.get("feature"))
        sigma = float(srow.get("hellinger", 0.0) or 0.0)
        verdict = feature_calibration_verdict(
            feature, sigma, cal,
            seasonal_k=seasonal_k,
            fallback_threshold=fallback_threshold,
        )
        rows.append({
            "feature": feature,
            "kind": str(srow.get("kind", "")),
            "sigma_PX": sigma,
            "pattern": verdict["pattern"],
            "threshold": verdict["threshold"],
            "alarm": verdict["alarm"],
        })
    report = pd.DataFrame(rows)
    summary = {
        "n_features_tested": int(len(report)),
        "n_alarms": int(report.get("alarm", pd.Series(dtype=bool)).sum()),
        "n_abrupt_alarms": int(
            ((report.get("alarm", False)) & (report.get("pattern") == "abrupt")).sum()
        ),
    }
    return report, summary


def _run_layer1b_window(
    ref: Dict[str, Any],
    window_cleaned: pd.DataFrame,
    params: Mapping[str, Any],
) -> Dict[str, Any]:
    """Forward PCA-CD on text embeddings over the sliding window."""
    cal = ref["calibration"]
    emb_cal = cal.get("embedding_pca_cd", {}) or {}
    threshold = emb_cal.get("p95_change_score")
    layer1_cfg = params.get("layer1", {}) or {}
    embedding_prefix = str(layer1_cfg.get("embedding_col_prefix", "text_emb_"))
    n_components = int(layer1_cfg.get("pca_cd_components", 20))

    emb_cols = [c for c in ref["ref_cleaned"].columns if c.startswith(embedding_prefix)]
    emb_cols = [c for c in emb_cols if c in window_cleaned.columns]
    if not emb_cols:
        return {"change_score": None, "threshold": threshold, "alarm": False, "reason": "no_embedding_columns"}

    ref_arr = ref["ref_cleaned"][emb_cols].dropna().to_numpy(dtype=float)
    test_arr = window_cleaned[emb_cols].dropna().to_numpy(dtype=float)
    if ref_arr.shape[0] < n_components + 1 or test_arr.shape[0] < n_components + 1:
        return {"change_score": None, "threshold": threshold, "alarm": False, "reason": "insufficient_rows_for_pca"}

    from sklearn.decomposition import PCA
    n_comp = min(n_components, ref_arr.shape[1], ref_arr.shape[0] - 1)
    pca = PCA(n_components=n_comp, random_state=0)
    pca.fit(ref_arr)
    test_proj = pca.transform(test_arr)
    ref_proj = pca.transform(ref_arr)
    ks_stats = [float(stats.ks_2samp(ref_proj[:, i], test_proj[:, i]).statistic) for i in range(n_comp)]
    change_score = float(np.sum(ks_stats))
    alarm = bool(threshold is not None and change_score >= float(threshold))
    return {
        "change_score": change_score,
        "threshold": threshold,
        "alarm": alarm,
        "n_components": int(n_comp),
        "reason": None,
    }


def _run_layer1c_per_auction(
    ref: Dict[str, Any],
    cleaned: pd.DataFrame,
    params: Mapping[str, Any],
    *,
    use_raw: bool = False,
) -> Dict[str, Any]:
    """Per-class σ_PXgivenY on a single auction (Sold + Inquiry only).

    When ``use_raw=True`` the reference is the raw cleaned val frame and
    feature columns are the raw set (matching how profiling computed the
    calibration p95). Default ``use_raw=False`` keeps the legacy scored-
    frame path for backward compatibility.
    """
    cal = ref["calibration"]
    per_class_cal = cal.get("per_class_pxgiveny", {}) or {}
    layer1_cfg = params.get("layer1", {}) or {}
    classes = list(layer1_cfg.get("pxgiveny_classes", list(per_class_cal.keys())))
    class_col = str(layer1_cfg.get("class_column", "Interaction Type"))
    n_bins = int((params.get("webb", {}) or {}).get("n_bins", 5))
    min_class_n = int((params.get("webb", {}) or {}).get("min_class_n", 30))

    if use_raw:
        # Prefer the trailing-N-date ref window built in
        # load_reference_cohort (geometry-matched to profiling). Fall
        # back to the full raw val if the windowed ref is unavailable.
        ref_frame = ref.get("ref_raw_l3b", ref["ref_raw_cleaned"])
        numeric_cols = ref.get("raw_numeric_cols", ref["numeric_cols"])
        categorical_cols = ref.get("raw_categorical_cols", ref["categorical_cols"])
    else:
        ref_frame = ref["ref_cleaned"]
        numeric_cols = ref["numeric_cols"]
        categorical_cols = ref["categorical_cols"]

    # Indicator-column fallback (training frames carry binary Sold/Inquiry/PreBid).
    have_class_col = class_col in ref_frame.columns and class_col in cleaned.columns
    have_indicators = all(cls in ref_frame.columns and cls in cleaned.columns for cls in classes)
    if not have_class_col and not have_indicators:
        return {
            "active": False,
            "per_class": {},
            "alarm_classes": [],
            "reason": f"class_column_missing: {class_col} and indicators {classes}",
        }

    sigma_df = per_class_sigma_pxgiveny(
        ref_df=ref_frame,
        test_df=cleaned,
        class_col=class_col,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        classes=classes,
        n_bins=n_bins,
        min_class_n=min_class_n,
    )
    per_class: Dict[str, Dict[str, Any]] = {}
    alarms: List[str] = []
    for _, row in sigma_df.iterrows():
        cls = str(row.get("scope"))
        sigma = float(row.get("hellinger", 0.0) or 0.0)
        cal_info = per_class_cal.get(cls, {})
        p95 = float(cal_info.get("p95", 0.10))
        alarm = bool(row.get("active", False) and sigma >= p95)
        per_class[cls] = {
            "sigma_PXgivenY": sigma,
            "threshold_p95": p95,
            "alarm": alarm,
            "active": bool(row.get("active", False)),
            "n_ref": int(row.get("n_ref", 0) or 0),
            "n_test": int(row.get("n_test", 0) or 0),
        }
        if alarm:
            alarms.append(cls)
    return {"active": True, "per_class": per_class, "alarm_classes": alarms, "reason": None}


def _run_layer3_class_window(
    ref: Dict[str, Any],
    cleaned: pd.DataFrame,
    params: Mapping[str, Any],
) -> Dict[str, Any]:
    """σ_P(Y): multinomial Hellinger on Interaction Type shares.

    Compared to the reference cohort, this measures prior drift —
    Webb 2018's σ_PY. Combined with σ_P(X|Y) (L3b), this closes the
    Bayes triangle so we can distinguish *real concept drift*
    (σ_PXgivenY shifts, σ_PY stable → P(Y\\|X) must move) from a pure
    prior shift (σ_PY shifts, σ_PXgivenY stable → P(Y\\|X) may still be
    stable, the shift is just in label frequency).

    Window-gated (K=3) to match the cohort scale of L3b — single-
    auction multinomial estimates on PreBid (~5% × ~100 = ~5 rows)
    are too noisy.
    """
    from pipeline_ar.utils.drift_profiling import hellinger_categorical

    sig_cfg = params.get("score_signal", {}) or {}
    classes = list(sig_cfg.get("class_share_classes", ["Sold", "Inquiry", "PreBid"]))
    threshold = float(sig_cfg.get("class_alarm_threshold", 0.10))
    class_col = str(sig_cfg.get("class_column", "Interaction Type"))

    ref_df = ref["ref_cleaned"]

    def _shares(df: pd.DataFrame) -> Dict[str, float] | None:
        # Prefer string class column, fall back to one-hot indicators.
        if class_col in df.columns:
            vals = df[class_col].astype(str)
            return {c: float((vals == c).mean()) for c in classes} if len(vals) else None
        if all(c in df.columns for c in classes):
            n = max(len(df), 1)
            return {c: float(df[c].astype(float).sum() / n) for c in classes}
        return None

    ref_shares = _shares(ref_df)
    test_shares = _shares(cleaned)
    if ref_shares is None or test_shares is None:
        return {
            "signal": None, "threshold": threshold, "alarm": False,
            "status": "incomplete", "ref_shares": {}, "test_shares": {},
            "reason": f"class_column_or_indicators_missing: {class_col} / {classes}",
        }
    h = float(hellinger_categorical(
        [ref_shares[c] for c in classes],
        [test_shares[c] for c in classes],
    ))
    return {
        "signal": h,
        "threshold": threshold,
        "alarm": bool(h >= threshold),
        "status": "tested",
        "ref_shares": ref_shares,
        "test_shares": test_shares,
        "reason": None,
    }


def _run_layer2_per_auction(
    ref: Dict[str, Any],
    scored: pd.DataFrame,
    params: Mapping[str, Any],
) -> Dict[str, Any]:
    """SAMM JSD (aggregate + per-class) for a single auction vs a
    **size-matched** bootstrap-null threshold.

    Why size-matched? The bootstrap-null in `load_reference_cohort` is
    computed once at a fixed `sample_size` (default 5000). Per-auction
    test cohorts vary widely in size (28 to 28k rows in the current
    stream). JSD-under-no-drift is sample-size-dependent: smaller
    samples produce larger null JSDs because of bin-mass noise. So the
    fixed-size null over-alarms on small cohorts (e.g. auction with
    n=28 falsely fires when its true size-matched p95 is 0.67) and
    under-alarms on large ones. The fix: compute a null with
    `sample_size = n_test` each time, so the threshold tracks the
    actual test geometry. The cost is ~50 bootstrap iterations per
    auction = a few hundred ms.
    """
    score_col = ref["score_col"]
    sig_cfg = params.get("score_signal", {}) or {}
    bins = int(sig_cfg.get("bins", 50))
    bin_method = str(sig_cfg.get("bin_method", "quantile"))
    bootstrap_n = int(sig_cfg.get("per_auction_bootstrap_n", 50))
    bootstrap_seed = int(sig_cfg.get("bootstrap_seed", 1729))
    class_col = str(sig_cfg.get("class_column", "Interaction Type"))
    stratify_classes = list(sig_cfg.get("stratify_classes", ["Sold", "Inquiry"]))
    # Below this many test rows the size-matched bootstrap-null p95 is
    # so loose that even a JSD of ~0.5 fails to alarm — reporting that
    # as "clean" is misleading. We surface it as `underpowered` so the
    # timeline distinguishes "no drift" from "couldn't tell".
    min_samples_for_alarm = int(sig_cfg.get("min_samples_for_alarm", 100))

    fallback_threshold = ref["bootstrap_null"].get("p95")
    if score_col not in scored.columns or ref["ref_scores"].empty:
        return {"signal": None, "threshold": fallback_threshold, "alarm": False, "status": "incomplete", "per_class": {}, "alarm_classes": []}
    test_scores = scored[score_col].dropna()
    if test_scores.empty:
        return {"signal": None, "threshold": fallback_threshold, "alarm": False, "status": "incomplete", "per_class": {}, "alarm_classes": []}

    # Size-matched bootstrap null for this auction.
    n_test = int(len(test_scores))
    sized_null = bootstrap_jsd_null(
        ref["ref_scores"],
        sample_size=n_test,
        n_bootstrap=bootstrap_n,
        bins=bins,
        bin_method=bin_method,
        seed=bootstrap_seed,
    )
    threshold = sized_null.get("p95")

    signal = score_distribution_jsd(ref["ref_scores"], test_scores, bins=bins, bin_method=bin_method)
    underpowered = n_test < min_samples_for_alarm
    alarm = (not underpowered) and bool(
        np.isfinite(signal) and threshold is not None and np.isfinite(threshold) and signal > threshold
    )
    status = "incomplete" if underpowered else "tested"

    per_class: Dict[str, Dict[str, Any]] = {}
    alarm_classes: List[str] = []
    if class_col in ref["ref_scored"].columns and class_col in scored.columns:
        per_class_jsd = stratified_score_jsd(
            ref_df=ref["ref_scored"], test_df=scored,
            score_col=score_col, class_col=class_col,
            classes=stratify_classes, bins=bins, bin_method=bin_method,
        )
        for cls, jsd in per_class_jsd.items():
            # Per-class null is also size-matched (use this class's
            # fresh-cohort size as sample_size against ref's full pool).
            cls_n = int((scored[class_col].astype(str) == str(cls)).sum())
            if cls_n > 1:
                cls_null = bootstrap_jsd_null(
                    ref["ref_scores"], sample_size=cls_n,
                    n_bootstrap=bootstrap_n, bins=bins, bin_method=bin_method,
                    seed=bootstrap_seed,
                )
                cls_threshold = cls_null.get("p95")
            else:
                cls_threshold = threshold
            cls_alarm = bool(cls_threshold is not None and np.isfinite(cls_threshold) and jsd > float(cls_threshold))
            per_class[cls] = {
                "jsd": float(jsd),
                "threshold": float(cls_threshold) if cls_threshold is not None and np.isfinite(cls_threshold) else None,
                "alarm": cls_alarm,
                "n_test": cls_n,
            }
            if cls_alarm:
                alarm_classes.append(cls)
    return {
        "signal": float(signal) if np.isfinite(signal) else None,
        "threshold": float(threshold) if threshold is not None and np.isfinite(threshold) else None,
        "n_test": n_test,
        "alarm": alarm,
        "status": status,
        "per_class": per_class,
        "alarm_classes": alarm_classes,
    }


def _flatten_l3c_calibrated(verdict: Dict[str, Any] | None) -> Dict[str, Any]:
    """Flatten the calibrated L3c verdict dict (Conde et al. 2022, Eq. 3 + Eq. 4)
    into scalar columns for the timeline parquet.

    Returns a column-prefixed dict; missing or inactive verdicts emit
    ``layer3c_calibrated_active = False`` with the other fields nulled.
    """
    out: Dict[str, Any] = {
        "layer3c_calibrated_active": False,
        "layer3c_alpha_fwer": None,
        "layer3c_family_alarm": None,
        "layer3c_n_tested": None,
        "layer3c_z_aggregate": None,
        "layer3c_z_Sold": None,
        "layer3c_z_Inquiry": None,
        "layer3c_p_aggregate": None,
        "layer3c_p_Sold": None,
        "layer3c_p_Inquiry": None,
        "layer3c_holm_aggregate": None,
        "layer3c_holm_Sold": None,
        "layer3c_holm_Inquiry": None,
    }
    if not isinstance(verdict, dict) or not verdict.get("active"):
        return out
    out["layer3c_calibrated_active"] = True
    out["layer3c_alpha_fwer"] = float(verdict.get("alpha_fwer")) if verdict.get("alpha_fwer") is not None else None
    out["layer3c_family_alarm"] = bool(verdict.get("family_alarm", False))
    out["layer3c_n_tested"] = int(verdict.get("n_tested", 0))
    zs = verdict.get("z_observed") or {}
    ps = verdict.get("empirical_p_values") or {}
    ss = verdict.get("holm_scaled_signals") or {}
    for key in ("Aggregate", "Sold", "Inquiry"):
        col = key if key != "Aggregate" else "aggregate"
        out[f"layer3c_z_{col}"] = float(zs[key]) if zs.get(key) is not None else None
        out[f"layer3c_p_{col}"] = float(ps[key]) if ps.get(key) is not None else None
        out[f"layer3c_holm_{col}"] = float(ss[key]) if ss.get(key) is not None else None
    return out


def _update_layer3(
    ref: Dict[str, Any],
    scored: pd.DataFrame,
    state: Dict[str, Any],
    params: Mapping[str, Any],
    concept: Mapping[str, Any] | None = None,
    prior: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    """Update Layer-3 HR@1 accumulators with this auction's outcomes,
    then evaluate aggregate + per-class STEPD on HR@1 and return a
    verdict with a signed `direction` (worse | better).

    **Metric**: HR@1 per (Customer, Auction) group — is the positive row
    ranked at the top of the 100 candidates? This is the ranking-aware
    metric appropriate for MultiRec (the ranker's job is to put the
    positive above the negatives, not to give it a probability ≥ 0.5).

    The previous threshold-based "classifier error rate" was a
    binary-classifier metric being applied to a ranking system. On the
    1+99-imbalanced cohort it produced misleading aggregates: the model
    became more conservative on fresh, false-positives on the 99
    negatives dropped, false-negatives on the 1 positive rose — but the
    99-vs-1 weighting made the aggregate error rate look "better" when
    HR@1 was actually worse (3.9 % → 2.6 %). See
    ``docs/stream_exploration.md`` §4.9.

    **Direction handling**: STEPD is two-sided. Layer 3 records the
    signed `rate_delta = fresh_hr1 - ref_hr1`. Negative = fresh ranks
    worse → verdict gets `direction: "worse"`; positive = fresh ranks
    better → `direction: "better"`. ``decide_overall_verdict`` uses
    this to differentiate `prediction_drift` (worse) from
    `prediction_drift_better`.

    ADWIN was dropped (see §4.7); only STEPD on HR@1 runs here.

    The 2026-05-28 refactor (see §4.11) moved σ_PXgivenY into Layer 3
    as the **concept** sub-test (it needs the per-row interaction-type
    label, so it's strictly label-aware). Pass its result via the
    ``concept`` kwarg — a dict with at least ``status``, ``alarm``,
    ``alarm_classes``. Layer 3 then exposes two parallel sub-alarms:

    - ``conditional_alarm`` (from σ_PXgivenY) — mechanism evidence
    - ``performance_alarm`` (from STEPD on HR@1) — direct performance evidence

    ``decide_overall_verdict`` reads both and resolves to ``conditional_drift``,
    ``prediction_drift``, ``structural_drift`` etc. accordingly.
    """
    label_col = ref["label_col"]
    score_col = ref["score_col"]
    stepd_cfg = params.get("stepd", {}) or {}
    alpha = float(stepd_cfg.get("alpha", params.get("alpha", 0.01)))
    min_groups = int(stepd_cfg.get("min_groups_per_cohort", stepd_cfg.get("min_samples_per_cohort", 100)))
    min_groups_per_class = int(stepd_cfg.get("min_groups_per_class", stepd_cfg.get("min_samples_per_class", 30)))
    class_col = str(stepd_cfg.get("class_column", "Interaction Type"))
    classes = list(stepd_cfg.get("classes", ["Sold", "Inquiry"]))

    cond_d = concept or {}
    conditional_alarm = bool(cond_d.get("alarm", False))
    conditional_classes = list(cond_d.get("alarm_classes") or [])
    conditional_status = str(cond_d.get("status", "incomplete"))

    prior_d = prior or {}
    class_alarm = bool(prior_d.get("alarm", False))
    class_status = str(prior_d.get("status", "incomplete"))
    class_signal = prior_d.get("signal")

    early_status = "tested" if (conditional_status == "tested" or class_status == "tested") else "incomplete"
    early_alarm = conditional_alarm or class_alarm
    if scored.empty or score_col not in scored.columns or label_col not in scored.columns:
        return {
            "alarm": early_alarm, "performance_alarm": False,
            "conditional_alarm": conditional_alarm, "conditional_status": conditional_status,
            "conditional_alarm_classes": conditional_classes,
            "class_alarm": class_alarm, "class_status": class_status, "class_signal": class_signal,
            "aggregate_stepd_alarm": False, "per_class_alarm_classes": [],
            "direction": None, "status": early_status, "reason": "no_labelled_data",
        }
    if "Customer ID" not in scored.columns or "Auction ID" not in scored.columns:
        return {
            "alarm": early_alarm, "performance_alarm": False,
            "conditional_alarm": conditional_alarm, "conditional_status": conditional_status,
            "conditional_alarm_classes": conditional_classes,
            "class_alarm": class_alarm, "class_status": class_status, "class_signal": class_signal,
            "aggregate_stepd_alarm": False, "per_class_alarm_classes": [],
            "direction": None, "status": early_status, "reason": "no_group_keys",
        }

    df = scored
    per_group_hit, is_pos = _per_group_hr1(df, label_col, score_col)
    state["hr1_total"] += int(len(per_group_hit))
    state["hr1_hits"] += int(per_group_hit.sum())

    if class_col in df.columns:
        for cls, acc in _per_class_hr1(df, per_group_hit, is_pos, class_col, classes).items():
            agg = state["hr1_per_class"].setdefault(cls, {"n": 0, "hits": 0})
            agg["n"] += acc["n"]
            agg["hits"] += acc["hits"]

    # Aggregate STEPD on HR@1: compare fresh HR@1 to reference HR@1.
    stepd_alarm = False
    rate_delta = 0.0
    direction = None
    aggregate_status = "incomplete"
    if state["hr1_total"] >= min_groups and ref["ref_hr1_total"] >= min_groups:
        aggregate_status = "tested"
        # Code STEPD in "error" terms (1 - HR@1) so existing helper applies.
        ref_misses = ref["ref_hr1_total"] - ref["ref_hr1_hits"]
        fresh_misses = state["hr1_total"] - state["hr1_hits"]
        stepd_result = stepd_two_proportion(
            n_hist=ref["ref_hr1_total"], n_hist_errors=ref_misses,
            n_fresh=state["hr1_total"], n_fresh_errors=fresh_misses,
            alpha=alpha,
        )
        # Convert to HR@1 framing for the saved state.
        ref_hr1 = ref["ref_hr1_hits"] / max(ref["ref_hr1_total"], 1)
        fresh_hr1 = state["hr1_hits"] / max(state["hr1_total"], 1)
        rate_delta = fresh_hr1 - ref_hr1
        direction = "worse" if rate_delta < 0 else "better"
        state["stepd_last"] = {
            **stepd_result,
            "ref_hr1": ref_hr1,
            "fresh_hr1": fresh_hr1,
            "hr1_delta": rate_delta,
            "direction": direction,
        }
        stepd_alarm = bool(stepd_result.get("alarm", False))

    # Per-class STEPD on HR@1.
    per_class_alarms: List[str] = []
    per_class_results: Dict[str, Dict[str, Any]] = {}
    if state.get("ref_hr1_per_class") is None:
        ref_df = ref["ref_scored"]
        ref_per_class: Dict[str, Dict[str, int]] = {}
        if {class_col, score_col, label_col}.issubset(ref_df.columns):
            ref_hits, ref_is_pos = _per_group_hr1(ref_df, label_col, score_col)
            ref_per_class = _per_class_hr1(ref_df, ref_hits, ref_is_pos, class_col, classes)
        state["ref_hr1_per_class"] = ref_per_class

    for cls, acc in state["hr1_per_class"].items():
        ref_c = state["ref_hr1_per_class"].get(cls)
        if ref_c is None:
            per_class_results[cls] = {"status": "no_ref"}
            continue
        if acc["n"] < min_groups_per_class or ref_c["n"] < min_groups_per_class:
            per_class_results[cls] = {"status": "inconclusive_small_n", "n_fresh": acc["n"], "n_ref": ref_c["n"]}
            continue
        ref_c_misses = ref_c["n"] - ref_c["hits"]
        fresh_c_misses = acc["n"] - acc["hits"]
        out = stepd_two_proportion(
            n_hist=ref_c["n"], n_hist_errors=ref_c_misses,
            n_fresh=acc["n"], n_fresh_errors=fresh_c_misses,
            alpha=alpha,
        )
        ref_hr1_c = ref_c["hits"] / max(ref_c["n"], 1)
        fresh_hr1_c = acc["hits"] / max(acc["n"], 1)
        cls_delta = fresh_hr1_c - ref_hr1_c
        out["ref_hr1"] = ref_hr1_c
        out["fresh_hr1"] = fresh_hr1_c
        out["hr1_delta"] = cls_delta
        out["direction"] = "worse" if cls_delta < 0 else "better"
        out["status"] = "tested"
        per_class_results[cls] = out
        if out.get("alarm"):
            per_class_alarms.append(cls)
    state["stepd_per_class_last"] = per_class_results

    # ------------------------------------------------------------------
    # Layer 3c — calibrated verdict (Conde et al. 2022, Eq. 3 + Eq. 4)
    # ------------------------------------------------------------------
    # If the calibration carries a `stepd_hr1_null` block (built by
    # drift_profiling), look up empirical p-values for the aggregate +
    # per-class |z| from the bootstrap null, then apply Holm-Bonferroni
    # across the L3c family at the configured family-wise alpha. The
    # boolean alarms below are then driven by Holm rather than by the
    # legacy per-test asymptotic α = 0.01 (which §6 of
    # docs/L3C_THRESHOLD_REVIEW.md shows fires ~29× the nominal rate
    # under the null on our reference geometry).
    cal_block = (ref.get("calibration") or {}).get("stepd_hr1_null") or {}
    use_calibrated = bool(stepd_cfg.get("use_empirical_null", True)) and cal_block.get("status") == "tested"
    calibrated_verdict: Dict[str, Any] = {"active": False, "reason": "no_calibration_block"}
    if use_calibrated:
        from pipeline_ar.utils.drift_detection import (
            empirical_pvalue_from_sorted_null,
            holm_bonferroni_alarm,
        )
        alpha_fwer = float(stepd_cfg.get("family_wise_alpha", 0.01))
        agg_block = cal_block.get("aggregate") or {}
        agg_null = agg_block.get("z_null_sorted") or []
        agg_z = None
        if state.get("stepd_last"):
            agg_z = state["stepd_last"].get("z")
            agg_z = abs(float(agg_z)) if agg_z is not None else None
        p_agg = empirical_pvalue_from_sorted_null(agg_z, agg_null) if agg_null else None

        per_class_pvals: Dict[str, float | None] = {}
        per_class_z: Dict[str, float | None] = {}
        for cls, cls_block in (cal_block.get("per_class") or {}).items():
            cls_null = cls_block.get("z_null_sorted") if isinstance(cls_block, dict) else None
            if not cls_null:
                per_class_pvals[cls] = None
                per_class_z[cls] = None
                continue
            r = per_class_results.get(cls) or {}
            z_obs = r.get("z")
            z_obs = abs(float(z_obs)) if z_obs is not None else None
            per_class_z[cls] = z_obs
            per_class_pvals[cls] = empirical_pvalue_from_sorted_null(z_obs, cls_null)

        family_pvals = {"Aggregate": p_agg, **per_class_pvals}
        holm = holm_bonferroni_alarm(family_pvals, alpha_fwer=alpha_fwer)

        # Re-derive boolean alarms from the calibrated decision.
        # Aggregate: alarm iff Holm rejected and the aggregate test was the
        # rejected member (or any rejected member). Per-class: same gating
        # — alarm if the per-class p-value got rejected by Holm.
        scaled = holm.get("scaled_signals", {})
        new_stepd_alarm = bool(scaled.get("Aggregate") is not None and scaled["Aggregate"] < alpha_fwer)
        new_per_class_alarms: List[str] = [
            cls for cls in per_class_pvals
            if scaled.get(cls) is not None and scaled[cls] < alpha_fwer
        ]
        # Override the legacy decisions while keeping the diagnostic
        # p_value / z / rate_delta fields the timeline already records.
        stepd_alarm = new_stepd_alarm
        per_class_alarms = new_per_class_alarms
        for cls in per_class_pvals:
            if cls in per_class_results and per_class_results[cls].get("status") == "tested":
                per_class_results[cls]["alarm"] = bool(
                    scaled.get(cls) is not None and scaled[cls] < alpha_fwer
                )
                per_class_results[cls]["empirical_p_value"] = per_class_pvals[cls]
                per_class_results[cls]["holm_scaled_signal"] = scaled.get(cls)

        calibrated_verdict = {
            "active": True,
            "alpha_fwer": alpha_fwer,
            "empirical_p_values": family_pvals,
            "holm_scaled_signals": scaled,
            "family_alarm": bool(holm.get("alarm")),
            "n_tested": int(holm.get("n_tested", 0)),
            "z_observed": {"Aggregate": agg_z, **per_class_z},
            "calibration_method": cal_block.get("method"),
            "calibration_B": cal_block.get("B"),
            "calibration_K": cal_block.get("K_window_auctions"),
        }

    performance_alarm = stepd_alarm or bool(per_class_alarms)
    per_class_tested = any(r.get("status") == "tested" for r in per_class_results.values())
    perf_status = "tested" if (aggregate_status == "tested" or per_class_tested) else "incomplete"
    # Layer 3 overall status = tested if either sub-test produced an
    # informative result. Either alone suffices to consider the label-
    # aware layer "live".
    overall_status = "tested" if (
        perf_status == "tested" or conditional_status == "tested" or class_status == "tested"
    ) else "incomplete"
    return {
        "alarm": performance_alarm or conditional_alarm or class_alarm,
        "performance_alarm": performance_alarm,
        "conditional_alarm": conditional_alarm,
        "conditional_status": conditional_status,
        "conditional_alarm_classes": conditional_classes,
        "class_alarm": class_alarm,
        "class_status": class_status,
        "class_signal": class_signal,
        "aggregate_stepd_alarm": stepd_alarm,
        "per_class_alarm_classes": per_class_alarms,
        "aggregate_status": aggregate_status,
        "performance_status": perf_status,
        "status": overall_status,
        "n_fresh_groups": int(state["hr1_total"]),
        "direction": direction,
        "rate_delta": rate_delta,
        "l3c_calibrated_verdict": calibrated_verdict,
    }


def iterate_auctions(
    fresh_auction_stream: List[Dict[str, Any]],
    reference_state: Dict[str, Any],
    detection_params: Dict[str, Any],
    stream_params: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Loop over the per-auction stream in chronological order and run
    the layered detector once per auction.

    Takes both ``detection_params`` (the `drift_detection` config block:
    layer0/1/2/3 thresholds, adwin/stepd settings, score_signal binning)
    and ``stream_params`` (the `drift_stream` config block: streaming-
    specific knobs like ``window_size_K``). They're merged internally
    so the per-layer helpers see one combined dict.

    Earlier wiring passed only ``stream_params``, which silently fell
    back to all the function defaults for adwin / layer3 — so
    `min_window_size=32` (default) instead of the configured 100, and
    ADWIN appeared to fire even though the configured threshold should
    have kept it silent. Now both blocks flow through.

    State maintained across iterations:

    - ``sliding_window``: deque of the last K auctions' cleaned frames
    - ``hr1_total``, ``hr1_hits``: aggregate HR@1 accumulators
      (1 group = 1 (Customer, Auction) pair = 100 candidates)
    - ``hr1_per_class``: per-class HR@1 accumulators (Sold + Inquiry)
    - ``verdict_history``: list of per-auction verdict dicts

    Returns the final state including the full verdict timeline.
    """
    params = {**(detection_params or {}), **(stream_params or {})}
    window_size_K = int(params.get("window_size_K", 3))
    sliding: Deque[pd.DataFrame] = deque(maxlen=window_size_K)
    # Parallel raw-frame window for L3b — preserves full class balance.
    sliding_raw: Deque[pd.DataFrame] = deque(maxlen=window_size_K)
    sig_cfg = params.get("score_signal", {}) or {}
    l2_min_history = int(sig_cfg.get("min_history_for_temporal_threshold", 3))
    l2_temporal_pct = float(sig_cfg.get("temporal_percentile", 95))
    layer2_jsd_history: List[float] = []
    state: Dict[str, Any] = {
        "hr1_total": 0,
        "hr1_hits": 0,
        "hr1_per_class": {},
        "ref_hr1_per_class": None,
        "stepd_last": None,
        "stepd_per_class_last": {},
    }
    verdicts: List[Dict[str, Any]] = []

    for idx, auction in enumerate(fresh_auction_stream):
        aid = auction.get("auction_id")
        adate = auction.get("auction_date")
        cleaned = auction.get("cleaned", pd.DataFrame())
        scored = auction.get("scored", pd.DataFrame())

        # T0 — label-free per-auction layers
        layer0 = _run_layer0(reference_state, cleaned, params)
        layer2 = _run_layer2_per_auction(reference_state, scored, params) if not scored.empty else {"signal": None, "threshold": None, "alarm": False, "status": "incomplete", "per_class": {}, "alarm_classes": []}

        # SAMM-paper §3.2: once enough history is recorded, the alarm
        # threshold is `max(bootstrap_floor, p{temporal_percentile} of
        # past tested JSDs)`. The bootstrap floor remains a safety net
        # so spuriously tiny p_temporal can't admit micro-shifts. Prior
        # to burn-in we record the signal but report `incomplete` —
        # alarming without a baseline would be premature.
        l2_signal = layer2.get("signal")
        l2_bootstrap_floor = layer2.get("threshold")
        if l2_signal is not None and np.isfinite(l2_signal) and layer2.get("status") == "tested":
            if len(layer2_jsd_history) >= l2_min_history:
                temporal_threshold = float(np.percentile(layer2_jsd_history, l2_temporal_pct))
                floor = float(l2_bootstrap_floor) if l2_bootstrap_floor is not None else 0.0
                combined = max(floor, temporal_threshold)
                layer2.update({
                    "threshold": combined,
                    "bootstrap_floor": floor,
                    "temporal_threshold": temporal_threshold,
                    "alarm": bool(l2_signal > combined),
                    "status": "tested",
                })
            else:
                layer2.update({
                    "bootstrap_floor": l2_bootstrap_floor,
                    "temporal_threshold": None,
                    "alarm": False,
                    "status": "incomplete",
                    "reason": "temporal_threshold_burn_in",
                })
            layer2_jsd_history.append(float(l2_signal))

        # Sliding window (K) — Layer 1a, 1b *and* 1c fire once the
        # window is full. Layer 1c was previously fired per auction
        # (~100 rows/class), which is much smaller than the per-window
        # calibration sample (~3000 rows/class). The resulting
        # small-sample bias inflated single-auction σ_PXgivenY above
        # the historical p95 even when the underlying distribution was
        # in-envelope. Moving Layer 1c onto the same K-window puts the
        # test cohort at ~K × ~100 rows/class — comparable to the
        # calibration scale.
        # The K-window detectors operate on the **scored** frame so they
        # see MultiRec's engineered feature set (user_*, global_*,
        # text_emb_*) — not arbitrary raw cleaned columns. This is what
        # restricts L1/L3-data-side drift tests to the model's actual
        # input space, faithful to the question we're answering: "did
        # the data the model consumes drift?".
        sliding.append(scored if not scored.empty else cleaned)
        sliding_raw.append(cleaned)
        layer1_active = len(sliding) >= window_size_K
        if layer1_active:
            window_cleaned = pd.concat(list(sliding), ignore_index=True)
            window_raw = pd.concat(list(sliding_raw), ignore_index=True)
            layer1a_df, layer1a_summary = _run_layer1a_window(reference_state, window_cleaned, params)
            layer1b = _run_layer1b_window(reference_state, window_cleaned, params)
            # σ_PXgivenY (Webb 2018 eq. 9) runs against the **raw** cleaned
            # frame: profiling computed the calibration p95 over raw rows
            # (where Inquiry has full class share), so the test cohort must
            # match. The scored candidate frame collapses to 1 positive per
            # group and biases toward Sold — Inquiry would be uncomputable.
            layer3_conditional = _run_layer1c_per_auction(
                reference_state, window_raw, params, use_raw=True,
            )
            layer3_conditional["status"] = "tested"
            layer3_conditional["alarm"] = bool(layer3_conditional.get("alarm_classes"))
            layer3_prior = _run_layer3_class_window(reference_state, window_cleaned, params)
            layer1a_summary["status"] = "active"
            layer1b["status"] = "active"
            feature_verdicts = layer1a_df[["feature", "pattern", "alarm"]].to_dict(orient="records") if not layer1a_df.empty else []
        else:
            layer1a_df = pd.DataFrame()
            layer1a_summary = {"n_features_tested": 0, "n_alarms": 0, "n_abrupt_alarms": 0,
                               "status": "incomplete", "reason": "window_not_full"}
            layer1b = {"change_score": None, "threshold": None, "alarm": False,
                       "status": "incomplete", "reason": "window_not_full"}
            layer3_conditional = {"alarm": False, "per_class": {}, "alarm_classes": [],
                                   "status": "incomplete", "reason": "window_not_full"}
            layer3_prior = {"signal": None, "threshold": None, "alarm": False,
                            "status": "incomplete", "reason": "window_not_full"}
            feature_verdicts = []

        layer1 = decide_layer1_verdict(
            feature_verdicts=feature_verdicts,
            pca_cd_alarm=bool(layer1b.get("alarm", False)),
            n_abrupt_for_structural=int((params.get("layer1", {}) or {}).get("n_abrupt_for_structural", 2)),
            active=layer1_active,
        )

        # T1 — label-aware Layer 3 combines σ_PXgivenY (concept) +
        # STEPD on HR@1 (performance).
        layer3 = _update_layer3(
            reference_state, scored, state, params,
            concept=layer3_conditional, prior=layer3_prior,
        )

        # Overall verdict
        overall = decide_overall_verdict(layer0=layer0, layer1=layer1, layer2=layer2, layer3=layer3)

        verdicts.append({
            "iteration": idx,
            "auction_id": aid,
            "auction_date": adate,
            "n_lots": int(auction.get("n_lots", 0)),
            "n_scored": int(auction.get("n_scored", 0)),
            "layer0_ok": bool(layer0.get("ok", False)),
            "layer0_warning": layer0.get("warning"),
            "layer0_n_unseen_values": int(layer0.get("n_unseen_values", 0)),
            "layer1_verdict": layer1["verdict"],
            "layer1_n_feature_alarms": layer1.get("n_feature_alarms", 0),
            "layer1_n_abrupt_alarms": layer1.get("n_abrupt_feature_alarms", 0),
            "layer1_pca_cd_alarm": bool(layer1b.get("alarm", False)),
            "layer1_drifted_features": ",".join(
                str(v.get("feature")) for v in feature_verdicts if v.get("alarm")
            ),
            "layer1_pca_cd_score": layer1b.get("change_score"),
            "layer1_pca_cd_threshold": layer1b.get("threshold"),
            "layer1_max_sigma_px": max(
                (float(v.get("sigma_PX", 0.0) or 0.0) for v in (layer1a_df.to_dict(orient="records") if not layer1a_df.empty else [])),
                default=None,
            ),
            # JSON-encoded per-feature σ_PX + threshold for the K-window.
            # Enables the per-feature heatmap visualisation in the notebook
            # (max-only summary is uninformative — Hellinger saturates at 1
            # on categorical features with disjoint vocabulary).
            "layer1_per_feature_sigma_json": json.dumps(
                [{"feature": v["feature"], "kind": str(v.get("kind", "") or ""),
                  "sigma": float(v.get("sigma_PX", 0.0) or 0.0),
                  "threshold": float(v.get("threshold", 0.0) or 0.0), "alarm": bool(v.get("alarm", False))}
                 for v in (layer1a_df.to_dict(orient="records") if not layer1a_df.empty else [])]
            ),
            "layer2_jsd": layer2.get("signal"),
            "layer2_threshold": layer2.get("threshold"),
            "layer2_bootstrap_floor": layer2.get("bootstrap_floor"),
            "layer2_temporal_threshold": layer2.get("temporal_threshold"),
            "layer2_alarm": bool(layer2.get("alarm", False)),
            "layer2_status": layer2.get("status", "tested"),
            "layer2_alarm_classes": ",".join(layer2.get("alarm_classes", []) or []),
            "layer3_alarm": bool(layer3.get("alarm", False)),
            "layer3_status": layer3.get("status", "tested"),
            "layer3_n_fresh_groups": int(layer3.get("n_fresh_groups", 0)),
            "layer3_class_signal": layer3.get("class_signal"),
            "layer3_class_alarm": bool(layer3.get("class_alarm", False)),
            "layer3_class_status": layer3.get("class_status", "incomplete"),
            "layer3_conditional_alarm": bool(layer3.get("conditional_alarm", False)),
            "layer3_conditional_status": layer3.get("conditional_status", "incomplete"),
            "layer3_conditional_alarm_classes": ",".join(layer3.get("conditional_alarm_classes") or []),
            # Per-class σ_PXgivenY values for plotting (one column per
            # tracked class). Inactive classes (insufficient sample size
            # in either ref or test cohort) are stored as NaN so the chart
            # can render them as a "—" gap rather than 0.
            **{
                f"layer3_conditional_sigma_{cls}": (
                    float(info["sigma_PXgivenY"])
                    if info.get("active") and info.get("sigma_PXgivenY") is not None
                    and not (isinstance(info.get("sigma_PXgivenY"), float) and np.isnan(info["sigma_PXgivenY"]))
                    else float("nan")
                )
                for cls, info in (layer3_conditional.get("per_class") or {}).items()
            },
            # Max over *active* classes only — inactive classes have NaN
            # sigma which would otherwise poison the aggregate.
            "layer3_conditional_max_sigma": (
                max(
                    (float(info["sigma_PXgivenY"]) for info in (layer3_conditional.get("per_class") or {}).values()
                     if info.get("active") and info.get("sigma_PXgivenY") is not None
                     and not (isinstance(info.get("sigma_PXgivenY"), float) and np.isnan(info["sigma_PXgivenY"]))),
                    default=float("nan"),
                )
            ),
            "layer3_performance_alarm": bool(layer3.get("performance_alarm", False)),
            "layer3_aggregate_stepd_alarm": bool(layer3.get("aggregate_stepd_alarm", False)),
            "layer3_per_class_alarms": ",".join(layer3.get("per_class_alarm_classes", []) or []),
            "layer3_direction": layer3.get("direction"),
            "layer3_hr1_delta": layer3.get("rate_delta"),
            # Flatten the calibrated L3c verdict (Conde et al. Eq. 3 + Eq. 4)
            # into scalar columns so the timeline carries the empirical
            # p-values and Holm signals that drove the L3c alarm.
            **_flatten_l3c_calibrated(layer3.get("l3c_calibrated_verdict")),
            "severity": overall["severity"],
            "action": overall["action"],
            "reason": overall["reason"],
        })
        logger.info(
            "auction %d/%d (id=%s, %s): severity=%s layer1=%s l2_alarm=%s l3_alarm=%s",
            idx + 1, len(fresh_auction_stream), aid, adate,
            overall["severity"], layer1["verdict"],
            bool(layer2.get("alarm", False)), bool(layer3.get("alarm", False)),
        )

    return {
        "verdict_history": verdicts,
        "final_state": {
            "hr1_total": state["hr1_total"],
            "hr1_hits": state["hr1_hits"],
            "hr1_per_class": state["hr1_per_class"],
            "stepd_last": state["stepd_last"],
            "stepd_per_class_last": state["stepd_per_class_last"],
        },
    }


# ---------------------------------------------------------------------------
# Node: compute_layer4_explanation (gated post-stream diagnostic)
# ---------------------------------------------------------------------------


def _severity_rank(s: str) -> int:
    # Collapsed ladder — per-axis verdicts (feature/embedding/class/
    # class-conditional) all share the same operational action and roll
    # up to `data_drift`. `_better` variants rank below their
    # "worse" siblings: still drift, but no retrain action.
    return {
        "inconclusive": -1, "no_drift": 0,
        "data_drift": 1,
        "scoring_drift": 2,
        "prediction_drift_better": 3, "prediction_drift": 4,
        "concept_drift_better": 5, "concept_drift": 6,
    }.get(s, -1)


def compute_layer4_explanation(
    iterate_auctions_result: Dict[str, Any],
    fresh_auction_stream: List[Dict[str, Any]],
    reference_state: Dict[str, Any],
    params: Dict[str, Any],
) -> Dict[str, Any]:
    """Layer 4 — GBDT explanation, gated on Layer-3 escalation.

    Runs once at the end of the stream, **only** if any auction
    reached `degrade` or `structural`. Trains a GBDT to discriminate
    the reference cohort (R=0) from the accumulated fresh batch
    (T=1), runs a MIC time-correlation filter (with relax fallback),
    reports top feature importances, 5-fold CV ROC AUC + 95% CI, and
    the SAMM validation curve (signal decay as the top anomalous
    events are progressively removed from T).

    This is the *retraining dossier*: when the layered stack says
    "retrain", Layer 4 says "and here's what changed".
    """

    verdicts = iterate_auctions_result.get("verdict_history", [])
    worst = max((v.get("severity", "no_drift") for v in verdicts), key=_severity_rank, default="no_drift")

    inactive_result = {
        "active": False,
        "reason": f"worst_severity={worst!r} did not reach prediction_drift/concept_drift",
        "worst_severity": worst,
        "auc_mean": None, "auc_std": None, "auc_ci_lo": None, "auc_ci_hi": None,
        "verdict": None, "mic_fallback": None,
        "top_features": [], "top_events_n": 0,
        "validation_curve": [],
    }
    if _severity_rank(worst) < _severity_rank("prediction_drift"):
        logger.info("Layer 4 — skipped: %s", inactive_result["reason"])
        return inactive_result

    cfg = params.get("explanation_gbdt", {}) or {}
    mic_cfg = params.get("mic_filter", {}) or {}
    sig_cfg = params.get("score_signal", {}) or {}
    roc_threshold = float(params.get("roc_alarm_threshold", 0.6))
    n_estimators = int(cfg.get("n_estimators", 50))
    max_depth = int(cfg.get("max_depth", 5))
    top_features = int(cfg.get("top_features", 5))
    top_events = int(cfg.get("top_events", 100))
    n_splits = int(cfg.get("n_splits", 5))
    n_steps = int(params.get("validation_curve_steps", 20))
    score_col = reference_state["score_col"]

    # Accumulate the full fresh cohort from the stream.
    fresh_cleaned = pd.concat([a["cleaned"] for a in fresh_auction_stream if not a["cleaned"].empty], ignore_index=True)
    fresh_scored = pd.concat([a["scored"] for a in fresh_auction_stream if not a["scored"].empty], ignore_index=True)
    # Reference and test frames for the GBDT must carry the same feature
    # space. ``reference_state["ref_cleaned"]`` is `multirec_val_predictions`
    # (the scored val frame with engineered user_*/global_*/embedding
    # columns; see ``load_reference_cohort`` returns), so the fresh side
    # has to be the scored frame too — using `fresh_cleaned` (raw cleaned
    # post-cutoff data) leaves zero column overlap and triggers the
    # `No valid feature columns for GBDT explanation model.` ValueError.
    ref_engineered = reference_state["ref_cleaned"]
    fresh_engineered = fresh_scored if not fresh_scored.empty else fresh_cleaned
    feature_cols = list(reference_state["numeric_cols"]) + list(reference_state["categorical_cols"])
    if not feature_cols:
        return {**inactive_result, "active": False, "reason": "no_feature_columns"}

    # MIC time-correlation filter (only meaningful if a date column is present).
    date_col = params.get("date_column", "Auction Date")
    combined = pd.concat([ref_engineered, fresh_engineered], ignore_index=True)
    mic_fallback = False
    if date_col in combined.columns:
        mic_results = mic_time_correlation(
            combined, date_col=date_col, feature_cols=feature_cols,
            n_permutations=int(mic_cfg.get("n_permutations", 60)),
            alpha=float(mic_cfg.get("alpha", 0.05)),
        )
        time_correlated = [f for f, info in mic_results.items() if info.get("correlated")]
        dropped_ratio = len(time_correlated) / max(len(feature_cols), 1)
        relax = float(mic_cfg.get("relax_threshold", 0.5))
        if dropped_ratio > relax:
            logger.warning(
                "Layer 4 MIC filter dropped %.0f%% of features (>%.0f%% threshold) — "
                "falling back to raw feature set.", dropped_ratio * 100, relax * 100,
            )
            filtered_cols = list(feature_cols)
            mic_fallback = True
        else:
            filtered_cols = [c for c in feature_cols if c not in time_correlated]
            if not filtered_cols:
                filtered_cols = list(feature_cols)
                mic_fallback = True
    else:
        filtered_cols = list(feature_cols)

    # GBDT R vs T + top-N anomalous events.
    _, importance_df, event_scores_df = train_explanation_gbdt(
        ref_df=ref_engineered, test_df=fresh_engineered,
        feature_cols=filtered_cols,
        n_estimators=n_estimators, max_depth=max_depth,
    )
    event_scores_df = event_scores_df.sort_values("alarm_score", ascending=False).head(top_events).reset_index(drop=True)

    # ROC AUC with normal-approximation 95% CI.
    roc = compute_roc_validation(
        ref_df=ref_engineered, test_df=fresh_engineered,
        feature_cols=filtered_cols,
        n_splits=n_splits, n_estimators=n_estimators, max_depth=max_depth,
        alarm_threshold=roc_threshold,
    )
    auc_mean = float(roc.get("auc_mean", float("nan")))
    auc_std = float(roc.get("auc_std", float("nan")))
    if np.isfinite(auc_mean) and np.isfinite(auc_std) and n_splits > 1:
        se = auc_std / np.sqrt(n_splits)
        auc_ci_lo = float(auc_mean - 1.96 * se)
        auc_ci_hi = float(auc_mean + 1.96 * se)
    else:
        auc_ci_lo = auc_ci_hi = float("nan")

    # SAMM validation curve: remove top-scored events from T, recompute JSD.
    curve = []
    if score_col in ref_engineered.columns or score_col in reference_state["ref_scored"].columns:
        r_scores = reference_state["ref_scores"]
    else:
        r_scores = pd.Series(dtype=float)
    if score_col in fresh_scored.columns and not r_scores.empty:
        t_scores = fresh_scored[score_col].dropna()
        if not t_scores.empty:
            curve = compute_validation_curve(
                ref_scores=r_scores, test_scores=t_scores,
                event_alarm_scores=event_scores_df.get("alarm_score", pd.Series(dtype=float)),
                bins=int(sig_cfg.get("bins", 50)),
                bin_method=str(sig_cfg.get("bin_method", "quantile")),
                n_steps=n_steps,
            )

    top_rows = importance_df.head(top_features).to_dict(orient="records") if not importance_df.empty else []

    logger.info(
        "Layer 4 explanation — ROC AUC = %.4f ± %.4f (95%% CI [%.3f, %.3f]); "
        "top features: %s; mic_fallback=%s",
        auc_mean, auc_std, auc_ci_lo, auc_ci_hi,
        [r.get("feature") for r in top_rows], mic_fallback,
    )

    return {
        "active": True,
        "worst_severity": worst,
        "reason": None,
        "auc_mean": auc_mean, "auc_std": auc_std,
        "auc_ci_lo": auc_ci_lo, "auc_ci_hi": auc_ci_hi,
        "verdict": roc.get("verdict"),
        "mic_fallback": mic_fallback,
        "n_features_total": int(len(feature_cols)),
        "n_features_used": int(len(filtered_cols)),
        "top_features": top_rows,
        "top_events_n": int(len(event_scores_df)),
        "validation_curve": curve,
    }


# ---------------------------------------------------------------------------
# Node: summarise_stream
# ---------------------------------------------------------------------------


def summarise_stream(
    iterate_auctions_result: Dict[str, Any],
    layer4_explanation: Dict[str, Any],
    params: Dict[str, Any],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Write the per-auction verdict timeline and a run summary (incl.
    the Layer-4 explanation block when active)."""

    verdicts = iterate_auctions_result.get("verdict_history", [])
    final = iterate_auctions_result.get("final_state", {})
    if not verdicts:
        timeline = pd.DataFrame()
    else:
        timeline = pd.DataFrame(verdicts)

    severity_counts: Dict[str, int] = {}
    if not timeline.empty:
        severity_counts = timeline["severity"].value_counts().to_dict()

    # Order severity by escalation gravity for the worst-of summary.
    # Collapsed ladder: data-side single-axis verdicts merged into
    # `data_drift`; `_better` variants rank below "worse".
    severity_rank = {
        "inconclusive": 0, "no_drift": 1,
        "data_drift": 2,
        "scoring_drift": 3,
        "prediction_drift_better": 4, "prediction_drift": 5,
        "concept_drift_better": 6, "concept_drift": 7,
    }
    worst = "no_drift"
    if not timeline.empty:
        worst = max(timeline["severity"].dropna().unique(), key=lambda s: severity_rank.get(s, -1), default="no_drift")

    first_trip = {}
    if not timeline.empty:
        for col, label in [
            ("layer1_verdict", "layer1_escalated"),
            ("layer2_alarm", "layer2"),
            ("layer3_conditional_alarm", "layer3_concept"),
            ("layer3_performance_alarm", "layer3_performance"),
            ("layer3_alarm", "layer3"),
        ]:
            if col == "layer1_verdict":
                hits = timeline[timeline[col].isin(["feature-only", "structural"])]
            else:
                hits = timeline[timeline[col] == True]  # noqa: E712
            if not hits.empty:
                row = hits.iloc[0]
                first_trip[label] = {
                    "iteration": int(row["iteration"]),
                    "auction_id": row.get("auction_id"),
                    "auction_date": row.get("auction_date"),
                }

    summary = {
        "n_auctions": int(len(timeline)),
        "worst_severity": worst,
        "severity_counts": {k: int(v) for k, v in severity_counts.items()},
        "first_trip_per_layer": first_trip,
        "final_stepd": final.get("stepd_last"),
        "final_per_class_stepd": final.get("stepd_per_class_last"),
        "window_size_K": int(params.get("window_size_K", 3)),
        "layer4_explanation": layer4_explanation or {"active": False},
    }
    logger.info(
        "drift_stream summary — n_auctions=%d worst=%s",
        summary["n_auctions"], worst,
    )
    logger.info("drift_stream: %s", json.dumps({k: v for k, v in summary.items() if k not in ("final_per_class_stepd",)}, default=str))
    return timeline, summary
