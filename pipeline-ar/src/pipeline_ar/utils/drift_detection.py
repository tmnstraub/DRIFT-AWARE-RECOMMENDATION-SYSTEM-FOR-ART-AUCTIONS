"""
Concept drift detection utilities for MultiRec.

Pure functions, no Kedro imports — unit-testable.

Layered HHT-AG-style detector primitives (Yu, Wang & Príncipe 2018):

- Layer-0 sanity:     ``schema_vocabulary_guard``
- Layer-1 unsupervised:
    - per-feature: ``per_feature_sigma_px`` (+ Webb Hellinger via
      :mod:`pipeline_ar.utils.drift_profiling`)
    - calibration: ``load_feature_calibration``,
      ``feature_calibration_verdict``
    - class-conditional: ``per_class_sigma_pxgiveny``
- Layer-2 score-based: ``bootstrap_jsd_null``,
  ``score_distribution_jsd`` (existing)
- Layer-3 label-aware: ``adwin_detect`` with
  ``min_distance_between_points`` regulariser; ``per_class_stepd``
- Layer-4 explanation: existing GBDT helpers

Plus the original primitives kept for backward compatibility:
``ks_drift``, ``chi2_drift``, ``jensen_shannon``, ``per_feature_drift``,
``performance_loss_stream``, ``score_distribution_jsd``,
``stepd_two_proportion``, ``compute_signal_threshold``,
``mic_time_correlation``, ``train_explanation_gbdt``,
``compute_roc_validation``, ``compute_validation_curve``.

All functions are stateless and accept plain pandas / numpy inputs. See
``docs/DATA_DRIFT.md`` for the design rationale.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from pipeline_ar.utils.drift_profiling import (
    class_conditional_covariate_magnitude,
    covariate_drift_magnitude,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public dataclasses
# ---------------------------------------------------------------------------


@dataclass
class DriftReport:
    """Result of a single two-sample drift test."""

    feature: str
    kind: str               # "numeric" | "categorical" | "label"
    statistic: float
    p_value: float
    js_distance: float
    drift_detected: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DriftPoint:
    """A single change point produced by ADWIN."""

    index: int
    mean_before: float
    mean_after: float
    n_before: int
    n_after: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# ADWIN (Adaptive Windowing) — Bifet & Gavaldà 2007
# ---------------------------------------------------------------------------


def adwin_detect(
    stream: np.ndarray,
    delta: float = 0.002,
    min_window_size: int = 32,
) -> List[DriftPoint]:
    """
    Detect change points in a 1-D real-valued stream using ADWIN.

    The window W is grown one element at a time. After each insertion the
    algorithm tests a *logarithmic* set of candidate splits at offsets
    ``min_w, 2*min_w, 4*min_w, ...`` from the start of the window. A split
    is rejected (drift detected) when

        |mean(W0) - mean(W1)| > eps_cut(n0, n1)

    with the Hoeffding-style cut value

        eps_cut = sqrt(  (1 / (2 * m)) * ln(4 * |W| / delta)  )

    where m is the harmonic mean ``m = 1 / (1/n0 + 1/n1)``. When a cut
    fires, the older half W0 is dropped and detection resumes from the new
    window. The exponential-spacing trick is the same one used by the
    original ADWIN paper's bucket structure to bound per-step work at
    O(log W); we just enumerate the bucket boundaries explicitly.

    Parameters
    ----------
    stream:
        1-D float array of observations in temporal order. Values should
        ideally be bounded in ``[0, 1]`` (e.g. a binary loss). Unbounded
        signals still work but the Hoeffding bound becomes conservative.
    delta:
        Confidence parameter. Smaller delta → fewer false alarms.
    min_window_size:
        Minimum size of either sub-window before a cut is considered.

    Returns
    -------
    list[DriftPoint]
        One entry per detected change point, in chronological order. The
        ``index`` field is the position in the original ``stream``.
    """

    arr = np.asarray(stream, dtype=float).ravel()
    n = arr.shape[0]
    if n == 0:
        return []

    delta = max(float(delta), 1e-12)
    min_w = max(int(min_window_size), 1)

    drift_points: List[DriftPoint] = []
    window_start = 0
    # Maintain an incrementally-updated cumulative sum for the current window.
    # `cumsum[i]` is the sum of the first i+1 elements; `cumsum[-1]` is the
    # window total.
    cumsum: List[float] = []

    def _eps_cut(n0: int, n1: int, total: int) -> float:
        m = 1.0 / (1.0 / n0 + 1.0 / n1)
        return float(np.sqrt((1.0 / (2.0 * m)) * np.log(4.0 * total / delta)))

    for i in range(n):
        prev_total = cumsum[-1] if cumsum else 0.0
        cumsum.append(prev_total + float(arr[i]))
        w_len = len(cumsum)
        if w_len < 2 * min_w:
            continue

        total_sum = cumsum[-1]
        cut_found_at = -1

        # Test split offsets at min_w, 2*min_w, 4*min_w, ... up to w_len-min_w.
        split = min_w
        while split <= w_len - min_w:
            n0 = split
            n1 = w_len - split
            mean0 = cumsum[split - 1] / n0
            mean1 = (total_sum - cumsum[split - 1]) / n1
            if abs(mean0 - mean1) > _eps_cut(n0, n1, w_len):
                cut_found_at = split
                break
            # Exponential spacing: doubles each step → O(log W) tests.
            next_split = split * 2
            if next_split == split:
                next_split += 1
            split = next_split
        # Always also test the symmetric tail position (w_len - min_w) so that
        # late drifts inside the most recent block can still be caught.
        if cut_found_at < 0:
            tail_split = w_len - min_w
            if tail_split >= min_w:
                n0 = tail_split
                n1 = w_len - tail_split
                mean0 = cumsum[tail_split - 1] / n0
                mean1 = (total_sum - cumsum[tail_split - 1]) / n1
                if abs(mean0 - mean1) > _eps_cut(n0, n1, w_len):
                    cut_found_at = tail_split

        if cut_found_at >= 0:
            n0 = cut_found_at
            n1 = w_len - cut_found_at
            mean0 = float(cumsum[cut_found_at - 1] / n0)
            mean1 = float((total_sum - cumsum[cut_found_at - 1]) / n1)
            drift_points.append(
                DriftPoint(
                    index=window_start + cut_found_at,
                    mean_before=mean0,
                    mean_after=mean1,
                    n_before=int(n0),
                    n_after=int(n1),
                )
            )
            # Drop the older half: rebuild the cumsum for the surviving tail.
            tail = [
                cumsum[k] - cumsum[cut_found_at - 1]
                for k in range(cut_found_at, w_len)
            ]
            cumsum = tail
            window_start += cut_found_at

    return drift_points


# ---------------------------------------------------------------------------
# Two-sample tests
# ---------------------------------------------------------------------------


def ks_drift(
    hist: pd.Series,
    new: pd.Series,
    alpha: float = 0.01,
) -> DriftReport:
    """Kolmogorov–Smirnov two-sample test on a numeric column."""

    name = str(hist.name) if hist.name is not None else "feature"
    h = pd.to_numeric(hist, errors="coerce").dropna().to_numpy()
    nn = pd.to_numeric(new, errors="coerce").dropna().to_numpy()

    if h.size == 0 or nn.size == 0:
        return DriftReport(
            feature=name,
            kind="numeric",
            statistic=float("nan"),
            p_value=float("nan"),
            js_distance=float("nan"),
            drift_detected=False,
        )

    result = stats.ks_2samp(h, nn)
    js = jensen_shannon(pd.Series(h), pd.Series(nn))
    return DriftReport(
        feature=name,
        kind="numeric",
        statistic=float(result.statistic),
        p_value=float(result.pvalue),
        js_distance=float(js),
        drift_detected=bool(result.pvalue < alpha),
    )


def chi2_drift(
    hist: pd.Series,
    new: pd.Series,
    alpha: float = 0.01,
) -> DriftReport:
    """
    Chi-squared two-sample test on a categorical column.

    Both series are tabulated over the union of their categories with
    Laplace smoothing (+1) so that unseen categories don't blow up the
    test statistic.
    """

    name = str(hist.name) if hist.name is not None else "feature"
    h_counts = hist.dropna().astype(str).value_counts()
    n_counts = new.dropna().astype(str).value_counts()

    if h_counts.empty or n_counts.empty:
        return DriftReport(
            feature=name,
            kind="categorical",
            statistic=float("nan"),
            p_value=float("nan"),
            js_distance=float("nan"),
            drift_detected=False,
        )

    categories = sorted(set(h_counts.index) | set(n_counts.index))
    h_vec = np.array([h_counts.get(c, 0) for c in categories], dtype=float) + 1.0
    n_vec = np.array([n_counts.get(c, 0) for c in categories], dtype=float) + 1.0
    table = np.vstack([h_vec, n_vec])

    chi2, p_value, _, _ = stats.chi2_contingency(table)
    js = jensen_shannon(
        pd.Series(hist.dropna().astype(str)),
        pd.Series(new.dropna().astype(str)),
    )
    return DriftReport(
        feature=name,
        kind="categorical",
        statistic=float(chi2),
        p_value=float(p_value),
        js_distance=float(js),
        drift_detected=bool(p_value < alpha),
    )


# ---------------------------------------------------------------------------
# Jensen–Shannon divergence
# ---------------------------------------------------------------------------


def _jsd_from_counts(p: np.ndarray, q: np.ndarray) -> float:
    """JSD (base 2, bits) from two count vectors.

    Adds a 1e-12 smoothing constant, normalises to probabilities, and
    returns ``0.5 * (KL(p || m) + KL(q || m))`` where ``m = 0.5*(p+q)``.
    Used by both :func:`jensen_shannon` and :func:`score_distribution_jsd`
    so that the bin layout — not the JSD math — is the only difference.
    """
    p = p.astype(float) + 1e-12
    q = q.astype(float) + 1e-12
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    kl_pm = float(np.sum(p * np.log2(p / m)))
    kl_qm = float(np.sum(q * np.log2(q / m)))
    return 0.5 * (kl_pm + kl_qm)


def jensen_shannon(hist: pd.Series, new: pd.Series, *, bins: int = 30) -> float:
    """
    Jensen–Shannon divergence (base 2, in bits) between two empirical
    distributions.

    For numeric series the distributions are histogrammed onto a shared
    range with ``bins`` bins. For categorical / string series the value
    counts over the union of categories are used directly.

    Returns a value in ``[0, 1]`` (Shannon units / bits). 0 means
    identical, 1 means disjoint domains. Matches Pinto et al. 2019
    (SAMM, KDD-ADF) Fig. 5 axis convention and the bounded form of
    Lin 1991's original JSD definition.
    """

    if hist.empty or new.empty:
        return float("nan")

    is_numeric = pd.api.types.is_numeric_dtype(hist) and pd.api.types.is_numeric_dtype(new)

    if is_numeric:
        h = pd.to_numeric(hist, errors="coerce").dropna().to_numpy().astype(float)
        nn = pd.to_numeric(new, errors="coerce").dropna().to_numpy().astype(float)
        if h.size == 0 or nn.size == 0:
            return float("nan")
        lo = float(min(h.min(), nn.min()))
        hi = float(max(h.max(), nn.max()))
        if hi <= lo:
            return 0.0
        edges = np.linspace(lo, hi, bins + 1)
        p, _ = np.histogram(h, bins=edges, density=False)
        q, _ = np.histogram(nn, bins=edges, density=False)
    else:
        h_counts = hist.dropna().astype(str).value_counts()
        n_counts = new.dropna().astype(str).value_counts()
        categories = sorted(set(h_counts.index) | set(n_counts.index))
        if not categories:
            return float("nan")
        p = np.array([h_counts.get(c, 0) for c in categories], dtype=float)
        q = np.array([n_counts.get(c, 0) for c in categories], dtype=float)

    return _jsd_from_counts(p, q)


# ---------------------------------------------------------------------------
# Per-feature & label drift sweeps
# ---------------------------------------------------------------------------


def per_feature_drift(
    hist_df: pd.DataFrame,
    new_df: pd.DataFrame,
    numeric_cols: Sequence[str],
    cat_cols: Sequence[str],
    alpha: float = 0.01,
) -> pd.DataFrame:
    """
    Run KS / χ² for every requested column and return one row per feature.

    Columns absent from either frame are silently skipped (the report will
    just not contain a row for them).
    """

    rows: List[Dict[str, Any]] = []
    for col in numeric_cols:
        if col not in hist_df.columns or col not in new_df.columns:
            continue
        rows.append(ks_drift(hist_df[col], new_df[col], alpha=alpha).to_dict())
    for col in cat_cols:
        if col not in hist_df.columns or col not in new_df.columns:
            continue
        rows.append(chi2_drift(hist_df[col], new_df[col], alpha=alpha).to_dict())

    if not rows:
        return pd.DataFrame(
            columns=[
                "feature",
                "kind",
                "statistic",
                "p_value",
                "js_distance",
                "drift_detected",
            ]
        )
    return pd.DataFrame(rows)


def label_drift(
    hist_df: pd.DataFrame,
    new_df: pd.DataFrame,
    label_col: str,
    alpha: float = 0.01,
) -> DriftReport:
    """χ² test on the binary label distribution (prior-probability drift)."""

    if label_col not in hist_df.columns or label_col not in new_df.columns:
        return DriftReport(
            feature=label_col,
            kind="label",
            statistic=float("nan"),
            p_value=float("nan"),
            js_distance=float("nan"),
            drift_detected=False,
        )
    report = chi2_drift(hist_df[label_col], new_df[label_col], alpha=alpha)
    # Re-tag as a label test instead of a generic categorical one.
    return DriftReport(
        feature=label_col,
        kind="label",
        statistic=report.statistic,
        p_value=report.p_value,
        js_distance=report.js_distance,
        drift_detected=report.drift_detected,
    )


# ---------------------------------------------------------------------------
# Performance loss stream (input to ADWIN)
# ---------------------------------------------------------------------------


def performance_loss_stream(
    scored_df: pd.DataFrame,
    date_col: str,
    label_col: str,
    score_col: str = "interaction_probs",
) -> np.ndarray:
    """
    Build the per-row binary log-loss stream sorted by date.

    Used as input to :func:`adwin_detect`. ``score_col`` may point at either
    a probability column (``interaction_probs``) or a logit column
    (``interaction_logits``); logits are passed through a sigmoid before
    log-loss.
    """

    required = {date_col, label_col, score_col}
    missing = required - set(scored_df.columns)
    if missing:
        raise KeyError(
            f"performance_loss_stream missing columns {sorted(missing)}; "
            f"frame has {list(scored_df.columns)}"
        )

    df = scored_df[[date_col, label_col, score_col]].copy()
    df = df.dropna(subset=[date_col, label_col, score_col])
    if df.empty:
        return np.array([], dtype=float)

    if not pd.api.types.is_datetime64_any_dtype(df[date_col]):
        df[date_col] = pd.to_datetime(df[date_col], utc=True, errors="coerce")
        df = df.dropna(subset=[date_col])

    df = df.sort_values(date_col, kind="mergesort").reset_index(drop=True)

    raw_scores = df[score_col].astype(float).to_numpy()
    if score_col == "interaction_logits" or raw_scores.min() < 0.0 or raw_scores.max() > 1.0:
        # Treat as logits → sigmoid.
        probs = 1.0 / (1.0 + np.exp(-raw_scores))
    else:
        probs = raw_scores

    eps = 1e-7
    probs = np.clip(probs, eps, 1.0 - eps)
    labels = (
        pd.to_numeric(df[label_col], errors="coerce").fillna(0).to_numpy() > 0
    ).astype(float)
    loss = -(labels * np.log(probs) + (1.0 - labels) * np.log(1.0 - probs))
    return loss.astype(float)


# ---------------------------------------------------------------------------
# SAMM: Score-distribution signal (Pinto et al. KDD-ADF 2019)
# ---------------------------------------------------------------------------


def score_distribution_jsd(
    ref_scores: pd.Series,
    test_scores: pd.Series,
    bins: int = 50,
    bin_method: str = "quantile",
) -> float:
    """
    JSD between histograms of model output scores from reference and test
    windows.

    Unlike :func:`jensen_shannon` (which uses equal-width bins), this
    function supports configurable binning strategies tuned for skewed
    score distributions such as ``interaction_probs``.

    Parameters
    ----------
    ref_scores, test_scores:
        1-D numeric series of model output probabilities (e.g.
        ``interaction_probs``).
    bins:
        Number of histogram bins.
    bin_method:
        ``"quantile"`` — bin edges from quantiles of the combined data.
        ``"log"``      — log-spaced bins in ``[eps, 1]``.
        ``"uniform"``  — equal-width bins (same as ``jensen_shannon``).

    Returns
    -------
    float
        JSD in ``[0, 1]`` (Shannon units / bits). Matches Pinto et al.
        2019 (SAMM, KDD-ADF) Fig. 5 axis convention and the bounded
        form of Lin 1991's original JSD definition.
    """

    r = pd.to_numeric(ref_scores, errors="coerce").dropna().to_numpy().astype(float)
    t = pd.to_numeric(test_scores, errors="coerce").dropna().to_numpy().astype(float)
    if r.size == 0 or t.size == 0:
        return float("nan")

    if bin_method == "quantile":
        combined = np.concatenate([r, t])
        quantiles = np.linspace(0.0, 1.0, bins + 1)
        edges = np.unique(np.quantile(combined, quantiles))
        if len(edges) < 3:
            edges = np.linspace(float(combined.min()), float(combined.max()), bins + 1)
    elif bin_method == "log":
        eps = 1e-8
        edges = np.concatenate(
            [[0.0], np.logspace(np.log10(eps), 0.0, bins)]
        )
        edges = np.unique(edges)
    else:  # uniform
        lo = float(min(r.min(), t.min()))
        hi = float(max(r.max(), t.max()))
        if hi <= lo:
            return 0.0
        edges = np.linspace(lo, hi, bins + 1)

    p, _ = np.histogram(r, bins=edges, density=False)
    q, _ = np.histogram(t, bins=edges, density=False)

    # Base 2 (Shannon/bits): JSD in [0, 1]. Matches SAMM Fig. 5 axis.
    # Threshold-crossings are unit-invariant because the bootstrap null
    # below is computed via the same function, so signal and threshold
    # scale together.
    return _jsd_from_counts(p, q)


def stepd_two_proportion(
    n_hist: int,
    n_hist_errors: int,
    n_fresh: int,
    n_fresh_errors: int,
    alpha: float = 0.01,
) -> Dict[str, Any]:
    """
    STEPD-style pooled two-proportion z-test on classifier error rate.

    Compares the error rate of a classifier on two cohorts — a historical
    window (training-era predictions) and a fresh window (post-cutoff
    predictions). Used in `drift_detection` Phase 2 as a confirmatory
    comparative signal alongside SAMM's label-free JSD: SAMM watches the
    score distribution, STEPD watches actual correctness.

    Note on STEPD's classical form: the original Nishida & Yamauchi 2007
    formulation slides ``w_new`` within a stream and tests "recent vs.
    older" error rates online. Here we operate on two fixed cohorts
    already partitioned upstream (historical = val_predictions, fresh =
    multirec_fresh_predictions), so the sliding-window machinery is
    unnecessary — the comparison reduces to a single pooled-variance
    two-proportion z-test. This is the same statistical core STEPD uses;
    only the windowing layer is omitted.

    Parameters
    ----------
    n_hist, n_fresh
        Sample size of each cohort.
    n_hist_errors, n_fresh_errors
        Count of incorrect predictions in each cohort (using the binary
        threshold defined upstream).
    alpha
        Two-sided significance level for the alarm.

    Returns
    -------
    dict with keys
        ``n_hist, n_fresh, error_rate_hist, error_rate_fresh,
        rate_delta, z, p_value, alarm``.
        ``alarm`` is True when the two-sided test rejects equal error rates
        at the requested ``alpha``.
    """

    null_result: Dict[str, Any] = {
        "n_hist": int(n_hist),
        "n_fresh": int(n_fresh),
        "error_rate_hist": None,
        "error_rate_fresh": None,
        "rate_delta": None,
        "z": None,
        "p_value": None,
        "alarm": False,
    }

    if n_hist <= 0 or n_fresh <= 0:
        return null_result

    p_hist = n_hist_errors / n_hist
    p_fresh = n_fresh_errors / n_fresh
    p_pool = (n_hist_errors + n_fresh_errors) / (n_hist + n_fresh)

    var = p_pool * (1.0 - p_pool) * (1.0 / n_hist + 1.0 / n_fresh)
    if var <= 0.0:
        result = {**null_result}
        result["error_rate_hist"] = float(p_hist)
        result["error_rate_fresh"] = float(p_fresh)
        result["rate_delta"] = float(p_fresh - p_hist)
        result["z"] = 0.0
        result["p_value"] = 1.0
        result["alarm"] = False
        return result

    z = (p_fresh - p_hist) / float(np.sqrt(var))
    p_value = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))

    return {
        "n_hist": int(n_hist),
        "n_fresh": int(n_fresh),
        "error_rate_hist": float(p_hist),
        "error_rate_fresh": float(p_fresh),
        "rate_delta": float(p_fresh - p_hist),
        "z": float(z),
        "p_value": p_value,
        "alarm": bool(p_value < alpha),
    }


def compute_signal_threshold(
    signal_values: Sequence[float],
    percentile: float = 95.0,
) -> float:
    """
    Empirical percentile threshold from training-period JSD signal values.

    With the project's ~20–28 training-period values, direct
    ``np.percentile`` suffices — no SPEAR streaming estimation needed.
    """

    arr = np.asarray(signal_values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    return float(np.percentile(arr, percentile))


# ---------------------------------------------------------------------------
# SAMM: MIC time-correlation filter
# ---------------------------------------------------------------------------


def mic_time_correlation(
    df: pd.DataFrame,
    date_col: str,
    feature_cols: list[str],
    n_permutations: int = 60,
    alpha: float = 0.05,
) -> Dict[str, Dict[str, Any]]:
    """
    Identify features that correlate with time using mutual information
    with a permutation-based significance threshold.

    Features flagged as time-correlated should be excluded from the GBDT
    explanation model to avoid trivial explanations ("drift was caused by
    the date being different").

    Parameters
    ----------
    df:
        Combined R + T data with a parseable date column.
    date_col:
        Column containing dates.
    feature_cols:
        Candidate feature columns to test.
    n_permutations:
        Number of permutation shuffles for the null threshold (paper
        recommends M >= 60).
    alpha:
        Significance level. The ``(1 - alpha)`` percentile of the
        permutation distribution is used as the threshold.

    Returns
    -------
    dict
        ``{feature: {"mic": float, "threshold": float, "correlated": bool}}``.
    """

    from sklearn.feature_selection import mutual_info_regression

    if date_col not in df.columns:
        return {}

    work = df[[date_col] + [c for c in feature_cols if c in df.columns]].copy()
    if not pd.api.types.is_datetime64_any_dtype(work[date_col]):
        work[date_col] = pd.to_datetime(work[date_col], utc=True, errors="coerce")
    work = work.dropna(subset=[date_col])
    if work.empty:
        return {}

    # Aggregate per date — mean for numeric, mode for others.
    agg_funcs = {}
    valid_cols: list[str] = []
    for col in feature_cols:
        if col not in work.columns:
            continue
        if pd.api.types.is_numeric_dtype(work[col]):
            agg_funcs[col] = "mean"
        else:
            agg_funcs[col] = lambda s: s.mode().iloc[0] if not s.mode().empty else np.nan
        valid_cols.append(col)

    if not valid_cols:
        return {}

    agged = work.groupby(date_col, sort=True).agg(agg_funcs).reset_index()
    # Date ordinal as the time axis.
    date_ordinal = (
        agged[date_col].astype("int64") // 10**9
    ).to_numpy().astype(float).reshape(-1, 1)

    if agged.shape[0] < 5:
        logger.warning(
            "MIC: only %d unique dates — too few for reliable MI estimation.",
            agged.shape[0],
        )
        return {}

    results: Dict[str, Dict[str, Any]] = {}
    rng = np.random.default_rng(42)

    for col in valid_cols:
        vals = pd.to_numeric(agged[col], errors="coerce").to_numpy().astype(float)
        mask = np.isfinite(vals) & np.isfinite(date_ordinal.ravel())
        if mask.sum() < 5:
            continue

        x = vals[mask].reshape(-1, 1)
        y = date_ordinal.ravel()[mask]

        observed_mi = float(mutual_info_regression(x, y, random_state=42)[0])

        # Permutation null distribution. Vary the kNN-MI estimator's
        # random_state per iteration so the null reflects both
        # permutation noise AND estimator stochasticity (vs. the prior
        # implementation which pinned random_state=42 inside the loop).
        perm_mis = np.empty(n_permutations, dtype=float)
        for i in range(n_permutations):
            y_perm = rng.permutation(y)
            perm_mis[i] = float(
                mutual_info_regression(x, y_perm, random_state=42 + i + 1)[0]
            )

        threshold = float(np.percentile(perm_mis, 100.0 * (1.0 - alpha)))
        results[col] = {
            "mic": observed_mi,
            "threshold": threshold,
            "correlated": bool(observed_mi > threshold),
        }

    return results


# ---------------------------------------------------------------------------
# SAMM: GBDT explanation model
# ---------------------------------------------------------------------------


def _fit_gbdt_preprocessor(
    df_train: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[Dict[str, Dict[str, int]], Dict[str, float]]:
    """
    Fit label encoders + median imputers on a training-only frame.

    Returns ``(encoders, medians)``. ``encoders`` maps categorical column
    names to ``{value: code}`` dicts. ``medians`` maps every column to its
    fit-time median (used for imputation; for unseen categorical values
    we fall back to the median code).

    Pulled out of :func:`_prepare_gbdt_frames` so :func:`compute_roc_validation`
    can fit *per fold* and avoid the train/test leak that biased AUC.
    """

    encoders: Dict[str, Dict[str, int]] = {}
    medians: Dict[str, float] = {}

    for c in feature_cols:
        if c not in df_train.columns:
            continue
        col = df_train[c]
        if pd.api.types.is_numeric_dtype(col):
            numeric = pd.to_numeric(col, errors="coerce")
        else:
            uniq = col.dropna().astype(str).unique()
            encoders[c] = {v: i for i, v in enumerate(uniq)}
            numeric = col.astype(str).map(encoders[c]).astype(float)
        if numeric.notna().any():
            medians[c] = float(numeric.median())
        else:
            medians[c] = 0.0

    return encoders, medians


def _apply_gbdt_preprocessor(
    df: pd.DataFrame,
    feature_cols: list[str],
    encoders: Dict[str, Dict[str, int]],
    medians: Dict[str, float],
) -> pd.DataFrame:
    """
    Apply a previously-fit ``(encoders, medians)`` preprocessor to ``df``.

    Unseen categorical values are mapped to NaN then imputed with the
    fit-time median code (sklearn ``handle_unknown="ignore"`` semantics).
    """

    out = pd.DataFrame(index=df.index)
    for c in feature_cols:
        if c not in df.columns:
            continue
        if c in encoders:
            mapped = df[c].astype(str).map(encoders[c])
            out[c] = pd.to_numeric(mapped, errors="coerce")
        else:
            out[c] = pd.to_numeric(df[c], errors="coerce")
        out[c] = out[c].fillna(medians.get(c, 0.0))
    return out


def _prepare_gbdt_frames(
    ref_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """
    Prepare R and T DataFrames for GBDT training (global, R∪T-fit).

    Used by :func:`train_explanation_gbdt` where the model is fit on the
    full R+T population (no held-out test split → no leak risk).

    Cross-validated AUC estimation uses :func:`_fit_gbdt_preprocessor`
    inside the fold loop instead.
    """

    cols = [c for c in feature_cols if c in ref_df.columns and c in test_df.columns]
    if not cols:
        return pd.DataFrame(), pd.DataFrame(), []

    combined = pd.concat([ref_df[cols], test_df[cols]], ignore_index=True)
    encoders, medians = _fit_gbdt_preprocessor(combined, cols)
    r = _apply_gbdt_preprocessor(ref_df[cols], cols, encoders, medians)
    t = _apply_gbdt_preprocessor(test_df[cols], cols, encoders, medians)

    valid = [c for c in cols if not (r[c].isna().all() or t[c].isna().all())]
    if len(valid) < len(cols):
        r = r[valid]
        t = t[valid]

    return r, t, valid


def train_explanation_gbdt(
    ref_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    n_estimators: int = 50,
    max_depth: int = 5,
) -> tuple:
    """
    Train a GBDT to separate reference (label 0) from test (label 1) data.

    Returns
    -------
    (model, feature_importance_df, event_scores_df)
        - ``model``: fitted ``GradientBoostingClassifier``.
        - ``feature_importance_df``: ``(feature, importance, rank)`` sorted
          descending.
        - ``event_scores_df``: T-window rows with an ``alarm_score`` column
          (GBDT predicted probability — higher = more anomalous).
    """

    from sklearn.ensemble import GradientBoostingClassifier

    r, t, cols = _prepare_gbdt_frames(ref_df, test_df, feature_cols)
    if not cols:
        raise ValueError("No valid feature columns for GBDT explanation model.")

    X = pd.concat([r, t], ignore_index=True).to_numpy(dtype=float)
    y = np.concatenate([np.zeros(len(r)), np.ones(len(t))])

    model = GradientBoostingClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=42,
    )
    model.fit(X, y)

    # Feature importance.
    importances = model.feature_importances_
    imp_df = pd.DataFrame({
        "feature": cols,
        "importance": importances,
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    imp_df["rank"] = range(1, len(imp_df) + 1)

    # Event scores for T-window rows.
    t_probs = model.predict_proba(t.to_numpy(dtype=float))[:, 1]
    event_df = test_df.copy()
    event_df["alarm_score"] = t_probs

    return model, imp_df, event_df


def compute_roc_validation(
    ref_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    n_splits: int = 5,
    n_estimators: int = 50,
    max_depth: int = 5,
    alarm_threshold: float = 0.6,
) -> Dict[str, Any]:
    """
    Cross-validated ROC AUC on the R-vs-T classification.

    An AUC significantly above 0.5 means R and T are distinguishable →
    genuine drift (``"alarm"``). AUC near 0.5 → indistinguishable
    (``"valley"``).
    """

    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    cols = [c for c in feature_cols if c in ref_df.columns and c in test_df.columns]
    if not cols:
        return {"auc_mean": float("nan"), "auc_std": float("nan"), "verdict": "valley"}

    # Combine R and T but keep raw — fit preprocessing per fold below to
    # avoid the leak that previously inflated AUC (medians + label encoders
    # were fit on R∪T and then evaluated on the same rows).
    raw = pd.concat([ref_df[cols], test_df[cols]], ignore_index=True)
    y = np.concatenate([np.zeros(len(ref_df)), np.ones(len(test_df))])

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    aucs: list[float] = []

    for train_idx, test_idx in skf.split(raw, y):
        train_slice = raw.iloc[train_idx]
        test_slice = raw.iloc[test_idx]
        encoders, medians = _fit_gbdt_preprocessor(train_slice, cols)
        X_tr = _apply_gbdt_preprocessor(train_slice, cols, encoders, medians).to_numpy(dtype=float)
        X_te = _apply_gbdt_preprocessor(test_slice, cols, encoders, medians).to_numpy(dtype=float)

        clf = GradientBoostingClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42,
        )
        clf.fit(X_tr, y[train_idx])
        probs = clf.predict_proba(X_te)[:, 1]
        aucs.append(float(roc_auc_score(y[test_idx], probs)))

    auc_mean = float(np.mean(aucs))
    auc_std = float(np.std(aucs))
    verdict = "alarm" if auc_mean > alarm_threshold else "valley"

    return {"auc_mean": auc_mean, "auc_std": auc_std, "verdict": verdict}


def compute_validation_curve(
    ref_scores: pd.Series,
    test_scores: pd.Series,
    event_alarm_scores: pd.Series,
    bins: int = 50,
    bin_method: str = "quantile",
    n_steps: int = 20,
) -> List[Dict[str, Any]]:
    """
    Validation curve: progressively remove the most anomalous T events
    and recompute the score-distribution JSD.

    For a true alarm, the signal drops as anomalous events are removed.
    For a false positive (valley), the signal stays flat.

    Parameters
    ----------
    ref_scores:
        Model scores from the reference window.
    test_scores:
        Model scores from the test window (same length as
        ``event_alarm_scores``).
    event_alarm_scores:
        GBDT alarm scores for each T event — higher = more anomalous.
    """

    r = pd.to_numeric(ref_scores, errors="coerce").dropna()
    t = pd.to_numeric(test_scores, errors="coerce").dropna()
    alarm = pd.to_numeric(event_alarm_scores, errors="coerce").dropna()

    if r.empty or t.empty or alarm.empty:
        return []

    # Align test scores and alarm scores by index. Both are expected to
    # share the original test_df index (alarm = test_df.copy()'s index;
    # test_scores = test_df[score_col].dropna()). Empty intersection or
    # severe shrinkage indicates an upstream index reset that breaks the
    # row-to-row pairing — fall back to positional alignment with a
    # logged warning rather than silently scoring against wrong pairs.
    common_idx = t.index.intersection(alarm.index)
    coverage = len(common_idx) / max(min(len(t), len(alarm)), 1)
    if coverage < 0.5 and len(t) == len(alarm):
        logger.warning(
            "validation_curve: index intersection covers only %.1f%% of rows "
            "(%d / %d) but lengths match (%d). Falling back to positional "
            "alignment — verify upstream index preservation.",
            100 * coverage, len(common_idx), min(len(t), len(alarm)), len(t),
        )
        t = pd.Series(t.values, index=range(len(t)))
        alarm = pd.Series(alarm.values, index=range(len(alarm)))
    else:
        t = t.loc[common_idx]
        alarm = alarm.loc[common_idx]

    # Sort by alarm score descending.
    order = alarm.sort_values(ascending=False).index
    t_sorted = t.loc[order]

    n_total = len(t_sorted)
    curve: List[Dict[str, Any]] = []

    # Step 0: full T.
    full_signal = score_distribution_jsd(r, t_sorted, bins=bins, bin_method=bin_method)
    curve.append({"n_removed": 0, "pct_removed": 0.0, "signal": full_signal})

    for step in range(1, n_steps + 1):
        k = int(n_total * step / n_steps)
        if k >= n_total:
            break
        remaining = t_sorted.iloc[k:]
        if remaining.empty:
            break
        signal = score_distribution_jsd(r, remaining, bins=bins, bin_method=bin_method)
        curve.append({
            "n_removed": k,
            "pct_removed": round(k / n_total, 4),
            "signal": signal,
        })

    return curve


# ===========================================================================
# Layered HHT-AG detector primitives
# ===========================================================================
#
# These helpers back the five-layer forward detector described in
# ``docs/DATA_DRIFT.md``. They consume the calibration artefact emitted
# by ``drift_profiling.compute_drift_calibration`` to pick per-feature
# thresholds instead of using flat α-levels.


# Layer-0 -------------------------------------------------------------------


def schema_vocabulary_guard(
    ref_df: pd.DataFrame,
    test_df: pd.DataFrame,
    primary_features: Sequence[str],
    min_rows: int = 50,
) -> Dict[str, Any]:
    """Layer-0 sanity check.

    Returns a dict with:

    - ``ok`` (bool): True only if both cohorts are large enough and no
      primary feature in ``test_df`` contains a categorical value unseen
      in ``ref_df``.
    - ``reason`` (str | None): human-readable explanation when ``ok`` is
      False.
    - ``unseen_categories``: ``{feature: [values, ...]}`` for any primary
      feature that introduced new categories in ``test_df``. An unseen
      value in an ``abrupt``-pattern feature like ``Auction Type`` is a
      maximum-severity P(X) event (historical σ_PX = 1.0 in profiling).
    - ``n_ref``, ``n_test``: row counts.

    The guard does not look at non-primary features — Layer-1's
    per-feature σ_PX handles those at the right resolution.
    """

    out: Dict[str, Any] = {
        "ok": True,
        "reason": None,
        "unseen_categories": {},
        "n_ref": int(len(ref_df)),
        "n_test": int(len(test_df)),
    }

    if len(ref_df) < min_rows or len(test_df) < min_rows:
        out["ok"] = False
        out["reason"] = (
            f"insufficient_rows: ref={len(ref_df)} test={len(test_df)} "
            f"(min={min_rows})"
        )
        return out

    unseen: Dict[str, List[str]] = {}
    for feature in primary_features:
        if feature not in ref_df.columns or feature not in test_df.columns:
            continue
        # Vocabulary guard is meaningful only for categoricals — for
        # continuous numerics every fresh batch trivially introduces new
        # exact values, which would warn forever without informing.
        # Layer 1a's per-feature σ_PX handles numeric drift at the right
        # binned resolution.
        ref_series = ref_df[feature]
        if pd.api.types.is_numeric_dtype(ref_series) and not pd.api.types.is_bool_dtype(ref_series):
            continue
        ref_vals = set(pd.Series(ref_series).dropna().astype(str).unique())
        test_vals = set(pd.Series(test_df[feature]).dropna().astype(str).unique())
        new = sorted(test_vals - ref_vals)
        if new:
            unseen[feature] = new
    if unseen:
        out["unseen_categories"] = unseen
        out["ok"] = False
        out["reason"] = (
            f"unseen_categories_in_primary_features: "
            f"{', '.join(sorted(unseen.keys()))}"
        )
    return out


# Layer-1 -------------------------------------------------------------------


def load_feature_calibration(
    calibration: Mapping[str, Any] | str | Path,
) -> Dict[str, Any]:
    """Accept either an already-loaded calibration dict (from Kedro
    JSONDataset) or a path to the JSON file produced by
    ``compute_drift_calibration`` in ``drift_profiling``."""

    if isinstance(calibration, Mapping):
        return dict(calibration)
    path = Path(calibration)
    with path.open("r") as fh:
        return json.load(fh)


def feature_calibration_verdict(
    feature: str,
    observed_sigma: float,
    calibration: Mapping[str, Any],
    seasonal_k: float = 2.0,
    fallback_threshold: float = 0.10,
) -> Dict[str, Any]:
    """Decide whether ``observed_sigma`` (current σ_PX for ``feature``)
    trips an alarm under the historical calibration.

    Threshold logic, gated by the feature's Webb pattern:

    - ``abrupt``     → alarm if ``observed_sigma >= p99``.
    - ``recurring``  → alarm if ``observed_sigma >= mean + seasonal_k * std``
      (seasonal residual envelope; profiling shows Country and
      "Number of Winning Bids" follow seasonal patterns and would
      otherwise trip the detector at every seasonal trough).
    - ``none`` / unknown → alarm if ``observed_sigma >= p95``.
    - ``incremental`` / ``gradual`` → same as ``none`` (we treat them as
      "above the historical envelope" without further pattern gating —
      pattern continuity is profiling-side concern).

    Features absent from the calibration fall back to
    ``fallback_threshold`` (default 0.10, the Webb 2016 abrupt cutoff).
    """

    per_feature = calibration.get("per_feature", {}) or {}
    info = per_feature.get(feature)
    if info is None:
        return {
            "feature": feature,
            "observed_sigma": float(observed_sigma),
            "pattern": "unknown",
            "threshold": float(fallback_threshold),
            "threshold_rule": "fallback",
            "alarm": bool(observed_sigma >= fallback_threshold),
        }

    pattern = str(info.get("pattern", "none"))
    p95 = float(info.get("p95_sigma_PX", 0.0))
    p99 = float(info.get("p99_sigma_PX", 0.0))
    mean = float(info.get("mean_sigma_PX", 0.0))
    std = float(info.get("std_sigma_PX", 0.0))

    if pattern == "abrupt":
        threshold = p99
        rule = "p99 (abrupt)"
    elif pattern == "recurring":
        threshold = mean + seasonal_k * std
        rule = f"mean + {seasonal_k}*std (recurring seasonal envelope)"
    else:
        threshold = p95
        rule = f"p95 ({pattern})"

    return {
        "feature": feature,
        "observed_sigma": float(observed_sigma),
        "pattern": pattern,
        "threshold": float(threshold),
        "threshold_rule": rule,
        "alarm": bool(observed_sigma >= threshold),
    }


def per_feature_sigma_px(
    ref_df: pd.DataFrame,
    test_df: pd.DataFrame,
    numeric_cols: Sequence[str],
    categorical_cols: Sequence[str],
    n_bins: int = 5,
) -> pd.DataFrame:
    """Compute σ_PX (binned-Hellinger) per feature between two cohorts.

    Thin wrapper around ``covariate_drift_magnitude`` in
    ``utils/drift_profiling.py`` so the forward detector and the
    historical profiler share one Hellinger implementation.

    Returns a DataFrame with columns: ``feature``, ``kind``,
    ``hellinger``. The detector uses per-feature thresholds, so the
    profiling-side aggregate is dropped.
    """

    raw = covariate_drift_magnitude(
        ref_df=ref_df,
        test_df=test_df,
        numeric_cols=list(numeric_cols),
        cat_cols=list(categorical_cols),
        n_bins=n_bins,
    )
    per_feat = raw.get("per_feature", {}) or {}
    numeric_set = set(numeric_cols)
    rows: List[Dict[str, Any]] = []
    for feature, hell in per_feat.items():
        rows.append(
            {
                "feature": str(feature),
                "kind": "numeric" if feature in numeric_set else "categorical",
                "hellinger": float(hell) if hell is not None else float("nan"),
            }
        )
    return pd.DataFrame(rows, columns=["feature", "kind", "hellinger"])


def per_class_sigma_pxgiveny(
    ref_df: pd.DataFrame,
    test_df: pd.DataFrame,
    class_col: str,
    numeric_cols: Sequence[str],
    categorical_cols: Sequence[str],
    classes: Sequence[str],
    n_bins: int = 5,
    min_class_n: int = 30,
) -> pd.DataFrame:
    """Compute σ_PXgivenY (Webb 2018 eq. 9) per class between two cohorts.

    The profiling implementation
    (:func:`class_conditional_covariate_magnitude`) expects ``class_cols``
    as a list of *binary indicator columns* (e.g. ``["Sold", "Inquiry",
    "PreBid"]``) and uses a first-match priority rule. The forward
    detector receives the same interaction-type columns: if ``class_col``
    is the multinomial label (e.g. ``"Interaction Type"`` with values
    ``Sold``/``Inquiry``/``PreBid``), we transparently derive the
    indicator columns on the fly so the same eq. 9 estimator can be
    reused without changes.

    Returns one row per requested class in ``classes`` with columns:
    ``scope`` (class name), ``hellinger``, ``n_ref``, ``n_test``.
    """

    classes = list(classes)
    ref_copy = ref_df
    test_copy = test_df
    indicator_cols: List[str] = []

    # If indicator columns already exist for each requested class, use
    # them directly; otherwise build temporary indicators from the
    # multinomial ``class_col`` value.
    have_indicators = all(
        cls in ref_df.columns and cls in test_df.columns for cls in classes
    )
    if have_indicators:
        indicator_cols = classes
    else:
        if class_col not in ref_df.columns or class_col not in test_df.columns:
            return pd.DataFrame(
                columns=["scope", "hellinger", "n_ref", "n_test"]
            )
        ref_copy = ref_df.copy()
        test_copy = test_df.copy()
        for cls in classes:
            tmp = f"__cls_{cls}"
            ref_copy[tmp] = (ref_copy[class_col].astype(str) == str(cls)).astype(int)
            test_copy[tmp] = (test_copy[class_col].astype(str) == str(cls)).astype(int)
            indicator_cols.append(tmp)

    raw = class_conditional_covariate_magnitude(
        ref_df=ref_copy,
        test_df=test_copy,
        class_cols=indicator_cols,
        numeric_cols=list(numeric_cols),
        cat_cols=list(categorical_cols),
        n_bins=n_bins,
        min_class_n=min_class_n,
    )
    per_class = raw.get("per_class", {}) or {}
    rows: List[Dict[str, Any]] = []
    for indicator, info in per_class.items():
        # Map indicator back to user-facing class name (strip __cls_ prefix
        # for temporary indicators).
        scope = indicator[len("__cls_") :] if indicator.startswith("__cls_") else indicator
        rows.append(
            {
                "scope": str(scope),
                "hellinger": float(info.get("hellinger", float("nan"))),
                "n_ref": int(info.get("n_ref", 0)),
                "n_test": int(info.get("n_test", 0)),
                "active": bool(info.get("active", False)),
            }
        )
    return pd.DataFrame(rows, columns=["scope", "hellinger", "n_ref", "n_test", "active"])


# Layer-2 -------------------------------------------------------------------


def bootstrap_jsd_null(
    scores: pd.Series,
    sample_size: int,
    n_bootstrap: int = 200,
    bins: int = 50,
    bin_method: str = "quantile",
    seed: int = 1729,
) -> Dict[str, float]:
    """Bootstrap a null distribution for SAMM JSD on ``scores``.

    Splits ``scores`` into two random halves (``sample_size`` rows each)
    ``n_bootstrap`` times, computes JSD between them, and returns
    p50/p95/p99 + mean/std. The resulting p95 is the no-drift baseline
    threshold for the production SAMM signal — replaces the original
    warmup branch which silenced alarms for the first five runs.

    Sampling is **with replacement** when ``2 * sample_size > len(scores)``
    so the bootstrap stays defined on the typical Phase-1 cohort sizes.
    """

    s = pd.to_numeric(scores, errors="coerce").dropna().to_numpy().astype(float)
    if s.size < 2 or sample_size < 1:
        return {"p50": float("nan"), "p95": float("nan"), "p99": float("nan"),
                "mean": float("nan"), "std": float("nan"), "n_bootstrap": 0}

    rng = np.random.default_rng(seed)
    replace = (2 * sample_size > s.size)
    sample_size = min(sample_size, s.size if replace else s.size // 2)

    jsds: List[float] = []
    for _ in range(int(n_bootstrap)):
        a = rng.choice(s, size=sample_size, replace=replace)
        b = rng.choice(s, size=sample_size, replace=replace)
        jsd = score_distribution_jsd(
            pd.Series(a), pd.Series(b), bins=bins, bin_method=bin_method
        )
        if np.isfinite(jsd):
            jsds.append(float(jsd))

    if not jsds:
        return {"p50": float("nan"), "p95": float("nan"), "p99": float("nan"),
                "mean": float("nan"), "std": float("nan"), "n_bootstrap": 0}

    arr = np.asarray(jsds, dtype=float)
    return {
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=0)),
        "n_bootstrap": int(arr.size),
    }


def stratified_score_jsd(
    ref_df: pd.DataFrame,
    test_df: pd.DataFrame,
    score_col: str,
    class_col: str,
    classes: Sequence[str],
    bins: int = 50,
    bin_method: str = "quantile",
) -> Dict[str, float]:
    """SAMM JSD on ``score_col`` stratified by ``class_col``.

    Returns ``{class_name: jsd}`` for each class in ``classes`` that has
    non-empty support in both cohorts; classes with empty support are
    omitted. Mirrors the σ_PXgivenY decomposition — a global JSD averages
    the within-class structural drift out (which is exactly what
    profiling shows is the dominant signal).
    """

    out: Dict[str, float] = {}
    for cls in classes:
        ref_slice = ref_df[ref_df[class_col].astype(str) == str(cls)]
        test_slice = test_df[test_df[class_col].astype(str) == str(cls)]
        if ref_slice.empty or test_slice.empty:
            continue
        jsd = score_distribution_jsd(
            ref_slice[score_col],
            test_slice[score_col],
            bins=bins,
            bin_method=bin_method,
        )
        if np.isfinite(jsd):
            out[str(cls)] = float(jsd)
    return out


# Layer-3 -------------------------------------------------------------------


def regularise_drift_points(
    points: Sequence[DriftPoint],
    min_distance: int,
) -> List[DriftPoint]:
    """Drop ADWIN change points that are closer together than
    ``min_distance`` indices. Keeps the *earliest* point in each cluster.

    Profiling motivation: the per-row log-loss stream is noisy enough
    that ADWIN can fire several change points within a few buckets, each
    of which would be reported as an independent alarm. The regulariser
    collapses such clusters so the operator sees one drift event per
    cluster, not three.
    """

    if min_distance <= 1 or len(points) <= 1:
        return list(points)

    sorted_pts = sorted(points, key=lambda p: p.index)
    kept: List[DriftPoint] = [sorted_pts[0]]
    for pt in sorted_pts[1:]:
        if pt.index - kept[-1].index >= int(min_distance):
            kept.append(pt)
    return kept


def bootstrap_stepd_hr1_null(
    reference_df: pd.DataFrame,
    *,
    label_col: str = "Interaction",
    score_col: str = "interaction_logits",
    class_col: str = "Interaction Type",
    classes: Sequence[str] = ("Sold", "Inquiry"),
    indicator_cols_fallback: Sequence[str] = ("Sold", "Inquiry", "PreBid"),
    K_window_auctions: int = 3,
    B: int = 5000,
    min_per_class: int = 30,
    seed: int = 42,
    round_decimals: int = 4,
) -> Dict[str, Any]:
    """Paper-strict bootstrap of the STEPD `|z|` null on HR@1 (Conde et al. 2022, Eq. 3).

    For each of ``B`` draws sample ``K_window_auctions`` auctions at
    random from ``reference_df`` and compute
    ``stepd_two_proportion(fresh=S_b, hist=full_reference)``. The sorted
    arrays of `|z|` are returned so the forward detector can compute
    empirical p-values at inference time and apply Holm-Bonferroni
    across the L3c family at a user-chosen family-wise alpha.

    Notes
    -----
    * Sampling is at the **auction level**, which preserves the
      within-auction cluster correlation that breaks the textbook
      asymptotic z-null on small-cluster cohorts (10 auctions, K=3 here).
    * Per-class STEPD is reported as ``status="untestable_small_n"`` if
      the reference has fewer than ``min_per_class`` positive
      ``(Customer, Auction)`` groups for that class.
    * The class column is derived from ``indicator_cols_fallback`` when
      ``class_col`` is missing, matching the fallback in
      ``drift_stream._update_layer3``.
    """

    # Need the per-group HR@1 helpers from drift_detection (avoid hard import
    # to keep this module unit-testable in isolation; lazy-load instead).
    from pipeline_ar.pipelines.drift_detection.nodes import _per_group_hr1

    df = reference_df.copy()
    if class_col not in df.columns:
        if not all(c in df.columns for c in indicator_cols_fallback):
            return {
                "status": "untestable_missing_class_col",
                "class_col": class_col,
                "indicator_cols_fallback": list(indicator_cols_fallback),
            }
        df[class_col] = "None"
        for cls in indicator_cols_fallback:
            df.loc[df[cls].fillna(False).astype(bool), class_col] = cls

    if {label_col, score_col, "Customer ID", "Auction ID"}.difference(df.columns):
        return {
            "status": "untestable_missing_columns",
            "missing": sorted(
                {label_col, score_col, "Customer ID", "Auction ID"}.difference(df.columns)
            ),
        }

    per_group_hit, is_pos = _per_group_hr1(df, label_col, score_col)
    hit_arr = per_group_hit.to_numpy().astype(np.int64)
    auction_arr = per_group_hit.index.get_level_values("Auction ID").to_numpy()

    pos_class = (
        df.loc[is_pos, ["Customer ID", "Auction ID", class_col]]
        .drop_duplicates(["Customer ID", "Auction ID"])
        .set_index(["Customer ID", "Auction ID"])[class_col]
        .astype(str)
    )
    class_arr = pos_class.reindex(per_group_hit.index, fill_value="None").to_numpy()

    unique_auctions = list(pd.unique(auction_arr))
    n_auctions = len(unique_auctions)
    n_ref = int(len(hit_arr))
    h_ref = int(hit_arr.sum())
    if n_auctions < K_window_auctions + 1 or n_ref == 0:
        return {
            "status": "untestable_small_reference",
            "n_unique_auctions": int(n_auctions),
            "K_window_auctions": int(K_window_auctions),
            "n_reference_groups": int(n_ref),
        }

    ref_class_counts: Dict[str, Dict[str, int]] = {}
    for cls in classes:
        cm = (class_arr == str(cls))
        ref_class_counts[str(cls)] = {"n": int(cm.sum()), "hits": int(hit_arr[cm].sum())}

    rng = np.random.default_rng(seed)
    z_agg: List[float] = []
    z_class: Dict[str, List[float]] = {str(cls): [] for cls in classes}
    untestable_class: Dict[str, str] = {}
    for cls in classes:
        if ref_class_counts[str(cls)]["n"] < min_per_class:
            untestable_class[str(cls)] = "untestable_small_n_in_reference"

    for _ in range(int(B)):
        fresh_aucs = rng.choice(unique_auctions, size=int(K_window_auctions), replace=False)
        fm = np.isin(auction_arr, fresh_aucs)
        nf = int(fm.sum())
        if nf < 10:
            continue
        hf = int(hit_arr[fm].sum())
        r = stepd_two_proportion(
            n_hist=n_ref, n_hist_errors=n_ref - h_ref,
            n_fresh=nf, n_fresh_errors=nf - hf, alpha=0.01,
        )
        if r["z"] is not None:
            z_agg.append(abs(float(r["z"])))

        for cls in classes:
            cls_s = str(cls)
            if cls_s in untestable_class:
                continue
            cm = (class_arr == cls_s)
            n_ref_c = ref_class_counts[cls_s]["n"]
            h_ref_c = ref_class_counts[cls_s]["hits"]
            nfc = int((cm & fm).sum())
            if nfc < min_per_class:
                continue
            hfc = int(hit_arr[cm & fm].sum())
            rc = stepd_two_proportion(
                n_hist=n_ref_c, n_hist_errors=n_ref_c - h_ref_c,
                n_fresh=nfc, n_fresh_errors=nfc - hfc, alpha=0.01,
            )
            if rc["z"] is not None:
                z_class[cls_s].append(abs(float(rc["z"])))

    def _block(arr: List[float]) -> Dict[str, Any]:
        a = np.asarray(arr, dtype=float)
        if a.size == 0:
            return {"status": "no_valid_draws", "B_eff": 0}
        a_sorted = np.sort(a)
        return {
            "status": "tested",
            "B_eff": int(a.size),
            "z_null_sorted": [float(round(v, round_decimals)) for v in a_sorted],
            "p50_abs_z": float(round(np.percentile(a_sorted, 50), round_decimals)),
            "p95_abs_z": float(round(np.percentile(a_sorted, 95), round_decimals)),
            "p99_abs_z": float(round(np.percentile(a_sorted, 99), round_decimals)),
            "mean_abs_z": float(round(a_sorted.mean(), round_decimals)),
            "std_abs_z": float(round(a_sorted.std(), round_decimals)),
            "max_abs_z": float(round(a_sorted.max(), round_decimals)),
        }

    per_class_blocks: Dict[str, Dict[str, Any]] = {}
    for cls in classes:
        cls_s = str(cls)
        if cls_s in untestable_class:
            per_class_blocks[cls_s] = {
                "status": untestable_class[cls_s],
                "n_reference_positive_groups": int(ref_class_counts[cls_s]["n"]),
                "min_per_class": int(min_per_class),
            }
        else:
            per_class_blocks[cls_s] = _block(z_class[cls_s])

    return {
        "status": "tested",
        "aggregate": _block(z_agg),
        "per_class": per_class_blocks,
        "method": "paper_strict_subsample_vs_full",
        "K_window_auctions": int(K_window_auctions),
        "B": int(B),
        "min_per_class": int(min_per_class),
        "seed": int(seed),
        "round_decimals": int(round_decimals),
        "reference_n_groups": n_ref,
        "reference_hits": h_ref,
        "reference_hr1": float(round(h_ref / max(n_ref, 1), 6)),
        "reference_n_unique_auctions": int(n_auctions),
        "reference_per_class_counts": ref_class_counts,
    }


def empirical_pvalue_from_sorted_null(
    abs_z: float | None,
    z_null_sorted: Sequence[float],
) -> float | None:
    """Right-tail empirical p-value: ``#{ z_null >= |z| } / len(z_null)``.

    Returns ``None`` if ``abs_z`` is None or the null array is empty.
    Adds the canonical (k+1) / (B+1) continuity correction to keep the
    p-value strictly positive even when every bootstrap draw is
    smaller than ``abs_z``.
    """
    if abs_z is None or len(z_null_sorted) == 0:
        return None
    arr = np.asarray(z_null_sorted, dtype=float)
    k = int(np.sum(arr >= float(abs_z)))
    return float((k + 1) / (arr.size + 1))


def holm_bonferroni_alarm(
    p_values: Mapping[str, float | None],
    alpha_fwer: float = 0.01,
) -> Dict[str, Any]:
    """Holm step-down across a family of tests (Conde et al. 2022, Eq. 4).

    Tests with ``p=None`` (untestable / insufficient data) are dropped
    from the family; ``N`` is the remaining count. Returns the
    per-test scaled signals ``s_i = p_(i) · (N + 1 − i)`` and a boolean
    ``alarm`` flag set when any ``s_i < alpha_fwer``.
    """
    items = [(name, p) for name, p in p_values.items() if p is not None]
    if not items:
        return {"alarm": False, "n_tested": 0, "scaled_signals": {}, "alpha_fwer": float(alpha_fwer)}

    items.sort(key=lambda kv: kv[1])
    N = len(items)
    scaled = {}
    alarm = False
    for i, (name, p) in enumerate(items):
        # Holm scales the i-th smallest p-value by (N - i), one-indexed.
        signal = float(p) * (N - i)
        scaled[name] = float(signal)
        if signal < alpha_fwer:
            alarm = True
    return {
        "alarm": bool(alarm),
        "n_tested": int(N),
        "scaled_signals": scaled,
        "alpha_fwer": float(alpha_fwer),
    }


def per_class_stepd(
    hist_df: pd.DataFrame,
    fresh_df: pd.DataFrame,
    class_col: str,
    label_col: str,
    score_col: str,
    classes: Sequence[str],
    threshold: float = 0.5,
    alpha: float = 0.01,
    min_samples_per_class: int = 100,
) -> Dict[str, Dict[str, Any]]:
    """Run :func:`stepd_two_proportion` separately for each class in
    ``classes``.

    Profiling shows σ_PXgivenY drift is per-class (Sold and Inquiry both
    drift but with different magnitudes). A global STEPD can be silent
    while one class's error rate is moving — this wrapper exposes that
    asymmetry. Classes with fewer than ``min_samples_per_class`` rows in
    either cohort are returned with ``alarm=False`` and
    ``status="inconclusive_small_n"``.
    """

    results: Dict[str, Dict[str, Any]] = {}
    for cls in classes:
        h = hist_df[hist_df[class_col].astype(str) == str(cls)]
        f = fresh_df[fresh_df[class_col].astype(str) == str(cls)]
        if len(h) < min_samples_per_class or len(f) < min_samples_per_class:
            results[str(cls)] = {
                "alarm": False,
                "status": "inconclusive_small_n",
                "n_hist": int(len(h)),
                "n_fresh": int(len(f)),
                "min_samples_per_class": int(min_samples_per_class),
            }
            continue
        # Binary error: predicted positive (score >= threshold) disagrees with label.
        pred_h = (h[score_col].to_numpy() >= threshold).astype(int)
        pred_f = (f[score_col].to_numpy() >= threshold).astype(int)
        lab_h = pd.to_numeric(h[label_col], errors="coerce").fillna(0).to_numpy().astype(int)
        lab_f = pd.to_numeric(f[label_col], errors="coerce").fillna(0).to_numpy().astype(int)
        n_hist_errors = int((pred_h != lab_h).sum())
        n_fresh_errors = int((pred_f != lab_f).sum())
        outcome = stepd_two_proportion(
            n_hist=len(h),
            n_hist_errors=n_hist_errors,
            n_fresh=len(f),
            n_fresh_errors=n_fresh_errors,
            alpha=alpha,
        )
        outcome["status"] = "tested"
        results[str(cls)] = outcome
    return results


# Verdict / overall-decision helpers ----------------------------------------


def decide_layer1_verdict(
    feature_verdicts: Sequence[Mapping[str, Any]],
    pca_cd_alarm: bool,
    n_abrupt_for_structural: int = 2,
    active: bool = True,
) -> Dict[str, Any]:
    """Combine Layer-1 sub-detector verdicts into a single outcome
    (``incomplete`` / ``green`` / ``feature-only`` / ``structural``).

    Layer 1 is **strictly label-free**: only σ_PX and PCA-CD feed in.
    σ_PXgivenY (Webb 2018 eq. 9) is class-conditional and requires the
    interaction-type label, so it lives in **Layer 3** as the concept
    sub-test — see ``_update_layer3``. This split is faithful to
    HHT-AG's label-free/label-aware partition (Yu/Wang/Príncipe 2018):
    σ_PXgivenY is a label-aware mechanism signal that complements the
    label-aware HR@1 performance signal.

    Escalation rules:

    - ``structural`` — PCA-CD alarms, or ≥``n_abrupt_for_structural``
      historically-abrupt features alarm together. Embedding-space or
      many-feature shift.
    - ``feature-only`` — at least one per-feature σ_PX alarm without
      structural conditions.
    - ``green`` — sub-detectors ran and nothing tripped.
    - ``incomplete`` — sub-detectors did not run (e.g. K-window not full).
    """

    abrupt_alarms = [
        v for v in feature_verdicts
        if v.get("alarm") and v.get("pattern") == "abrupt"
    ]
    any_feature_alarm = any(v.get("alarm") for v in feature_verdicts)

    structural = (
        bool(pca_cd_alarm)
        or len(abrupt_alarms) >= int(n_abrupt_for_structural)
    )

    if not active:
        verdict = "incomplete"
    elif structural:
        verdict = "structural"
    elif any_feature_alarm:
        verdict = "feature-only"
    else:
        verdict = "green"

    return {
        "verdict": verdict,
        "n_feature_alarms": int(sum(1 for v in feature_verdicts if v.get("alarm"))),
        "n_abrupt_feature_alarms": int(len(abrupt_alarms)),
        "pca_cd_alarm": bool(pca_cd_alarm),
    }


def decide_overall_verdict(
    layer0: Mapping[str, Any],
    layer1: Mapping[str, Any],
    layer2: Mapping[str, Any] | None,
    layer3: Mapping[str, Any] | None,
) -> Dict[str, Any]:
    """Map the per-layer outcomes to the final ``severity`` field.

    Collapsed ladder (post the 2026-05-29 refactor — see
    ``docs/DATA_DRIFT.md`` §3c): operationally-distinct actions only.
    Per-axis diagnostic detail (which feature, which class) lives on
    the individual layer rows in the timeline, not in the verdict.

    - ``inconclusive`` — any layer still in warm-up and no real alarm
      yet (or Layer 0 guard tripped).
    - ``no_drift`` — every layer silent.
    - ``data_drift`` — at least one of L1a / L1b / L3a / L3b fired
      and L3c is silent. The input drifted on some axis; predictions
      haven't confirmed damage. Action: investigate the alarmed axis
      (the layer cells carry the *which*); queue retrain candidate.
    - ``scoring_drift`` — L2 alarm with every data-side layer silent.
      Score distribution shifted in a way the data side did not
      explain → suspect scoring infrastructure, not data.
    - ``prediction_drift`` / ``prediction_drift_better`` — L3c
      ``performance_alarm`` fires without any data-side corroboration.
    - ``concept_drift`` — L3c ``performance_alarm`` fires AND a
      data-side mechanism layer (L1b or L3b) corroborates. Both
      sides of the Bayes decomposition agree; strongest signal.

    Note: ``class_drift``, ``class_conditional_drift`` and the
    structural / feature / embedding split are intentionally not
    distinct verdicts. They were collapsed because their operational
    actions overlapped (all → investigate + queue retrain). Diagnostic
    per-axis content is preserved on the L1a / L1b / L3a / L3b layer
    cells and the per-class σ_PXgivenY chart.
    """

    if not layer0.get("ok", False):
        return {
            "severity": "inconclusive",
            "action": "wait_for_more_data",
            "reason": layer0.get("reason"),
        }

    layer1_verdict = str(layer1.get("verdict", "green"))
    layer2_alarm = bool((layer2 or {}).get("alarm", False))
    l3 = layer3 or {}
    conditional_alarm = bool(l3.get("conditional_alarm", False))
    class_alarm = bool(l3.get("class_alarm", False))
    performance_alarm = bool(l3.get("performance_alarm", False))
    direction = str(l3.get("direction") or "worse")

    # Did any data-side layer fire?
    # L1a/L1b are folded into layer1_verdict (`feature-only` / `structural`).
    layer1_alarm = layer1_verdict in {"feature-only", "structural"}
    layer1_structural = layer1_verdict == "structural"
    data_side_alarm = layer1_alarm or conditional_alarm or class_alarm

    # Strongest tier: HR@1 fired (L3c). Split on whether the data side
    # corroborates (concept_drift) or not (prediction_drift).
    if performance_alarm:
        # Use "concept" naming when the data side confirms HR@1 damage —
        # both Bayes factors agree. Embedding-subspace shift (structural)
        # or per-class σ_PXgivenY both count as data-side corroboration.
        data_side_corroborates = layer1_structural or conditional_alarm
        if data_side_corroborates:
            if direction == "better":
                return {
                    "severity": "concept_drift_better",
                    "action": "investigate_unexpected_improvement",
                    "reason": "hr1_better_with_data_side_corroboration",
                }
            return {
                "severity": "concept_drift",
                "action": "retrain_and_refit_embeddings",
                "reason": "hr1_worse_with_data_side_corroboration",
            }
        if direction == "better":
            return {
                "severity": "prediction_drift_better",
                "action": "investigate_unexpected_improvement",
                "reason": "hr1_better_without_data_side_corroboration",
            }
        return {
            "severity": "prediction_drift",
            "action": "retrain_candidate",
            "reason": "hr1_worse_without_data_side_corroboration",
        }

    # No L3c — collapse all data-side single-axis verdicts into one.
    if data_side_alarm:
        return {
            "severity": "data_drift",
            "action": "investigate_and_queue_retrain_candidate",
            "reason": (
                f"layer1={layer1_verdict}"
                + (",class_alarm" if class_alarm else "")
                + (",conditional_alarm" if conditional_alarm else "")
            ),
        }

    # Plumbing alarm: scores moved with no data-side or label-aware
    # corroboration → suspect the scoring path itself.
    if layer2_alarm:
        suffix = "_layer1_incomplete" if layer1_verdict == "incomplete" else ""
        return {
            "severity": "scoring_drift",
            "action": "investigate_scoring_infrastructure",
            "reason": "samm_alarm_without_data_side_corroboration" + suffix,
        }

    suffix = "_layer1_incomplete" if layer1_verdict == "incomplete" else ""
    return {
        "severity": "no_drift",
        "action": "none",
        "reason": "all_layers_clean" + suffix,
    }
