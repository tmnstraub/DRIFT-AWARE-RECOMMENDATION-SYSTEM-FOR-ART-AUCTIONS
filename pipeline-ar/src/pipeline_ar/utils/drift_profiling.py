"""
Webb-grounded drift magnitude estimators.

Pure stat functions, no Kedro imports. Implements the empirical drift
magnitudes of Webb et al. 2016 ("Characterizing concept drift", DMKD 30(4))
and Webb et al. 2018 ("Analyzing concept drift and shift from sample data",
DMKD 32(5)), plus the Webb 2016 formal drift-pattern classifier.

References
----------
- Webb 2016, eq. 23 (abrupt), eq. 26 (gradual), eq. 27 (incremental),
  eq. 29 (recurring), eq. 37 (categorical Hellinger).
- Webb 2018, eq. 6 (covariate magnitude on binned marginals), eq. 8
  (stratified P(Y|X) magnitude).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

__all__ = [
    "hellinger_binary",
    "hellinger_categorical",
    "total_variation",
    "equal_freq_discretize",
    "covariate_drift_magnitude",
    "prior_drift_magnitude",
    "concept_drift_magnitude",
    "concept_drift_magnitude_multiclass",
    "class_conditional_covariate_magnitude",
    "classify_drift_pattern",
]


# ---------------------------------------------------------------------------
# Distance primitives
# ---------------------------------------------------------------------------


def hellinger_binary(p1: float, p2: float) -> float:
    """
    Hellinger distance between two Bernoulli(p) distributions.

    H = sqrt(1 - (sqrt(p1*p2) + sqrt((1-p1)*(1-p2))))

    Bounded in [0, 1]. Webb 2018 eq. 6, specialized to a binary marginal.
    """
    if not (0.0 <= p1 <= 1.0) or not (0.0 <= p2 <= 1.0):
        raise ValueError(f"probabilities must be in [0, 1]; got {p1}, {p2}")
    bc = math.sqrt(p1 * p2) + math.sqrt((1.0 - p1) * (1.0 - p2))
    # numerical guard: BC can drift slightly above 1 due to FP error
    bc = min(bc, 1.0)
    return math.sqrt(max(0.0, 1.0 - bc))


def hellinger_categorical(p: Sequence[float], q: Sequence[float]) -> float:
    """
    Normalized Hellinger distance between two discrete distributions.

    H(p, q) = (1/sqrt(2)) * sqrt(sum_i (sqrt(p_i) - sqrt(q_i))^2)

    Bounded in [0, 1]. Webb 2016 eq. 37.
    """
    p_arr = np.asarray(p, dtype=float)
    q_arr = np.asarray(q, dtype=float)
    if p_arr.shape != q_arr.shape:
        raise ValueError(
            f"p and q must have the same shape; got {p_arr.shape} vs {q_arr.shape}"
        )
    if p_arr.size == 0:
        return 0.0
    # tolerate small FP departures from normalization
    p_sum = p_arr.sum()
    q_sum = q_arr.sum()
    if p_sum <= 0 or q_sum <= 0:
        return 0.0
    p_norm = p_arr / p_sum
    q_norm = q_arr / q_sum
    diff = np.sqrt(p_norm) - np.sqrt(q_norm)
    return float(np.sqrt(0.5 * np.sum(diff * diff)))


def total_variation(p: Sequence[float], q: Sequence[float]) -> float:
    """
    Total Variation distance: TV = 0.5 * sum |p_i - q_i|, bounded in [0, 1].

    Webb 2018's computationally cheaper alternative to Hellinger.
    """
    p_arr = np.asarray(p, dtype=float)
    q_arr = np.asarray(q, dtype=float)
    if p_arr.shape != q_arr.shape:
        raise ValueError(
            f"p and q must have the same shape; got {p_arr.shape} vs {q_arr.shape}"
        )
    if p_arr.size == 0:
        return 0.0
    p_sum = p_arr.sum()
    q_sum = q_arr.sum()
    if p_sum <= 0 or q_sum <= 0:
        return 0.0
    return float(0.5 * np.sum(np.abs(p_arr / p_sum - q_arr / q_sum)))


# ---------------------------------------------------------------------------
# Discretization
# ---------------------------------------------------------------------------


def equal_freq_discretize(
    values: pd.Series,
    n_bins: int = 5,
    edges: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Equal-frequency (quantile) binning for a numeric series.

    Webb 2018 §4 — bin edges are learned on combined ref+test data (passed
    in via `edges`) so that ref and test are coded against the same axis.

    Parameters
    ----------
    values : pd.Series
        Numeric series to discretize. NaN values are coded as -1.
    n_bins : int
        Number of bins (only used when `edges` is None).
    edges : np.ndarray, optional
        Precomputed bin edges (length n_bins+1). If None, computed on
        `values`'s non-NaN quantiles.

    Returns
    -------
    codes : np.ndarray
        Integer bin codes in {-1, 0, ..., n_bins-1}. -1 means NaN.
    edges : np.ndarray
        Bin edges actually used.
    """
    s = pd.to_numeric(values, errors="coerce").astype(float)
    finite = s.dropna()
    if edges is None:
        if finite.empty:
            edges = np.array([0.0, 1.0])
        else:
            q = np.linspace(0.0, 1.0, n_bins + 1)
            raw = np.quantile(finite.to_numpy(), q)
            edges = np.unique(raw)
            if edges.size < 2:
                # degenerate (constant) series — emit a trivial 1-bin edge set
                v = float(finite.iloc[0])
                edges = np.array([v, v + 1e-12])
    codes = np.full(len(s), -1, dtype=np.int64)
    mask = s.notna().to_numpy()
    if mask.any():
        binned = np.digitize(s[mask].to_numpy(), edges[1:-1], right=False)
        codes[mask] = binned
    return codes, edges


# ---------------------------------------------------------------------------
# Webb magnitudes
# ---------------------------------------------------------------------------


def _first_match_class_labels(
    frame: pd.DataFrame,
    class_cols: Sequence[str],
) -> np.ndarray:
    """First-match priority class assignment over ``class_cols``.

    Returns an int64 array of length ``len(frame)`` where each row is
    labelled by the index of the first column in ``class_cols`` whose
    value is truthy (positive after numeric coercion). Unassigned rows
    receive ``-1``. Shared by ``class_conditional_covariate_magnitude``
    (Webb 2018 eq. 9) and ``profiling_composition_drift`` so that both
    treat priority assignment identically — required for eq. 9's
    weighting to sum class densities to one.
    """
    labels = np.full(len(frame), -1, dtype=np.int64)
    if len(frame) == 0:
        return labels
    unassigned = np.ones(len(frame), dtype=bool)
    for idx, col in enumerate(class_cols):
        mask = pd.to_numeric(frame[col], errors="coerce").fillna(0).to_numpy() > 0
        claim = unassigned & mask
        labels[claim] = idx
        unassigned &= ~claim
    return labels


def _empirical_distribution(codes: np.ndarray, k: int) -> np.ndarray:
    """Probability vector over k categories, ignoring NaN code = -1."""
    valid = codes[codes >= 0]
    if valid.size == 0:
        return np.zeros(k, dtype=float)
    counts = np.bincount(valid, minlength=k).astype(float)
    return counts / counts.sum()


def _hellinger_for_columns(
    ref: pd.Series,
    test: pd.Series,
    is_numeric: bool,
    n_bins: int,
) -> float:
    """Hellinger between ref and test marginals for one column."""
    if is_numeric:
        combined = pd.concat([ref, test], ignore_index=True)
        _, edges = equal_freq_discretize(combined, n_bins=n_bins)
        ref_codes, _ = equal_freq_discretize(ref, edges=edges)
        test_codes, _ = equal_freq_discretize(test, edges=edges)
        k = max(int(ref_codes.max(initial=-1)),
                int(test_codes.max(initial=-1))) + 1
        if k <= 0:
            return 0.0
        p = _empirical_distribution(ref_codes, k)
        q = _empirical_distribution(test_codes, k)
    else:
        cats = pd.Index(
            pd.concat([ref.astype("object"), test.astype("object")]).dropna().unique()
        )
        if len(cats) == 0:
            return 0.0
        ref_counts = ref.astype("object").value_counts().reindex(cats, fill_value=0)
        test_counts = test.astype("object").value_counts().reindex(cats, fill_value=0)
        p_sum = float(ref_counts.sum())
        q_sum = float(test_counts.sum())
        if p_sum == 0 or q_sum == 0:
            return 0.0
        p = ref_counts.to_numpy(dtype=float) / p_sum
        q = test_counts.to_numpy(dtype=float) / q_sum
    return hellinger_categorical(p, q)


def covariate_drift_magnitude(
    ref_df: pd.DataFrame,
    test_df: pd.DataFrame,
    numeric_cols: Sequence[str] = (),
    cat_cols: Sequence[str] = (),
    n_bins: int = 5,
) -> Dict[str, Any]:
    """
    Webb 2018 eq. 6: per-feature Hellinger on binned/categorical marginals.

    Returns a dict with `per_feature` (mapping column → Hellinger),
    `mean`, and `max` aggregates.

    Missing-column contract: when a requested column is absent from
    `ref_df` or `test_df`, its `per_feature` entry is `float("nan")` and
    it is *excluded* from the `mean` / `max` aggregates (only finite
    per-feature values contribute). The aggregates default to `0.0` when
    every requested column is missing or NaN.
    """
    per_feature: Dict[str, float] = {}
    for col in numeric_cols:
        if col not in ref_df.columns or col not in test_df.columns:
            per_feature[col] = float("nan")
            continue
        per_feature[col] = _hellinger_for_columns(
            ref_df[col], test_df[col], is_numeric=True, n_bins=n_bins
        )
    for col in cat_cols:
        if col not in ref_df.columns or col not in test_df.columns:
            per_feature[col] = float("nan")
            continue
        per_feature[col] = _hellinger_for_columns(
            ref_df[col], test_df[col], is_numeric=False, n_bins=n_bins
        )
    finite_vals = [v for v in per_feature.values() if np.isfinite(v)]
    mean = float(np.mean(finite_vals)) if finite_vals else 0.0
    max_v = float(np.max(finite_vals)) if finite_vals else 0.0
    return {"per_feature": per_feature, "mean": mean, "max": max_v}


def prior_drift_magnitude(
    ref_df: pd.DataFrame,
    test_df: pd.DataFrame,
    label_col: str,
) -> Dict[str, float]:
    """
    σ_PY: Webb 2018 prior-drift magnitude.

    For a binary label, this is the Hellinger distance between the two
    Bernoulli rates. Returns {p_ref, p_test, hellinger}.
    """
    if label_col not in ref_df.columns or label_col not in test_df.columns:
        return {"p_ref": float("nan"), "p_test": float("nan"), "hellinger": 0.0}
    p_ref = float(ref_df[label_col].astype(float).mean()) if len(ref_df) else 0.0
    p_test = float(test_df[label_col].astype(float).mean()) if len(test_df) else 0.0
    if not np.isfinite(p_ref) or not np.isfinite(p_test):
        return {"p_ref": p_ref, "p_test": p_test, "hellinger": 0.0}
    return {"p_ref": p_ref, "p_test": p_test, "hellinger": hellinger_binary(p_ref, p_test)}


def concept_drift_magnitude(
    ref_df: pd.DataFrame,
    test_df: pd.DataFrame,
    strata_cols: Sequence[str],
    label_col: str,
    min_cell_n: int = 30,
) -> Dict[str, Any]:
    """
    σ_PYgivenX: Webb 2018 eq. 8 stratified P(Y|X) drift magnitude.

    Stratify the joint domain by the Cartesian product of `strata_cols`,
    compute per-stratum Hellinger between the ref and test Bernoulli
    rates of `label_col`, and combine by weight (P_ref(x̄) + P_test(x̄)) / 2.
    Strata with fewer than `min_cell_n` rows in either window are dropped.

    The returned magnitude is the **literal Webb 2018 eq. 8 weighted sum**
    over the *active* strata — dropped strata contribute zero. With full
    coverage the active weights sum to 1 (Webb eq. 8 over the joint
    domain); under censoring they sum to `coverage`, so the result is a
    **coverage-weighted lower bound** on the population magnitude. The
    `coverage` field is reported alongside so the censoring is
    transparent. We do *not* re-normalise by the active weight sum, which
    would change the quantity into "average per-stratum magnitude among
    active strata" — a different statistic that would inflate spuriously
    whenever rare strata are excluded.

    Returns {hellinger, n_active_strata, n_dropped_strata, coverage}.
    """
    missing = [c for c in strata_cols if c not in ref_df.columns or c not in test_df.columns]
    if missing or label_col not in ref_df.columns or label_col not in test_df.columns:
        return {
            "hellinger": 0.0,
            "n_active_strata": 0,
            "n_dropped_strata": 0,
            "coverage": 0.0,
        }
    if len(ref_df) == 0 or len(test_df) == 0:
        return {
            "hellinger": 0.0,
            "n_active_strata": 0,
            "n_dropped_strata": 0,
            "coverage": 0.0,
        }

    strata = list(strata_cols)
    ref_grouped = ref_df.groupby(strata, dropna=False, observed=True)[label_col].agg(
        ["size", "mean"]
    )
    test_grouped = test_df.groupby(strata, dropna=False, observed=True)[label_col].agg(
        ["size", "mean"]
    )
    joined = ref_grouped.join(
        test_grouped, how="outer", lsuffix="_ref", rsuffix="_test"
    ).fillna({"size_ref": 0, "size_test": 0})

    n_ref = float(len(ref_df))
    n_test = float(len(test_df))
    if n_ref == 0 or n_test == 0:
        return {
            "hellinger": 0.0,
            "n_active_strata": 0,
            "n_dropped_strata": 0,
            "coverage": 0.0,
        }

    weighted_sum = 0.0
    n_active = 0
    n_dropped = 0
    rows_retained = 0.0

    for _, row in joined.iterrows():
        size_r = float(row["size_ref"])
        size_t = float(row["size_test"])
        if size_r < min_cell_n or size_t < min_cell_n:
            n_dropped += 1
            continue
        p_r = float(row["mean_ref"]) if pd.notna(row.get("mean_ref")) else 0.0
        p_t = float(row["mean_test"]) if pd.notna(row.get("mean_test")) else 0.0
        h = hellinger_binary(p_r, p_t)
        w = 0.5 * (size_r / n_ref + size_t / n_test)
        weighted_sum += w * h
        n_active += 1
        rows_retained += size_r + size_t

    coverage = rows_retained / (n_ref + n_test) if (n_ref + n_test) > 0 else 0.0

    return {
        "hellinger": float(weighted_sum),
        "n_active_strata": n_active,
        "n_dropped_strata": n_dropped,
        "coverage": float(coverage),
    }


def concept_drift_magnitude_multiclass(
    ref_df: pd.DataFrame,
    test_df: pd.DataFrame,
    strata_cols: Sequence[str],
    class_cols: Sequence[str],
    min_cell_n: int = 30,
) -> Dict[str, Any]:
    """
    σ_PYgivenX with multinomial Y ∈ ``class_cols`` (Webb 2018 eq. 8).

    The binary specialization ``concept_drift_magnitude(label_col=…)`` is
    degenerate on this dataset because the natural ``Interaction`` label
    is constant by labelling protocol (every retained row is an
    interaction). Webb 2018 § 3 explicitly recommends redefining Y onto
    the class-conditional axis when that happens; here Y is the
    interaction *type* (Sold / Inquiry / PreBid), resolved by the same
    first-match priority rule used elsewhere in the profiling pipeline
    (``_first_match_class_labels``) so each row contributes to exactly
    one class.

    Per stratum ``x̄`` we compute the 3-vector of class shares for ref
    and test, take ``hellinger_categorical`` between them, and combine
    with the eq. 8 weight ``w(x̄) = (size_r/n_ref + size_t/n_test)/2``.
    Strata with fewer than ``min_cell_n`` rows in either window are
    dropped; the returned magnitude is the literal eq. 8 weighted sum
    over active strata — a coverage-weighted lower bound on the
    population value, matching the convention of the binary variant.

    Also returns a per-class diagnostic: for each ``y ∈ class_cols`` the
    binary eq. 8 magnitude on the one-vs-rest indicator (mirroring the
    per-class decomposition in σ_PXgivenY). Useful for reading *which*
    interaction-type conditional drifted; not equal to the aggregate by
    construction (Hellinger is not additive over class indicators).

    Returns ``{hellinger, n_active_strata, n_dropped_strata, coverage,
    per_class: {name: {hellinger, active}}}``.
    """
    missing_strata = [
        c for c in strata_cols if c not in ref_df.columns or c not in test_df.columns
    ]
    missing_classes = [
        c for c in class_cols if c not in ref_df.columns or c not in test_df.columns
    ]
    if missing_strata or missing_classes or not class_cols:
        return {
            "hellinger": 0.0,
            "n_active_strata": 0,
            "n_dropped_strata": 0,
            "coverage": 0.0,
            "per_class": {},
        }
    if len(ref_df) == 0 or len(test_df) == 0:
        return {
            "hellinger": 0.0,
            "n_active_strata": 0,
            "n_dropped_strata": 0,
            "coverage": 0.0,
            "per_class": {},
        }

    strata = list(strata_cols)
    classes = list(class_cols)
    k = len(classes)

    ref = ref_df.copy()
    test = test_df.copy()
    ref["__cls__"] = _first_match_class_labels(ref, classes)
    test["__cls__"] = _first_match_class_labels(test, classes)

    n_ref = float(len(ref))
    n_test = float(len(test))

    ref_cell_counts = (
        ref.groupby(strata + ["__cls__"], dropna=False, observed=True)
        .size()
        .unstack("__cls__", fill_value=0)
    )
    test_cell_counts = (
        test.groupby(strata + ["__cls__"], dropna=False, observed=True)
        .size()
        .unstack("__cls__", fill_value=0)
    )
    # Ensure all class columns plus the -1 "unassigned" bucket are present.
    for col in list(range(k)) + [-1]:
        if col not in ref_cell_counts.columns:
            ref_cell_counts[col] = 0
        if col not in test_cell_counts.columns:
            test_cell_counts[col] = 0

    joined = ref_cell_counts.join(
        test_cell_counts, how="outer", lsuffix="_ref", rsuffix="_test"
    ).fillna(0)

    weighted_sum = 0.0
    n_active = 0
    n_dropped = 0
    rows_retained = 0.0

    for _, row in joined.iterrows():
        ref_shares = np.array(
            [float(row[f"{i}_ref"]) for i in range(k)], dtype=float
        )
        test_shares = np.array(
            [float(row[f"{i}_test"]) for i in range(k)], dtype=float
        )
        size_r = float(ref_shares.sum())
        size_t = float(test_shares.sum())
        if size_r < min_cell_n or size_t < min_cell_n:
            n_dropped += 1
            continue
        h = hellinger_categorical(ref_shares, test_shares)
        w = 0.5 * (size_r / n_ref + size_t / n_test)
        weighted_sum += w * h
        n_active += 1
        rows_retained += size_r + size_t

    coverage = rows_retained / (n_ref + n_test) if (n_ref + n_test) > 0 else 0.0

    # Per-class one-vs-rest diagnostic via the existing binary estimator.
    per_class: Dict[str, Any] = {}
    for idx, name in enumerate(classes):
        ref_ovr = ref.assign(__ovr__=(ref["__cls__"] == idx).astype(int))
        test_ovr = test.assign(__ovr__=(test["__cls__"] == idx).astype(int))
        sub = concept_drift_magnitude(
            ref_ovr,
            test_ovr,
            strata_cols=strata,
            label_col="__ovr__",
            min_cell_n=min_cell_n,
        )
        per_class[name] = {
            "hellinger": float(sub["hellinger"]),
            "n_active_strata": int(sub["n_active_strata"]),
            "n_dropped_strata": int(sub["n_dropped_strata"]),
            "coverage": float(sub["coverage"]),
            "active": sub["n_active_strata"] > 0,
        }

    return {
        "hellinger": float(weighted_sum),
        "n_active_strata": n_active,
        "n_dropped_strata": n_dropped,
        "coverage": float(coverage),
        "per_class": per_class,
    }


def class_conditional_covariate_magnitude(
    ref_df: pd.DataFrame,
    test_df: pd.DataFrame,
    class_cols: Sequence[str],
    numeric_cols: Sequence[str] = (),
    cat_cols: Sequence[str] = (),
    n_bins: int = 5,
    min_class_n: int = 30,
) -> Dict[str, Any]:
    """
    σ_PXgivenY: Webb 2018 eq. 9 — class-conditional covariate drift magnitude.

    Decomposes σ_PX by class: for each class ``y`` indicated by a binary
    column in ``class_cols``, compute the within-class covariate Hellinger
    on rows belonging to that class. Combine with the eq. 9 weights:

        σ_PXgivenY = Σ_y w_y · σ_PX|Y=y    where w_y = (P_r(y) + P_t(y)) / 2

    Classes are resolved via the same first-match priority rule used by
    ``profiling_composition_drift`` so that each row is attributed to
    exactly one class — required for eq. 9's weighting to sum the class
    densities to one.

    Parameters
    ----------
    class_cols
        Ordered list of boolean class columns. A row is assigned to the
        first column whose value is truthy. The order encodes priority.
    min_class_n
        Drop classes with fewer than ``min_class_n`` rows in either window.

    Returns
    -------
    dict with::

        {
          "hellinger": <weighted σ_PXgivenY>,
          "per_class": {class_name: {"hellinger": ..., "n_ref": ..., "n_test": ...}},
          "n_active_classes": <int>,
          "n_dropped_classes": <int>,
          "coverage": <float>,
        }

    Reading: if σ_PX(t) is large but σ_PXgivenY(t) is small, the drift is
    purely compositional (class mix shifted, within-class populations stable).
    If σ_PXgivenY(t) is comparable to σ_PX(t), the class-conditional
    populations themselves are drifting — a stronger signal of structural
    change.
    """
    missing = [c for c in class_cols if c not in ref_df.columns or c not in test_df.columns]
    if missing:
        return {
            "hellinger": 0.0,
            "per_class": {},
            "n_active_classes": 0,
            "n_dropped_classes": 0,
            "coverage": 0.0,
        }

    ref_labels = _first_match_class_labels(ref_df, class_cols)
    test_labels = _first_match_class_labels(test_df, class_cols)

    n_ref = int((ref_labels >= 0).sum())
    n_test = int((test_labels >= 0).sum())
    if n_ref == 0 or n_test == 0:
        return {
            "hellinger": 0.0,
            "per_class": {},
            "n_active_classes": 0,
            "n_dropped_classes": 0,
            "coverage": 0.0,
        }

    per_class: Dict[str, Any] = {}
    weighted_sum = 0.0
    n_active = 0
    n_dropped = 0
    rows_retained = 0

    for idx, name in enumerate(class_cols):
        ref_mask = ref_labels == idx
        test_mask = test_labels == idx
        size_r = int(ref_mask.sum())
        size_t = int(test_mask.sum())
        if size_r < min_class_n or size_t < min_class_n:
            per_class[name] = {
                "hellinger": float("nan"),
                "n_ref": size_r,
                "n_test": size_t,
                "active": False,
            }
            n_dropped += 1
            continue

        out = covariate_drift_magnitude(
            ref_df.loc[ref_mask],
            test_df.loc[test_mask],
            numeric_cols=numeric_cols,
            cat_cols=cat_cols,
            n_bins=n_bins,
        )
        h = float(out["mean"])
        w = 0.5 * (size_r / n_ref + size_t / n_test)
        # Literal Webb 2018 eq. 9 weighted sum; dropped classes contribute
        # zero. The active weights sum to `coverage`, not 1, so the result
        # is a coverage-weighted lower bound on the population magnitude
        # (matches the σ_PYgivenX convention in concept_drift_magnitude;
        # see that function's docstring for the rationale).
        weighted_sum += w * h
        per_class[name] = {
            "hellinger": h,
            "n_ref": size_r,
            "n_test": size_t,
            "active": True,
        }
        n_active += 1
        rows_retained += size_r + size_t

    coverage = rows_retained / (n_ref + n_test) if (n_ref + n_test) > 0 else 0.0

    return {
        "hellinger": float(weighted_sum),
        "per_class": per_class,
        "n_active_classes": n_active,
        "n_dropped_classes": n_dropped,
        "coverage": float(coverage),
    }


# ---------------------------------------------------------------------------
# Webb 2016 formal pattern classifier
# ---------------------------------------------------------------------------


@dataclass
class DriftPatternParams:
    abrupt_delta: float = 0.10
    gradual_max_delta: float = 0.05
    incremental_min_windows: int = 3
    recurring_min_groups: int = 3


def _coerce_params(params: Mapping[str, Any] | None) -> DriftPatternParams:
    if params is None:
        return DriftPatternParams()
    return DriftPatternParams(
        abrupt_delta=float(params.get("abrupt_delta", 0.10)),
        gradual_max_delta=float(params.get("gradual_max_delta", 0.05)),
        incremental_min_windows=int(params.get("incremental_min_windows", 3)),
        recurring_min_groups=int(params.get("recurring_min_groups", 3)),
    )


def classify_drift_pattern(
    magnitude_series: Sequence[float] | pd.Series,
    params: Mapping[str, Any] | None = None,
) -> str:
    """
    Webb 2016 formal drift-pattern classifier.

    Classifies a magnitude timeline into one of:

    - "abrupt"      (eq. 23): a single-step jump ≥ `abrupt_delta`.
    - "incremental" (eq. 27): strictly monotonic non-trivial rise over at
                              least `incremental_min_windows` consecutive
                              windows, total Δ ≥ abrupt_delta.
    - "gradual"     (eq. 26): overall rise (last − first) ≥ abrupt_delta
                              but no per-step Δ exceeds `gradual_max_delta`.
    - "recurring"   (eq. 29): at least `recurring_min_groups` distinct runs
                              above the abrupt_delta threshold, separated
                              by at least one below-threshold window.
    - "none"        : otherwise.

    Precedence: abrupt > incremental > recurring > gradual > none.
    The precedence is deliberate — a single-step jump is the strongest
    evidence; recurring needs at least one return to baseline so it can
    only fire when no incremental ramp is present.
    """
    cfg = _coerce_params(params)
    s = pd.Series(magnitude_series, dtype=float).dropna().reset_index(drop=True)
    if len(s) < 2:
        return "none"

    deltas = s.diff().dropna()
    max_step = float(deltas.abs().max()) if len(deltas) else 0.0
    overall_change = float(s.iloc[-1] - s.iloc[0])
    run_len, run_span = _longest_monotone_run(s, increasing=True)

    # 1. Abrupt — any single-step jump above threshold.
    if max_step >= cfg.abrupt_delta:
        # If the jump is part of a sustained monotone ramp (small per-step
        # increases summing to at least abrupt_delta over ≥ min_windows),
        # call it incremental instead.
        if (
            run_len >= cfg.incremental_min_windows
            and run_span >= cfg.abrupt_delta
            and float(deltas.max()) < cfg.abrupt_delta
        ):
            return "incremental"
        return "abrupt"

    # 2. Incremental — monotonic rise across ≥ min_windows whose own
    #    span (max − min within the run) accounts for ≥ abrupt_delta.
    if (
        run_len >= cfg.incremental_min_windows
        and run_span >= cfg.abrupt_delta
    ):
        return "incremental"

    # 3. Recurring — multiple above-threshold groups.
    above = (s > cfg.abrupt_delta).to_numpy()
    n_groups = _count_runs(above)
    if n_groups >= cfg.recurring_min_groups:
        return "recurring"

    # 4. Gradual — overall rise without any abrupt step.
    if (
        overall_change >= cfg.abrupt_delta
        and max_step <= cfg.gradual_max_delta
    ):
        return "gradual"

    return "none"


def _longest_monotone_run(s: pd.Series, increasing: bool) -> Tuple[int, float]:
    """Longest strictly monotone subrun: returns (length, span).

    `span` is max(run) − min(run), i.e. the magnitude change covered by
    the run. A length-1 run has span 0.
    """
    if len(s) < 2:
        return 0, 0.0
    arr = s.to_numpy()
    best_len = 1
    best_span = 0.0
    run_start = 0
    for i in range(1, len(arr)):
        step = arr[i] - arr[i - 1]
        if (increasing and step > 0) or (not increasing and step < 0):
            run_len = i - run_start + 1
            run_span = float(arr[i] - arr[run_start])
            if run_len > best_len or (run_len == best_len and abs(run_span) > abs(best_span)):
                best_len = run_len
                best_span = run_span
        else:
            run_start = i
    return best_len, abs(best_span)


def _count_runs(mask: np.ndarray) -> int:
    """Count the number of True-runs in a boolean array."""
    if mask.size == 0:
        return 0
    diff = np.diff(mask.astype(np.int8))
    starts = int((diff == 1).sum()) + (1 if mask[0] else 0)
    return starts
