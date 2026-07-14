"""
Sliding-window drift profiling utilities (legacy KS/χ²/PCA-CD/BH).

Pure functions, no Kedro imports — unit-testable. Slides reference +
test windows across auction dates and produces the per-feature
significance signals, composition χ², PCA-CD on embeddings, and the BH
helpers used by the ``drift_profiling`` pipeline. The Webb 2018
magnitude estimators live separately in ``utils/drift_profiling.py``.

Reuses ``ks_drift``, ``chi2_drift``, ``jensen_shannon``, and
``label_drift`` from ``pipeline_ar.utils.drift_detection``.
"""

from __future__ import annotations

import logging
from typing import Iterator

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA

from pipeline_ar.utils.drift_detection import (
    chi2_drift,
    jensen_shannon,
    ks_drift,
    label_drift,
)
from pipeline_ar.utils.drift_profiling import (
    _first_match_class_labels,
    _hellinger_for_columns,
    hellinger_binary,
    hellinger_categorical,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _slide_windows(
    df: pd.DataFrame,
    date_col: str,
    ref_window_dates: int,
    test_window_dates: int,
    step_dates: int,
) -> Iterator[tuple[pd.Timestamp, pd.DataFrame, pd.DataFrame]]:
    """
    Yield ``(window_end_date, ref_df, test_df)`` by sliding a
    (ref, test) window pair across the sorted unique values of
    *date_col*.

    Parameters
    ----------
    df:
        Full-timeline DataFrame containing *date_col*.
    date_col:
        Column whose unique sorted values define the time axis.
    ref_window_dates:
        Number of unique dates in the reference window.
    test_window_dates:
        Number of unique dates in the test window.
    step_dates:
        Stride (in unique dates) between successive window positions.
    """
    if date_col not in df.columns:
        return

    dates = df[date_col].dropna()
    if not pd.api.types.is_datetime64_any_dtype(dates):
        dates = pd.to_datetime(dates, utc=True, errors="coerce").dropna()

    unique_dates = sorted(dates.unique())
    total_needed = ref_window_dates + test_window_dates

    if len(unique_dates) < total_needed:
        logger.warning(
            "Only %d unique dates but need %d (ref=%d + test=%d). "
            "No windows can be formed.",
            len(unique_dates),
            total_needed,
            ref_window_dates,
            test_window_dates,
        )
        return

    # Normalise date column in df for reliable isin() matching.
    dt_col = df[date_col]
    if not pd.api.types.is_datetime64_any_dtype(dt_col):
        dt_col = pd.to_datetime(dt_col, utc=True, errors="coerce")

    pos = 0
    while pos + total_needed <= len(unique_dates):
        ref_dates = unique_dates[pos : pos + ref_window_dates]
        test_dates = unique_dates[
            pos + ref_window_dates : pos + total_needed
        ]
        window_end_date = test_dates[-1]

        ref_mask = dt_col.isin(ref_dates)
        test_mask = dt_col.isin(test_dates)

        yield window_end_date, df.loc[ref_mask], df.loc[test_mask]
        pos += step_dates


# ---------------------------------------------------------------------------
# 1a. Per-feature significance drift — P(X)
# ---------------------------------------------------------------------------


def profiling_feature_drift(
    df: pd.DataFrame,
    date_col: str,
    numeric_cols: list[str],
    cat_cols: list[str],
    ref_window_dates: int = 8,
    test_window_dates: int = 3,
    step_dates: int = 1,
    alpha: float = 0.01,
) -> pd.DataFrame:
    """
    Slide a (ref, test) window pair across unique dates and run
    per-feature KS / chi-squared tests at each position.

    Returns
    -------
    DataFrame with columns:
        ``window_end_date, feature, kind, statistic, p_value,
        js_distance, drift_detected``
    """
    rows: list[dict] = []

    for window_end, ref_df, test_df in _slide_windows(
        df, date_col, ref_window_dates, test_window_dates, step_dates
    ):
        for col in numeric_cols:
            if col not in ref_df.columns or col not in test_df.columns:
                continue
            report = ks_drift(ref_df[col], test_df[col], alpha=alpha)
            hellinger = _hellinger_for_columns(
                ref_df[col], test_df[col], is_numeric=True, n_bins=5
            )
            rows.append(
                {
                    "window_end_date": window_end,
                    **report.to_dict(),
                    "hellinger": hellinger,
                }
            )
        for col in cat_cols:
            if col not in ref_df.columns or col not in test_df.columns:
                continue
            report = chi2_drift(ref_df[col], test_df[col], alpha=alpha)
            hellinger = _hellinger_for_columns(
                ref_df[col], test_df[col], is_numeric=False, n_bins=5
            )
            rows.append(
                {
                    "window_end_date": window_end,
                    **report.to_dict(),
                    "hellinger": hellinger,
                }
            )

    if not rows:
        return pd.DataFrame(
            columns=[
                "window_end_date",
                "feature",
                "kind",
                "statistic",
                "p_value",
                "js_distance",
                "hellinger",
                "drift_detected",
            ]
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 1b. Per-window label drift — P(Y)
# ---------------------------------------------------------------------------


def profiling_label_drift(
    df: pd.DataFrame,
    date_col: str,
    label_col: str = "Sold",
    ref_window_dates: int = 8,
    test_window_dates: int = 3,
    step_dates: int = 1,
    alpha: float = 0.01,
) -> pd.DataFrame:
    """
    Slide windows and test for prior-probability drift on a binary label.

    Returns
    -------
    DataFrame with columns:
        ``window_end_date, label_col, positive_rate_ref,
        positive_rate_test, statistic, p_value, js_distance,
        drift_detected``
    """
    rows: list[dict] = []

    for window_end, ref_df, test_df in _slide_windows(
        df, date_col, ref_window_dates, test_window_dates, step_dates
    ):
        if label_col not in ref_df.columns or label_col not in test_df.columns:
            continue

        report = label_drift(ref_df, test_df, label_col=label_col, alpha=alpha)
        ref_rate = float(
            pd.to_numeric(ref_df[label_col], errors="coerce").mean()
        )
        test_rate = float(
            pd.to_numeric(test_df[label_col], errors="coerce").mean()
        )
        # σ_PY: Webb 2018 binary-prior Hellinger. Guards against NaN rates
        # from empty windows by defaulting to 0.0 — no drift signal.
        if np.isfinite(ref_rate) and np.isfinite(test_rate):
            hellinger = hellinger_binary(
                max(0.0, min(1.0, ref_rate)),
                max(0.0, min(1.0, test_rate)),
            )
        else:
            hellinger = 0.0
        rows.append(
            {
                "window_end_date": window_end,
                "label_col": label_col,
                "positive_rate_ref": ref_rate,
                "positive_rate_test": test_rate,
                "statistic": report.statistic,
                "p_value": report.p_value,
                "js_distance": report.js_distance,
                "hellinger": hellinger,
                "drift_detected": report.drift_detected,
            }
        )

    if not rows:
        return pd.DataFrame(
            columns=[
                "window_end_date",
                "label_col",
                "positive_rate_ref",
                "positive_rate_test",
                "statistic",
                "p_value",
                "js_distance",
                "hellinger",
                "drift_detected",
            ]
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 1b'. Composition drift — interaction-mix χ²
# ---------------------------------------------------------------------------


def profiling_composition_drift(
    df: pd.DataFrame,
    date_col: str,
    components: list[str],
    interaction_col: str = "Interaction",
    ref_window_dates: int = 8,
    test_window_dates: int = 3,
    step_dates: int = 1,
    alpha: float = 0.01,
) -> pd.DataFrame:
    """
    Test whether the mix of component labels (Sold / Inquiry / PreBid)
    that make up an Interaction shifts between ref and test windows.

    Each interaction row is mapped to **exactly one** component via the
    priority order given by ``components`` (e.g. ``["Sold", "Inquiry",
    "PreBid"]`` ⇒ Sold > Inquiry > PreBid). Multi-hot rows (a row with
    more than one component flag) are resolved to the first matching
    component in the priority list. This guarantees the per-window
    counts form a true partition over interaction rows, so
    ``scipy.stats.chi2_contingency`` on the 2 × len(components) table
    is statistically valid (the test's independence assumption requires
    each observation to land in exactly one cell). Empirically the
    current data has <0.01 % overlap between components, so the priority
    almost never has to break a tie — but enforcing it makes the test
    correct by construction rather than by data luck.

    Rows whose ``interaction_col`` is truthy but match *no* component
    are dropped from the partition with a logged warning (they would
    otherwise inflate the χ²'s residual category). With current data
    this is empty.

    Returns one row per window with the ref / test share for each
    component (now a proper probability distribution that sums to 1.0
    up to numerical noise), plus the χ² statistic, p-value, and drift
    flag.
    """

    rows: list[dict] = []
    n_comp = len(components)
    nan = float("nan")

    def _truthy_mask(series: pd.Series) -> pd.Series:
        return pd.to_numeric(series, errors="coerce").fillna(0) > 0

    def _partition_counts(frame: pd.DataFrame) -> np.ndarray:
        """Assign one component per interaction row via the priority order.

        Returns a length-``n_comp`` int array of counts summing to
        ``len(frame)`` minus any rows that match no component. Shares
        the first-match priority rule with ``class_conditional_covariate_magnitude``
        via ``_first_match_class_labels``.
        """
        if len(frame) == 0:
            return np.zeros(n_comp, dtype=float)
        labels = _first_match_class_labels(frame, components)
        counts = np.bincount(labels[labels >= 0], minlength=n_comp).astype(float)
        n_unclaimed = int((labels < 0).sum())
        if n_unclaimed:
            logger.warning(
                "profiling_composition_drift: %d interaction rows match no "
                "component (%s) — excluded from the χ² table.",
                n_unclaimed,
                ", ".join(components),
            )
        return counts

    for window_end, ref_df, test_df in _slide_windows(
        df, date_col, ref_window_dates, test_window_dates, step_dates
    ):
        if interaction_col not in ref_df.columns or interaction_col not in test_df.columns:
            continue
        if any(c not in ref_df.columns or c not in test_df.columns for c in components):
            continue

        ref_pos = ref_df.loc[_truthy_mask(ref_df[interaction_col])]
        test_pos = test_df.loc[_truthy_mask(test_df[interaction_col])]
        n_ref = int(len(ref_pos))
        n_test = int(len(test_pos))

        ref_counts = _partition_counts(ref_pos)
        test_counts = _partition_counts(test_pos)
        ref_total = float(ref_counts.sum())
        test_total = float(test_counts.sum())

        ref_shares = ref_counts / ref_total if ref_total > 0 else np.full(n_comp, np.nan)
        test_shares = test_counts / test_total if test_total > 0 else np.full(n_comp, np.nan)

        # χ² of independence on the 2 × len(components) table. Counts now
        # form a partition (each interaction row → exactly one component),
        # so the test's independence assumption is satisfied. Laplace
        # smoothing protects against all-zero columns (a component that
        # neither ref nor test observed).
        chi2_stat: float = nan
        p_value: float = nan
        drift_flag = False
        if ref_total > 0 and test_total > 0:
            table = np.vstack([ref_counts, test_counts]) + 1.0
            try:
                chi2_raw, p_raw, _, _ = stats.chi2_contingency(table)
                chi2_stat = float(chi2_raw)
                p_value = float(p_raw)
                drift_flag = bool(p_value < alpha)
            except (ValueError, ZeroDivisionError):
                pass

        # Webb 2018 σ_PY over the multinomial interaction-type label. With
        # `cleaned_hist_data` cleaned to 100 % interactions, the binary
        # Interaction prior is constant by construction (Hellinger = 0).
        # Redefining Y as the interaction *type* (Sold / Inquiry / PreBid)
        # gives a Webb-faithful prior-drift magnitude that actually carries
        # signal on our data — this is the standard Webb framework treatment
        # for cases where the literal label is constant by labelling protocol
        # (Webb 2018 § 3 discussion following eq. 7).
        if ref_total > 0 and test_total > 0:
            hellinger = float(hellinger_categorical(ref_shares, test_shares))
        else:
            hellinger = nan

        row: dict = {
            "window_end_date": window_end,
            "n_ref": n_ref,
            "n_test": n_test,
            "chi2": chi2_stat,
            "p_value": p_value,
            "hellinger": hellinger,
            "drift_detected": drift_flag,
        }
        for c, ref_s, test_s in zip(components, ref_shares, test_shares):
            row[f"p_{c}_ref"] = float(ref_s)
            row[f"p_{c}_test"] = float(test_s)
            row[f"delta_{c}"] = float(test_s - ref_s)
        rows.append(row)

    if not rows:
        cols: list[str] = ["window_end_date", "n_ref", "n_test", "chi2", "p_value", "drift_detected"]
        for c in components:
            cols += [f"p_{c}_ref", f"p_{c}_test", f"delta_{c}"]
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 1c. Benjamini–Hochberg FDR correction
# ---------------------------------------------------------------------------


def _bh_reject(pvals: np.ndarray, alpha: float) -> np.ndarray:
    """Return a boolean reject-mask under Benjamini–Hochberg FDR control."""
    pvals_clean = np.where(np.isnan(pvals), 1.0, pvals)
    n = len(pvals_clean)
    if n == 0:
        return np.zeros(0, dtype=bool)
    sorted_idx = np.argsort(pvals_clean)
    sorted_pvals = pvals_clean[sorted_idx]
    thresholds = (np.arange(1, n + 1) / n) * alpha
    rejected = sorted_pvals <= thresholds
    if not rejected.any():
        return np.zeros(n, dtype=bool)
    max_k = int(np.max(np.where(rejected)[0]))
    out = np.zeros(n, dtype=bool)
    out[sorted_idx[: max_k + 1]] = True
    return out


def apply_bh_correction(
    drift_timeline: pd.DataFrame,
    alpha: float = 0.05,
    group_keys: tuple[str, ...] = ("window_end_date", "kind"),
) -> pd.DataFrame:
    """
    Apply Benjamini–Hochberg FDR correction with grouped p-value pools.

    Defaults to grouping by ``(window_end_date, kind)`` so that the
    pooled p-values come from a single test family per window — KS
    p-values for numeric features and chi² p-values for categoricals
    are corrected separately. Pooling them under a single BH ignores
    that the test families have different null distributions and produces
    biased rejection rates (#9 from the post-merge review). Pass a
    different ``group_keys`` tuple to override.

    Adds a ``drift_detected_bh`` boolean column alongside the raw
    ``drift_detected``.
    """
    if drift_timeline.empty or "p_value" not in drift_timeline.columns:
        out = drift_timeline.copy()
        out["drift_detected_bh"] = False
        return out

    result = drift_timeline.copy()
    result["drift_detected_bh"] = False

    keys = [k for k in group_keys if k in result.columns]
    if not keys:
        keys = ["window_end_date"] if "window_end_date" in result.columns else None
    if keys:
        groups = result.groupby(list(keys), dropna=False).groups.items()
    else:
        groups = [((None,), result.index)]

    for _, group_idx in groups:
        pvals = result.loc[group_idx, "p_value"].values
        reject_mask = _bh_reject(pvals, alpha)
        result.loc[group_idx, "drift_detected_bh"] = reject_mask

    return result


# ---------------------------------------------------------------------------
# 1d. PCA-CD embedding drift
# ---------------------------------------------------------------------------


def pca_cd_embedding_drift(
    df: pd.DataFrame,
    date_col: str,
    embedding_cols: list[str],
    ref_window_dates: int = 8,
    test_window_dates: int = 3,
    step_dates: int = 1,
    n_components: int = 20,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """
    PCA Change Detection on high-dimensional embeddings.

    At each window position:
    1. Fit PCA on the reference window embeddings.
    2. Project both reference and test data through the same basis.
    3. Run a KS two-sample test on each principal component's projected
       scores. ``change_score`` = sum of per-PC KS statistics (primary
       signal — catches mean shifts).
    4. Combine per-PC p-values via Fisher's method.
    5. Report ``structural_shift`` = sum(|var_ratio_test - var_ratio_ref|)
       as a secondary diagnostic for shape changes that are not captured
       by KS on individual PCs.

    The drift verdict (``drift_detected``) compares ``ks_combined_pvalue``
    against ``alpha`` (default 0.05). Pass a different alpha to align with
    the drift_profiling pipeline's significance level if changed in
    ``parameters_drift_profiling.yml``.

    Returns
    -------
    DataFrame with columns:
        ``window_end_date, change_score, structural_shift,
        ks_mean_statistic, ks_combined_pvalue, drift_detected``
    """
    rows: list[dict] = []
    cols_present = [c for c in embedding_cols if c in df.columns]
    if not cols_present:
        return pd.DataFrame(
            columns=[
                "window_end_date",
                "change_score",
                "structural_shift",
                "ks_mean_statistic",
                "ks_combined_pvalue",
                "drift_detected",
            ]
        )

    n_comp = min(n_components, len(cols_present))

    for window_end, ref_df, test_df in _slide_windows(
        df, date_col, ref_window_dates, test_window_dates, step_dates
    ):
        # Use a common-mask drop on each side independently (fixes #12 from
        # the post-merge review — previously the two .dropna() calls could
        # decouple R and T sample sizes when columns had non-overlapping
        # missingness across rows).
        ref_mask = ref_df[cols_present].notna().all(axis=1)
        test_mask = test_df[cols_present].notna().all(axis=1)
        ref_emb = ref_df.loc[ref_mask, cols_present].values.astype(float)
        test_emb = test_df.loc[test_mask, cols_present].values.astype(float)

        if ref_emb.shape[0] < n_comp or test_emb.shape[0] < n_comp:
            rows.append(
                {
                    "window_end_date": window_end,
                    "change_score": float("nan"),
                    "structural_shift": float("nan"),
                    "ks_mean_statistic": float("nan"),
                    "ks_combined_pvalue": float("nan"),
                    "drift_detected": False,
                }
            )
            continue

        pca = PCA(n_components=n_comp)
        pca.fit(ref_emb)
        ref_var_ratio = pca.explained_variance_ratio_

        # Project ref + test through the same PCA basis.
        ref_proj = pca.transform(ref_emb)
        test_proj = pca.transform(test_emb)
        test_var = np.var(test_proj, axis=0)
        total_test_var = test_var.sum()
        test_var_ratio = (
            test_var / total_test_var if total_test_var > 0 else test_var
        )

        # KS test per principal component on projected scores. This is the
        # primary change signal (sum of KS statistics) — catches mean shifts
        # that variance-ratio comparison misses (#11). Variance-ratio
        # divergence is kept as a secondary "structural_shift" diagnostic.
        ks_stats = []
        ks_pvals = []
        for pc_idx in range(n_comp):
            result = stats.ks_2samp(ref_proj[:, pc_idx], test_proj[:, pc_idx])
            ks_stats.append(float(result.statistic))
            ks_pvals.append(float(result.pvalue))

        change_score = float(np.sum(ks_stats))
        structural_shift = float(np.sum(np.abs(test_var_ratio - ref_var_ratio)))
        # Combine per-PC p-values via Fisher's method (#2 — averaging
        # p-values is statistically meaningless; Fisher gives a proper
        # combined p-value under independence).
        clipped_pvals = np.clip(ks_pvals, 1e-300, 1.0)
        _, combined_pval = stats.combine_pvalues(clipped_pvals, method="fisher")
        ks_mean_stat = float(np.mean(ks_stats))
        drift_detected = bool(combined_pval < alpha)

        rows.append(
            {
                "window_end_date": window_end,
                "change_score": change_score,
                "structural_shift": structural_shift,
                "ks_mean_statistic": ks_mean_stat,
                "ks_combined_pvalue": float(combined_pval),
                "drift_detected": drift_detected,
            }
        )

    if not rows:
        return pd.DataFrame(
            columns=[
                "window_end_date",
                "change_score",
                "structural_shift",
                "ks_mean_statistic",
                "ks_combined_pvalue",
                "drift_detected",
            ]
        )
    return pd.DataFrame(rows)


