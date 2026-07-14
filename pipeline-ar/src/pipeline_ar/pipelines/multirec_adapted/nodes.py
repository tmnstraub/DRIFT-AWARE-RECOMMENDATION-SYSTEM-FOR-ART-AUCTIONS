"""Nodes for the MultiRec adaptation pipeline.

Phase-1 of the drift adaptation loop:

1. ``pick_first_drift_auction`` — read ``drift_stream_timeline`` and
   locate the chronologically first auction whose verdict is in the
   drift severity set.
2. ``prepare_multirec_adapted_data`` — concat train + val + the
   chronological prefix of the fresh batch strictly before that
   auction, then build a MultiRec package using the *frozen* training
   encoders (so categorical vocabularies, ID maps, etc. stay aligned
   with the original reference cohort).
3. ``train_multirec_adapted_model`` — thin wrapper around the shared
   ``train_multirec`` utility.
4. ``score_fresh_adapted`` — score the held-out part of the fresh
   batch (drift auction onwards) with the adapted model so
   ``drift_adaptation`` can re-verify against the same calibration.

Deliberately a sibling of ``multirec_production`` rather than a
parameterised flavour: the production train+val model stays the
deployment artefact and the leak-free reference cohort, while the
adapted model is only used for the drift verification loop.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Mapping, Tuple

import pandas as pd

# Register custom Keras layers so any downstream catalog load of the
# SavedModel can deserialize ``multirec>ReduceSumKeepdims``.
import pipeline_ar.models.multirec  # noqa: F401
from pipeline_ar.models.multirec import build_multirec_model
from pipeline_ar.utils.drift_detection import bootstrap_stepd_hr1_null
from pipeline_ar.utils.multirec_preprocessing import (
    MultiRecPackage,
    prepare_multirec_package,
)
from pipeline_ar.utils.multirec_training import (
    score_multirec,
    set_global_seed,
    train_multirec,
)

logger = logging.getLogger(__name__)


# Severities the plan treats as "drifting" — anything in this set
# triggers adaptation. ``*_better`` variants are excluded: they are
# drift events that improved performance and explicitly do not call
# for retraining (see ``_severity_rank`` in drift_detection/nodes.py).
# ``scoring_drift`` is also excluded: per ``decide_overall_verdict``
# it indicates a scoring-infrastructure issue (wrong artefact /
# preprocessing version), not a data drift that retraining would fix.
_DRIFT_SEVERITIES: frozenset[str] = frozenset(
    {
        "data_drift",
        "prediction_drift",
        "concept_drift",
    }
)


def pick_first_drift_auction(
    drift_stream_timeline: pd.DataFrame,
    params: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    """Return the marker for the first drifting auction in chronological
    order. Fails loudly if the timeline contains no drift events — that
    would mean there is nothing to adapt to and running this pipeline
    is a misconfiguration.

    If ``params["cutoff_iteration"]`` is set, override the auto-pick and
    return the marker for that 0-indexed iteration directly (no severity
    filter applied). Useful for fixing the adaptation cohort to a
    specific N for a sweep or presentation graph.
    """
    if drift_stream_timeline.empty:
        raise ValueError(
            "pick_first_drift_auction: drift_stream_timeline is empty — "
            "run drift_detection (or drift_full) first."
        )

    override = (params or {}).get("cutoff_iteration") if params else None
    if override is not None:
        target = int(override)
        match = drift_stream_timeline.loc[
            drift_stream_timeline["iteration"].astype(int) == target
        ]
        if match.empty:
            raise ValueError(
                f"pick_first_drift_auction: cutoff_iteration={target} "
                f"not found in drift_stream_timeline "
                f"(iterations present: "
                f"{sorted(drift_stream_timeline['iteration'].astype(int).unique())})."
            )
        row = match.iloc[0]
        marker = {
            "iteration": int(row["iteration"]),
            "auction_id": int(row["auction_id"]) if pd.notna(row.get("auction_id")) else None,
            "auction_date": str(row["auction_date"]),
            "severity": str(row["severity"]),
        }
        logger.info(
            "pick_first_drift_auction: OVERRIDE via params.cutoff_iteration=%d "
            "-> auction_id=%s auction_date=%s severity=%s.",
            marker["iteration"], marker["auction_id"],
            marker["auction_date"], marker["severity"],
        )
        return marker

    severities = drift_stream_timeline["severity"].astype(str)
    mask = severities.isin(_DRIFT_SEVERITIES)
    if not mask.any():
        raise ValueError(
            "pick_first_drift_auction: no drifting auction found in "
            f"drift_stream_timeline (severity values present: "
            f"{sorted(severities.unique())}). Nothing to adapt to."
        )

    drifting = drift_stream_timeline.loc[mask].sort_values(
        ["iteration"], kind="mergesort"
    )
    row = drifting.iloc[0]
    marker = {
        "iteration": int(row["iteration"]),
        "auction_id": int(row["auction_id"]) if pd.notna(row.get("auction_id")) else None,
        "auction_date": str(row["auction_date"]),
        "severity": str(row["severity"]),
    }
    logger.info(
        "pick_first_drift_auction: first drift at iteration=%d auction_id=%s "
        "auction_date=%s severity=%s.",
        marker["iteration"], marker["auction_id"], marker["auction_date"],
        marker["severity"],
    )
    return marker


def _fresh_cohort_mask(
    fresh_eval_model_input: pd.DataFrame,
    first_drift_auction_marker: Mapping[str, Any],
) -> pd.Series:
    """Boolean mask of fresh rows dated strictly before the drift auction,
    i.e. the rows that enter the adapted model's training cohort."""
    # The model_input frames carry the canonical Auction Date as
    # ``Auction Date_x`` (the train/fresh assembly joins twice and pandas
    # suffixes the duplicate). Both columns are identical; prefer _x and
    # fall back to plain ``Auction Date`` for forward-compat.
    cutoff_date_str = str(first_drift_auction_marker["auction_date"])
    date_col = next(
        (c for c in ("Auction Date_x", "Auction Date", "Auction Date_y")
         if c in fresh_eval_model_input.columns),
        None,
    )
    if date_col is None:
        raise ValueError(
            "multirec_adapted: fresh_eval_model_input has no "
            "Auction Date column (looked for 'Auction Date_x', "
            "'Auction Date', 'Auction Date_y')."
        )

    cutoff_ts = pd.to_datetime(cutoff_date_str, utc=True, errors="coerce")
    if pd.isna(cutoff_ts):
        raise ValueError(
            "multirec_adapted: could not parse "
            f"first_drift_auction_marker.auction_date={cutoff_date_str!r}."
        )
    fresh_dates = pd.to_datetime(
        fresh_eval_model_input[date_col], utc=True, errors="coerce"
    )
    return fresh_dates < cutoff_ts


def prepare_multirec_adapted_data(
    train_model_input: pd.DataFrame,
    val_model_input: pd.DataFrame,
    fresh_eval_model_input: pd.DataFrame,
    train_candidates: pd.DataFrame,
    feature_metadata: Mapping[str, Any] | None,
    model_input_encoders: Mapping[str, Any] | None,
    first_drift_auction_marker: Mapping[str, Any],
    params: Dict[str, Any],
    model_input_params: Mapping[str, Any] | None = None,
) -> MultiRecPackage:
    """Build the MultiRec training package for the adapted model.

    Cohort = ``train + val + fresh_eval_model_input[Auction Date < N]``.
    The drift auction N itself and every later auction stay out of the
    cohort, so they remain out-of-sample for the adapted model.
    The fresh eval frame is 1+99 candidate-set rows per group, which
    is the same row format as ``train_model_input`` (positive label=1
    + 99 sampled negatives label=0), so it can be appended directly.

    Early stopping is forced OFF (no held-out val by design — same
    pattern as ``prepare_multirec_production_data``).
    """
    cutoff_date_str = str(first_drift_auction_marker["auction_date"])
    in_cohort = _fresh_cohort_mask(fresh_eval_model_input, first_drift_auction_marker)
    fresh_prefix = fresh_eval_model_input.loc[in_cohort].copy()
    logger.info(
        "multirec_adapted: fresh prefix [<%s] = %d rows (of %d).",
        cutoff_date_str, len(fresh_prefix), len(fresh_eval_model_input),
    )
    if fresh_prefix.empty:
        raise ValueError(
            f"prepare_multirec_adapted_data: no fresh rows before "
            f"{cutoff_date_str!r} — there is no post-cutoff data to adapt on."
        )

    early_stopping_enabled = bool(
        params.get("training", {}).get("early_stopping", {}).get("enabled", False)
    )
    if early_stopping_enabled:
        logger.warning(
            "multirec_adapted: training.early_stopping.enabled=true but no "
            "val frame is available; forcing it off for this run."
        )
        params = {
            **params,
            "training": {
                **params["training"],
                "early_stopping": {
                    **params["training"]["early_stopping"],
                    "enabled": False,
                },
            },
        }

    combined = pd.concat(
        [train_model_input, val_model_input, fresh_prefix],
        ignore_index=True,
        sort=False,
    )
    logger.info(
        "multirec_adapted: combined cohort train=%d + val=%d + fresh_prefix=%d "
        "= %d rows.",
        len(train_model_input), len(val_model_input), len(fresh_prefix),
        len(combined),
    )

    empty_val = val_model_input.iloc[0:0].copy()
    return prepare_multirec_package(
        train_df=combined,
        val_df=empty_val,
        candidate_df=train_candidates,
        feature_metadata=feature_metadata,
        model_input_params=model_input_params,
        model_input_encoders=model_input_encoders,
        cfg=params,
    )


def train_multirec_adapted_model(
    multirec_adapted_package: MultiRecPackage,
    params: Dict[str, Any],
) -> Tuple[Any, Any, Dict[str, Any]]:
    """Train the adapted MultiRec; mirrors ``train_multirec_production_model``."""
    seed = int(params.get("training", {}).get("seed", 42))
    set_global_seed(seed)
    model = build_multirec_model(multirec_adapted_package.preprocessor, params)
    history = train_multirec(model, multirec_adapted_package, params)
    return model, multirec_adapted_package.preprocessor, {"history": history}


def score_fresh_adapted(
    multirec_adapted_model_instance: Any,
    multirec_adapted_preprocessor: Any,
    fresh_eval_model_input_encoded: pd.DataFrame,
    multirec_fresh_predictions: pd.DataFrame,
    first_drift_auction_marker: Mapping[str, Any],
    params: Dict[str, Any],
) -> pd.DataFrame:
    """Score the fresh 1+99 eval set for the post-adaptation stream.

    Auctions inside the adapted model's training cohort (before the
    drift auction) keep the original model's predictions — that is the
    model that was live for them, and scoring them with the adapted
    model would be in-sample. The adapted model only scores the drift
    auction onwards, which it has never seen.
    """
    batch_size = int(params.get("training", {}).get("batch_size", 1024))
    in_cohort = _fresh_cohort_mask(fresh_eval_model_input_encoded, first_drift_auction_marker)
    cohort_auctions = set(fresh_eval_model_input_encoded.loc[in_cohort, "Auction ID"])

    adapted = score_multirec(
        multirec_adapted_model_instance,
        fresh_eval_model_input_encoded.loc[~in_cohort].reset_index(drop=True),
        multirec_adapted_preprocessor,
        batch_size=batch_size,
    )
    original = multirec_fresh_predictions.loc[
        multirec_fresh_predictions["Auction ID"].isin(cohort_auctions)
    ]
    logger.info(
        "score_fresh_adapted: %d rows scored by the adapted model (held out), "
        "%d rows from %d in-cohort auctions keep the original predictions.",
        len(adapted), len(original), len(cohort_auctions),
    )
    return pd.concat([original, adapted], ignore_index=True, sort=False)


def score_val_adapted(
    multirec_adapted_model_instance: Any,
    multirec_adapted_preprocessor: Any,
    val_eval_model_input_encoded: pd.DataFrame,
    params: Dict[str, Any],
) -> pd.DataFrame:
    """Score the held-out val 1+99 eval set with the adapted model.

    Used as the **re-baselined Layer 2 reference** for ``drift_stream_adapted``.
    Pinto et al. 2019 (SAMM, KDD-ADF) §5 + Fig. 9 prescribes this: any model
    redeploy shifts the score-distribution regime by design, so the SAMM JSD
    reference must be recomputed under the new model — otherwise post-deploy
    Layer 2 mixes "data drift" with "model swap" and the alarm interpretation
    becomes muddled.

    Note: val is in the adapted model's training cohort (train + val +
    fresh[≤N]); the adapted-val score distribution is therefore slightly
    in-sample. This is preferable to keeping a stale train-only reference,
    which would confound every post-adapt L2 reading.
    """
    batch_size = int(params.get("training", {}).get("batch_size", 1024))
    return score_multirec(
        multirec_adapted_model_instance,
        val_eval_model_input_encoded,
        multirec_adapted_preprocessor,
        batch_size=batch_size,
    )


def recalibrate_stepd_null_adapted(
    multirec_val_predictions_adapted: pd.DataFrame,
    feature_drift_calibration: Dict[str, Any],
    drift_profiling_params: Dict[str, Any],
) -> Dict[str, Any]:
    """Re-bootstrap the Layer-3c STEPD ``|z|`` null under the adapted reference.

    Conde et al. 2022 (Eq. 3) defines the empirical null as the
    distribution of pooled two-proportion ``|z|`` under H_0 on the
    reference cohort. After the SAMM-grounded reference re-baseline
    (``multirec_val_predictions`` -> ``multirec_val_predictions_adapted``)
    the bootstrap is no longer drawn from the active reference, so the
    p99 gate stored in ``feature_drift_calibration.stepd_hr1_null`` is
    statistically stale. This node re-runs **only** the STEPD null
    bootstrap against the adapted-val cohort; all other calibration
    blocks (``per_feature``, ``per_class_pxgiveny``, ``embedding_pca_cd``,
    ``build_metadata``) are passed through unchanged -- they are anchored
    to the cleaned val frame + frozen text-embedding basis, neither of
    which moves under model adaptation (Webb 2018; Gama 2014 sec. 6 warns
    against refitting the wider Webb scan on the small adapted cohort --
    that's the Phase-2 rolling-reference story, gated on stability).

    Output mirrors the schema of ``feature_drift_calibration.json`` so
    it is a drop-in replacement consumed by ``drift_stream_adapted``'s
    ``load_reference_cohort_adapted``.
    """
    cfg = drift_profiling_params.get("stepd_hr1_null", {})
    block = bootstrap_stepd_hr1_null(
        multirec_val_predictions_adapted,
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

    original_p99 = (
        feature_drift_calibration.get("stepd_hr1_null", {})
        .get("aggregate", {})
        .get("p99_abs_z")
    )
    new_p99 = block.get("aggregate", {}).get("p99_abs_z")
    logger.info(
        "recalibrate_stepd_null_adapted: aggregate p99|z| %s -> %s "
        "(reference re-baselined to adapted-on-val).",
        original_p99, new_p99,
    )

    adapted = dict(feature_drift_calibration)
    adapted["stepd_hr1_null"] = block
    adapted["build_metadata"] = {
        **adapted.get("build_metadata", {}),
        "adapted_recalibration": {
            "stepd_hr1_null_rebootstrapped_against": "multirec_val_predictions_adapted",
            "other_blocks_passthrough_reason": (
                "Webb 2018 per_feature / per_class_pxgiveny / embedding_pca_cd "
                "are model-independent and anchored to the unchanged val frame "
                "+ frozen text-embedding basis; refitting on the small adapted "
                "cohort would violate sample-size constraints (Gama 2014 sec. 6)."
            ),
        },
    }
    return adapted
