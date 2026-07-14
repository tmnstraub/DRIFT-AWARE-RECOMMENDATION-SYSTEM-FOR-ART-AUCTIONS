"""Nodes for hyperparameter grid search across the 4 thesis models.

The actual grid execution is delegated to
``pipeline_ar.utils.gridsearch_utils.run_gridsearch_for_model``, which
dispatches on ``model_key`` via the adapter registry in
``pipeline_ar.utils.model_registry`` (multirec / aaneumf / dssm / deepfm).

Each per-model node reads its base parameter block (e.g. ``params:multirec``)
and the per-model sub-block from ``params:gridsearch`` (e.g.
``params:gridsearch.multirec.grid``).
"""

from __future__ import annotations

import copy
from datetime import datetime
from typing import Any, Dict, Tuple

import pandas as pd

from pipeline_ar.utils import run_gridsearch_for_model


def _run_for_model(
    model_key: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    base_params: Dict[str, Any],
    gridsearch_params: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any], pd.DataFrame]:
    """Generic per-model gridsearch runner.

    ``gridsearch_params`` is the full ``params:gridsearch`` block; this
    function looks up the ``<model_key>`` sub-block for the grid spec.
    """
    cfg = dict(gridsearch_params.get(model_key, {}) or {})
    if not cfg.get("grid"):
        raise ValueError(
            f"No grid defined for model_key='{model_key}' under "
            f"parameters_gridsearch.yml::gridsearch.{model_key}.grid"
        )
    cfg["model_key"] = model_key

    base_params = copy.deepcopy(base_params)
    base_params.setdefault("negative_sampling", {})
    base_params["negative_sampling"]["enabled"] = False

    best_artifact, best_summary, results_df = run_gridsearch_for_model(
        train_df=train_df,
        val_df=val_df,
        model_key=model_key,
        base_params=base_params,
        search_cfg=cfg,
    )

    best_summary["model_key"] = model_key
    best_summary["run_timestamp"] = datetime.utcnow().isoformat()
    best_artifact = _sanitize_artifact(best_artifact)
    results_df = results_df.copy()
    results_df["model_key"] = model_key
    return best_artifact, best_summary, results_df


def run_multirec_gridsearch(
    train_model_input: pd.DataFrame,
    val_model_input: pd.DataFrame,
    multirec_params: Dict[str, Any],
    gridsearch_params: Dict[str, Any],
):
    return _run_for_model(
        "multirec", train_model_input, val_model_input,
        multirec_params, gridsearch_params,
    )


def run_aaneumf_gridsearch(
    train_model_input: pd.DataFrame,
    val_model_input: pd.DataFrame,
    aaneumf_params: Dict[str, Any],
    gridsearch_params: Dict[str, Any],
):
    return _run_for_model(
        "aaneumf", train_model_input, val_model_input,
        aaneumf_params, gridsearch_params,
    )


def run_dssm_gridsearch(
    train_model_input: pd.DataFrame,
    val_model_input: pd.DataFrame,
    dssm_params: Dict[str, Any],
    gridsearch_params: Dict[str, Any],
):
    return _run_for_model(
        "dssm", train_model_input, val_model_input,
        dssm_params, gridsearch_params,
    )


def run_deepfm_gridsearch(
    train_model_input: pd.DataFrame,
    val_model_input: pd.DataFrame,
    deepfm_params: Dict[str, Any],
    gridsearch_params: Dict[str, Any],
):
    return _run_for_model(
        "deepfm", train_model_input, val_model_input,
        deepfm_params, gridsearch_params,
    )


def update_model_comparison(
    best_summary: Dict[str, Any],
    existing: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Append/merge best run summary into the cross-model comparison table."""
    row = {
        "model_key": best_summary.get("model_key"),
        "hr_at_k": best_summary.get("hr_at_k", 0.0),
        "ndcg_at_k": best_summary.get("ndcg_at_k", 0.0),
        "params": best_summary.get("params", {}),
        "run_timestamp": best_summary.get("run_timestamp"),
    }
    new_df = pd.DataFrame([row])
    if existing is None or existing.empty:
        return new_df
    existing = existing.copy()
    existing = existing[existing["model_key"] != row["model_key"]]
    return pd.concat([existing, new_df], ignore_index=True)


def _sanitize_artifact(artifact: Dict[str, Any]) -> Dict[str, Any]:
    """Remove unpicklable / heavy items from model artifacts before saving."""
    if not artifact:
        return {}
    safe = dict(artifact)
    for key in ["model_instance", "sess", "saver", "val_df", "val_frame", "preprocessor"]:
        if key in safe:
            safe[key] = None
    return safe
