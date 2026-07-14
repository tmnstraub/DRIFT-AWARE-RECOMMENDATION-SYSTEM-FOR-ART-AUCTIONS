"""Model-agnostic gridsearch utilities."""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterGrid

from pipeline_ar.utils.model_registry import get_model_entry


def _apply_flat_params(target: Dict[str, Any], flat_params: Dict[str, Any]) -> None:
    """
    Apply flat dict with dotted keys into nested dict.
    Example key: "training.learning_rate": 0.0005
    """
    for key, value in flat_params.items():
        parts = key.split(".")
        node = target
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value


def run_gridsearch_for_model(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    model_key: str,
    base_params: Dict[str, Any],
    search_cfg: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any], pd.DataFrame]:
    """
    Generic gridsearch runner that dispatches to a model adapter defined in the registry.

    Returns:
        best_artifact: dict of the best model artifact (may be empty if not returned by train_fn)
        best_summary: dict with best metrics and params
        results_df: DataFrame of all trials with metrics and params
    """
    entry = get_model_entry(model_key)
    build_package = entry["build_package"]
    train_fn = entry["train"]
    eval_fn = entry["evaluate"]
    eval_adapter = entry.get("eval_adapter")
    primary_metric = entry.get("primary_metric", "hr_at_k")
    secondary_metric = entry.get("secondary_metric", "ndcg_at_k")

    grid_def = search_cfg.get("grid", [])
    if not grid_def:
        raise ValueError("gridsearch.grid must be a non-empty list or dict of parameters.")
    grid_list = list(ParameterGrid(grid_def))

    base_params = copy.deepcopy(base_params)

    results: List[Dict[str, Any]] = []
    best_summary: Dict[str, Any] | None = None
    best_artifact: Dict[str, Any] | None = None

    for idx, combo in enumerate(grid_list):
        trial_params = copy.deepcopy(base_params)
        _apply_flat_params(trial_params, combo)

        package = build_package(train_df, val_df, trial_params)
        artifact, history, val_preds = train_fn(package, trial_params)
        if eval_adapter:
            metrics = eval_adapter(artifact, history, val_preds, trial_params, eval_fn)
        else:
            _, metrics, _ = eval_fn(artifact, history, val_preds, trial_params)

        primary_val = metrics.get(primary_metric, 0.0)
        secondary_val = metrics.get(secondary_metric, 0.0)
        trial_record = {
            "trial": idx,
            "params": combo,
            primary_metric: primary_val,
            secondary_metric: secondary_val,
            "metrics": metrics,
        }
        results.append(trial_record)

        if best_summary is None or primary_val > best_summary.get(primary_metric, 0):
            best_summary = {
                primary_metric: primary_val,
                secondary_metric: secondary_val,
                "params": combo,
            }
            best_artifact = artifact
        elif np.isclose(primary_val, best_summary.get(primary_metric, 0)) and secondary_val > best_summary.get(
            secondary_metric, 0
        ):
            best_summary = {
                primary_metric: primary_val,
                secondary_metric: secondary_val,
                "params": combo,
            }
            best_artifact = artifact

    results_df = pd.DataFrame(results)
    return best_artifact or {}, best_summary or {}, results_df
