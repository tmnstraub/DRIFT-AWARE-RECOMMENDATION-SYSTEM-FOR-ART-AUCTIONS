"""
Nodes for candidate generation pipeline.
"""

from __future__ import annotations

from typing import Dict, Tuple

import pandas as pd

from pipeline_ar.utils.candidate_builders import (
    CandidateResources,
    build_candidate_resources,
    generate_candidates_for_split,
)


def prepare_candidate_resources(
    train_features: pd.DataFrame,
    params: Dict,
) -> Tuple[CandidateResources, Dict[str, float]]:
    """Compute reusable artifacts for candidate generation."""
    structured_cfg = params.get("co_visitation", {})
    resources, metadata = build_candidate_resources(
        train_structured=train_features,
        train_features=train_features,
        max_co_vis_neighbors=structured_cfg.get("max_neighbors", 100),
    )
    return resources, metadata


def _generate_split_candidates(
    features: pd.DataFrame,
    candidate_resources: CandidateResources,
    params: Dict,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    return generate_candidates_for_split(
        split_structured=features,
        split_features=features,
        candidate_resources=candidate_resources,
        top_k_category=params["category"]["top_k"],
        top_k_covisitation=params["co_visitation"]["top_k"],
        top_k_content=params["content"]["top_k"],
        max_candidates=params["combine"]["max_candidates"],
        weights=params["combine"]["weights"],
    )


def generate_train_candidates(
    train_features: pd.DataFrame,
    candidate_resources: CandidateResources,
    params: Dict,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Generate candidate lots for the training split."""
    return _generate_split_candidates(train_features, candidate_resources, params)


def generate_val_candidates(
    val_features: pd.DataFrame,
    candidate_resources: CandidateResources,
    params: Dict,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Generate candidate lots for the validation/upcoming split."""
    return _generate_split_candidates(val_features, candidate_resources, params)
