"""
Utility helpers for the pipeline_ar project.

The `great_expectations` helpers are kept here so they can be reused across
pipelines and external interfaces such as Streamlit visualisations.
"""

from .great_expectations_utils import (
    EXPECTATION_DESCRIPTIONS,
    get_expectation_suite,
    run_validation,
    validation_results_to_dataframe,
    summarize_validation_failure,
)
from .deepfm_preprocessing import (
    DeepFMMapping,
    reduce_text_embeddings,
    build_feature_mapping,
    dataframe_to_deepfm_arrays,
    compute_numeric_stats,
    normalize_numeric_features,
)
from .evaluation import (
    add_deepfm_scores,
    evaluate_ranking,
    flatten_for_logging,
    log_model_to_mlflow,
)
from .model_registry import get_model_registry, get_model_entry
from .gridsearch_utils import run_gridsearch_for_model

__all__ = [
    "EXPECTATION_DESCRIPTIONS",
    "get_expectation_suite",
    "run_validation",
    "validation_results_to_dataframe",
    "summarize_validation_failure",
    "DeepFMMapping",
    "reduce_text_embeddings",
    "build_feature_mapping",
    "dataframe_to_deepfm_arrays",
    "compute_numeric_stats",
    "normalize_numeric_features",
    "add_deepfm_scores",
    "evaluate_ranking",
    "flatten_for_logging",
    "log_model_to_mlflow",
    "get_model_registry",
    "get_model_entry",
    "run_gridsearch_for_model",
]
