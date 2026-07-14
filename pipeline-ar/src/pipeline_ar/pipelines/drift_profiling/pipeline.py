"""
Kedro pipeline wiring for the drift_profiling pipeline.

Slides reference + test windows across the full timeline (train + val)
and produces Webb 2018 σ_PX / σ_PY / σ_PYgivenX magnitudes plus the
supporting KS/χ² / composition / PCA-CD signals.
"""

from kedro.pipeline import Pipeline, node

from .nodes import (
    apply_feature_bh_correction,
    classify_all_drift_types,
    compute_class_conditional_covariate_magnitude,
    compute_forward_class_conditional_calibration,
    compute_concept_drift_magnitude,
    compute_covariate_drift_magnitude,
    compute_drift_calibration,
    compute_prior_drift_magnitude,
    compute_profiling_composition_drift,
    compute_profiling_embedding_drift,
    compute_profiling_feature_drift,
    compute_profiling_label_drift,
    compute_stepd_hr1_null_calibration,
    prepare_combined_data,
    summarise_drift_profile,
)


def create_pipeline(**kwargs) -> Pipeline:
    return Pipeline(
        [
            # --- Head: prepare combined timeline ---
            node(
                func=prepare_combined_data,
                inputs=[
                    "train",
                    "val",
                    "train_features",
                    "val_features",
                    "params:drift_profiling",
                ],
                outputs=[
                    "profiling_combined_structured",
                    "profiling_combined_features",
                ],
                name="prepare_combined_data",
            ),
            # --- P(X) covariate drift ---
            # σ_PX runs on the engineered (04_feature) frame, scoped via
            # feature_metadata + multirec params to MultiRec's full
            # non-embedding input set (engineered features + raw base
            # inputs). Same scope L1a monitors at detection time, so
            # calibration p95/p99 thresholds key on the same feature
            # names the detector looks up.
            node(
                func=compute_profiling_feature_drift,
                inputs=[
                    "profiling_combined_features",
                    "feature_metadata",
                    "params:multirec",
                    "params:drift_profiling",
                ],
                outputs="profiling_feature_drift_timeline",
                name="compute_profiling_feature_drift",
            ),
            node(
                func=apply_feature_bh_correction,
                inputs=[
                    "profiling_feature_drift_timeline",
                    "params:drift_profiling",
                ],
                outputs="profiling_feature_drift_bh",
                name="apply_feature_bh_correction",
            ),
            node(
                func=classify_all_drift_types,
                inputs=[
                    "profiling_feature_drift_bh",
                    "profiling_label_drift_timeline",
                    "profiling_composition_drift_timeline",
                    "profiling_covariate_magnitudes",
                    "profiling_prior_magnitudes",
                    "profiling_concept_magnitudes",
                    "profiling_class_conditional_magnitudes",
                    "params:drift_profiling",
                ],
                outputs="profiling_drift_types",
                name="classify_all_drift_types",
            ),
            # --- P(Y) label drift ---
            node(
                func=compute_profiling_label_drift,
                inputs=[
                    "profiling_combined_structured",
                    "params:drift_profiling",
                ],
                outputs="profiling_label_drift_timeline",
                name="compute_profiling_label_drift",
            ),
            # --- Composition drift (Sold/Inquiry/PreBid mix within Interaction) ---
            node(
                func=compute_profiling_composition_drift,
                inputs=[
                    "profiling_combined_structured",
                    "params:drift_profiling",
                ],
                outputs="profiling_composition_drift_timeline",
                name="compute_profiling_composition_drift",
            ),
            # --- Embedding drift (PCA-CD) ---
            node(
                func=compute_profiling_embedding_drift,
                inputs=[
                    "profiling_combined_features",
                    "params:drift_profiling",
                ],
                outputs="profiling_embedding_drift_timeline",
                name="compute_profiling_embedding_drift",
            ),
            # --- Webb 2018 magnitudes: σ_PX, σ_PY, σ_PYgivenX ---
            node(
                func=compute_covariate_drift_magnitude,
                inputs=[
                    "profiling_combined_features",
                    "feature_metadata",
                    "params:multirec",
                    "params:drift_profiling",
                ],
                outputs="profiling_covariate_magnitudes",
                name="compute_covariate_drift_magnitude",
            ),
            node(
                func=compute_prior_drift_magnitude,
                inputs=[
                    "profiling_combined_structured",
                    "params:drift_profiling",
                ],
                outputs="profiling_prior_magnitudes",
                name="compute_prior_drift_magnitude",
            ),
            node(
                func=compute_concept_drift_magnitude,
                inputs=[
                    "profiling_combined_structured",
                    "params:drift_profiling",
                ],
                outputs="profiling_concept_magnitudes",
                name="compute_concept_drift_magnitude",
            ),
            node(
                func=compute_class_conditional_covariate_magnitude,
                inputs=[
                    "profiling_combined_structured",
                    "params:drift_profiling",
                ],
                outputs="profiling_class_conditional_magnitudes",
                name="compute_class_conditional_covariate_magnitude",
            ),
            # σ_PXgivenY under the forward-detector geometry — used by
            # compute_drift_calibration to set per-class p95 thresholds
            # that match what drift_stream actually compares.
            node(
                func=compute_forward_class_conditional_calibration,
                inputs=[
                    "profiling_combined_structured",
                    "params:drift_profiling",
                ],
                outputs="profiling_class_conditional_forward_magnitudes",
                name="compute_forward_class_conditional_calibration",
            ),
            # --- Layer 3c empirical null bootstrap (Conde et al. 2022, Eq. 3) ---
            # Resamples K-auction subsets from multirec_val_predictions and
            # builds the empirical |z| distribution for aggregate + per-class
            # STEPD on HR@1. The forward detector reads this block to set
            # data-driven thresholds and apply Holm-Bonferroni (Eq. 4)
            # instead of the textbook asymptotic α = 0.01. See
            # ``docs/L3C_THRESHOLD_REVIEW.md`` for the derivation.
            node(
                func=compute_stepd_hr1_null_calibration,
                inputs=[
                    "multirec_val_predictions",
                    "params:drift_profiling",
                ],
                outputs="stepd_hr1_null_calibration",
                name="compute_stepd_hr1_null_calibration",
            ),
            # --- Calibration artefact consumed by forward drift_detection ---
            # Detection thresholds are per-feature historical quantiles
            # (p95/p99) gated by Webb pattern, not flat α-levels. This
            # node persists those quantiles so the forward detector
            # doesn't have to re-scan the 28-window history on every run.
            node(
                func=compute_drift_calibration,
                inputs=[
                    "profiling_covariate_magnitudes",
                    "profiling_class_conditional_magnitudes",
                    "profiling_class_conditional_forward_magnitudes",
                    "profiling_embedding_drift_timeline",
                    "profiling_drift_types",
                    "stepd_hr1_null_calibration",
                    "params:drift_profiling",
                ],
                outputs="feature_drift_calibration",
                name="compute_drift_calibration",
            ),
            # --- Summary ---
            node(
                func=summarise_drift_profile,
                inputs=[
                    "profiling_feature_drift_bh",
                    "profiling_label_drift_timeline",
                    "profiling_composition_drift_timeline",
                    "profiling_embedding_drift_timeline",
                    "profiling_covariate_magnitudes",
                    "profiling_prior_magnitudes",
                    "profiling_concept_magnitudes",
                    "profiling_class_conditional_magnitudes",
                    "profiling_drift_types",
                    "params:drift_profiling",
                ],
                outputs="drift_profile_summary",
                name="summarise_drift_profile",
            ),
        ]
    )
