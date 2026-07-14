"""Kedro wiring for the MultiRec adaptation pipeline."""

from kedro.pipeline import Pipeline, node

from .nodes import (
    pick_first_drift_auction,
    prepare_multirec_adapted_data,
    recalibrate_stepd_null_adapted,
    score_fresh_adapted,
    score_val_adapted,
    train_multirec_adapted_model,
)


def create_pipeline(**kwargs) -> Pipeline:
    return Pipeline(
        [
            node(
                func=pick_first_drift_auction,
                inputs=["drift_stream_timeline", "params:multirec_adapted"],
                outputs="first_drift_auction_marker",
                name="pick_first_drift_auction",
            ),
            node(
                func=prepare_multirec_adapted_data,
                inputs=[
                    "train_model_input",
                    "val_model_input",
                    "fresh_eval_model_input",
                    "train_candidates",
                    "feature_metadata",
                    "model_input_encoders",
                    "first_drift_auction_marker",
                    "params:multirec",
                    "params:model_input",
                ],
                outputs="multirec_adapted_package",
                name="prepare_multirec_adapted_data",
            ),
            node(
                func=train_multirec_adapted_model,
                inputs=["multirec_adapted_package", "params:multirec"],
                outputs=[
                    "multirec_adapted_model_instance",
                    "multirec_adapted_preprocessor",
                    "multirec_adapted_training_history",
                ],
                name="train_multirec_adapted_model",
            ),
            node(
                func=score_fresh_adapted,
                inputs=[
                    "multirec_adapted_model_instance",
                    "multirec_adapted_preprocessor",
                    # Non-encoded — preprocessor maps strings via the
                    # categorical vocabulary at score time. Feeding the
                    # encoded variant collapses every categorical to
                    # __MISSING__ (same bug fixed in
                    # drift_data_prep/pipeline.py::score_fresh_academic).
                    "fresh_eval_model_input",
                    "multirec_fresh_predictions",
                    "first_drift_auction_marker",
                    "params:multirec",
                ],
                outputs="multirec_fresh_predictions_adapted",
                name="score_fresh_adapted",
            ),
            node(
                func=score_val_adapted,
                inputs=[
                    "multirec_adapted_model_instance",
                    "multirec_adapted_preprocessor",
                    # Non-encoded for the same reason as fresh above.
                    "val_eval_model_input",
                    "params:multirec",
                ],
                outputs="multirec_val_predictions_adapted",
                name="score_val_adapted",
            ),
            node(
                func=recalibrate_stepd_null_adapted,
                inputs=[
                    "multirec_val_predictions_adapted",
                    "feature_drift_calibration",
                    "params:drift_profiling",
                ],
                outputs="feature_drift_calibration_adapted",
                name="recalibrate_stepd_null_adapted",
            ),
        ]
    )
