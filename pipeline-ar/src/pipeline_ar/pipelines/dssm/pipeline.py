"""DSSM pipeline definition."""

from kedro.pipeline import Pipeline, node, pipeline

from .nodes import (
    evaluate_dssm_model,
    prepare_dssm_training_data,
    score_dssm_eval,
    train_dssm_model,
)


def create_pipeline(**kwargs) -> Pipeline:
    return pipeline(
        [
            node(
                func=prepare_dssm_training_data,
                inputs=[
                    "train_model_input",
                    "val_model_input",
                    "feature_metadata",
                    "model_input_encoders",
                    "params:dssm",
                    "params:model_input",
                ],
                outputs="dssm_training_package",
                name="prepare_dssm_training_data",
            ),
            node(
                func=train_dssm_model,
                inputs=["dssm_training_package", "params:dssm"],
                outputs=["dssm_model_artifact", "dssm_training_history"],
                name="train_dssm_model",
            ),
            node(
                func=score_dssm_eval,
                inputs=["dssm_model_artifact", "val_eval_model_input", "params:dssm"],
                outputs="dssm_val_predictions",
                name="score_dssm_eval",
            ),
            node(
                func=evaluate_dssm_model,
                inputs=[
                    "dssm_model_artifact",
                    "dssm_training_history",
                    "dssm_val_predictions",
                    "params:dssm",
                ],
                outputs=["dssm_metrics", "dssm_mlflow_info"],
                name="evaluate_dssm_model",
            ),
        ]
    )
