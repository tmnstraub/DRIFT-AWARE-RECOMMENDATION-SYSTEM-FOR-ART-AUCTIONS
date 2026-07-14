"""
Kedro pipeline wiring for AANeuMF training and evaluation.
"""

from kedro.pipeline import Pipeline, node

from .nodes import (
    evaluate_aaneumf_model,
    prepare_aaneumf_training_data,
    score_aaneumf_eval,
    train_aaneumf_model,
)


def create_pipeline(**kwargs) -> Pipeline:
    return Pipeline(
        [
            node(
                func=prepare_aaneumf_training_data,
                inputs=[
                    "train_model_input",
                    "val_model_input",
                    "feature_metadata",
                    "model_input_encoders",
                    "params:aaneumf",
                    "params:model_input",
                ],
                outputs="aaneumf_training_package",
                name="prepare_aaneumf_training_data",
            ),
            node(
                func=train_aaneumf_model,
                inputs=[
                    "aaneumf_training_package",
                    "params:aaneumf",
                    "train_model_input",
                ],
                outputs=["aaneumf_model_artifact", "aaneumf_training_history"],
                name="train_aaneumf_model",
            ),
            node(
                func=score_aaneumf_eval,
                inputs=["aaneumf_model_artifact", "val_eval_model_input", "params:aaneumf"],
                outputs="aaneumf_val_predictions",
                name="score_aaneumf_eval",
            ),
            node(
                func=evaluate_aaneumf_model,
                inputs=[
                    "aaneumf_model_artifact",
                    "aaneumf_training_history",
                    "aaneumf_val_predictions",
                    "params:aaneumf",
                ],
                outputs=["aaneumf_metrics", "aaneumf_mlflow_info"],
                name="evaluate_aaneumf_model",
            ),
        ]
    )
