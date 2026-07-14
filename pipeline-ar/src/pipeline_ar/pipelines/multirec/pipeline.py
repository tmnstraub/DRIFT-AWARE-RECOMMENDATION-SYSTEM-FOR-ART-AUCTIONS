"""
Kedro pipeline wiring for MultiRec training and evaluation.
"""

from kedro.pipeline import Pipeline, node

from .nodes import (
    assemble_multirec_artifact,
    evaluate_multirec_model,
    prepare_multirec_training_data,
    score_multirec_academic,
    train_multirec_model,
)


def create_pipeline(**kwargs) -> Pipeline:
    return Pipeline(
        [
            node(
                func=prepare_multirec_training_data,
                inputs=[
                    "train_model_input",
                    "val_model_input",
                    "train_candidates",
                    "feature_metadata",
                    "model_input_encoders",
                    "params:multirec",
                    "params:model_input",
                ],
                outputs="multirec_package",
                name="prepare_multirec_training_data",
            ),
            node(
                func=train_multirec_model,
                inputs=["multirec_package", "params:multirec"],
                outputs=[
                    "multirec_model_instance",
                    "multirec_preprocessor",
                    "multirec_val_df_cached",
                    "multirec_training_history",
                ],
                name="train_multirec_model",
            ),
            node(
                func=assemble_multirec_artifact,
                inputs=[
                    "multirec_model_instance",
                    "multirec_preprocessor",
                    "multirec_val_df_cached",
                ],
                outputs="multirec_model_artifact",
                name="assemble_multirec_artifact",
            ),
            node(
                func=score_multirec_academic,
                inputs=["multirec_model_artifact", "val_eval_model_input", "params:multirec"],
                outputs="multirec_val_predictions",
                name="score_multirec_academic",
            ),
            node(
                func=evaluate_multirec_model,
                inputs=[
                    "multirec_model_artifact",
                    "multirec_training_history",
                    "multirec_val_predictions",
                    "params:multirec",
                ],
                outputs=["multirec_metrics", "multirec_mlflow_info"],
                name="evaluate_multirec_model",
            ),
        ]
    )
