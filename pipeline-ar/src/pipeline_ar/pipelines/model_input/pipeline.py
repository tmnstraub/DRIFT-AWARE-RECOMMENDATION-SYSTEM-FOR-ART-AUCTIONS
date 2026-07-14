"""Modeling pipeline."""

from kedro.pipeline import Pipeline, node

from .nodes import assemble_model_input


def create_pipeline(**kwargs) -> Pipeline:
    return Pipeline(
        [
            node(
                func=assemble_model_input,
                inputs=[
                    "train_candidates",
                    "val_candidates",
                    "train_features",
                    "val_features",
                    "feature_metadata",
                    "params:model_input",
                ],
                outputs=[
                    "train_model_input",
                    "val_model_input",
                    "train_model_input_encoded",
                    "val_model_input_encoded",
                    "val_eval_model_input",
                    "val_eval_model_input_encoded",
                    "model_input_metadata",
                    "model_input_encoders",
                ],
                name="assemble_model_input",
            ),
        ]
    )
