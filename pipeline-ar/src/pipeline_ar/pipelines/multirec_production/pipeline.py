"""Kedro wiring for MultiRec production training (train + val combined)."""

from kedro.pipeline import Pipeline, node

from .nodes import (
    prepare_multirec_production_data,
    train_multirec_production_model,
)


def create_pipeline(**kwargs) -> Pipeline:
    return Pipeline(
        [
            node(
                func=prepare_multirec_production_data,
                inputs=[
                    "train_model_input",
                    "val_model_input",
                    "train_candidates",
                    "feature_metadata",
                    "model_input_encoders",
                    "params:multirec",
                    "params:model_input",
                ],
                outputs="multirec_production_package",
                name="prepare_multirec_production_data",
            ),
            node(
                func=train_multirec_production_model,
                inputs=["multirec_production_package", "params:multirec"],
                outputs=[
                    "multirec_production_model_instance",
                    "multirec_production_preprocessor",
                    "multirec_production_training_history",
                ],
                name="train_multirec_production_model",
            ),
        ]
    )
