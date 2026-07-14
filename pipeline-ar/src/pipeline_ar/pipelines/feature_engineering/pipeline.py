"""
Feature engineering pipeline.
"""

from kedro.pipeline import Pipeline, node

from .nodes import (
    build_structured_features,
    enrich_with_text_embeddings,
    validate_train_final_features,
    validate_val_final_features,
)


def create_pipeline(**kwargs) -> Pipeline:
    return Pipeline(
        [
            node(
                func=build_structured_features,
                inputs=["train", "val", "params:feature_engineering"],
                outputs=[
                    "train_structured_features",
                    "val_structured_features",
                    "feature_metadata",
                ],
                name="build_structured_features",
            ),
            node(
                func=enrich_with_text_embeddings,
                inputs=[
                    "train_structured_features",
                    "val_structured_features",
                    "params:feature_engineering",
                ],
                outputs=["train_features", "val_features", "text_embedding_model"],
                name="add_text_embeddings",
            ),
            node(
                func=validate_train_final_features,
                inputs=["train_features", "final_features_schema"],
                outputs="train_features_gx_results",
                name="validate_train_features",
            ),
            node(
                func=validate_val_final_features,
                inputs=["val_features", "final_features_schema"],
                outputs="val_features_gx_results",
                name="validate_val_features",
            ),
        ]
    )
