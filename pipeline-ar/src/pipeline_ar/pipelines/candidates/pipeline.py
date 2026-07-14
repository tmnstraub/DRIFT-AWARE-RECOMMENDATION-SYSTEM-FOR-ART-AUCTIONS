"""
Candidate generation pipeline.
"""

from kedro.pipeline import Pipeline, node

from .nodes import (
    prepare_candidate_resources,
    generate_train_candidates,
    generate_val_candidates,
)


def create_pipeline(**kwargs) -> Pipeline:
    return Pipeline(
        [
            node(
                func=prepare_candidate_resources,
                inputs=["train_features", "params:candidates"],
                outputs=["candidate_resources", "candidate_resources_metadata"],
                name="prepare_candidate_resources",
            ),
            node(
                func=generate_train_candidates,
                inputs=[
                    "train_features",
                    "candidate_resources",
                    "params:candidates",
                ],
                outputs=["train_candidates", "train_candidates_metadata"],
                name="generate_train_candidates",
            ),
            node(
                func=generate_val_candidates,
                inputs=[
                    "val_features",
                    "candidate_resources",
                    "params:candidates",
                ],
                outputs=["val_candidates", "val_candidates_metadata"],
                name="generate_val_candidates",
            ),
        ]
    )
