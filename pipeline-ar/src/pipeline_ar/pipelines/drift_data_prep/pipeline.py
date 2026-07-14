"""
Kedro pipeline wiring for the Phase-2 drift data-prep DAG.

Reads the fresh post-cutoff batch from the catalog (``fresh_hist_data``)
— see the published-repo README for where to drop the file. Reuses every
fitted training artifact (text_embedding_model, candidate_resources,
model_input_encoders, feature_metadata, MultiRec model + preprocessor)
and produces:

  - fresh_cleaned                (consumed as the fresh frame by drift_detection)
  - hist_combined                (concat of train + val splits)
  - multirec_fresh_predictions   (consumed by drift_detection for ADWIN)
"""

from kedro.pipeline import Pipeline, node

from .nodes import (
    assemble_fresh_model_input,
    clean_fresh,
    concat_train_val,
    generate_fresh_candidates,
    score_fresh_academic,
    transform_fresh_features,
)


def create_pipeline(**kwargs) -> Pipeline:
    return Pipeline(
        [
            node(
                func=clean_fresh,
                inputs=["fresh_hist_data", "params:cleaning"],
                outputs="fresh_cleaned",
                name="clean_fresh",
            ),
            node(
                func=transform_fresh_features,
                inputs=[
                    "fresh_cleaned",
                    "hist_combined",  # training-era history for user-tenure features
                    "text_embedding_model",
                    "params:feature_engineering",
                ],
                outputs="fresh_features",
                name="transform_fresh_features",
            ),
            node(
                func=generate_fresh_candidates,
                inputs=[
                    "fresh_features",
                    "candidate_resources",
                    "params:candidates",
                ],
                outputs="fresh_candidates",
                name="generate_fresh_candidates",
            ),
            node(
                func=assemble_fresh_model_input,
                inputs=[
                    "fresh_candidates",
                    "fresh_features",
                    "feature_metadata",
                    "model_input_encoders",
                    "params:model_input",
                    "params:drift_data_prep",
                ],
                outputs=[
                    "fresh_eval_model_input",
                    "fresh_eval_model_input_encoded",
                ],
                name="assemble_fresh_model_input",
            ),
            # Score with the **train-only** MultiRec — the same model
            # that produced ``multirec_val_predictions`` (the leak-free
            # reference cohort). Using the same model on both sides gives
            # SAMM JSD / STEPD a clean *data-drift* signal, uncontaminated
            # by model-upgrade effects. The ``multirec_production``
            # pipeline trains the train+val-combined deployment artefact
            # separately; drift detection deliberately monitors the
            # reference (train-only) model.
            node(
                func=score_fresh_academic,
                inputs=[
                    "multirec_model_instance",
                    "multirec_preprocessor",
                    "fresh_eval_model_input",
                    "params:multirec",
                ],
                outputs="multirec_fresh_predictions",
                name="score_fresh_academic",
            ),
            node(
                func=concat_train_val,
                inputs=["train", "val"],
                outputs="hist_combined",
                name="concat_train_val",
            ),
        ]
    )
