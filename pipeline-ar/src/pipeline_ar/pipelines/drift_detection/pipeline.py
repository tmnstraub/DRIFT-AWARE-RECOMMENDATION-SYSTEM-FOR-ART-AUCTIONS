"""Kedro wiring for the auction-by-auction layered drift detector.

Inputs (all already present in the catalog):
  - multirec_val_predictions     (leak-free reference: train-only model on val)
  - val                          (cleaned val frame for structured-feature ref)
  - feature_drift_calibration    (per-feature p95/p99 thresholds from profiling)
  - feature_metadata
  - fresh_auction_stream         (per-auction list from drift_data_prep)
  - params:drift_stream
  - params:drift_detection       (re-use the layer-config blocks: webb, layer0..3, score_signal, stepd, adwin)

Outputs:
  - drift_stream_timeline   (parquet: one row per fresh auction)
  - drift_stream_summary    (YAML: worst severity + per-layer first-trip)
"""

from kedro.pipeline import Pipeline, node

from .nodes import (
    compute_layer4_explanation,
    iterate_auctions,
    load_reference_cohort,
    partition_fresh_by_auction,
    summarise_stream,
)


def create_pipeline(**kwargs) -> Pipeline:
    return Pipeline(
        [
            node(
                func=partition_fresh_by_auction,
                inputs=[
                    "fresh_cleaned",
                    "multirec_fresh_predictions",
                    "params:drift_detection",
                ],
                outputs="fresh_auction_stream",
                name="partition_fresh_by_auction",
            ),
            node(
                func=load_reference_cohort,
                inputs=[
                    "multirec_val_predictions",
                    "val",
                    "feature_drift_calibration",
                    "feature_metadata",
                    "params:drift_detection",
                    "params:multirec",
                ],
                outputs="drift_stream_reference",
                name="load_reference_cohort",
            ),
            node(
                func=iterate_auctions,
                inputs=[
                    "fresh_auction_stream",
                    "drift_stream_reference",
                    "params:drift_detection",
                    "params:drift_stream",
                ],
                outputs="drift_stream_state",
                name="iterate_auctions",
            ),
            # Layer 4 — GBDT explanation, gated on severity reaching
            # degrade/structural. Produces the retraining dossier:
            # top drift-driving features + ROC AUC + validation curve.
            node(
                func=compute_layer4_explanation,
                inputs=[
                    "drift_stream_state",
                    "fresh_auction_stream",
                    "drift_stream_reference",
                    "params:drift_detection",
                ],
                outputs="drift_stream_layer4",
                name="compute_layer4_explanation",
            ),
            node(
                func=summarise_stream,
                inputs=["drift_stream_state", "drift_stream_layer4", "params:drift_stream"],
                outputs=["drift_stream_timeline", "drift_stream_summary"],
                name="summarise_stream",
            ),
        ]
    )
