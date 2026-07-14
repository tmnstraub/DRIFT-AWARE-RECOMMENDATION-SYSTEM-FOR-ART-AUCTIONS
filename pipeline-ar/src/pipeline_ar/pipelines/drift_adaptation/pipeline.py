"""Kedro wiring for the adapted-model drift re-verification pipeline.

No new node code — reuses the existing ``drift_stream`` nodes but swaps
two inputs:

  - ``multirec_fresh_predictions`` -> ``multirec_fresh_predictions_adapted``
    (the adapted model's score on the fresh batch).

  - ``fresh_auction_stream``, ``drift_stream_reference``,
    ``drift_stream_state``, ``drift_stream_layer4`` -> ``*_adapted``
    variants so the two streams do not collide in the catalog.

Calibration (``feature_drift_calibration``) and the leak-free reference
cohort (``multirec_val_predictions`` + ``val``) are *unchanged* —
keeping the frozen yardstick is the whole point of the verification
A/B (per the approved plan).
"""

from kedro.pipeline import Pipeline, node

from pipeline_ar.pipelines.drift_detection.nodes import (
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
                    "multirec_fresh_predictions_adapted",
                    "params:drift_detection",
                ],
                outputs="fresh_auction_stream_adapted",
                name="partition_fresh_by_auction_adapted",
            ),
            # SAMM-grounded re-baseline (Pinto et al. 2019 §5 + Fig. 9):
            # swap the Layer-2 reference scores to the adapted model's
            # val predictions so the JSD comparison is "adapted-on-val"
            # vs "adapted-on-fresh" — same model on both sides.
            # Calibration is the **adapted** JSON: only stepd_hr1_null
            # is re-bootstrapped (Conde et al. 2022 Eq. 3 ties the null
            # to the reference cohort); all other blocks pass through
            # from the original frozen calibration.
            node(
                func=load_reference_cohort,
                inputs=[
                    "multirec_val_predictions_adapted",
                    "val",
                    "feature_drift_calibration_adapted",
                    "feature_metadata",
                    "params:drift_detection",
                ],
                outputs="drift_stream_reference_adapted",
                name="load_reference_cohort_adapted",
            ),
            node(
                func=iterate_auctions,
                inputs=[
                    "fresh_auction_stream_adapted",
                    "drift_stream_reference_adapted",
                    "params:drift_detection",
                    "params:drift_stream",
                ],
                outputs="drift_stream_state_adapted",
                name="iterate_auctions_adapted",
            ),
            node(
                func=compute_layer4_explanation,
                inputs=[
                    "drift_stream_state_adapted",
                    "fresh_auction_stream_adapted",
                    "drift_stream_reference_adapted",
                    "params:drift_detection",
                ],
                outputs="drift_stream_layer4_adapted",
                name="compute_layer4_explanation_adapted",
            ),
            node(
                func=summarise_stream,
                inputs=[
                    "drift_stream_state_adapted",
                    "drift_stream_layer4_adapted",
                    "params:drift_stream",
                ],
                outputs=["drift_stream_timeline_adapted", "drift_stream_summary_adapted"],
                name="summarise_stream_adapted",
            ),
        ]
    )
