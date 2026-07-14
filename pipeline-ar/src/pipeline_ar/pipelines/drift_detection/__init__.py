"""Auction-by-auction layered drift detector (production-realistic).

Iterates over the per-auction stream produced by
``drift_data_prep.partition_fresh_by_auction`` and runs the HHT-AG
layered detector once per auction:

- Layer 0 + Layer 1c + Layer 2 fire **per auction** (label-free, T0).
- Layer 1a + Layer 1b fire on a sliding window of K=3 auctions.
- Layer 3 (ADWIN + STEPD + per-class STEPD) accumulates across
  auctions, firing once enough labelled observations accumulate (T1).

The reference cohort is the leak-free ``multirec_val_predictions``
produced by the train-only ``multirec`` pipeline. The model used to
score the fresh stream is the production MultiRec from
``multirec_production`` (trained on train+val combined).
"""

from .pipeline import create_pipeline

__all__ = ["create_pipeline"]
