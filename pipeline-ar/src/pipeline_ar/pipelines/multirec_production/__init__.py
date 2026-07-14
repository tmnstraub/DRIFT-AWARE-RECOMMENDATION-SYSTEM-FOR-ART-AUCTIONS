"""MultiRec production-training pipeline (trains on train+val combined).

The model trained here is the *production model* — used by
``drift_data_prep`` to score fresh post-cutoff auctions. The original
``multirec`` pipeline stays untouched: its train-only model and the
resulting ``multirec_val_predictions.parquet`` remain the leak-free
reference cohort used by ``drift_stream``.
"""

from .pipeline import create_pipeline

__all__ = ["create_pipeline"]
