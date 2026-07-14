"""Drift stream re-verification pipeline.

Re-runs the layered drift detector against ``multirec_fresh_predictions_adapted``
(scored by the adapted MultiRec model) using the *same* frozen
calibration and reference cohort as the baseline ``drift_stream``. The
adapted timeline / summary are written to dedicated ``*_adapted``
artefacts so the pre/post comparison is a clean A/B.
"""

from . import pipeline  # noqa: F401
