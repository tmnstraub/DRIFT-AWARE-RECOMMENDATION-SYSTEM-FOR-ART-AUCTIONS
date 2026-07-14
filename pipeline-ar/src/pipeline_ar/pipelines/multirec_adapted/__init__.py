"""MultiRec adaptation pipeline (closes the drift detection loop).

Triggered after ``drift_stream`` flags drift on the fresh batch. Picks
the first drifting auction ``N`` from ``drift_stream_timeline``, retrains
MultiRec on ``train + val + fresh[Auction Date <= N.auction_date]``, and
re-scores the full fresh batch with the adapted model so the detector
can be re-run for verification (HHT-AG Request-and-Reverify; Yu 2018).
"""

from . import pipeline  # noqa: F401
