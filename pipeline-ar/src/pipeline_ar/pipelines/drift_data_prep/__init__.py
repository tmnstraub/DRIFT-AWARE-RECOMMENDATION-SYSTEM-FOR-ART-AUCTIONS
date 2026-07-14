"""
Phase-2 drift data-prep pipeline: pull a fresh Neo4j slice, reuse the
frozen feature-engineering / candidates / encoders from training, and
score the result with the trained MultiRec model so the downstream
``drift_detection`` pipeline can compare hist vs fresh.
"""

from .pipeline import create_pipeline

__all__ = ["create_pipeline"]

__version__ = "0.1"
