"""
TraceSURV — Temporal Representation Attentive Cross-Encoders for Survival Prediction.

A three-stream cross-attention survival network that operates end-to-end on raw
multivariate vital-sign sequences without an external feature-engineering pipeline.
"""

from .model import TraceSURV

__version__ = "1.0.0"
__all__ = ["TraceSURV"]
