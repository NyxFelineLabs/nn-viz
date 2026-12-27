"""Numerical probes for TransformerLens models."""

from .attention_entropy import compute_attention_entropy
from .param_budget import compute_param_budget

__all__ = ["compute_attention_entropy", "compute_param_budget"]

