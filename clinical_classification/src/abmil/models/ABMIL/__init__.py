"""Attention-based multiple-instance learning models."""

from .gated_abmil import GatedABMIL, GatedABMILClassifierWithValidation

__all__ = ["GatedABMIL", "GatedABMILClassifierWithValidation"]
