"""Hierarchical parent-conditioned clinical prediction with foundation-model bags."""

from .decoding import beam_decode, greedy_decode
from .engine import run_edoctor
from .head import (
    AttentionPooler,
    EdoctorHead,
    EdoctorMILHead,
    GatedABMILMILHead,
    GatedABMILMultiTaskHead,
)
from .losses import edoctor_loss
from .profiles import load_profiles
from .schema import EdoctorSchema, FeatureSpec

__all__ = [
    "AttentionPooler",
    "EdoctorHead",
    "EdoctorMILHead",
    "GatedABMILMILHead",
    "GatedABMILMultiTaskHead",
    "EdoctorSchema",
    "FeatureSpec",
    "beam_decode",
    "edoctor_loss",
    "greedy_decode",
    "load_profiles",
    "run_edoctor",
]
