"""TORCH detector physics helpers and vectorized feature extraction."""

from graphtorch.physics.features import (
    HIT_FEATURE_NAMES,
    TRACK_FEATURE_NAMES,
    PhysicsFeatureExtractor,
    PhysicsFeatures,
    eval_horner,
    focus_slope,
    focus_ypath,
    particle_beta,
    particle_tof,
    track_emission_midpoint,
)

__all__ = [
    "HIT_FEATURE_NAMES",
    "TRACK_FEATURE_NAMES",
    "PhysicsFeatureExtractor",
    "PhysicsFeatures",
    "eval_horner",
    "focus_slope",
    "focus_ypath",
    "particle_beta",
    "particle_tof",
    "track_emission_midpoint",
]
