"""The NPE estimator and the result types it returns."""

from neuralne.estimators.base import (
    LEVELS,
    EstimateResult,
    Estimator,
    Interval,
    derive_intervals,
    design_of,
)
from neuralne.estimators.npe import NPEEstimator, posterior_table

__all__ = [
    "LEVELS",
    "EstimateResult",
    "Estimator",
    "Interval",
    "NPEEstimator",
    "derive_intervals",
    "design_of",
    "posterior_table",
]
