"""Shared Ne arithmetic.

Project rule: Ne is only ever averaged harmonically, i.e. as the mean of 1/Ne.
Every average of Ne in the package goes through `harmonic_mean`.
"""

import logging

import numpy as np
from numpy.typing import ArrayLike

logger = logging.getLogger(__name__)


def negative_to_infinite(ne: ArrayLike) -> np.ndarray:
    """Map negative Ne estimates to +inf, as NeEstimator reports them (Do et al. 2014).

    LD estimators return a negative Ne when the bias-corrected r^2 falls below its expectation
    under drift-free sampling; this is read as "no detectable drift", i.e. infinite Ne.

    Args:
        ne: Ne estimates or interval bounds. Zero and NaN are left as they are, so that
            `harmonic_mean` can reject them.

    Returns:
        A float array of the same shape, with negative entries replaced by +inf.
    """
    arr = np.asarray(ne, dtype=float).copy()
    n_neg = int(np.sum(arr < 0))
    if n_neg:
        logger.warning("Treating %d negative Ne value(s) as infinite", n_neg)
    arr[arr < 0] = np.inf
    return arr


def harmonic_mean(ne: ArrayLike, weights: ArrayLike | None = None) -> float:
    """Weighted harmonic mean of Ne values: 1 / sum(w_i / Ne_i), with weights normalised.

    Infinite Ne contributes 1/Ne = 0, so a mix of finite and infinite estimates gives a finite
    mean, and all-infinite input gives +inf.

    Args:
        ne: Positive Ne values (+inf allowed). Use `negative_to_infinite` first for raw LD
            estimates that may be negative.
        weights: Non-negative weights, same length as `ne`, not all zero. Defaults to equal
            weights.

    Returns:
        The weighted harmonic mean (+inf if every weighted 1/Ne is zero).

    Raises:
        ValueError: If `ne` is empty or contains NaN, zero, negative or vanishingly small
            (1/Ne overflows) values, or if the weights are malformed.
    """
    arr = np.asarray(ne, dtype=float).ravel()
    if arr.size == 0:
        raise ValueError("harmonic_mean needs at least one value")
    if np.isnan(arr).any():
        raise ValueError("Ne values must not be NaN")
    if (arr <= 0).any():
        raise ValueError(
            "Ne values must be positive; map negative LD estimates with negative_to_infinite first"
        )

    if weights is None:
        w = np.full(arr.size, 1.0 / arr.size)
    else:
        w = np.asarray(weights, dtype=float).ravel()
        if w.shape != arr.shape:
            raise ValueError(f"weights shape {w.shape} does not match Ne shape {arr.shape}")
        if np.isnan(w).any() or (w < 0).any() or w.sum() == 0:
            raise ValueError("weights must be non-negative, not NaN, and not all zero")
        w = w / w.sum()

    with np.errstate(over="ignore"):
        mean_inverse = float(np.sum(w / arr))  # 1/inf == 0 in numpy, as intended
    if not np.isfinite(mean_inverse):
        # Only reachable for Ne so close to zero that 1/Ne overflows: invalid input, not a mean.
        raise ValueError("Ne values too small to invert")
    return np.inf if mean_inverse == 0 else 1.0 / mean_inverse
