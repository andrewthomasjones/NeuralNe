"""Tests for the NeEstimator LD re-implementation against stored NeEstimator output."""

import math
from pathlib import Path

import numpy as np
import pytest
from neestimator_output import parse_ld_output
from scipy.optimize import brentq
from scipy.stats import chi2

from neuralne.estimators.ldne import (
    LDResult,
    expected_r2_sample,
    inverse_ne_from_r2_drift,
    ld_estimate,
    ne_from_r2_drift,
)
from neuralne.io.genepop import read_genepop, to_counts

DATA = Path(__file__).parent / "data"
# Five simulated datasets (S = 30, 50, 25, 50 with a
# large Ne, 40 with 5% missing genotypes; 80 loci) and NeEstimator v2.1's LD output for them.
MATRICES = to_counts(read_genepop(DATA / "ldne_cases.gen"))
OUTPUTS = parse_ld_output((DATA / "ldne_cases.txt").read_text())
ROWS = [
    (m, o, k) for m, o in zip(MATRICES, OUTPUTS, strict=True) for k in range(len(o["critical"]))
]


def _rounded(values: tuple[float, ...]) -> tuple[float, ...]:
    """Round to NeEstimator's one printed decimal.

    Args:
        values: Numbers (inf allowed).

    Returns:
        The rounded values.
    """
    return tuple(v if math.isinf(v) else round(v, 1) for v in values)


@pytest.mark.parametrize(("genotypes", "out", "k"), ROWS)
def test_matches_neestimator_estimate_and_parametric(genotypes, out, k):
    """Ne, r^2, pairs, S and the parametric 95% interval match NeEstimator to its precision."""
    res = ld_estimate(genotypes, out["critical"][k], jackknife=False)
    assert _rounded((res.ne,)) == (out["estimate"][k],)
    assert round(res.r2, 6) == out["r2"][k]
    assert res.pairs == out["comparisons"][k]
    assert round(res.s_harmonic, 1) == out["sample_size"][k]
    assert _rounded(res.parametric(0.95)) == (
        out["parametric_lower"][k],
        out["parametric_upper"][k],
    )


def _r2_of_ne(ne: float, s: float, expected: float) -> float:
    """Total R^2 that gives this Ne (inverse of `ne_from_r2_drift`, plus the expectation).

    Args:
        ne: Ne (+inf gives the expectation itself).
        s: Harmonic mean sample size.
        expected: Sampling expectation of R^2.

    Returns:
        The R^2.
    """
    if math.isinf(ne):
        return expected
    return expected + brentq(lambda r: float(ne_from_r2_drift(r, s)) - ne, 1e-12, 0.3)


@pytest.mark.parametrize(("genotypes", "out", "k"), ROWS)
def test_jackknife_close_to_neestimator(genotypes, out, k):
    """Jackknife 95% bounds are within 0.3% of R^2 of NeEstimator's (see `LDResult.jackknife`).

    Compared on the R^2 scale the interval is built on: near an infinite bound a tiny R^2
    difference is a large Ne difference.
    """
    res = ld_estimate(genotypes, out["critical"][k])
    theirs = (out["jackknife_lower"][k], out["jackknife_upper"][k])
    for a, b in zip(res.jackknife(0.95), theirs, strict=True):
        r_a = _r2_of_ne(a, res.s_harmonic, res.r2_expected)
        r_b = _r2_of_ne(b, res.s_harmonic, res.r2_expected)
        assert abs(r_a - r_b) < 3e-3 * res.r2


def test_intervals_nest_by_level():
    """Every interval family widens with the level and contains the estimate."""
    res = ld_estimate(MATRICES[1], 0.02)
    for family in (
        res.parametric,
        res.jackknife,
        res.chi_jackknife,
        res.normal_jackknife,
        res.ld_jackknife,
    ):
        (l90, u90), (l95, u95), (l99, u99) = (family(v) for v in (0.90, 0.95, 0.99))
        assert l99 < l95 < l90 < res.ne < u90 < u95 < u99


def test_ld_jackknife_matches_r_nprime():
    """The closed-form n' equals the R code's leave-one-pair-out loop (`nprime`)."""
    res = ld_estimate(MATRICES[2], 0.05, jackknife=False)
    r = res.pair_r2
    loop = sum(
        2 / (np.var(np.delete(r, i), ddof=1) / np.mean(np.delete(r, i)) ** 2) for i in range(len(r))
    )
    lo, hi = res.ld_jackknife(0.95)
    expect_lo = float(
        ne_from_r2_drift(res.r2 * loop / chi2.ppf(0.025, loop) - res.r2_expected, res.s_harmonic)
    )
    expect_hi = float(
        ne_from_r2_drift(res.r2 * loop / chi2.ppf(0.975, loop) - res.r2_expected, res.s_harmonic)
    )
    assert (lo, hi) == pytest.approx((expect_lo, expect_hi), rel=1e-9)


def test_s30_switches():
    """At S = 30 (even a few ulps above) E(r^2) uses the large-S form and Ne the small-S form."""
    s = 30.000000000000004
    assert expected_r2_sample(s) == pytest.approx(1 / 30 + 3.19 / 900)
    r = 0.01
    assert ne_from_r2_drift(r, s) == pytest.approx(
        (0.308 + math.sqrt(0.094864 - 2.08 * r)) / (2 * r)
    )
    assert ne_from_r2_drift(r, 31.0) == pytest.approx(
        (1 / 3 + math.sqrt(1 / 9 - 2.76 * r)) / (2 * r)
    )
    assert math.isinf(ne_from_r2_drift(0.0, 50.0))


def test_two_singletons_in_one_individual_give_r2_one():
    """The S/(S-1) factor can push r^2 above 1; NeEstimator caps it at 1 (regression)."""
    x = np.zeros((10, 2), dtype=int)
    x[0] = 1
    res = ld_estimate(x, 0.0, jackknife=False)
    assert res.r2 == pytest.approx(1.0)


def test_no_usable_pair():
    """Data with fewer than two polymorphic loci gives NaN and no intervals."""
    x = np.zeros((10, 3), dtype=int)
    x[0, 0] = 1
    res = ld_estimate(x, 0.0)
    assert math.isnan(res.ne) and res.pairs == 0
    assert all(math.isnan(v) for v in res.jackknife(0.95))
    assert all(math.isnan(v) for v in res.ld_jackknife(0.95))


def test_degenerate_jackknife_gives_nan_intervals():
    """Constant leave-one-out values (zero variance) or constant pair r^2 give NaN bounds."""
    flat = LDResult(100.0, 0.03, 0.02, 50.0, 10, 5, np.full(50, 0.03), np.zeros(10))
    for family in (flat.jackknife, flat.chi_jackknife, flat.normal_jackknife, flat.ld_jackknife):
        assert all(math.isnan(v) for v in family(0.95))
    one = LDResult(100.0, 0.03, 0.02, 50.0, 10, 5, np.array([0.03, np.nan]), np.zeros(10))
    assert all(math.isnan(v) for v in one.jackknife(0.95))


def test_missing_data_with_infinite_first_estimate_keeps_plain_weights():
    """With missing data and no drift signal (Ne_0 infinite) pairs keep the S_ij^2 weights."""
    rng = np.random.default_rng(1)
    x = rng.binomial(2, 0.5, (400, 6)).astype(np.int8)  # unlinked loci in a huge sample
    x[0, 0] = -1
    res = ld_estimate(x, 0.0, jackknife=False)
    assert math.isinf(res.ne) and res.pairs == 15


@pytest.mark.parametrize("s", [25.0, 50.0])
def test_signed_inverse_matches_ne_and_keeps_negative_signal(s):
    """1/Ne inverts ne_from_r2_drift where Ne is finite and stays negative past it."""
    for r2 in (0.0005, 0.004, 0.02):
        assert inverse_ne_from_r2_drift(r2, s) == pytest.approx(1 / float(ne_from_r2_drift(r2, s)))
    assert inverse_ne_from_r2_drift(0.0, s) == 0.0
    assert inverse_ne_from_r2_drift(-0.001, s) < 0
