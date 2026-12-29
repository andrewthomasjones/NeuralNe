"""Tests for neuralne.simulate.filters (missingness, allele counts, locus filters)."""

import numpy as np
import pytest

from neuralne.simulate.filters import MISSING, add_missing, allele_counts, passing_loci


def test_add_missing_zero_rate_returns_input():
    """No missingness: the same array comes back."""
    g = np.ones((5, 4), dtype=np.int8)
    assert add_missing(g, 0.0, np.random.default_rng(0)) is g


def test_add_missing_rate_and_copy():
    """Roughly `rate` of entries become -1; the input is untouched."""
    g = np.ones((200, 200), dtype=np.int8)
    out = add_missing(g, 0.1, np.random.default_rng(0))
    assert (g == 1).all()
    assert abs((out == MISSING).mean() - 0.1) < 0.01


@pytest.mark.parametrize("rate", [-0.1, 1.0])
def test_add_missing_rejects_bad_rate(rate):
    """Rates outside [0, 1) are errors."""
    with pytest.raises(ValueError):
        add_missing(np.zeros((2, 2), dtype=np.int8), rate, np.random.default_rng(0))


def test_allele_counts_ignores_missing():
    """Missing calls count neither copies nor called individuals."""
    g = np.array([[0, 2, -1], [1, 2, -1], [2, -1, -1]], dtype=np.int8)
    copies, called = allele_counts(g)
    assert copies.tolist() == [3, 4, 0]
    assert called.tolist() == [3, 2, 0]


def test_passing_loci_maf_and_monomorphic():
    """Monomorphic and rare loci fail; common ones pass (maf compares minor allele)."""
    g = np.array(
        [[0, 0, 2, 1], [0, 0, 2, 1], [0, 0, 2, 1], [0, 1, 1, 1], [0, 0, 2, 1]],
        dtype=np.int8,
    )
    # freq of counted allele: 0, 0.1, 0.9, 0.5
    assert passing_loci([g], maf=0.05, min_call_rate=0).tolist() == [False, True, True, True]
    assert passing_loci([g], maf=0.2, min_call_rate=0).tolist() == [False, False, False, True]
    assert passing_loci([g], maf=0.0, min_call_rate=0).tolist() == [False, True, True, True]


def test_passing_loci_call_rate_per_sample_and_pooled_maf():
    """Call rate is checked per sample; MAF is pooled across samples."""
    s1 = np.array([[0, 1], [0, -1], [0, -1], [0, -1]], dtype=np.int8)
    s2 = np.array([[2, 1], [2, 1], [2, 1], [2, 1]], dtype=np.int8)
    # Locus 0 is monomorphic within each sample but polymorphic pooled -> passes.
    # Locus 1 has 25% calls in sample 1 -> fails at min_call_rate 0.5.
    assert passing_loci([s1, s2], maf=0.05, min_call_rate=0.5).tolist() == [True, False]


def test_passing_loci_never_called_fails():
    """A locus with no calls at all fails (NaN frequency)."""
    g = np.array([[-1, 1], [-1, 0]], dtype=np.int8)
    assert passing_loci([g], maf=0.0, min_call_rate=0).tolist() == [False, True]


@pytest.mark.parametrize(
    ("samples", "maf", "rate"),
    [
        ([np.zeros((2, 2), np.int8)], 0.5, 0.5),
        ([np.zeros((2, 2), np.int8)], 0.1, 1.5),
        ([np.zeros((2, 2), np.int8), np.zeros((2, 3), np.int8)], 0.1, 0.5),
    ],
    ids=["maf", "call-rate", "loci-mismatch"],
)
def test_passing_loci_rejects_bad_input(samples, maf, rate):
    """Out-of-range thresholds and mismatched samples are errors."""
    with pytest.raises(ValueError):
        passing_loci(samples, maf, rate)


def test_add_het_artifact_calls_the_rarer_allele_heterozygous_at_chosen_loci():
    """Only common homozygotes at a share of loci change, all to heterozygotes; input untouched."""
    from neuralne.simulate.filters import add_het_artifact

    rng = np.random.default_rng(0)
    # Counted allele rare at loci 0-99 (mostly 0), common at loci 100-199 (mostly 2).
    g = np.concatenate(
        [rng.choice([0, 1], (60, 100), p=[0.9, 0.1]), rng.choice([2, 1], (60, 100), p=[0.9, 0.1])],
        axis=1,
    ).astype(np.int8)
    g[0, 0] = MISSING
    out = add_het_artifact(g, 0.2, 0.5, np.random.default_rng(1))
    changed = out != g
    assert (g[changed] != 1).all() and (out[changed] == 1).all()
    assert changed.any(axis=0).sum() == 40  # round(0.2 * 200) loci, each with some flips
    assert out[0, 0] == MISSING
    left, right = changed[:, :100], changed[:, 100:]
    assert (g[:, :100][left] == 0).all() and (g[:, 100:][right] == 2).all()
    assert 0.4 < changed.sum() / (g[:, changed.any(axis=0)] != 1).sum() < 0.6


def test_add_het_artifact_off_and_validation():
    """Zero loci or rate returns the input; values outside [0, 1] are refused."""
    from neuralne.simulate.filters import add_het_artifact

    g = np.zeros((5, 10), dtype=np.int8)
    assert add_het_artifact(g, 0.0, 0.5, np.random.default_rng(0)) is g
    assert add_het_artifact(g, 0.5, 0.0, np.random.default_rng(0)) is g
    with pytest.raises(ValueError, match="loci and rate"):
        add_het_artifact(g, 1.5, 0.5, np.random.default_rng(0))
