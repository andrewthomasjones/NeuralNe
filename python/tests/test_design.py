"""Tests for neuralne.design (sampling designs)."""

import pytest

from neuralne.design import SamplingDesign


def test_one_sample_design():
    """One-sample constructor sets k = 1, no gaps, and a readable key."""
    d = SamplingDesign.one_sample(50, 200)
    assert d.n_samples == 1
    assert d.gaps == ()
    assert d.span == 0
    assert d.key() == "S50_L200"


def test_temporal_design():
    """Temporal constructor keeps sample sizes and gaps; span sums the gaps."""
    d = SamplingDesign.temporal((50, 60, 40), 300, (2, 3))
    assert d.n_samples == 3
    assert d.span == 5
    assert d.key() == "S50-60-40_L300_g2-3"


def test_design_is_hashable_and_normalises_lists():
    """Designs are dictionary keys; lists are converted to tuples."""
    a = SamplingDesign([50], 200)
    b = SamplingDesign.one_sample(50, 200)
    assert a == b
    assert {a: 1}[b] == 1


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"sample_sizes": (), "n_loci": 10}, "at least one"),
        ({"sample_sizes": (1,), "n_loci": 10}, "sample sizes"),
        ({"sample_sizes": (10,), "n_loci": 1}, "n_loci"),
        ({"sample_sizes": (10, 10), "n_loci": 10}, "gap"),
        ({"sample_sizes": (10, 10), "n_loci": 10, "gaps": (0,)}, "gaps must be"),
    ],
)
def test_invalid_designs_rejected(kwargs, match):
    """Malformed designs raise ValueError with a helpful message."""
    with pytest.raises(ValueError, match=match):
        SamplingDesign(**kwargs)


def test_temporal_needs_two_samples():
    """The temporal constructor refuses a single sample."""
    with pytest.raises(ValueError, match="two samples"):
        SamplingDesign.temporal((50,), 100, ())
