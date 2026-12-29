"""Tests for neuralne.stats (harmonic averaging of Ne)."""

import logging

import numpy as np
import pytest

from neuralne.stats import harmonic_mean, negative_to_infinite


def test_harmonic_mean_unweighted_matches_definition():
    """Unweighted mean is n / sum(1/Ne)."""
    assert harmonic_mean([100, 200, 400]) == pytest.approx(3 / (1 / 100 + 1 / 200 + 1 / 400))


def test_harmonic_mean_is_below_arithmetic_mean():
    """Harmonic mean is dominated by small values, unlike the arithmetic mean."""
    assert harmonic_mean([10, 1000]) == pytest.approx(2 / (0.1 + 0.001))
    assert harmonic_mean([10, 1000]) < np.mean([10, 1000])


def test_harmonic_mean_single_value_and_identical_values():
    """A constant input returns that constant."""
    assert harmonic_mean([50]) == pytest.approx(50)
    assert harmonic_mean([70, 70, 70]) == pytest.approx(70)


def test_harmonic_mean_weights_are_normalised():
    """Weights act as proportions; scaling them changes nothing."""
    a = harmonic_mean([100, 300], weights=[1, 3])
    b = harmonic_mean([100, 300], weights=[0.25, 0.75])
    assert a == pytest.approx(b)
    assert a == pytest.approx(1 / (0.25 / 100 + 0.75 / 300))


def test_harmonic_mean_zero_weight_ignores_value():
    """A zero-weighted value has no influence."""
    assert harmonic_mean([100, 5], weights=[1, 0]) == pytest.approx(100)


def test_infinite_values_contribute_zero():
    """1/inf = 0, so infinite estimates pull the mean up but keep it finite."""
    assert harmonic_mean([100, np.inf]) == pytest.approx(200)


def test_all_infinite_gives_infinity():
    """No finite information means an infinite mean."""
    assert harmonic_mean([np.inf, np.inf]) == np.inf


def test_accepts_numpy_and_2d_input():
    """Any array-like is flattened."""
    assert harmonic_mean(np.array([[100.0, 100.0], [100.0, 100.0]])) == pytest.approx(100)


@pytest.mark.parametrize(
    "bad",
    [[], [100, np.nan], [100, 0], [100, -5]],
    ids=["empty", "nan", "zero", "negative"],
)
def test_harmonic_mean_rejects_invalid_ne(bad):
    """Empty, NaN, zero and negative Ne are errors, not silently averaged."""
    with pytest.raises(ValueError):
        harmonic_mean(bad)


@pytest.mark.parametrize(
    "weights",
    [[1], [1, -1], [0, 0], [1, np.nan]],
    ids=["wrong-shape", "negative", "all-zero", "nan"],
)
def test_harmonic_mean_rejects_invalid_weights(weights):
    """Malformed weights are errors."""
    with pytest.raises(ValueError):
        harmonic_mean([100, 200], weights=weights)


def test_negative_to_infinite_maps_only_negatives(caplog):
    """Negatives become +inf with a warning; other values, including 0 and NaN, are kept."""
    raw = np.array([-20.0, 0.0, 150.0, np.nan, np.inf])
    with caplog.at_level(logging.WARNING, logger="neuralne.stats"):
        out = negative_to_infinite(raw)
    assert out[0] == np.inf
    assert out[1] == 0.0
    assert out[2] == 150.0
    assert np.isnan(out[3])
    assert out[4] == np.inf
    assert raw[0] == -20.0  # input not modified in place
    assert "1 negative" in caplog.text


def test_negative_to_infinite_then_harmonic_mean():
    """The intended pipeline for raw LD estimates."""
    assert harmonic_mean(negative_to_infinite([100, -40])) == pytest.approx(200)


def test_negative_to_infinite_no_warning_without_negatives(caplog):
    """No warning when nothing is converted."""
    with caplog.at_level(logging.WARNING, logger="neuralne.stats"):
        negative_to_infinite([1.0, 2.0])
    assert caplog.text == ""


def test_harmonic_mean_rejects_ne_too_small_to_invert():
    """Regression: 1/Ne overflowing to inf used to return 0.0 silently."""
    with pytest.raises(ValueError, match="too small"):
        harmonic_mean([1e-320, 1.0])
