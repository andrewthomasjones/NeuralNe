"""Tests for the comparison metrics."""

import math

import numpy as np
import pandas as pd
import pytest

from neuralne.benchmark import pit_ks, score

BOUNDS = (10.0, 2000.0)


def results(**columns):
    """A results table with defaults for every column `score` reads.

    Args:
        **columns: Columns to override (lists of equal length).

    Returns:
        The table.
    """
    n = len(next(iter(columns.values())))
    table = {"truth": [100.0] * n, "estimate": [100.0] * n, "status": ["ok"] * n}
    for tag in ("90", "95", "99"):
        table |= {f"lower_{tag}": [50.0] * n, f"upper_{tag}": [200.0] * n}
        table[f"kind_{tag}"] = ["native"] * n
    return pd.DataFrame(table | columns)


def test_perfect_estimates():
    """Exact estimates give zero error, zero bias and full coverage."""
    out = score(results(truth=[100.0, 400.0], estimate=[100.0, 400.0],
                        lower_90=[50.0, 300.0], upper_90=[200.0, 500.0]), BOUNDS)  # fmt: skip
    assert out["rmse"] == out["mae"] == out["bias"] == 0
    assert out["relative_bias"] == pytest.approx(0)
    assert out["coverage_90"] == 1
    assert out["width_95"] == pytest.approx(math.log10(4))


def test_errors_and_harmonic_relative_bias():
    """Log10 errors of +1 and -1: RMSE 1, bias 0; relative bias is harmonic (1/mean(1/r)) - 1."""
    out = score(results(truth=[100.0, 100.0], estimate=[1000.0, 10.0]), BOUNDS)
    assert out["rmse"] == pytest.approx(1) and out["mae"] == pytest.approx(1)
    assert out["bias"] == pytest.approx(0)
    assert out["relative_bias"] == pytest.approx(1 / ((0.1 + 10) / 2) - 1)
    assert out["mae_ne"] == pytest.approx((900 + 90) / 2)
    assert out["rmse_ne"] == pytest.approx(math.sqrt((900**2 + 90**2) / 2))


def test_infinite_and_negative_estimates_clip_to_prior():
    """Negative estimates count as infinite; both clip to the prior's upper bound on log10."""
    out = score(results(truth=[2000.0, 2000.0], estimate=[-50.0, math.inf],
                        status=["infinite", "infinite"]), BOUNDS)  # fmt: skip
    assert out["rmse"] == pytest.approx(0)
    assert out["mae_ne"] == pytest.approx(0)  # clipped to the prior's upper bound, 2000
    assert out["infinite_rate"] == 1
    assert out["relative_bias"] == math.inf


def test_infinite_upper_bound_covers_large_truth():
    """An infinite upper bound covers any truth above the lower bound."""
    out = score(results(truth=[1500.0], upper_95=[math.inf]), BOUNDS)
    assert out["coverage_95"] == 1


def test_coverage_uses_unclipped_bounds_and_truth():
    """Regression: bounds clipped to the range missed truths outside it."""
    # Truths outside the range, under bounds beyond it (infinite, finite, zero): covered.
    out = score(results(truth=[2600.0, 2600.0, 7.0], upper_95=[math.inf, 3000.0, 200.0],
                        lower_95=[50.0, 50.0, 0.0]), BOUNDS)  # fmt: skip
    assert out["coverage_95"] == 1
    # A truth below the range under a lower bound above it, but still below the range's
    # edge, is a miss (clipping both truth and bound to 10 would count it covered).
    missed = score(results(truth=[3.0], lower_95=[5.0], upper_95=[50.0]), BOUNDS)
    assert missed["coverage_95"] == 0
    # The error still uses the unclipped truth.
    assert out["bias"] == pytest.approx(
        np.mean([math.log10(100 / 2600), math.log10(100 / 2600), math.log10(100 / 7)])
    )


def test_failures_are_rates_not_scores():
    """Failed and not-applicable rows count only in their rates."""
    out = score(results(truth=[100.0] * 4, estimate=[100.0, np.nan, np.nan, 100.0],
                        status=["ok", "failed", "not-applicable", "ok"]), BOUNDS)  # fmt: skip
    assert out["failure_rate"] == 0.25 and out["not_applicable_rate"] == 0.25
    assert out["rmse"] == 0


def test_all_failed_returns_only_rates(caplog):
    """With nothing to score, only the rates are reported (with a warning)."""
    out = score(results(status=["failed"], estimate=[np.nan]), BOUNDS)
    assert out["failure_rate"] == 1 and "rmse" not in out
    assert "No scorable" in caplog.text


def test_unavailable_levels_are_nan():
    """A level no row provides has NaN coverage and width."""
    out = score(results(kind_99=["unavailable"], lower_99=[np.nan], upper_99=[np.nan]), BOUNDS)
    assert math.isnan(out["coverage_99"]) and math.isnan(out["width_99"])
    assert out["coverage_95"] == 1


def test_pit_and_nll_reported_when_present():
    """Methods with a posterior also get the PIT KS distance and mean NLL."""
    out = score(results(pit=[0.25, 0.75], nll=[1.0, 3.0]), BOUNDS)
    assert out["pit_ks"] == pytest.approx(0.25)
    assert out["nll"] == 2


def test_empty_table_is_refused():
    """Scoring nothing is an error."""
    with pytest.raises(ValueError):
        score(results(truth=[]), BOUNDS)


def test_pit_ks_near_zero_for_uniform():
    """Evenly spread PIT values are close to uniform; piled-up values are not."""
    assert pit_ks((np.arange(1000) + 0.5) / 1000) == pytest.approx(0.0005)
    assert pit_ks(np.full(100, 0.5)) == pytest.approx(0.5)


def test_missing_kind_columns_count_as_unavailable():
    """A table without a level's columns scores that level as unavailable."""
    table = results(truth=[100.0]).drop(columns=["lower_99", "upper_99", "kind_99"])
    out = score(table, BOUNDS)
    assert math.isnan(out["coverage_99"]) and out["coverage_95"] == 1


def test_nan_estimate_marked_ok_is_refused():
    """A NaN estimate must be marked failed, not silently scored."""
    with pytest.raises(ValueError, match="NaN estimate"):
        score(results(estimate=[np.nan]), BOUNDS)


def test_pit_ks_noise95_reported_with_pit():
    """score() reports the 1.36/sqrt(n) noise threshold next to PIT KS."""
    n = 400
    table = pd.DataFrame(
        {
            "truth": np.full(n, 100.0),
            "estimate": 100.0,
            "status": "ok",
            "pit": (np.arange(n) + 0.5) / n,
        }
    )
    for level in (90, 95, 99):
        table[f"lower_{level}"], table[f"upper_{level}"] = 50.0, 200.0
        table[f"kind_{level}"] = "native"
    out = score(table, (10, 2000))
    assert out["pit_ks_noise95"] == pytest.approx(1.36 / 20)
    assert out["pit_ks"] < out["pit_ks_noise95"]


def test_coverage_curve_from_pit():
    """Uniform PIT lies on the diagonal; PIT piled at the centre over-covers every level."""
    from neuralne.benchmark import coverage_curve

    uniform = coverage_curve((np.arange(10_000) + 0.5) / 10_000)
    assert np.allclose(uniform["coverage"], uniform["level"], atol=1e-3)
    assert uniform["level"].iloc[-1] == pytest.approx(0.99)
    narrow = coverage_curve(np.full(10, 0.5), np.array([0.1, 0.5]))
    assert narrow["coverage"].tolist() == [1.0, 1.0]


def test_score_bins_reference_and_pit_rules():
    """Truth bins drop PIT KS and report the constant-guess RMSE; estimate bins keep PIT KS."""
    from neuralne.benchmark import score_bins

    table = results(
        truth=[20.0, 80.0, 1000.0, 1500.0],
        estimate=[30.0, 60.0, np.inf, 1200.0],
        status=["ok", "ok", "infinite", "ok"],
        pit=[0.2, 0.4, 0.6, 0.8],
    )
    edges = np.array([10.0, 100.0, 2000.0])
    by_truth = score_bins(table, "truth", edges, BOUNDS)
    assert [r["bin"] for r in by_truth] == ["10-100", "100-2000"]
    assert all(math.isnan(r["pit_ks"]) for r in by_truth)
    assert math.isnan(by_truth[0]["corr_log"])  # fewer than 3 rows
    tracked = results(truth=[20.0, 40.0, 80.0], estimate=[25.0, 45.0, 70.0])
    (row,) = score_bins(tracked, "truth", np.array([10.0, 100.0]), BOUNDS)
    assert row["corr_log"] > 0.99
    by_estimate = score_bins(table, "estimate", edges, BOUNDS)
    # The infinite estimate is clipped to the prior's top and lands in the upper bin.
    assert [r["n"] for r in by_estimate] == [2, 2]
    assert all(not math.isnan(r["pit_ks"]) and "corr_log" not in r for r in by_estimate)


def test_pit_ks_exceeds_threshold_when_miscalibrated():
    """PIT piled towards 1 (posterior too low) exceeds the noise threshold."""
    n = 400
    out = score(results(pit=list(np.sqrt((np.arange(n) + 0.5) / n))), BOUNDS)
    assert out["pit_ks"] > out["pit_ks_noise95"]


def test_no_pit_column_means_no_pit_ks():
    """Without PIT values (e.g. NeEstimator rows) neither PIT KS nor its threshold appears."""
    out = score(results(truth=[100.0, 200.0]), BOUNDS)
    assert "pit_ks" not in out and "pit_ks_noise95" not in out
    # Regression: an all-NaN pit column (a baseline concatenated with NPE) gave a noise level.
    out = score(results(truth=[100.0, 200.0], pit=[np.nan, np.nan]), BOUNDS)
    assert "pit_ks" not in out and "pit_ks_noise95" not in out


def test_coverage_curve_drops_nan_and_refuses_empty(caplog):
    """NaN PIT values are dropped (not counted as misses); all-NaN input is refused."""
    from neuralne.benchmark import coverage_curve

    curve = coverage_curve(np.array([0.5, 0.5, np.nan]), np.array([0.5]))
    assert curve["coverage"].tolist() == [1.0]
    assert "dropped 1 non-finite PIT" in caplog.text
    with pytest.raises(ValueError, match="finite PIT"):
        coverage_curve(np.array([np.nan]))


def test_score_bins_label_nominal_edges_and_skip_unbinnable(caplog):
    """Out-of-prior values join the end bins under nominal labels; NaN rows are warned about."""
    from neuralne.benchmark import score_bins

    table = results(truth=[9.0, 50.0, 500.0, 1100.0, np.nan], pit=[0.5] * 5)
    rows = score_bins(table, "truth", np.array([10.0, 100.0, 1000.0]), (10.0, 1000.0))
    assert [r["bin"] for r in rows] == ["10-100", "100-1000"]
    assert [r["n"] for r in rows] == [2, 2]
    assert "1 rows with no truth value left out of the bins" in caplog.text


def test_score_bins_with_nothing_binnable_returns_no_bins(caplog):
    """Every value NaN gives no bins (not an error from nanmin)."""
    from neuralne.benchmark import score_bins

    table = results(truth=[np.nan, np.nan])
    assert score_bins(table, "truth", np.array([10.0, 100.0]), BOUNDS) == []


def test_calibration_measures_from_pit():
    """Uniform PIT: no coverage gap beyond noise, mean 0.5; a shifted posterior shows both."""
    n = 1000
    uniform = score(results(pit=list((np.arange(n) + 0.5) / n)), BOUNDS)
    assert abs(uniform["coverage_dev"]) <= uniform["coverage_dev_noise95"]
    assert uniform["pit_mean"] == pytest.approx(0.5)
    # Piled near 0: the truth sits low in every posterior, so central intervals under-cover.
    low = score(results(pit=list(((np.arange(n) + 0.5) / n) ** 2)), BOUNDS)
    assert low["pit_mean"] < 0.4 and low["coverage_dev"] < -low["coverage_dev_noise95"]
    assert 0 < low["coverage_dev_level"] < 1


def test_shift_sd_is_the_error_in_posterior_sds():
    """An estimate one 95%-interval half-width / 1.96 above the truth is a shift of 1 SD."""
    half = 0.3  # log10 half-width of the 95% interval
    truth, estimate = 100.0, 100.0 * 10 ** (half / 1.96)
    table = results(truth=[truth] * 4, estimate=[estimate] * 4, pit=[0.2, 0.3, 0.4, 0.5])
    table["lower_95"], table["upper_95"] = estimate / 10**half, estimate * 10**half
    assert score(table, BOUNDS)["shift_sd"] == pytest.approx(1.0)
    assert "shift_sd" not in score(results(truth=[100.0]), BOUNDS)  # no PIT, no posterior


def test_truth_bins_drop_every_pit_measure():
    """Every PIT measure, not only PIT KS, is dropped in truth bins (invalid given the truth)."""
    from neuralne.benchmark import score_bins
    from neuralne.benchmark.metrics import PIT_MEASURES

    table = results(truth=[20.0, 30.0, 40.0], estimate=[25.0, 35.0, 45.0], pit=[0.2, 0.5, 0.7])
    (row,) = score_bins(table, "truth", np.array([10.0, 100.0]), BOUNDS)
    assert all(math.isnan(row[name]) for name in PIT_MEASURES)
