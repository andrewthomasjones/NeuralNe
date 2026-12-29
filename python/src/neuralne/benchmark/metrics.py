"""Comparison metrics, the same for every method and combined estimate.

Input is a results table with one row per dataset: the true Ne (`truth`), the columns of
`EstimateResult.row()` (estimate, status, lower_90/upper_90, ...), and optionally `pit` and `nll`
for methods with a full posterior (NPE). Scores are on log10 Ne, with infinite values clipped to
the prior range.
"""

import logging

import numpy as np
import pandas as pd

from neuralne.estimators.base import LEVELS
from neuralne.stats import harmonic_mean, negative_to_infinite

logger = logging.getLogger(__name__)

# Measures read from PIT values: not valid within bins of the true Ne (`score_bins`).
PIT_MEASURES = ("coverage_dev", "coverage_dev_level", "coverage_dev_noise95", "pit_mean",
                "shift_sd", "pit_ks", "pit_ks_noise95")  # fmt: skip
SCORED = ("ok", "infinite")  # failed and not-applicable rows are reported only as rates


def log10_ne(values: pd.Series) -> np.ndarray:
    """log10 of Ne values, negatives treated as infinite (zero gives -inf), not clipped.

    Args:
        values: Ne values (may be negative, +inf).

    Returns:
        log10 values.
    """
    ne = negative_to_infinite(values.to_numpy(dtype=float))
    with np.errstate(divide="ignore"):
        return np.log10(ne)


def log10_clipped(values: pd.Series, bounds: tuple[float, float]) -> np.ndarray:
    """log10 of Ne values, negatives treated as infinite and everything clipped to the prior.

    Args:
        values: Ne values (may be negative, +inf).
        bounds: Prior range of Ne (low, high).

    Returns:
        Clipped log10 values.
    """
    return clip_logs(log10_ne(values), bounds)


def clip_logs(logs: np.ndarray, bounds: tuple[float, float]) -> np.ndarray:
    """Clip log10 Ne values to the prior range.

    Args:
        logs: log10 Ne values.
        bounds: Prior range of Ne (low, high).

    Returns:
        The clipped values.
    """
    return np.clip(logs, np.log10(bounds[0]), np.log10(bounds[1]))


def score(table: pd.DataFrame, bounds: tuple[float, float]) -> dict[str, float]:
    """Accuracy, bias, coverage and diagnostics of one method's estimates.

    Args:
        table: Per-dataset results (see the module docstring).
        bounds: Prior range of Ne, used to clip infinite estimates and bounds on log10.

    Returns:
        n, failure_rate, not_applicable_rate, infinite_rate, rmse, mae, bias (all log10), rmse_ne
        and mae_ne (absolute error on the Ne scale, estimates clipped to the prior), relative_bias
        (harmonic mean of estimate/truth, minus 1), and per level coverage_XX and width_XX (median
        log10 width). With PIT values (NPE), the calibration measures:
        coverage_dev, the largest signed gap between empirical and nominal coverage over the
        `coverage_curve` levels, with its level coverage_dev_level and binomial 95% noise band
        coverage_dev_noise95; pit_mean (0.5 when calibrated; below it the posterior sits above the
        truth); shift_sd, the mean error in posterior standard deviations (each dataset's SD from
        its 95% interval on log10, as for a normal posterior; intervals clipped at the prior's
        bounds give smaller SDs, so datasets near an edge weigh more), the size of a systematic
        shift; and,
        descriptive only, pit_ks with its noise level pit_ks_noise95 (1.36/sqrt(n)). PIT KS weighs
        the middle of the PIT distribution, not the tails intervals depend on, and at a thousand
        or more datasets flags shifts too small to matter, so it is never a pass mark. None of the
        PIT measures is valid within bins of the true Ne (a correct posterior is calibrated
        averaged over the prior, not for each true value), and a posterior equal to the prior
        scores perfectly on all of them, so they never choose models. nll when the table has it.

    Raises:
        ValueError: If the table is empty.
    """
    if table.empty:
        raise ValueError("no results to score")
    out: dict[str, float] = {
        "n": float(len(table)),
        "failure_rate": float((table["status"] == "failed").mean()),
        "not_applicable_rate": float((table["status"] == "not-applicable").mean()),
    }
    rows = table[table["status"].isin(SCORED)]
    out["infinite_rate"] = float((rows["status"] == "infinite").mean()) if len(rows) else np.nan
    if rows.empty:
        logger.warning("No scorable results (all failed or not applicable)")
        return out

    if rows["estimate"].isna().any():
        raise ValueError("a result marked ok or infinite has a NaN estimate; mark it failed")
    truth = np.log10(rows["truth"].to_numpy(dtype=float))
    error = log10_clipped(rows["estimate"], bounds) - truth
    out["rmse"] = float(np.sqrt(np.mean(error**2)))
    out["mae"] = float(np.mean(np.abs(error)))
    out["bias"] = float(np.mean(error))
    # Absolute-scale error; clipping keeps infinite estimates finite.
    error_ne = 10 ** log10_clipped(rows["estimate"], bounds) - rows["truth"].to_numpy(dtype=float)
    out["rmse_ne"] = float(np.sqrt(np.mean(error_ne**2)))
    out["mae_ne"] = float(np.mean(np.abs(error_ne)))
    ratios = negative_to_infinite(rows["estimate"].to_numpy(dtype=float)) / rows["truth"]
    out["relative_bias"] = harmonic_mean(ratios) - 1.0  # Ne is only averaged harmonically

    for level in LEVELS:
        tag = f"{round(level * 100)}"
        kind = rows.get(f"kind_{tag}", pd.Series("unavailable", index=rows.index))
        available = kind != "unavailable"
        if not available.any():
            out[f"coverage_{tag}"] = np.nan
            out[f"width_{tag}"] = np.nan
            continue
        lower = log10_ne(rows.loc[available, f"lower_{tag}"])
        upper = log10_ne(rows.loc[available, f"upper_{tag}"])
        out[f"width_{tag}"] = float(np.median(clip_logs(upper, bounds) - clip_logs(lower, bounds)))
        # Coverage compares the bounds as given (an infinite upper bound covers any truth
        # above the lower bound) with the truth, both unclipped. Clipping only
        # the bounds would miss a truth outside the range under a bound beyond it; clipping both
        # would cover a truth below the range under any bound between the truth and the range's
        # edge.
        t = truth[available.to_numpy()]
        out[f"coverage_{tag}"] = float(np.mean((lower <= t) & (t <= upper)))

    pit = rows["pit"].to_numpy(dtype=float) if "pit" in rows else np.array([])
    pit = pit[np.isfinite(pit)]
    # Only NPE has PIT values; a method without a posterior CDF (an all-NaN column after
    # concatenating methods) gets no PIT KS at all.
    if len(pit):
        out |= coverage_deviation(pit)
        out["pit_mean"] = float(pit.mean())
        out["pit_ks"] = pit_ks(pit)
        out["pit_ks_noise95"] = 1.36 / np.sqrt(len(pit))
        if "lower_95" in rows and "upper_95" in rows:
            # A normal posterior's central 95% interval spans 2 x 1.96 SD.
            sd = (
                log10_clipped(rows["upper_95"], bounds) - log10_clipped(rows["lower_95"], bounds)
            ) / (2 * 1.96)
            ok = sd > 0
            if ok.any():
                out["shift_sd"] = float(np.mean(error[ok] / sd[ok]))
    if "nll" in rows:
        out["nll"] = float(rows["nll"].mean())
    return out


def score_bins(
    table: pd.DataFrame, column: str, edges: np.ndarray, bounds: tuple[float, float]
) -> list[dict]:
    """Scores within log-spaced bins of one column (the truth or the estimate).

    Binned by the truth, PIT KS is dropped (NaN): a correct posterior is calibrated averaged over
    the prior, not for each true value. Binned by the estimate it is
    kept, since calibration given the data holds for any function of the data.

    Truth bins also get `corr_log`, the correlation of log10 estimate (clipped) with log10 truth
    inside the bin: where the data carry little signal (large Ne), a biased method can have the
    lowest RMSE in a truth bin merely because its bias puts it near the bin's centre, without its
    estimates following Ne inside the bin.

    Args:
        table: Per-dataset results, as for `score`.
        column: "truth" or "estimate".
        edges: Bin edges (ascending); the end bins are widened to hold every value.
        bounds: Prior range of Ne, for `score`.

    Returns:
        One score dict per non-empty bin, labelled `bin` ("low-high") by its nominal edges.
    """
    values = negative_to_infinite(table[column].to_numpy(dtype=float))
    values = np.clip(values, bounds[0], bounds[1]) if column == "estimate" else values
    edges = np.asarray(edges, dtype=float)
    unbinnable = int(np.isnan(values).sum())
    if unbinnable:
        # Failed rows have no estimate; they still count in the overall failure rate.
        logger.warning("%d rows with no %s value left out of the bins", unbinnable, column)
    if unbinnable == len(values):
        return []
    cut = edges.copy()
    # Realized Ne can stray just outside the prior on nominal N; keep it in the end bins, but
    # label the bins by their nominal edges.
    cut[0] = min(cut[0], np.nanmin(values))
    cut[-1] = max(cut[-1], np.nanmax(values))
    codes = pd.cut(pd.Series(values, index=table.index), cut, include_lowest=True, labels=False)
    rows = []
    for code, group in table.groupby(codes):
        label = f"{edges[int(code)]:.0f}-{edges[int(code) + 1]:.0f}"
        row = {"bin": label, **score(group, bounds)}
        if column == "truth":
            for name in PIT_MEASURES:
                if name in row:
                    row[name] = np.nan
            row["corr_log"] = _within_bin_correlation(group, bounds)
        rows.append(row)
    return rows


def _within_bin_correlation(group: pd.DataFrame, bounds: tuple[float, float]) -> float:
    """Pearson correlation of log10 estimate (clipped to the prior) with log10 truth.

    Args:
        group: Results within one bin.
        bounds: Prior range of Ne.

    Returns:
        The correlation over scorable rows; NaN with fewer than 3 rows or no spread.
    """
    rows = group[group["status"].isin(SCORED)]
    if len(rows) < 3:
        return np.nan
    estimate = log10_clipped(rows["estimate"], bounds)
    truth = np.log10(rows["truth"].to_numpy(dtype=float))
    if estimate.std() == 0 or truth.std() == 0:
        return np.nan
    return float(np.corrcoef(estimate, truth)[0, 1])


def coverage_deviation(pit: np.ndarray) -> dict[str, float]:
    """The largest gap between empirical and nominal coverage over the coverage-curve levels.

    The primary calibration measure: whether the intervals can be trusted, in points of
    coverage, at every level including the tails.

    Args:
        pit: Finite PIT values.

    Returns:
        coverage_dev (empirical minus nominal at the level of largest absolute gap; positive
        means the intervals over-cover), coverage_dev_level, and coverage_dev_noise95, the
        binomial 95% half-width at that level (1.96 sqrt(a(1-a)/n)). The band is pointwise: the
        largest of about 20 correlated gaps exceeds it by chance more often than 5% of the time,
        so it is a scale for the gap, not a test.
    """
    curve = coverage_curve(pit)
    gap = (curve["coverage"] - curve["level"]).to_numpy()
    worst = int(np.argmax(np.abs(gap)))
    level = float(curve["level"].iloc[worst])
    noise = 1.96 * float(np.sqrt(level * (1 - level) / len(pit)))
    return {"coverage_dev": float(gap[worst]), "coverage_dev_level": level,
            "coverage_dev_noise95": noise}  # fmt: skip


def pit_ks(pit: np.ndarray) -> float:
    """Kolmogorov-Smirnov distance of PIT values from Uniform(0, 1).

    With truths drawn from the prior, an exact posterior gives uniform PIT values (the posterior CDF
    at the truth; Cook, Gelman & Rubin 2006, theorem 1), so 0 is perfect. With n values, about
    1.36/sqrt(n) is the distance sampling noise alone exceeds 5% of the time (1.36 is the 95%
    point of the Kolmogorov distribution: asymptotic, with no multiplicity correction). It is a
    noise reference, not a quality threshold: at large n, practically harmless deviations exceed
    it. Only meaningful for NPE, whose posteriors give PIT values.

    Args:
        pit: PIT values in [0, 1].

    Returns:
        The KS distance.
    """
    x = np.sort(pit)
    n = len(x)
    above = np.arange(1, n + 1) / n - x
    below = x - np.arange(n) / n
    return float(max(above.max(), below.max()))


def coverage_curve(pit: np.ndarray, levels: np.ndarray | None = None) -> pd.DataFrame:
    """Empirical coverage of central posterior intervals at many levels, from PIT values.

    The central interval at level a covers the truth exactly when |PIT - 0.5| <= a/2, so one
    PIT value per dataset gives coverage at every level. A calibrated posterior lies on the
    diagonal; the curve shows tails (high levels) that a KS distance barely weighs.

    Args:
        pit: PIT values in [0, 1]; NaN (failed or unscored rows) are dropped with a warning.
        levels: Nominal levels in (0, 1); default 0.05, 0.10, ..., 0.95 plus 0.99.

    Returns:
        Columns `level` and `coverage`.

    Raises:
        ValueError: If no finite PIT value is left.
    """
    if levels is None:
        levels = np.append(np.round(np.arange(0.05, 0.96, 0.05), 2), 0.99)
    pit = np.asarray(pit, dtype=float)
    finite = np.isfinite(pit)
    if not finite.any():
        raise ValueError("coverage_curve needs at least one finite PIT value")
    if not finite.all():
        # A NaN would otherwise count as a miss at every level.
        logger.warning("coverage_curve: dropped %d non-finite PIT values", int((~finite).sum()))
    distance = np.abs(pit[finite] - 0.5)
    coverage = [(distance <= level / 2).mean() for level in levels]
    return pd.DataFrame({"level": levels, "coverage": coverage})
