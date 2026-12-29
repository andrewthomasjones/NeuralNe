"""Common estimator interface: genotypes in, Ne with intervals out.

Every method (NPE, NeEstimator, ONeSAMP, moments.LD) returns an `EstimateResult`, so the
benchmark scores them all the same way. Results hold only plain Python/numpy values, so they
cross reticulate unchanged.
"""

import math
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Any, Literal, Protocol

import numpy as np

from neuralne.design import SamplingDesign
from neuralne.timing import TimingRecord

LEVELS = (0.90, 0.95, 0.99)  # interval levels scored in every comparison

IntervalKind = Literal["native", "derived", "unavailable"]
Status = Literal["ok", "infinite", "failed", "not-applicable"]


@dataclass(frozen=True)
class Interval:
    """An interval for Ne at one level.

    Attributes:
        level: Nominal coverage, e.g. 0.95.
        lower: Lower bound of Ne (NaN if unavailable).
        upper: Upper bound of Ne (may be +inf; NaN if unavailable).
        kind: "native" (produced by the method), "derived" (computed under a stated assumption)
            or "unavailable".
    """

    level: float
    lower: float = math.nan
    upper: float = math.nan
    kind: IntervalKind = "unavailable"


@dataclass
class EstimateResult:
    """One method's estimate for one dataset.

    Attributes:
        method: Method name, e.g. "npe/default" or "neestimator/ld".
        estimate: Point estimate of Ne (posterior median for NPE; +inf allowed; NaN on failure).
        intervals: One `Interval` per level in `LEVELS`.
        status: "ok", "infinite", "failed" or "not-applicable".
        timing: Wall/CPU time of the estimate.
        message: Why it failed or was not applicable (empty when ok).
        raw: Method-specific output kept for audit (e.g. tool stdout, posterior parameters).
    """

    method: str
    estimate: float
    intervals: dict[float, Interval]
    status: Status
    timing: TimingRecord
    message: str = ""
    raw: dict[str, Any] = field(default_factory=dict)

    def row(self) -> dict[str, Any]:
        """Flat record for a results table.

        Returns:
            Method, estimate, status, timing, and lower/upper/kind per level (e.g. `lower_95`).
        """
        out: dict[str, Any] = {
            "method": self.method,
            "estimate": self.estimate,
            "status": self.status,
            "wall_s": self.timing.wall_s,
            "cpu_s": self.timing.cpu_s,
            "message": self.message,
        }
        for level in LEVELS:
            interval = self.intervals.get(level, Interval(level))
            tag = f"{round(level * 100)}"
            out[f"lower_{tag}"] = interval.lower
            out[f"upper_{tag}"] = interval.upper
            out[f"kind_{tag}"] = interval.kind
        return out


class Estimator(Protocol):
    """What every method implements."""

    name: str

    def estimate(self, samples: list[np.ndarray], gaps: tuple[int, ...] = ()) -> EstimateResult:
        """Estimate Ne from one dataset.

        Args:
            samples: One (S_i, L) int8 genotype matrix per sample: 0/1/2, -1 for missing.
            gaps: Generations between consecutive samples (temporal designs only).

        Returns:
            The estimate.
        """
        ...


def design_of(samples: list[np.ndarray], gaps: tuple[int, ...] = ()) -> SamplingDesign:
    """The sampling design of a dataset.

    Args:
        samples: One (S_i, L) genotype matrix per sample, all with the same L.
        gaps: Generations between consecutive samples.

    Returns:
        The design.

    Raises:
        ValueError: If there are no samples, a matrix is not 2-D, or the loci differ.
    """
    if not samples:
        raise ValueError("no samples given")
    samples = [np.asarray(s) for s in samples]  # accept nested lists as well as arrays
    if any(s.ndim != 2 for s in samples):
        raise ValueError("each sample must be a 2-D (individuals, loci) matrix")
    n_loci = {s.shape[1] for s in samples}
    if len(n_loci) != 1:
        raise ValueError(f"samples have different numbers of loci: {sorted(n_loci)}")
    return SamplingDesign(tuple(s.shape[0] for s in samples), n_loci.pop(), tuple(gaps))


Z95 = 1.959963984540054  # standard normal quantile at 0.975


def derive_intervals(
    estimate: float, lower: float, upper: float, levels: tuple[float, ...] = LEVELS
) -> dict[float, Interval]:
    """Intervals at other levels derived from a native 95% interval.

    The stated assumption: 1/Ne is normal on each side of 1/estimate (a split normal; estimates of
    1/Ne are roughly normal where those of Ne are not, Waples 2026), with each
    side's standard deviation fitted to the native 95% bound. This keeps the 95% interval
    exactly. An upper bound whose 1/Ne falls to zero or below becomes infinite, as in LD methods.

    Args:
        estimate: Point estimate of Ne (+inf allowed).
        lower: Native 95% lower bound of Ne (+inf allowed).
        upper: Native 95% upper bound of Ne (+inf allowed).
        levels: Levels to return; 0.95 is marked native, the others derived.

    Returns:
        One interval per level.
    """
    inv, inv_high, inv_low = 1 / estimate, 1 / lower, 1 / upper  # 1/inf == 0.0 in Python floats
    sd_up, sd_down = (inv_high - inv) / Z95, (inv - inv_low) / Z95
    out = {}
    for level in levels:
        if math.isclose(level, 0.95):
            out[level] = Interval(level, lower, upper, "native")
            continue
        z = NormalDist().inv_cdf((1 + level) / 2)
        top, bottom = inv + z * sd_up, inv - z * sd_down
        out[level] = Interval(
            level,
            math.inf if top <= 0 else 1 / top,
            math.inf if bottom <= 0 else 1 / bottom,
            "derived",
        )
    return out
