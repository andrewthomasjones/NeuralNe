"""Re-implementation of NeEstimator v2.1's LD method (Do et al. 2014), at any interval level.

NeEstimator reports only 95% intervals. To score coverage at 90% and 99% as well,
this module recomputes its LD estimate and both of its intervals (parametric and
jackknife on individuals) at any level. It follows NeEstimator's own documentation, shipped with
the program ("On Burrows coefficients", "Ne Calculations", "Implementation of Jackknife Process
on Samples"), for biallelic loci, and is tested to reproduce NeEstimator's 95% output.
The extra interval variants are
ports of the R code in github.com/andrewthomasjones/LDNe_CI (R/MainCI.R),
the code of Jones, Ovenden & Wang (2016); where it and the paper's equations differ, they follow
the code.

For each pair of loci, with S_ij the individuals typed at both:
- r_ij is the correlation from Burrows' composite measure of disequilibrium (Weir 1979, section 7),
  which for biallelic loci is the correlation of the genotype counts, times S_ij / (S_ij - 1)
  (Weir's correction for sample size, section 5.2); pairs with zero genotype variance get r = 0;
- a pair is used if both loci have minor-allele frequency >= Pcrit (and > 0) among those S_ij;
- weights w_ij = S_ij^2 (one independent allele per biallelic locus), and S is the harmonic
  mean of S_ij;
- R^2 is the weighted mean of r_ij^2; R^2' = R^2 - E(r^2_sample)(S) (Waples 2006), and
  Ne = (1/3 + sqrt(1/9 - 2.76 R^2')) / (2 R^2') for S > 30 (E(r^2) switches at S >= 30), or
  (0.308 + sqrt(0.094864 - 2.08 R^2')) / (2 R^2') below (an infinite Ne when R^2' <= 0).
With missing data NeEstimator reweights pairs by S_ij^2 / (S_ij + 3 Ne_0)^2 using a first
estimate Ne_0 and subtracts each pair's own expectation (Peel et al. 2013, their estimator E,
eq. A3). Both are done here too, but pairs keep their first weights if Ne_0 is infinite.

Four details differ from the documentation. Three follow the program's own output: the formula for
Ne switches at S > 30, not S >= 30; the adjusted r_ij^2 is capped at 1; and the jackknife variance
has a further factor ((k - 1) / k)^2. The fourth may differ from the program too: with
missing data the leave-one-out values are reweighted as well, which the documentation says it does
not do.
"""

import math
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
from scipy.stats import chi2

# Harmonic means of equal sample sizes can land a few ulps off 30, so the S = 30 switches below
# compare with this tolerance.
_S_TOL = 1e-9
JACKKNIFE_SHRINK = 0.84  # Jones, Ovenden & Wang (2016) empirical correction of the jackknife SE


def expected_r2_sample(s: np.ndarray | float) -> np.ndarray:
    """E(r^2) from sampling alone (Waples 2006), by sample size.

    Args:
        s: Sample size(s).

    Returns:
        The expectation, elementwise.
    """
    s = np.asarray(s, dtype=float)
    return np.where(s >= 30 - _S_TOL, 1 / s + 3.19 / s**2, 0.0018 + 0.907 / s + 4.44 / s**2)


def ne_from_r2_drift(r2_drift: np.ndarray | float, s: np.ndarray | float) -> np.ndarray:
    """Ne from the drift component of r^2 (Waples 2006; NeEstimator's formula 1.7).

    Args:
        r2_drift: R^2 minus its sampling expectation.
        s: Harmonic mean sample size.

    Returns:
        Ne, elementwise; +inf where r2_drift <= 0. Negative radicands count as 0, as in
        NeEstimator.
    """
    r = np.asarray(r2_drift, dtype=float)
    s = np.asarray(s, dtype=float)
    # NeEstimator switches this formula at S > 30 although E(r^2) switches at S >= 30 (found by
    # matching its output at S = 30 exactly).
    big = s > 30 + _S_TOL
    a = np.where(big, 1 / 3, 0.308)
    b = np.where(big, 2.76, 2.08)
    with np.errstate(divide="ignore", invalid="ignore"):
        ne = (a + np.sqrt(np.maximum(a * a - b * r, 0.0))) / (2 * r)
    return np.where(r <= 0, np.inf, ne)


def inverse_ne_from_r2_drift(r2_drift: float, s: float) -> float:
    """1/Ne from the drift component of r^2, keeping its sign (for combining estimates).

    The inverse of `ne_from_r2_drift`, continued through r2_drift <= 0 so that a "negative"
    (infinite) LD estimate keeps its information on the 1/Ne scale (Waples 2026).

    Args:
        r2_drift: R^2 minus its sampling expectation.
        s: Harmonic mean sample size.

    Returns:
        1/Ne; zero or negative when r2_drift <= 0.
    """
    big = s > 30 + _S_TOL
    a, b = (1 / 3, 2.76) if big else (0.308, 2.08)
    return float(2 * r2_drift / (a + math.sqrt(max(a * a - b * r2_drift, 0.0))))


@dataclass
class _Moments:
    """Pairwise sums over individuals typed at both loci (L x L matrices).

    Attributes:
        n: Individuals typed at both loci.
        sx: Sum of locus-i genotypes over them (row i, column j).
        sxx: Sum of squared locus-i genotypes over them.
        sxy: Sum of products of the two loci's genotypes.
    """

    n: np.ndarray
    sx: np.ndarray
    sxx: np.ndarray
    sxy: np.ndarray

    @classmethod
    def of(cls, g: np.ndarray, typed: np.ndarray) -> "_Moments":
        """Sums for genotypes `g` (0 where missing) and the typed mask.

        Args:
            g: (S, L) float genotypes, 0 where missing.
            typed: (S, L) float, 1 where typed.

        Returns:
            The sums.
        """
        return cls(typed.T @ typed, g.T @ typed, (g * g).T @ typed, g.T @ g)

    def without(self, g: np.ndarray, typed: np.ndarray) -> "_Moments":
        """The sums with one individual removed.

        Args:
            g: (L,) that individual's genotypes (0 where missing).
            typed: (L,) its typed mask.

        Returns:
            The reduced sums.
        """
        return _Moments(
            self.n - np.outer(typed, typed),
            self.sx - np.outer(g, typed),
            self.sxx - np.outer(g * g, typed),
            self.sxy - np.outer(g, g),
        )


def _pair_r2(m: _Moments, critical: float) -> tuple[np.ndarray, np.ndarray]:
    """Burrows r^2 (with the S/(S-1) factor) and eligibility of every locus pair.

    Args:
        m: Pairwise sums.
        critical: Pcrit; both loci need minor-allele frequency >= it (and > 0) in the pair's
            shared individuals.

    Returns:
        (r2, eligible) L x L arrays; only the upper triangle is meaningful.
    """
    n = m.n
    safe = np.maximum(n, 1)
    p_row = m.sx / (2 * safe)  # allele frequency of locus i among individuals typed at i and j
    p_col = p_row.T
    maf_ok = lambda p: (np.minimum(p, 1 - p) >= critical) & (p > 0) & (p < 1)  # noqa: E731
    eligible = maf_ok(p_row) & maf_ok(p_col) & (n >= 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        cov = m.sxy / safe - m.sx * m.sx.T / safe**2
        var_row = m.sxx / safe - (m.sx / safe) ** 2
        var_prod = var_row * var_row.T
        r2 = np.where(var_prod > 1e-12, cov**2 / var_prod, 0.0) * (n / np.maximum(n - 1, 1)) ** 2
    # NeEstimator caps the adjusted r^2 at 1 (found by matching its output: two singletons in
    # the same individual give r^2 = 1, not (S/(S-1))^2).
    r2 = np.minimum(r2, 1.0)
    return r2, np.triu(eligible, 1)


@dataclass
class LDResult:
    """LD estimate with the quantities its intervals are built from.

    Attributes:
        ne: Point estimate (+inf allowed; NaN if no pair is usable).
        r2: Weighted mean r^2 over pairs.
        r2_expected: Sampling expectation subtracted from it.
        s_harmonic: Harmonic mean sample size S.
        pairs: Number of locus pairs used (the parametric degrees of freedom).
        loci: Loci passing Pcrit in the whole sample.
        jackknife_r2: Weighted mean r^2 with each individual left out (NaN if not computed).
        pair_r2: r^2 of each pair used (for the jackknife over locus pairs).
    """

    ne: float
    r2: float
    r2_expected: float
    s_harmonic: float
    pairs: int
    loci: int
    jackknife_r2: np.ndarray
    pair_r2: np.ndarray

    def parametric(self, level: float) -> tuple[float, float]:
        """Parametric interval: chi-square on r^2, one d.f. for each pair (Waples 2006, eq. 12).

        Args:
            level: Central coverage, e.g. 0.95.

        Returns:
            (lower, upper) bounds of Ne.
        """
        return self._chi_inverse(level, self.pairs)

    def _jackknife_variance(self) -> float:
        """Jackknife variance of R^2 over the leave-one-individual-out values.

        Returns:
            ((k-1)/k) * sum((R2_-i - mean)^2), as in the R code's `jackfun`; NaN with < 2 values.
        """
        loo = self.jackknife_r2[np.isfinite(self.jackknife_r2)]
        k = len(loo)
        if k < 2:
            return math.nan
        return float((k - 1) / k * np.sum((loo - loo.mean()) ** 2))

    def jackknife(self, level: float) -> tuple[float, float]:
        """NeEstimator's jackknife-on-individuals interval at any level.

        A chi-square on R^2 with df = 2 R^4 / var, where var is the jackknife variance with the
        0.84 correction of Jones, Ovenden & Wang (2016). Back-solving NeEstimator's printed 95%
        bounds over many datasets also needs a further ((k-1)/k)^2 factor on the variance; with
        it, and complete data, the bounds agree with NeEstimator's to about 0.3% (its own rounding
        is 0.1).
        k counts the finite leave-one-out values (with missing data a leave-one-out fit can
        have no usable pair).

        Args:
            level: Central coverage.

        Returns:
            (lower, upper) bounds of Ne; NaN if fewer than two jackknife values.
        """
        k = int(np.isfinite(self.jackknife_r2).sum())
        var = (
            self._jackknife_variance() * JACKKNIFE_SHRINK**2 * ((k - 1) / k) ** 2 if k else math.nan
        )
        if not var > 0:
            return math.nan, math.nan
        return self._chi_inverse(level, 2 * self.r2**2 / var)

    def chi_jackknife(self, level: float) -> tuple[float, float]:
        """`Chijackknife` from LDNe_CI (R/MainCI.R): R^2 as a scaled chi-square.

        R^2 ~ a * chi2(b) with a = var / (2 R^2) and b = R^2 / a (moment matching to the
        jackknife variance, no 0.84 correction).

        Args:
            level: Central coverage.

        Returns:
            (lower, upper) bounds of Ne.
        """
        var = self._jackknife_variance()
        if not var > 0:
            return math.nan, math.nan
        a = var / (2 * self.r2)
        b = self.r2 / a
        tail = (1 - level) / 2
        return self._ne_bounds(a * chi2.ppf(tail, b), a * chi2.ppf(1 - tail, b))

    def normal_jackknife(self, level: float) -> tuple[float, float]:
        """`Normjackknife` from LDNe_CI: R^2 +/- z * jackknife SE.

        Args:
            level: Central coverage.

        Returns:
            (lower, upper) bounds of Ne.
        """
        var = self._jackknife_variance()
        if not var > 0:
            return math.nan, math.nan
        half = NormalDist().inv_cdf((1 + level) / 2) * math.sqrt(var)
        return self._ne_bounds(self.r2 - half, self.r2 + half)

    def ld_jackknife(self, level: float) -> tuple[float, float]:
        """`LDjackknife` from LDNe_CI: chi-square with df n' from a jackknife over locus pairs.

        n' = sum over pairs i of 2 mean(r2_-i)^2 / var(r2_-i) (the R code's `nprime`, with the
        sample variance), computed in closed form rather than by refitting P times.

        Args:
            level: Central coverage.

        Returns:
            (lower, upper) bounds of Ne.
        """
        r = self.pair_r2
        m = len(r)
        if m < 3:
            return math.nan, math.nan
        total, total_sq = r.sum(), np.sum(r**2)
        mean = (total - r) / (m - 1)
        var = (total_sq - r**2 - (m - 1) * mean**2) / (m - 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            nprime = float(np.sum(2 * mean**2 / var))
        if not math.isfinite(nprime):
            return math.nan, math.nan
        return self._chi_inverse(level, nprime)

    def _chi_inverse(self, level: float, df: float) -> tuple[float, float]:
        """Interval from R^2 * df / chi2(df) quantiles (the parametric form with any df).

        Args:
            level: Central coverage.
            df: Degrees of freedom.

        Returns:
            (lower, upper) bounds of Ne.
        """
        tail = (1 - level) / 2
        return self._ne_bounds(
            self.r2 * df / chi2.ppf(1 - tail, df), self.r2 * df / chi2.ppf(tail, df)
        )

    def _ne_bounds(self, r2_low: float, r2_high: float) -> tuple[float, float]:
        """Ne bounds from r^2 bounds (larger r^2 means smaller Ne).

        Args:
            r2_low: Lower bound of r^2.
            r2_high: Upper bound of r^2.

        Returns:
            (lower, upper) bounds of Ne.
        """
        lower = float(ne_from_r2_drift(r2_high - self.r2_expected, self.s_harmonic))
        upper = float(ne_from_r2_drift(r2_low - self.r2_expected, self.s_harmonic))
        return lower, upper


def ld_estimate(genotypes: np.ndarray, critical: float = 0.02, jackknife: bool = True) -> LDResult:
    """NeEstimator's LD estimate (random mating) for one sample of biallelic loci.

    Args:
        genotypes: (S, L) 0/1/2 with -1 for missing.
        critical: Pcrit, the lowest minor-allele frequency used (0 = any polymorphic locus).
        jackknife: Also compute the leave-one-individual-out r^2 values.

    Returns:
        The estimate and the quantities behind its intervals.
    """
    x = np.asarray(genotypes)
    typed_all = x >= 0
    counts = np.where(typed_all, x, 0).sum(0)
    p = counts / (2 * np.maximum(typed_all.sum(0), 1))
    keep = (np.minimum(p, 1 - p) >= critical) & (p > 0) & (p < 1)
    typed = typed_all[:, keep].astype(float)
    g = np.where(typed_all[:, keep], x[:, keep], 0).astype(float)
    moments = _Moments.of(g, typed)
    r2, eligible = _pair_r2(moments, critical)
    complete = bool(typed.all())
    stats = _combine(r2, eligible, moments.n, complete)
    if stats is None:
        empty = np.array([])
        return LDResult(math.nan, math.nan, math.nan, math.nan, 0, int(keep.sum()), empty, empty)
    r2_mean, r2_expected, s_harmonic, ne = stats
    loo = np.full(len(x), np.nan)
    if jackknife:
        # O(S * L^2): fine for the planned designs (0.08 s at S=50, L=200; ~4 s at S=100, L=1000).
        for i in range(len(x)):
            reduced = moments.without(g[i], typed[i])
            r2_i, ok_i = _pair_r2(reduced, critical)
            # Only pairs used for the whole sample count (NeEstimator's jackknife note).
            loo_stats = _combine(r2_i, ok_i & eligible, reduced.n, complete)
            if loo_stats is not None:
                loo[i] = loo_stats[0]
    return LDResult(
        float(ne),
        r2_mean,
        r2_expected,
        s_harmonic,
        int(eligible.sum()),
        int(keep.sum()),
        loo,
        r2[eligible],
    )


def _combine(
    r2: np.ndarray, eligible: np.ndarray, n: np.ndarray, complete: bool
) -> tuple[float, float, float, float] | None:
    """Weighted mean r^2, its sampling expectation, harmonic S and Ne over eligible pairs.

    Args:
        r2: Pair r^2 values.
        eligible: Upper-triangle mask of usable pairs.
        n: Individuals typed at both loci of each pair.
        complete: No missing data (then every pair shares S and no reweighting is needed).

    Returns:
        (R^2, E(R^2), S, Ne), or None if no pair is usable.
    """
    if not eligible.any():
        return None
    s_ij = n[eligible].astype(float)
    r2_ij = r2[eligible]
    s_harmonic = len(s_ij) / np.sum(1 / s_ij)
    w = s_ij**2
    r2_mean = float(np.sum(w * r2_ij) / np.sum(w))
    if complete:
        expected = float(expected_r2_sample(s_harmonic))
        return (
            r2_mean,
            expected,
            float(s_harmonic),
            float(ne_from_r2_drift(r2_mean - expected, s_harmonic)),
        )
    # Missing data (NeCalcul §1c): subtract each pair's own expectation, then reweight once by
    # S_ij^2 / (S_ij + 3 Ne_0)^2 with the first estimate Ne_0 (unless it is infinite).
    drift = r2_ij - expected_r2_sample(s_ij)
    ne0 = float(ne_from_r2_drift(np.sum(w * drift) / np.sum(w), s_harmonic))
    if np.isfinite(ne0) and ne0 > 0:
        w = s_ij**2 / (s_ij + 3 * ne0) ** 2
    r2_mean = float(np.sum(w * r2_ij) / np.sum(w))
    expected = float(np.sum(w * expected_r2_sample(s_ij)) / np.sum(w))
    return (
        r2_mean,
        expected,
        float(s_harmonic),
        float(ne_from_r2_drift(r2_mean - expected, s_harmonic)),
    )
