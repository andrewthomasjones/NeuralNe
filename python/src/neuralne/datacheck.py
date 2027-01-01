"""Prior-predictive check: does a real dataset look like the training simulations?

An NPE model is only trustworthy on data inside the distribution it was trained on. Before a
model's estimate for real data is reported, the data's summary statistics are compared with the
same statistics of simulations from the training prior and simulator at the data's own design
(sample sizes, loci passing the MAF, gaps, missing rate). A statistic far outside the
simulated range (e.g. heterozygosity, FIS from population structure or inbreeding, LD r² from
linkage or admixture) flags a model misspecification the posterior cannot reveal by itself.

Statistics, per sample k (suffix `[k]`, 1-based; a single sample's statistics have no suffix):
- `he`, `ho`: mean expected (unbiased, 2n/(2n-1): Nei 1978, eq. 2) and observed
  heterozygosity over loci;
- `fis`: 1 - Ho / He, from the means;
- `missing`: fraction of missing genotypes;
- SNPs only: `maf`, mean minor-allele frequency; `r2`, the LD estimator's weighted mean r²
  over locus pairs (Pcrit 0.02 always; Waples & Do 2010: if S > 25); `het_only`, the
  share of loci whose minor allele is seen in no homozygote though Hardy-Weinberg expects at least
  HET_ONLY_EXPECTED of them (n q²): rare alleles called heterozygous in individuals without
  them raise it, at a smaller share of affected loci than FIS, averaged over all loci, picks up;
- microsatellites only: `alleles`, mean alleles per locus;
- temporal SNP designs: `fb[k-(k+1)]`, mean standardised allele-frequency change
  (p_k - p_{k+1})² / (p̄ (1 - p̄)) between consecutive samples (Nei & Tajima 1981, eq. 13:
  their F_b, not their Fc);
  `kin[k-(k+1)]`, cross-sample kinship: each later individual's largest genomic relationship
  with any individual of the earlier sample, averaged over the later sample (`cross_kinship`).
  A parent-offspring pair is about 0.5 (less in a small population), so data sampled under Plan I
  (sampled individuals breed) from a small population score high and Plan II data (sampled
  individuals never breed) lower: a model trained under the wrong sampling plan shows here.
  Not computed for microsatellites (alleles would need matching across samples).

The simulations depend only on the design and settings, so several datasets of one design (e.g.
the years of a study) can share one set: `simulated_statistics` once, then `compare_statistics`
for each dataset (`prior_predictive_check` does both for one dataset).
"""

import logging

import numpy as np
import pandas as pd

from neuralne.design import SamplingDesign
from neuralne.estimators.ldne import ld_estimate
from neuralne.simulate import (
    LogUniformPrior,
    SimulationError,
    SimulatorConfig,
    simulate_indexed,
    warn_skipped,
)

logger = logging.getLogger(__name__)

QUANTILES = (0.01, 0.05, 0.5, 0.95, 0.99)
OUTSIDE = (0.01, 0.99)  # observed percentiles outside this range are flagged
# Expected minor homozygotes for a locus without any to count towards `het_only`. Below 2 a
# locus has none by chance too often (P = exp(-2) = 0.14 under Poisson); higher loses the
# loci where the artifact lifts q only a little.
HET_ONLY_EXPECTED = 2.0


def _snp_frequencies(genotypes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Alternative-allele frequency and called individuals per locus of a SNP sample.

    Args:
        genotypes: (S, L) 0/1/2 counts, -1 missing.

    Returns:
        (frequency, called) per locus; frequency is NaN where no individual is called.
    """
    called = (genotypes >= 0).sum(axis=0)
    copies = np.where(genotypes >= 0, genotypes, 0).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return copies / (2.0 * called), called


def _microsat_frequencies(alleles: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    """Allele frequencies and called individuals per locus of a microsatellite sample.

    Args:
        alleles: (S, L, 2) allele codes, -1 missing.

    Returns:
        (frequencies of each locus's alleles, called individuals per locus).
    """
    called = (alleles[..., 0] >= 0).sum(axis=0)
    freqs = []
    for j in range(alleles.shape[1]):
        copies = alleles[:, j][alleles[:, j, 0] >= 0].ravel()
        _, counts = np.unique(copies, return_counts=True)
        # An uncalled locus has no frequencies: NaN keeps it out of He, Ho and alleles alike.
        freqs.append(counts / counts.sum() if counts.size else np.array([np.nan]))
    return freqs, called


def het_only_share(sample: np.ndarray) -> float:
    """Share of loci whose minor allele has no homozygote though Hardy-Weinberg expects some.

    Args:
        sample: (S, L) SNP 0/1/2 counts, -1 missing.

    Returns:
        Among loci with a called individual, the share where the sample's minor allele is
        never homozygous while n q² >= HET_ONLY_EXPECTED (n called individuals, q its
        frequency); NaN if no locus is called.
    """
    p, called = _snp_frequencies(sample)
    usable = called > 0
    if not usable.any():
        return np.nan
    p, called, sample = p[usable], called[usable], sample[:, usable]
    counted_minor = p <= 0.5
    q = np.where(counted_minor, p, 1 - p)
    minor_homozygotes = np.where(
        counted_minor, (sample == 2).sum(axis=0), (sample == 0).sum(axis=0)
    )
    return float(np.mean((minor_homozygotes == 0) & (called * q**2 >= HET_ONLY_EXPECTED)))


def sample_statistics(sample: np.ndarray) -> dict[str, float]:
    """Summary statistics of one sample.

    Args:
        sample: SNPs as (S, L) 0/1/2 counts, or microsatellites as (S, L, 2) allele codes;
            -1 for missing.

    Returns:
        Statistic name -> value (see the module docstring).
    """
    if sample.ndim == 3:
        freqs, called = _microsat_frequencies(sample)
        he_locus = np.array([1 - np.sum(f**2) for f in freqs])  # NaN where uncalled
        observed = sample[..., 0] >= 0
        het = (sample[..., 0] != sample[..., 1]) & observed
        stats = {
            "alleles": float(np.mean([f.size for f in freqs if not np.isnan(f[0])])),
            "missing": float(1 - observed.mean()),
        }
    else:
        p, called = _snp_frequencies(sample)
        he_locus = 2 * p * (1 - p)
        observed = sample >= 0
        het = sample == 1
        stats = {
            "maf": float(np.nanmean(np.minimum(p, 1 - p))),
            "missing": float(1 - observed.mean()),
            "r2": float(ld_estimate(sample, critical=0.02, jackknife=False).r2),
            "het_only": het_only_share(sample),
        }
    with np.errstate(invalid="ignore", divide="ignore"):
        he_locus = he_locus * 2 * called / (2 * called - 1)  # unbiased for sample size
        ho_locus = het.sum(axis=0) / called
    he, ho = float(np.nanmean(he_locus)), float(np.nanmean(ho_locus))
    return {"he": he, "ho": ho, "fis": 1 - ho / he if he > 0 else np.nan, **stats}


def cross_kinship(earlier: np.ndarray, later: np.ndarray) -> float:
    """Mean over the later sample of each individual's closest relationship to the earlier one.

    The relationship is the genomic relationship of VanRaden (2008, method 2; each locus
    standardised by sqrt(2p(1-p))) with allele frequencies pooled over both
    samples, averaged over the loci both individuals are called at (about 2 x kinship: 0.5 for
    parent and offspring or full sibs, 0.25 for half sibs, in a large population).

    Args:
        earlier: (S1, L) 0/1/2 counts, -1 missing.
        later: (S2, L) counts at the same loci.

    Returns:
        The mean, over the S2 later individuals, of their largest relationship with any of the
        S1 earlier ones; NaN if no locus is polymorphic in the pooled samples.
    """
    pooled, _ = _snp_frequencies(np.vstack([earlier, later]))
    keep = np.isfinite(pooled) & (pooled > 0) & (pooled < 1)
    if not keep.any():
        return np.nan
    p = pooled[keep]
    scale = np.sqrt(2 * p * (1 - p))

    def standardised(sample: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Standardised genotypes (0 where missing) and the called indicator."""
        g = sample[:, keep].astype(float)
        called = g >= 0
        return np.where(called, (g - 2 * p) / scale, 0.0), called.astype(float)

    z1, c1 = standardised(earlier)
    z2, c2 = standardised(later)
    shared = c2 @ c1.T  # loci called in both individuals of each pair
    with np.errstate(invalid="ignore", divide="ignore"):
        relationship = np.where(shared > 0, (z2 @ z1.T) / shared, np.nan)
    # A later individual sharing no called locus with anyone has no relationship: left out.
    relationship = relationship[np.isfinite(relationship).any(axis=1)]
    if not relationship.size:
        return np.nan
    return float(np.nanmax(relationship, axis=1).mean())


def dataset_statistics(samples: list[np.ndarray]) -> dict[str, float]:
    """Summary statistics of a dataset: each sample's, plus frequency change for temporal data.

    Args:
        samples: The samples, in time order (SNP counts or microsatellite allele arrays).

    Returns:
        Statistic name -> value. With one sample, names have no index; with several, each
        statistic carries its sample's number as `[k]`, and the change between them as `[k-k']`.
    """
    stats = {}
    for k, sample in enumerate(samples, start=1):
        named = sample_statistics(sample)
        stats |= named if len(samples) == 1 else {f"{name}[{k}]": v for name, v in named.items()}
    if samples[0].ndim == 3 and len(samples) > 1:
        logger.warning("No frequency-change statistic for temporal microsatellite data")
    if samples[0].ndim == 2:
        for k in range(len(samples) - 1):
            p1, _ = _snp_frequencies(samples[k])
            p2, _ = _snp_frequencies(samples[k + 1])
            mean = (p1 + p2) / 2
            with np.errstate(invalid="ignore", divide="ignore"):
                fb = (p1 - p2) ** 2 / (mean * (1 - mean))
            fb = fb[np.isfinite(fb)]
            # No usable locus gives NaN, which the check then flags as outside.
            stats[f"fb[{k + 1}-{k + 2}]"] = float(fb.mean()) if fb.size else np.nan
            stats[f"kin[{k + 1}-{k + 2}]"] = cross_kinship(samples[k], samples[k + 1])
    return stats


def simulated_statistics(
    design: SamplingDesign,
    prior: LogUniformPrior | None = None,
    config: SimulatorConfig | None = None,
    n: int = 200,
    seed: int = 0,
) -> pd.DataFrame:
    """Statistics of simulations of a design from the training prior and simulator.

    They depend only on the design and settings, so several datasets of one design (e.g. the
    years of a study) can be compared with one set (`compare_statistics`): linked simulations
    are slow.

    Args:
        design: The data's design, which the simulations share.
        prior: Training prior (default: the package default).
        config: Training simulator settings, with the data's MAF and missing rate.
        n: Simulated datasets.
        seed: Seed of the simulations.

    Returns:
        One row per simulated dataset, one column per statistic (`dataset_statistics`). Datasets
        that can't be simulated are left out, with a warning.

    Raises:
        SimulationError: If none can be simulated.
    """
    prior = prior or LogUniformPrior()
    config = config or SimulatorConfig()
    logger.info("Simulating %d datasets of %s for the prior-predictive check", n, design.key())
    statistics, failed = [], None
    for index in range(n):
        try:
            dataset = simulate_indexed(design, seed, index, prior, config)
        except SimulationError as error:  # left out in training too
            failed = error
            continue
        loci = dataset.alleles if design.is_microsat else dataset.samples
        statistics.append(dataset_statistics(loci))
    if not statistics and failed:
        raise failed
    warn_skipped(n - len(statistics), n)
    return pd.DataFrame(statistics)


def compare_statistics(samples: list[np.ndarray], simulated: pd.DataFrame) -> pd.DataFrame:
    """Place a dataset's statistics among simulated ones and flag those outside 1-99%.

    Args:
        samples: The real samples, already filtered as the model will see them, in time order.
        simulated: `simulated_statistics` of the samples' design.

    Returns:
        One row per statistic: observed value, simulated quantiles (`q01` ... `q99`), the
        observed value's mid-rank percentile among the simulations, and `outside` (True when the
        percentile is outside 1-99%).

    Raises:
        ValueError: If the simulations lack a statistic of the samples (another design).
    """
    observed = dataset_statistics(samples)
    absent = sorted(set(observed) - set(simulated.columns))
    if absent:  # simulations of another design: every such statistic would just be "outside"
        raise ValueError(f"the simulations lack {', '.join(absent)}: simulate the data's design")
    rows = []
    for name, value in observed.items():
        values = simulated[name].dropna().to_numpy()
        # Mid-rank, so a statistic the simulations all share (e.g. no missing data) sits at
        # 0.5 rather than at an extreme.
        below, tied = np.mean(values < value), np.mean(values == value)
        percentile = float(below + 0.5 * tied) if values.size else np.nan
        quantiles = np.quantile(values, QUANTILES) if values.size else [np.nan] * len(QUANTILES)
        rows.append({
            "statistic": name, "observed": value,
            **{f"q{round(q * 100):02d}": v for q, v in zip(QUANTILES, quantiles, strict=True)},
            "percentile": percentile,
            "outside": bool(not OUTSIDE[0] <= percentile <= OUTSIDE[1]),
        })  # fmt: skip
    table = pd.DataFrame(rows)
    for row in table[table.outside].itertuples():
        logger.warning("%s = %.4g is outside the simulations (percentile %.3f; 1-99%%: %.4g-%.4g)",
                       row.statistic, row.observed, row.percentile, row.q01, row.q99)  # fmt: skip
    logger.info("Prior-predictive check: %d of %d statistics outside 1-99%%",
                int(table.outside.sum()), len(table))  # fmt: skip
    return table


def prior_predictive_check(
    samples: list[np.ndarray],
    design: SamplingDesign,
    prior: LogUniformPrior | None = None,
    config: SimulatorConfig | None = None,
    n: int = 200,
    seed: int = 0,
) -> pd.DataFrame:
    """Compare a dataset's statistics with simulations of its design from the training prior.

    Args:
        samples: The real samples, already filtered as the model will see them (loci passing
            the MAF; see `io.describe`), in time order.
        design: Their design (`io.describe`), which the simulations share.
        prior: Training prior (default: the package default).
        config: Training simulator settings, with the data's MAF and missing rate.
        n: Simulated datasets.
        seed: Seed of the simulations.

    Returns:
        `compare_statistics` of the samples against `n` simulations of their design.
    """
    return compare_statistics(samples, simulated_statistics(design, prior, config, n, seed))
