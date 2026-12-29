"""Genotype post-processing shared by simulators and, later, real-data input.

Genotype matrices are (individuals, loci) int8 with 0/1/2 = copies of the counted allele and
-1 = missing.
"""

import numpy as np

MISSING = -1


def add_missing(genotypes: np.ndarray, rate: float, rng: np.random.Generator) -> np.ndarray:
    """Set genotypes to missing independently with probability `rate`.

    Args:
        genotypes: Genotype matrix; not modified.
        rate: Per-genotype missingness probability in [0, 1).
        rng: Random generator.

    Returns:
        A copy with missing entries set to -1 (the input itself if rate == 0).

    Raises:
        ValueError: If rate is outside [0, 1).
    """
    if not 0 <= rate < 1:
        raise ValueError(f"missing rate must be in [0, 1), got {rate}")
    if rate == 0:
        return genotypes
    out = genotypes.copy()
    out[rng.random(out.shape) < rate] = MISSING
    return out


def add_het_artifact(
    genotypes: np.ndarray, loci: float, rate: float, rng: np.random.Generator
) -> np.ndarray:
    """Call the rarer allele heterozygous in some common homozygotes at a share of loci.

    Mimics a genotyping artifact: in one batch of individuals, at a minority of loci, the rarer
    allele is called as a heterozygote in individuals that carry none, never as a
    homozygote, so heterozygosity rises far above the Hardy-Weinberg change. The rarer allele is
    the one rarer among this matrix's called genotypes.

    Args:
        genotypes: Genotype matrix of one sample; not modified.
        loci: Fraction of loci affected, chosen at random (round(loci * L) of them).
        rate: Probability that each called homozygote of the commoner allele at an affected
            locus becomes a heterozygote.
        rng: Random generator.

    Returns:
        A copy with the artifact (the input itself if loci or rate is 0).

    Raises:
        ValueError: If loci or rate is outside [0, 1].
    """
    if not (0 <= loci <= 1 and 0 <= rate <= 1):
        raise ValueError(f"loci and rate must be in [0, 1], got {loci}, {rate}")
    n_loci = genotypes.shape[1]
    chosen = rng.choice(n_loci, size=round(loci * n_loci), replace=False)
    if not len(chosen) or rate == 0:
        return genotypes
    out = genotypes.copy()
    block = out[:, chosen]
    counted, called = allele_counts(block)
    # Counted allele rarer: its absence (0) is the common homozygote; otherwise 2 is.
    common_homozygote = np.where(counted <= called, 0, 2)
    flip = (block == common_homozygote) & (rng.random(block.shape) < rate)
    block[flip] = 1
    out[:, chosen] = block
    return out


def allele_counts(genotypes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-locus counted-allele copies and called (non-missing) individuals.

    Args:
        genotypes: Genotype matrix.

    Returns:
        (allele copies, number of called individuals), each of shape (loci,).
    """
    called = genotypes >= 0
    copies = np.where(called, genotypes, 0).sum(axis=0, dtype=np.int64)
    return copies, called.sum(axis=0)


def passing_loci(samples: list[np.ndarray], maf: float, min_call_rate: float) -> np.ndarray:
    """Loci that pass the MAF and call-rate filters.

    MAF is computed on all samples pooled (so temporal designs keep the same loci in every
    sample); the call rate must be met in each sample separately.

    Args:
        samples: Genotype matrices with the same loci (columns).
        maf: Minimum minor-allele frequency, in [0, 0.5).
        min_call_rate: Minimum fraction of called individuals per sample, in [0, 1].

    Returns:
        Boolean mask over loci.

    Raises:
        ValueError: If thresholds are out of range or samples disagree on the number of loci.
    """
    if not 0 <= maf < 0.5:
        raise ValueError(f"maf must be in [0, 0.5), got {maf}")
    if not 0 <= min_call_rate <= 1:
        raise ValueError(f"min_call_rate must be in [0, 1], got {min_call_rate}")
    if len({s.shape[1] for s in samples}) != 1:
        raise ValueError("all samples must have the same number of loci")

    total_copies = np.zeros(samples[0].shape[1], dtype=np.int64)
    total_called = np.zeros(samples[0].shape[1], dtype=np.int64)
    keep = np.ones(samples[0].shape[1], dtype=bool)
    for s in samples:
        copies, called = allele_counts(s)
        total_copies += copies
        total_called += called
        keep &= called >= min_call_rate * s.shape[0]
    with np.errstate(invalid="ignore", divide="ignore"):
        freq = total_copies / (2.0 * total_called)
    minor = np.minimum(freq, 1 - freq)
    # Loci never called have NaN frequency and fail the comparison, as they should.
    return keep & (minor >= maf) & (minor > 0)
