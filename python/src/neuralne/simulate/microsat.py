"""Microsatellite datasets following the original ONeSAMP (Tallmon et al. 2008).

Tallmon, Koyuk, Luikart & Beaumont (2008) Mol Ecol Resour 8:299 simulate each population as
follows: its effective size is drawn from the prior, its initial genetic variation is set by
theta = 4 N* mu (N* the historic effective size), drawn per population from U(2, 12), and it
then reproduces as a Wright-Fisher population for 2 to 8 generations (drawn uniformly) before
being sampled. ONeSAMP 3.0's `-m` option is not this model: it writes biallelic loci as repeat
sizes (two alleles per locus whatever theta is), so it cannot be used to simulate microsatellites.

Choices the paper leaves open:
- Founder alleles come from the standard coalescent of the founders' 2N gene copies with the
  stepwise mutation model (SMM, +/- 1 repeat: Ohta & Kimura 1973), simulated by msprime
  (Baumdicker et al. 2022), one independent genealogy per locus
  (unlinked loci in linkage equilibrium). The root allele sits mid-range in a wide bounded
  range, so the bounds never bind in practice.
- No mutation in the 2-8 forward generations: at microsatellite rates (~1e-3 per generation)
  it adds far fewer new alleles than the founders carry.
- Loci are kept if polymorphic in the pooled samples (no MAF filter for multi-allelic loci).

The population, pedigree and truth are those of the SNP simulator (`wright_fisher`): two sexes,
N/2 of each, the first sample t ~ U{2..8} generations after the founders, and the target is the
realized pedigree Ne (Crow & Denniston), not the nominal N.

Genotypes are repeat numbers (allele size in repeat units), shape (S, L, 2), -1 = missing.
The network sees each locus as allele-indicator columns (`allele_indicators`): with k_j alleles
for locus j in the design (taken from the data), the copies of its k_j - 1
commonest alleles in the dataset (0/1/2 per individual); rarer alleles are the implied last
category, and a dataset with fewer alleles at a locus has all-zero columns. Real data are
encoded the same way, so k_j - 1 columns cover all but the rarest observed allele.
"""

import logging

import numpy as np

from neuralne.design import SamplingDesign
from neuralne.simulate.wright_fisher import (
    Pedigree,
    SimulatedDataset,
    SimulationError,
    SimulatorConfig,
    draw_pedigree,
    target_ne,
    transition_ne,
)

logger = logging.getLogger(__name__)

HISTORIC_SIZE = 10_000  # N* of the coalescent; only theta = 4 N* mu matters for the founders
REPEAT_RANGE = (1, 199)  # bounded SMM range; the root allele starts in the middle
MISSING = -1


def microsat_founders(
    n_individuals: int, n_loci: int, theta: float, rng: np.random.Generator
) -> np.ndarray:
    """Founder repeat numbers from the coalescent with stepwise mutation (msprime).

    Args:
        n_individuals: Founders N (diploid), all of whose 2N gene copies are returned.
        n_loci: Independent loci.
        theta: 4 N* mu of the historic population.
        rng: Random generator (seeds msprime).

    Returns:
        (2N, n_loci) int16 repeat numbers; rows 2i, 2i + 1 are founder i's copies.

    Raises:
        ImportError: If msprime is not installed.
    """
    try:
        import msprime
    except ImportError as error:  # pragma: no cover - depends on the environment
        raise ImportError("msprime is needed for microsatellites") from error
    lo, hi = REPEAT_RANGE
    root = np.zeros(hi - lo + 1)
    root[(hi - lo) // 2] = 1.0
    model = msprime.SMM(lo, hi, root_distribution=root.tolist())
    rate = theta / (4 * HISTORIC_SIZE)
    seeds = rng.integers(1, 2**31 - 1, size=2)
    replicates = msprime.sim_ancestry(
        samples=n_individuals,
        population_size=HISTORIC_SIZE,
        sequence_length=1,
        num_replicates=n_loci,
        random_seed=int(seeds[0]),
    )
    founders = np.full((2 * n_individuals, n_loci), lo + (hi - lo) // 2, dtype=np.int16)
    for locus, ts in enumerate(replicates):
        mutated = msprime.sim_mutations(
            ts, rate=rate, model=model, discrete_genome=True, random_seed=int(seeds[1]) + locus
        )
        for variant in mutated.variants():
            # One site per locus (sequence length 1); alleles are repeat numbers as strings.
            states = np.array([int(a) for a in variant.alleles], dtype=np.int16)
            founders[:, locus] = states[variant.genotypes]
    return founders


def transmit_alleles(
    copies: np.ndarray, parents: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Offspring gene copies: each takes one of its parent's two copies at random, per locus.

    Args:
        copies: (2N, L) parental repeat numbers; rows 2i, 2i + 1 are parent i's.
        parents: (n, 2) (mother, father) indices of the n offspring.
        rng: Random generator.

    Returns:
        (2n, L) offspring repeat numbers; rows 2j, 2j + 1 come from offspring j's mother and
        father.
    """
    n, n_loci = parents.shape[0], copies.shape[1]
    child = np.empty((2 * n, n_loci), dtype=copies.dtype)
    columns = np.arange(n_loci)
    for j in (0, 1):
        # Free recombination: an independent fair choice of parental copy at every locus.
        rows = 2 * parents[:, j, None] + rng.integers(0, 2, (n, n_loci))
        child[j::2] = copies[rows, columns]
    return child


def simulate_microsat_loci(
    pedigree: Pedigree, n_loci: int, theta: float, rng: np.random.Generator
) -> list[np.ndarray]:
    """Pass a chunk of fresh microsatellite loci down a pedigree.

    Args:
        pedigree: Parentage drawn by `wright_fisher.draw_pedigree`.
        n_loci: Loci in this chunk (before filtering).
        theta: Founders' theta.
        rng: Random generator.

    Returns:
        One (S_i, n_loci, 2) int16 genotype array per sample.
    """
    copies = microsat_founders(pedigree.breeders, n_loci, theta, rng)
    members_at = dict(zip(pedigree.sample_generations, pedigree.sample_members, strict=True))
    samples = []
    for t, parents in enumerate(pedigree.parents, start=1):
        copies = transmit_alleles(copies, parents, rng)
        if t in members_at:
            members = members_at[t]
            samples.append(np.stack([copies[2 * members], copies[2 * members + 1]], axis=-1))
    return samples


def polymorphic_loci(samples: list[np.ndarray]) -> np.ndarray:
    """Loci with more than one allele in the pooled samples (missing calls ignored).

    Args:
        samples: (S_i, L, 2) genotype arrays.

    Returns:
        (L,) boolean mask.
    """
    # Stack every gene copy of every sample as rows: (sum of 2 S_i, L).
    pooled = np.concatenate([s.transpose(0, 2, 1).reshape(-1, s.shape[1]) for s in samples])
    called = pooled != MISSING
    big = np.iinfo(np.int16).max
    low = np.where(called, pooled, big).min(axis=0)
    high = np.where(called, pooled, -big).max(axis=0)
    return high > low


def allele_profile(samples: list[np.ndarray]) -> tuple[int, ...]:
    """Number of distinct alleles per locus in the pooled samples (missing calls ignored).

    Args:
        samples: (S_i, L, 2) genotype arrays.

    Returns:
        k_j per locus.
    """
    n_loci = samples[0].shape[1]
    pooled = np.concatenate([s.transpose(0, 2, 1).reshape(-1, n_loci) for s in samples])
    return tuple(len(np.unique(column[column != MISSING])) for column in pooled.T)


def add_missing_alleles(genotypes: np.ndarray, rate: float, rng: np.random.Generator) -> np.ndarray:
    """Set whole genotypes (both copies) missing at random.

    Args:
        genotypes: (S, L, 2) genotypes.
        rate: Per-genotype probability of a missing call.
        rng: Random generator.

    Returns:
        A copy with missing genotypes set to -1 (the input itself when rate is 0).
    """
    if rate <= 0:
        return genotypes
    out = genotypes.copy()
    out[rng.random(genotypes.shape[:2]) < rate] = MISSING
    return out


def allele_indicators(samples: list[np.ndarray], alleles: tuple[int, ...]) -> list[np.ndarray]:
    """Allele-indicator columns of microsatellite genotypes (see module docstring).

    Per locus j, alleles are ranked by their count over every called copy in all samples (ties
    by repeat number), and the k_j - 1 commonest each give one column: the individual's copies
    of that allele (0/1/2), -1 where the genotype is missing.

    Args:
        samples: (S_i, L, 2) repeat numbers, -1 = missing.
        alleles: k_j per locus (the design's allele profile).

    Returns:
        One (S_i, sum(k_j - 1)) int8 matrix per sample, columns grouped by locus.

    Raises:
        ValueError: If the allele profile does not match the loci.
    """
    n_loci = samples[0].shape[1]
    if len(alleles) != n_loci:
        raise ValueError(f"{len(alleles)} allele counts for {n_loci} loci")
    pooled = np.concatenate([s.reshape(-1, n_loci, 2).transpose(0, 2, 1).reshape(-1, n_loci)
                             for s in samples])  # fmt: skip
    columns: list[list[np.ndarray]] = [[] for _ in samples]
    for j, k in enumerate(alleles):
        values, counts = np.unique(pooled[:, j][pooled[:, j] != MISSING], return_counts=True)
        # Commonest first; np.unique sorts by value, and a stable sort keeps that for ties.
        ranked = values[np.argsort(-counts, kind="stable")][: k - 1]
        for i, sample in enumerate(samples):
            locus = sample[:, j, :]
            block = np.zeros((len(sample), k - 1), dtype=np.int8)
            for c, allele in enumerate(ranked):
                block[:, c] = (locus == allele).sum(axis=1)
            block[locus[:, 0] == MISSING] = -1
            columns[i].append(block)
    return [np.concatenate(blocks, axis=1) for blocks in columns]


def simulate_microsat_dataset(
    design: SamplingDesign,
    nominal_ne: float,
    rng: np.random.Generator,
    config: SimulatorConfig | None = None,
) -> SimulatedDataset:
    """Simulate one microsatellite dataset with exactly `design.n_loci` polymorphic loci.

    Args:
        design: Sampling design with an allele profile (`design.alleles`).
        nominal_ne: Nominal size; N is nominal_ne rounded to the nearest even number.
        rng: Random generator.
        config: Simulator settings (theta, duration, missing rate, loci budget); defaults to
            `SimulatorConfig()`. SNP-only settings (MAF, linkage) are refused.

    Returns:
        The dataset: allele-indicator `samples` for the network, raw repeat numbers in
        `alleles`, target `ne` the realized Ne.

    Raises:
        ValueError: If nominal_ne < 2, the design has no allele profile or a SNP-only setting
            is used.
        SimulationError: If too few loci are polymorphic within the loci budget.
    """
    config = config or SimulatorConfig()
    if not design.is_microsat:
        raise ValueError(f"design {design.key()} has no allele profile")
    if (
        config.maf > 0
        or config.chromosomes
        or config.migrates
        or config.custom_founders
        or config.has_missing_pattern
        or config.changes_size
    ):
        # Not modelled for microsatellites: refuse rather than silently ignore them.
        raise ValueError(
            "MAF filters, linkage, migration, founder_scale or founder_power, fitted missingness "
            "patterns and size changes are SNP-only settings"
        )
    if nominal_ne < 2:
        raise ValueError(f"nominal_ne must be >= 2, got {nominal_ne}")
    n = 2 * max(1, round(nominal_ne / 2))
    theta = float(rng.uniform(*config.theta))
    first_generation = int(rng.integers(config.duration[0], config.duration[1] + 1))
    pedigree = draw_pedigree(n, design, first_generation, rng, sampling_plan=config.sampling_plan)
    per_transition = transition_ne(pedigree)

    budget = config.max_loci_factor * design.n_loci
    kept: list[list[np.ndarray]] = [[] for _ in range(design.n_samples)]
    n_kept = n_simulated = 0
    while n_kept < design.n_loci:
        if n_simulated >= budget:
            raise SimulationError(
                f"only {n_kept} of {design.n_loci} microsatellite loci polymorphic after "
                f"simulating {n_simulated} (N={n}, theta={theta:.2f}, design {design.key()})"
            )
        # With theta >= 2 nearly every locus is polymorphic: top up with 20% headroom.
        chunk = min(budget - n_simulated, int(1.2 * (design.n_loci - n_kept)) + 1)
        chunk_samples = simulate_microsat_loci(pedigree, chunk, theta, rng)
        mask = polymorphic_loci(chunk_samples)
        n_simulated += chunk
        for i, s in enumerate(chunk_samples):
            kept[i].append(s[:, mask])
        n_kept += int(mask.sum())
    raw = [
        add_missing_alleles(np.concatenate(parts, axis=1)[:, : design.n_loci],
                            config.missing_rate, rng)
        for parts in kept
    ]  # fmt: skip
    logger.debug("Simulated microsatellites N=%d theta=%.2f: %d loci for %d", n, theta,
                 n_simulated, design.n_loci)  # fmt: skip
    return SimulatedDataset(
        allele_indicators(raw, design.alleles), target_ne(pedigree, per_transition), n,
        per_transition, n_simulated, alleles=raw,
    )  # fmt: skip
