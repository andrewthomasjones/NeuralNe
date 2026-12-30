"""Find individuals whose heterozygosity is far from that expected in their sample."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

# An individual is unusual if both its ratio of heterozygosity to that expected and its distance
# from it are beyond these. In simulated populations none was with unlinked loci or 1,000 SNPs on 20
# chromosomes. The ratio alone would name some with few loci: with 13 microsatellites it was 0.45 to
# 1.66, but at most 3 standard deviations away. On fewer chromosomes an individual inherits few
# separate pieces, and some of small populations are beyond both by chance: on 5 chromosomes 0.9%
# where Ne is 10 and 0.05% where it is 40, and more on 1 to 4.
_RATIOS = (0.5, 1.5)
_FEWEST_DEVIATIONS = 5.0


@dataclass(frozen=True)
class UnusualIndividual:
    """An individual with far fewer or more heterozygous genotypes than expected.

    Attributes:
        name: Its name in the file.
        observed: Share of its genotypes that are heterozygous.
        expected: The share expected at the same loci from the sample's allele frequencies.
    """

    name: str
    observed: float
    expected: float


def unusual_individuals(genotypes: np.ndarray, names: Sequence[str]) -> list[UnusualIndividual]:
    """Individuals of one sample whose heterozygosity is far from that expected.

    Args:
        genotypes: Allele codes by individual, locus and copy, 0 if missing.
        names: The individuals' names.

    Returns:
        Those that are unusual, in the sample's order.
    """
    typed = genotypes[:, :, 0] > 0
    chance = np.array([_expected(genotypes[typed[:, j], j]) for j in range(genotypes.shape[1])])
    heterozygous = ((genotypes[:, :, 0] != genotypes[:, :, 1]) & typed).sum(axis=1)
    expected = typed @ chance
    deviation = np.sqrt(typed @ (chance * (1 - chance)))
    low, high = _RATIOS
    unusual = ((heterozygous < low * expected) | (heterozygous > high * expected)) & (
        np.abs(heterozygous - expected) > _FEWEST_DEVIATIONS * deviation
    )
    many = typed.sum(axis=1)
    return [
        UnusualIndividual(names[i], float(heterozygous[i] / many[i]), float(expected[i] / many[i]))
        for i in np.flatnonzero(unusual)
    ]


def _expected(genotypes: np.ndarray) -> float:
    """Expected heterozygosity of a locus under random mating, corrected for the sample's size.

    Args:
        genotypes: Allele codes by individual and copy, none missing.

    Returns:
        The chance that an individual is heterozygous; 0 if there are no genotypes.
    """
    copies = genotypes.size
    if copies == 0:
        return 0.0
    counts = np.unique(genotypes, return_counts=True)[1]
    return float((1 - np.sum((counts / copies) ** 2)) * copies / (copies - 1))
