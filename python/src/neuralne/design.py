"""Sampling designs: the key that simulations, trained models and benchmark cells share.

There is one NPE model per sampling design: the sample sizes, the number of loci and the
generation gaps between samples.

Microsatellite designs also carry the number of alleles k_j of each locus, taken from the data.
Each locus enters the network as k_j - 1 allele-indicator columns (copies of its k_j - 1
commonest alleles; the last is implied), so a design has `n_columns` = sum(k_j - 1) columns,
fixed for the design, and simulated loci with fewer alleles give all-zero columns.
"""

import hashlib
from dataclasses import dataclass


@dataclass(frozen=True)
class SamplingDesign:
    """A fixed sampling design.

    Attributes:
        sample_sizes: Individuals per sample, one entry per sample (k = len(sample_sizes)).
        n_loci: Loci per dataset after filtering (L).
        gaps: Generations between consecutive samples; length k - 1 (empty for one sample).
        alleles: Microsatellites only: alleles per locus (k_j >= 2), one entry per locus; empty
            for biallelic SNPs.
    """

    sample_sizes: tuple[int, ...]
    n_loci: int
    gaps: tuple[int, ...] = ()
    alleles: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        """Validate the design.

        Raises:
            ValueError: If any field is out of range or the gaps do not match the samples.
        """
        object.__setattr__(self, "sample_sizes", tuple(int(s) for s in self.sample_sizes))
        object.__setattr__(self, "gaps", tuple(int(g) for g in self.gaps))
        object.__setattr__(self, "alleles", tuple(int(k) for k in self.alleles))
        if not self.sample_sizes:
            raise ValueError("a design needs at least one sample")
        if any(s < 2 for s in self.sample_sizes):
            raise ValueError(f"sample sizes must be >= 2, got {self.sample_sizes}")
        if self.n_loci < 2:
            raise ValueError(f"n_loci must be >= 2 (LD needs locus pairs), got {self.n_loci}")
        if len(self.gaps) != len(self.sample_sizes) - 1:
            raise ValueError(
                f"{len(self.sample_sizes)} samples need {len(self.sample_sizes) - 1} gap(s), "
                f"got {len(self.gaps)}"
            )
        if any(g < 1 for g in self.gaps):
            raise ValueError(f"gaps must be >= 1 generation, got {self.gaps}")
        if self.alleles and (len(self.alleles) != self.n_loci or min(self.alleles) < 2):
            raise ValueError(
                f"alleles needs one count >= 2 per locus ({self.n_loci}), got {self.alleles}"
            )

    @classmethod
    def one_sample(cls, sample_size: int, n_loci: int) -> "SamplingDesign":
        """Design with a single sample.

        Args:
            sample_size: Individuals sampled (S).
            n_loci: Loci after filtering (L).

        Returns:
            The design.
        """
        return cls((sample_size,), n_loci)

    @classmethod
    def temporal(cls, sample_sizes: tuple[int, ...], n_loci: int, gaps: tuple[int, ...]):
        """Design with two or more samples taken generations apart.

        Args:
            sample_sizes: Individuals per sample.
            n_loci: Loci after filtering (L).
            gaps: Generations between consecutive samples.

        Returns:
            The design.

        Raises:
            ValueError: If fewer than two samples are given.
        """
        if len(sample_sizes) < 2:
            raise ValueError("a temporal design needs at least two samples")
        return cls(tuple(sample_sizes), n_loci, tuple(gaps))

    @property
    def n_samples(self) -> int:
        """Number of samples (k)."""
        return len(self.sample_sizes)

    @property
    def is_microsat(self) -> bool:
        """Whether the loci are microsatellites (an allele profile is given)."""
        return bool(self.alleles)

    @property
    def n_columns(self) -> int:
        """Genotype columns the network sees: L for SNPs, sum(k_j - 1) for microsatellites."""
        return sum(k - 1 for k in self.alleles) if self.alleles else self.n_loci

    @property
    def span(self) -> int:
        """Generations from the first to the last sample."""
        return sum(self.gaps)

    def key(self) -> str:
        """Short, filesystem-safe identifier, e.g. "S50_L200" or "S50-60_L200_g3".

        Microsatellite designs add "_msat" with the largest k and a digest of the allele
        profile, e.g. "S50_L15_msatK12-1a2b3c4d".

        Returns:
            The key string.
        """
        key = f"S{'-'.join(map(str, self.sample_sizes))}_L{self.n_loci}"
        if self.gaps:
            key += f"_g{'-'.join(map(str, self.gaps))}"
        if self.alleles:
            digest = hashlib.sha1(",".join(map(str, self.alleles)).encode()).hexdigest()[:8]
            key += f"_msatK{max(self.alleles)}-{digest}"
        return key
