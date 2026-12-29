"""The user's genepop files as the datasets to estimate: one per population, or one over time."""

import logging
from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path

import numpy as np

from neuralne.io import GenepopData, is_microsat, read_genepop, to_alleles, to_counts
from neuralne.io.describe import drop_near_empty
from neuralne.simulate.filters import passing_loci

logger = logging.getLogger(__name__)

DEFAULT_SNP_MAF = 0.05


@dataclass(frozen=True)
class Dataset:
    """The samples that give one estimate.

    Attributes:
        label: What the estimate is of, for messages and results.
        data: One population block per sample, in time order.
        gaps: Generations between consecutive samples (empty for one sample).
        maf: Minor-allele frequency filter the model trains with and the data are held to.
        dropped: Per sample, the names of individuals left out for missing genotypes.
    """

    label: str
    data: GenepopData
    gaps: tuple[int, ...]
    maf: float
    dropped: tuple[tuple[str, ...], ...] = ()

    @property
    def samples(self) -> list[np.ndarray]:
        """One genotype array per sample, as the estimator takes them."""
        return to_alleles(self.data) if is_microsat(self.data) else to_counts(self.data)


def load_datasets(
    files: str | Path | Sequence[str | Path],
    generations: Sequence[int] | None = None,
    maf: float | None = None,
    missing_cutoff: float = 0.5,
) -> list[Dataset]:
    """Read genepop files and drop individuals with too many missing genotypes.

    Args:
        files: One genepop file or several.
        generations: When each sample was taken, in whole generations. Given, all the populations
            are samples of one population through time; otherwise each is a population of its own.
        maf: Minor-allele frequency filter; None is 0.05 for SNPs and none for microsatellites.
        missing_cutoff: Drop individuals missing more than this fraction of their loci.

    Returns:
        One dataset over time if `generations` is given, else one per population.

    Raises:
        ValueError: If a setting is out of range, or the files have different loci.
    """
    if not 0 < missing_cutoff <= 1:
        raise ValueError(f"missing_cutoff must be above 0 and at most 1, got {missing_cutoff}")
    paths = [Path(files)] if isinstance(files, str | Path) else [Path(f) for f in files]
    if not paths:
        raise ValueError("no genepop files given")
    read = [(path, read_genepop(path)) for path in paths]
    if generations is not None:
        data = _same_loci(read)
        gaps = generation_gaps(generations, len(data.populations))
        label = ", ".join(path.name for path in paths)
        return [_filtered(Dataset(label, data, gaps, _maf(data, maf)), missing_cutoff)]
    out = []
    for path, data in read:
        # The marker type is a property of the file: one population alone may show few alleles.
        file_maf = _maf(data, maf)
        many = len(data.populations) > 1
        for k, (block, names) in enumerate(zip(data.populations, data.names, strict=True)):
            label = f"{path.name}, population {k + 1}" if many else path.name
            one = GenepopData(data.title, data.loci, [block], [names])
            out.append(_filtered(Dataset(label, one, (), file_maf), missing_cutoff))
    return out


def _maf(data: GenepopData, maf: float | None) -> float:
    """The filter to use: the one given, or the default for the data's kind of marker.

    Args:
        data: The genotypes.
        maf: The filter asked for, or None.

    Returns:
        The minor-allele frequency filter.
    """
    if maf is not None:
        return maf
    return 0.0 if is_microsat(data) else DEFAULT_SNP_MAF


def generation_gaps(generations: Sequence[int], n_samples: int) -> tuple[int, ...]:
    """Generations between consecutive samples.

    Args:
        generations: When each sample was taken.
        n_samples: Samples in the data.

    Returns:
        One gap fewer than there are samples.

    Raises:
        ValueError: If the generations are not whole, increasing, one per sample and at least two.
    """
    if len(generations) != n_samples:
        raise ValueError(
            f"generations needs one value per sample: got {len(generations)} for {n_samples}"
        )
    if n_samples < 2:
        raise ValueError("generations is for samples taken at different times: give at least two")
    if any(int(g) != g for g in generations):
        raise ValueError(f"generations must be whole numbers, got {list(generations)}")
    gaps = tuple(int(b) - int(a) for a, b in pairwise(generations))
    if min(gaps) < 1:
        raise ValueError(f"generations must increase from sample to sample, got {generations}")
    return gaps


def _same_loci(read: list[tuple[Path, GenepopData]]) -> GenepopData:
    """Join files into one dataset, matching loci by name.

    Args:
        read: The files, in time order.

    Returns:
        Every population of every file, with the first file's order of loci.

    Raises:
        ValueError: If a file repeats a locus name, or the files do not have the same loci.
    """
    first_path, first = read[0]
    populations, names = [], []
    for path, data in read:
        if len(read) > 1 and len(set(data.loci)) < len(data.loci):
            raise ValueError(f"{path.name} repeats locus names, so files can't be matched by locus")
        if set(data.loci) != set(first.loci):
            differ = sorted(set(data.loci) ^ set(first.loci))
            raise ValueError(
                f"{path.name} and {first_path.name} have different loci ({len(differ)} are in "
                f"only one of them, such as {differ[0]!r})"
            )
        order = list(range(len(first.loci)))
        if data.loci != first.loci:
            column = {locus: j for j, locus in enumerate(data.loci)}
            order = [column[locus] for locus in first.loci]
        populations += [block[:, order] for block in data.populations]
        names += data.names
    return GenepopData(first.title, first.loci, populations, names)


def _filtered(dataset: Dataset, missing_cutoff: float) -> Dataset:
    """The dataset without individuals that miss too many genotypes.

    Args:
        dataset: The dataset as read.
        missing_cutoff: Largest missing fraction kept.

    Returns:
        The dataset, with the names of those dropped.

    Raises:
        ValueError: If no locus passes the minor-allele frequency filter.
    """
    data = dataset.data
    if not is_microsat(data) and not passing_loci(to_counts(data), dataset.maf, 0.0).any():
        raise ValueError(
            f"{dataset.label}: none of the {len(data.loci)} loci has a minor allele at a "
            f"frequency of {dataset.maf} or more"
        )
    kept, dropped = drop_near_empty(dataset.data, dataset.maf, missing_cutoff)
    names = tuple(
        tuple(block[i] for i in out) for block, out in zip(dataset.data.names, dropped, strict=True)
    )
    return replace(dataset, data=kept, dropped=names)
