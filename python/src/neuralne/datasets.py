"""The user's genepop files as the datasets to estimate: one per population, or one over time."""

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path
from typing import Literal

import numpy as np

from neuralne.checks import as_path, choice, number, several, whole
from neuralne.events import about, warn
from neuralne.individuals import UnusualIndividual, unusual_individuals
from neuralne.io import GenepopData, is_microsat, read_genepop, to_alleles, to_counts
from neuralne.io.describe import drop_near_empty
from neuralne.io.genepop import read_text
from neuralne.simulate.filters import passing_loci
from neuralne.simulate.microsat import polymorphic_loci

logger = logging.getLogger(__name__)

DEFAULT_SNP_MAF = 0.05

# Simulating each generation takes time: a thousand of them, about 40 s a dataset at an Ne of 2000.
MAX_GAP = 1000
MAX_GENERATION = 1_000_000  # they may count from any year or generation


Markers = Literal["auto", "microsatellites", "snps"]
# What the title line of a genepop file, which is free text, can hold to say what the loci are.
TAGS = {"microsatellites": "[microsatellites]", "snps": "[SNPs]"}
# Tags as people may write them: "[SNP]", "[microsat]", "[ Microsatellites ]".
_WRITTEN = {"microsatellites": r"\[\s*microsat(ellite)?s?\s*\]", "snps": r"\[\s*snps?\s*\]"}
# Below this share of homozygotes, SNP data were damaged on the way. Judged from this many
# genotypes.
_FEWEST_HOMOZYGOTES = 0.1
_ENOUGH_GENOTYPES = 100
# Individuals that a warning names; it counts the others.
_MOST_NAMED = 10


@dataclass(frozen=True)
class Dataset:
    """The samples that give one estimate.

    Attributes:
        label: What the estimate is of, for messages and results.
        data: One population block per sample, in time order.
        generations: When each sample was taken (empty for one sample).
        maf: Minor-allele frequency filter the model trains with and the data are held to.
        dropped: Per sample, the names of individuals left out for missing genotypes.
        missing_cutoff: The missing fraction above which they were.
        files: The files the data came from.
        population: The population's number in its file, from 1; None for samples over time.
    """

    label: str
    data: GenepopData
    generations: tuple[int, ...]
    maf: float
    dropped: tuple[tuple[str, ...], ...] = ()
    missing_cutoff: float = 1.0
    files: tuple[Path, ...] = ()
    population: int | None = None

    @property
    def gaps(self) -> tuple[int, ...]:
        """Generations between consecutive samples (empty for one sample)."""
        return gaps_between(self.generations)

    @property
    def samples(self) -> list[np.ndarray]:
        """One genotype array per sample, as the estimator takes them."""
        return to_alleles(self.data) if is_microsat(self.data) else to_counts(self.data)

    @property
    def seen(self) -> np.ndarray:
        """Which loci a model sees, as a mask: those that vary, and for SNPs pass the filter.

        `describe` and the estimator choose with the same two functions.
        """
        if is_microsat(self.data):
            return polymorphic_loci(self.samples)
        return passing_loci(self.samples, maf=self.maf, min_call_rate=0.0)


def load_datasets(
    files: str | Path | Sequence[str | Path],
    generations: Sequence[int] | None = None,
    maf: float | None = None,
    missing_cutoff: float = 0.5,
    markers: Markers = "auto",
) -> list[Dataset]:
    """Read genepop files and drop individuals with too many missing genotypes.

    Args:
        files: One genepop file or several.
        generations: When each sample was taken, in whole generations. Given, all the populations
            are samples of one population through time; otherwise each is a population of its own.
        maf: Minor-allele frequency filter; None is 0.05 for SNPs and none for microsatellites.
        missing_cutoff: Drop individuals missing more than this fraction of their loci.
        markers: "microsatellites", "snps", or "auto" to go by a tag in the title line or, without
            one, by the alleles.

    Returns:
        One dataset over time if `generations` is given, else one per population.

    Raises:
        ValueError: If a setting is out of range, the files have different loci, or what is said
            about the markers does not fit the data.
    """
    return [
        filter_dataset(dataset, maf, missing_cutoff)
        for dataset in read_datasets(files, generations, markers)
    ]


def read_datasets(
    files: str | Path | Sequence[str | Path],
    generations: Sequence[int] | None = None,
    markers: Markers = "auto",
) -> list[Dataset]:
    """Read genepop files as they are, unfiltered.

    Args:
        files: One genepop file or several.
        generations: As for `load_datasets`.
        markers: As for `load_datasets`.

    Returns:
        One dataset over time if `generations` is given, else one per population.

    Raises:
        FileNotFoundError: If there is no such file.
        ValueError: If there are no files, they have different loci, or what is said about the
            markers is unknown, contradictory or does not fit the data.
    """
    paths = _paths(files)
    labels = _labels(paths)
    for path in paths:
        _check_exists(path)
    read = [(label, _read(path)) for label, path in zip(labels, paths, strict=True)]
    if generations is not None:
        label = ", ".join(labels)
        with about(label):
            # Settled from all the samples together: each file alone may show only two alleles.
            data = _marked(_same_loci(read), label, [data.title for _, data in read], markers)
        times = sampling_times(generations, len(data.populations))
        return [Dataset(label, data, times, 0.0, files=tuple(paths))]
    out = []
    for path, (file, whole_file) in zip(paths, read, strict=True):
        with about(file):
            # Settled from the whole file: one population may show fewer alleles.
            data = _marked(whole_file, file, [whole_file.title], markers)
        many = len(data.populations) > 1
        for k, (block, names) in enumerate(zip(data.populations, data.names, strict=True)):
            label = f"{file}, population {k + 1}" if many else file
            one = replace(data, populations=[block], names=[names])
            out.append(Dataset(label, one, (), 0.0, files=(path,), population=k + 1))
    return out


def read_whole(path: Path, markers: Markers = "auto") -> GenepopData:
    """Read one file as it is, with its marker type settled.

    Args:
        path: The file.
        markers: As for `load_datasets`.

    Returns:
        Every population in it.

    Raises:
        FileNotFoundError: If there is no such file.
        ValueError: If it can't be read as genepop, or its marker type isn't clear.
    """
    _check_exists(path)
    data = _read(path)
    with about(path.name):
        return _marked(data, path.name, [data.title], markers)


def _check_exists(path: Path) -> None:
    """Say plainly that a file is not there.

    Args:
        path: The file.

    Raises:
        FileNotFoundError: If there is none, or it is a folder.
    """
    if path.is_dir():
        raise FileNotFoundError(f"{path} is a folder, not a file")
    if not path.exists():
        raise FileNotFoundError(f"there is no file {path}")


def _read(path: Path) -> GenepopData:
    """Read a genepop file, and say so if another program seems to have damaged it.

    Args:
        path: A file that exists.

    Returns:
        Its genotypes.

    Raises:
        ValueError: If it can't be read as genepop.
    """
    try:
        return read_genepop(path)
    except ValueError as error:
        # "00" alone would be haploid data. Among genotypes of two alleles it is most likely what
        # dartR's gl2genepop() makes of one homozygote if alleles are not named by letters; the
        # other becomes "0000", as if missing, so the file can't be repaired.
        place, found, _ = str(error).partition(": genotype '00' ")
        if not found or not _has_diploid(read_text(path)):
            raise
        raise ValueError(
            f"{place}: a genotype is '00' though others have 4 digits, so the program that wrote "
            "the file may have lost genotypes. dartR's gl2genepop() does so if alleles are named "
            "by numbers: name them by letters (A, C, G, T) and write the file again. If the locus "
            "is haploid, leave it out. Only if your program writes missing genotypes as '00', "
            "change those to '0000'"
        ) from error


def _has_diploid(text: str) -> bool:
    """Whether any genotype in a genepop file has 4 digits.

    Args:
        text: The file's text.

    Returns:
        True if one has. Names of loci and individuals don't count.
    """
    lines = iter(text.splitlines()[1:])  # without the title, which may be anything
    for line in lines:
        if re.fullmatch(r"\s*pop(\s.*)?", line, re.IGNORECASE):
            break
    # What is left are individuals: a name, a comma and the genotypes.
    return any(re.search(r"\b\d{4}\b", line.rpartition(",")[2]) for line in lines if "," in line)


def _paths(files: str | Path | Sequence[str | Path]) -> list[Path]:
    """The files as paths.

    Args:
        files: One genepop file or several. "~" is the home folder.

    Returns:
        A path for each.

    Raises:
        ValueError: If there are none, one is not a path, or one is given twice.
    """
    given = several("files", files)
    if not given:
        raise ValueError("no genepop files given")
    paths = [as_path("files", each) for each in given]
    real = [each.resolve() for each in paths]
    for k, file in enumerate(real):
        if file in real[:k]:
            raise ValueError(f"files has {paths[k]} twice")
    return paths


def _labels(paths: Sequence[Path]) -> list[str]:
    """A name for each file that tells it apart from the others.

    Args:
        paths: Different files.

    Returns:
        Their names, with as many of the folders they are in as it takes.
    """
    # Links are not followed, as different files can be linked to by the same name. Any ".." stays,
    # or two paths could look the same though one goes through a link.
    full = [each.absolute().parts for each in paths]
    out = []
    for parts in full:
        length = 1
        while sum(other[-length:] == parts[-length:] for other in full) > 1:
            length += 1
        out.append(Path(*parts[-length:]).as_posix())
    return out


def _marked(data: GenepopData, label: str, titles: Sequence[str], markers: Markers) -> GenepopData:
    """The data with their marker type settled, from what is said about them or their alleles.

    Args:
        data: A whole file, or every sample over time.
        label: Names the data in errors.
        titles: The title lines of the files, which may hold a tag such as "[SNPs]".
        markers: The marker type the user gave, or "auto".

    Returns:
        The same genotypes, known to be microsatellites or not.

    Raises:
        ValueError: If a locus has more than two alleles, though the loci are said to be SNPs, or
            nothing is said and it isn't clear what they are.
    """
    microsat = _stated(label, titles, markers)
    pooled = np.concatenate(data.populations)
    many = [
        locus
        for j, locus in enumerate(data.loci)
        if len(np.setdiff1d(pooled[:, j], [0])) > 2  # 0 is a missing allele
    ]
    if microsat is None:
        # SNP files have allele codes of 1 to 4. A few loci with a third allele may be mistakes in
        # them, or the loci may be microsatellites that vary little: only the user can say.
        if many and (2 * len(many) < len(data.loci) or pooled.max() <= 4):
            raise ValueError(
                f"{label}: can't tell whether the loci are SNPs or microsatellites: {len(many)} of "
                f"{len(data.loci)} loci have more than two alleles, such as {many[0]!r}, and the "
                f"allele codes go up to {pooled.max()}. If they are SNPs, correct or remove those "
                "loci; if they are microsatellites, set markers to 'microsatellites'"
            )
        if not many and pooled.max() > 4:
            raise ValueError(
                f"{label}: can't tell whether the loci are SNPs or microsatellites: no "
                "locus has more than two alleles, as in SNPs, but allele codes up to "
                f"{pooled.max()} look like microsatellites. Set markers to 'snps' or "
                "'microsatellites'"
            )
        microsat = bool(many)
    elif microsat and not many:
        warn("all_biallelic", "treated as microsatellites as asked, but no locus has more than two "
             "alleles: check that they are not SNPs")  # fmt: skip
    if many and not microsat:
        raise ValueError(
            f"{label}: the loci are said to be SNPs, but {len(many)} of {len(data.loci)} loci have "
            f"more than two alleles, such as {many[0]!r}"
        )
    if not microsat:
        _check_homozygotes(pooled)
    return replace(data, microsat=microsat)


def _check_homozygotes(genotypes: np.ndarray) -> None:
    """Warn if SNPs have far fewer homozygotes than random mating would give.

    Args:
        genotypes: Allele codes by individual, locus and copy, 0 if missing.
    """
    first, second = genotypes[genotypes[:, :, 0] > 0].T
    # With two alleles, at least half of the genotypes are expected to be homozygous under random
    # mating (p² + q²). Only such as first-generation hybrids or clones have hardly any.
    if len(first) >= _ENOUGH_GENOTYPES and np.mean(first == second) < _FEWEST_HOMOZYGOTES:
        warn("few_homozygotes", f"only {np.mean(first == second):.1%} of the SNP genotypes are "
             "homozygous, far fewer than random mating would give: the program that wrote the file "
             "may have turned homozygotes into missing genotypes. If so, write the file again: "
             "keeping more missing genotypes with missing_cutoff would not help")  # fmt: skip


def _stated(label: str, titles: Sequence[str], markers: Markers) -> bool | None:
    """What the user or the files say the markers are.

    Args:
        label: Names the data in errors.
        titles: The title lines of the files.
        markers: The marker type the user gave, or "auto". It goes before the files' own tags.

    Returns:
        True for microsatellites, False for SNPs, None if nothing is said.

    Raises:
        ValueError: If `markers` is not a known word, or the files' tags differ.
    """
    choice("markers", markers, ("auto", *TAGS))
    tags = {
        kind
        for title in titles
        for kind, tag in _WRITTEN.items()
        if re.search(tag, title, re.IGNORECASE)
    }
    if markers != "auto":
        if tags - {markers}:
            warn("marker_tag_ignored", f"the file says {TAGS[(tags - {markers}).pop()]}, but "
                 f"markers is {markers!r}, which is used")  # fmt: skip
        return markers == "microsatellites"
    if len(tags) > 1:
        raise ValueError(
            f"{label}: the title lines say both [microsatellites] and [SNPs]: set markers"
        )
    return tags == {"microsatellites"} if tags else None


def _maf(data: GenepopData, maf: float | None) -> float:
    """The filter to use: the one given, or the default for the data's kind of marker.

    Args:
        data: The genotypes.
        maf: The filter asked for, or None.

    Returns:
        The minor-allele frequency filter.

    Raises:
        ValueError: If it is not a frequency a rarer allele can have.
    """
    if maf is not None:
        return check_maf(maf)
    return 0.0 if is_microsat(data) else DEFAULT_SNP_MAF


def check_maf(maf: float) -> float:
    """A minor-allele frequency filter as a plain number.

    Args:
        maf: The filter asked for.

    Returns:
        The filter.

    Raises:
        ValueError: If it is not a frequency a rarer allele can have.
    """
    lowest = number("maf", maf)
    if not 0 <= lowest < 0.5:
        raise ValueError(f"maf must be at least 0 and below 0.5, got {lowest:g}")
    return lowest


def sampling_times(generations: Sequence[int], n_samples: int) -> tuple[int, ...]:
    """The generations samples were taken in, checked.

    Args:
        generations: When each sample was taken.
        n_samples: Samples in the data.

    Returns:
        The same, as plain whole numbers.

    Raises:
        ValueError: If the generations are not whole, increasing, one per sample and at least two,
            or two samples are too far apart.
    """
    generations = several("generations", generations)
    if len(generations) != n_samples:
        raise ValueError(
            f"generations needs one value per sample: got {len(generations)} for {n_samples}"
        )
    if n_samples < 2:
        raise ValueError("generations is for samples taken at different times: give at least two")
    try:
        times = tuple(whole("generations", each, -MAX_GENERATION, MAX_GENERATION)
                      for each in generations)  # fmt: skip
    except ValueError as error:
        raise ValueError(f"generations must be whole numbers from {-MAX_GENERATION} to "
                         f"{MAX_GENERATION}, got {generations}") from error  # fmt: skip
    if min(gaps_between(times)) < 1:
        raise ValueError(f"generations must increase from sample to sample, got {generations}")
    if max(gaps_between(times)) > MAX_GAP:
        raise ValueError(f"samples can be at most {MAX_GAP} generations apart, got generations "
                         f"{generations}")  # fmt: skip
    return times


def gaps_between(generations: Sequence[int]) -> tuple[int, ...]:
    """Generations between consecutive samples.

    Args:
        generations: When each sample was taken.

    Returns:
        One fewer than there are samples; empty for none or one.
    """
    return tuple(later - earlier for earlier, later in pairwise(generations))


def _same_loci(read: list[tuple[str, GenepopData]]) -> GenepopData:
    """Join files into one dataset, matching loci by name.

    Args:
        read: The files by their labels, in time order.

    Returns:
        Every population of every file, with the first file's order of loci.

    Raises:
        ValueError: If a file repeats a locus name, or the files do not have the same loci.
    """
    first_file, first = read[0]
    populations, names = [], []
    for file, data in read:
        if len(read) > 1 and len(set(data.loci)) < len(data.loci):
            raise ValueError(f"{file} repeats locus names, so files can't be matched by locus")
        if set(data.loci) != set(first.loci):
            differ = sorted(set(data.loci) ^ set(first.loci))
            raise ValueError(
                f"{file} and {first_file} have different loci ({len(differ)} are in "
                f"only one of them, such as {differ[0]!r})"
            )
        order = list(range(len(first.loci)))
        if data.loci != first.loci:
            column = {locus: j for j, locus in enumerate(data.loci)}
            order = [column[locus] for locus in first.loci]
        populations += [block[:, order] for block in data.populations]
        names += data.names
    return GenepopData(first.title, first.loci, populations, names)


def filter_dataset(dataset: Dataset, maf: float | None, missing_cutoff: float) -> Dataset:
    """The dataset without individuals that miss too many genotypes.

    Args:
        dataset: The dataset as read.
        maf: Minor-allele frequency filter; None is the default for the kind of marker.
        missing_cutoff: Largest missing fraction kept.

    Returns:
        The dataset, with its filter and the names of those dropped.

    Raises:
        ValueError: If `missing_cutoff` is out of range, no locus passes the filter, or fewer than
            two individuals are left in a sample.
    """
    missing_cutoff = number("missing_cutoff", missing_cutoff)
    if not 0 < missing_cutoff <= 1:
        raise ValueError(f"missing_cutoff must be above 0 and at most 1, got {missing_cutoff:g}")
    data = dataset.data
    for k, block in enumerate(data.populations):
        if len(block) < 2:
            where = f"sample {k + 1} has" if len(data.populations) > 1 else "there is"
            raise ValueError(f"{dataset.label}: {where} only one individual: at least two are "
                             "needed")  # fmt: skip
    maf = _maf(data, maf)
    if not is_microsat(data) and not replace(dataset, maf=maf).seen.any():
        raise ValueError(
            f"{dataset.label}: none of the {len(data.loci)} loci has a minor allele at a "
            f"frequency of {maf} or more"
        )
    try:
        kept, dropped = drop_near_empty(data, maf, missing_cutoff)
    except ValueError as error:
        text = str(error)
        if len(data.populations) == 1:
            text = text.removeprefix("sample 1 ")
        raise ValueError(f"{dataset.label}: {text}") from error
    names = tuple(
        tuple(block[i] for i in out) for block, out in zip(data.names, dropped, strict=True)
    )
    with about(dataset.label, dataset.population):
        for k, out in enumerate(names):
            if out:
                sample = f" of sample {k + 1}" if len(names) > 1 else ""
                people = "individual" if len(out) == 1 else "individuals"
                warn("individuals_dropped", f"left out {len(out)} {people}{sample}, missing over "
                     f"{missing_cutoff:.0%} of their loci: {', '.join(out)}")  # fmt: skip
        for k, (block, people) in enumerate(zip(kept.populations, kept.names, strict=True)):
            _warn_of_unusual(unusual_individuals(block, people), k + 1 if len(names) > 1 else None)
    return replace(dataset, data=kept, maf=maf, dropped=names, missing_cutoff=missing_cutoff)


def _warn_of_unusual(unusual: Sequence[UnusualIndividual], sample: int | None) -> None:
    """Name individuals whose heterozygosity is far from that expected.

    Args:
        unusual: Those found in one sample.
        sample: The sample's number, or None if it is the only one.
    """
    if not unusual:
        return
    each = [
        f"{one.name} ({one.observed:.0%} of genotypes heterozygous, {one.expected:.0%} expected)"
        for one in unusual[:_MOST_NAMED]
    ]
    if len(unusual) > _MOST_NAMED:
        each.append(f"and {len(unusual) - _MOST_NAMED} more")
    where = f" in sample {sample}" if sample else ""
    # No cause is suggested: genotypes alone don't show it.
    warn("unusual_heterozygosity", f"heterozygosity far from that expected{where}: "
         f"{', '.join(each)}. The reason can't be told from the genotypes. These individuals are "
         "kept, but a few of them can change the estimate: compare it with one made without "
         "them")  # fmt: skip
