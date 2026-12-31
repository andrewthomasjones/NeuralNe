"""The design of a real dataset, for training a model on its own terms.

A model is trained per dataset design: the sample sizes (one GENEPOP population per sample),
the number of loci polymorphic in the pooled samples, for microsatellites the number of alleles
of each locus (k_j), and the missing-call rate the training simulations should use (NPE is
trained at the data's own rate).
"""

import csv
import logging
from dataclasses import dataclass
from io import StringIO
from pathlib import Path

import numpy as np

from neuralne.design import SamplingDesign
from neuralne.io.genepop import (
    GenepopData,
    is_microsat,
    read_genepop,
    read_text,
    to_alleles,
    to_counts,
)
from neuralne.simulate.filters import passing_loci
from neuralne.simulate.microsat import allele_profile, polymorphic_loci

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DataDescription:
    """What a model needs to know about a dataset.

    Attributes:
        design: Sample sizes, polymorphic loci, gaps and (microsatellites) allele profile.
        missing_rate: Fraction of missing genotypes at the polymorphic loci, rounded to 0.001.
        loci: Names of the counted loci, in column order (those a model sees).
    """

    design: SamplingDesign
    missing_rate: float
    loci: tuple[str, ...] = ()


def describe(
    data: GenepopData | str | Path, gaps: tuple[int, ...] = (), maf: float = 0.0
) -> DataDescription:
    """Describe a GENEPOP dataset: its populations are the samples, in time order.

    Args:
        data: GENEPOP data or a path to a GENEPOP file.
        gaps: Generations between consecutive populations (temporal data only).
        maf: SNPs only: minimum minor-allele frequency (pooled over the samples, as in the
            simulator and in `NPEEstimator.estimate`), so L counts the loci a model trained
            at this MAF will see. 0 counts every polymorphic locus.

    Returns:
        The description; its missing rate is that of the counted loci.

    Raises:
        ValueError: If no locus passes, the gaps do not match the populations, or a MAF is
            given for microsatellite data (a SNP-only filter, as in the simulator).
    """
    if not isinstance(data, GenepopData):
        data = read_genepop(data)
    if is_microsat(data):
        if maf > 0:
            raise ValueError("a MAF filter is a SNP-only setting; microsatellites take maf=0")
        samples = to_alleles(data)
        keep = polymorphic_loci(samples)
        samples = [s[:, keep] for s in samples]
        alleles = allele_profile(samples)
        missing = sum(int((s[..., 0] == -1).sum()) for s in samples)
    else:
        samples = to_counts(data)
        keep = passing_loci(samples, maf=maf, min_call_rate=0.0)
        samples = [s[:, keep] for s in samples]
        alleles = ()
        missing = sum(int((s == -1).sum()) for s in samples)
    n_loci = int(keep.sum())
    if not n_loci:
        raise ValueError(f"no loci in the data pass the filter (polymorphic, MAF >= {maf:g})")
    if not keep.all():
        logger.info("%d locus/loci not counted in the design (monomorphic%s)",
                    int((~keep).sum()), f" or MAF < {maf:g}" if maf else "")  # fmt: skip
    sizes = tuple(len(s) for s in samples)
    design = SamplingDesign(sizes, n_loci, tuple(gaps), alleles=alleles)
    rate = round(missing / (sum(sizes) * n_loci), 3)
    if missing and not rate:
        logger.warning("%d missing genotype(s) round to a missing rate of 0: the model will be "
                       "trained on complete data", missing)  # fmt: skip
    kind = "microsatellite" if alleles else "SNP"
    logger.info("Data: %s design %s, missing rate %g", kind, design.key(), rate)
    if alleles:
        logger.info("Alleles per locus: %s", ", ".join(map(str, np.asarray(alleles))))
    names = tuple(locus for locus, kept in zip(data.loci, keep, strict=True) if kept)
    return DataDescription(design, rate, names)


def count_chromosomes(map_file: str | Path, loci: list[str]) -> int:
    """The number of chromosomes a dataset's loci lie on, from a linkage map file.

    Linked training uses only the chromosome number (equal 1-Morgan chromosomes);
    the map's positions, if any, are not used.

    Args:
        map_file: Comma- or tab-separated file with a header naming the columns `locus` and
            `chromosome` (other columns are ignored).
        loci: The data's locus names.

    Returns:
        Distinct chromosomes among the data's loci found in the map: all of them, before any
        MAF filter, since the count describes the genome the loci were drawn from.

    Raises:
        ValueError: If the columns are missing or none of the data's loci are in the map.
    """
    import pandas as pd

    # sep=None sniffs comma or tab; dtype=str keeps names such as "01" as written.
    table = pd.read_csv(StringIO(read_text(Path(map_file))), sep=None, engine="python", dtype=str)
    if not {"locus", "chromosome"} <= set(table.columns):
        raise ValueError(f"{map_file} needs a header with columns 'locus' and 'chromosome'")
    chromosome_of = dict(zip(table["locus"], table["chromosome"], strict=True))
    found = [chromosome_of[locus] for locus in loci if locus in chromosome_of]
    if not found:
        raise ValueError(f"none of the data's {len(loci)} loci are in {map_file}")
    if len(found) < len(loci):
        logger.warning("%d of %d loci are not in %s; the chromosome count uses the rest",
                       len(loci) - len(found), len(loci), map_file)  # fmt: skip
    count = len(set(found))
    logger.info("Linkage map %s: %d loci on %d chromosome(s)", map_file, len(found), count)
    return count


def read_map(map_file: str | Path, loci: list[str]) -> tuple[np.ndarray, np.ndarray | None]:
    """Each locus's chromosome and, if the map has them, its position.

    Args:
        map_file: Comma- or tab-separated file with a header naming the columns `locus` and
            `chromosome`, and optionally `position` in cM (other columns are ignored).
        loci: Locus names in the order wanted (e.g. the data's loci kept by the MAF filter).

    Returns:
        (L,) chromosome labels as written in the file (str), and (L,) positions in cM, or
        None if the map has no `position` column.

    Raises:
        ValueError: If the columns are missing, a locus is not in the map or appears twice,
            or a position is missing or negative.
    """
    table = _map_table(map_file)
    absent = [locus for locus in loci if locus not in table.index]
    if absent:
        raise ValueError(
            f"{len(absent)} of {len(loci)} loci are not in {map_file}, or have no chromosome there "
            f"(first: {absent[0]!r})"
        )
    rows = table.loc[loci]
    chromosome = rows["chromosome"].to_numpy(dtype=str)
    position = rows["position"].to_numpy(dtype=float) if "position" in table.columns else None
    logger.info(
        "Linkage map %s: %d loci on %d chromosome(s)%s",
        map_file,
        len(loci),
        len(set(chromosome)),
        " with positions" if position is not None else "",
    )
    return chromosome, position


def map_fields(
    map_file: str | Path,
    data: GenepopData | str | Path,
    gaps: tuple[int, ...] = (),
    maf: float = 0.0,
) -> dict[str, tuple]:
    """`SimulatorConfig` map fields for training on a dataset's own map.

    Args:
        map_file: The linkage map (`read_map`).
        data: GENEPOP data or a path to a GENEPOP file (SNPs).
        gaps: Generations between consecutive populations (temporal data).
        maf: The model's MAF filter: the map must cover the loci passing it.

    Returns:
        The map fields (`linkage.genome_fields`) of the data's counted loci: chromosomes and
        positions if the map has a `position` column, else chromosomes only.

    Raises:
        ValueError: The errors of `describe` and `read_map`.
    """
    from neuralne.simulate.linkage import genome_fields

    description = describe(data, gaps, maf=maf)
    chromosome, position = read_map(map_file, list(description.loci))
    return genome_fields(chromosome, position)


# Individuals missing more than this fraction of their counted loci are flagged before training:
# a few such individuals can badly bias NPE trained on uniform missingness.
NEAR_EMPTY = 0.5


def drop_near_empty(
    data: GenepopData, maf: float = 0.0, threshold: float = NEAR_EMPTY
) -> tuple[GenepopData, list[list[int]]]:
    """The data without individuals missing more than `threshold` of their counted loci.

    The remedy for near-empty individuals: dropping them and training at the reduced sample size
    removes the low bias they cause.

    Args:
        data: GENEPOP data.
        maf: The model's MAF filter: rates are over the loci it counts (SNPs; microsatellites
            use every locus).
        threshold: Largest missing fraction kept; 1 keeps everyone.

    Returns:
        The kept data and, per sample, the 0-based indices of the dropped individuals.

    Raises:
        ValueError: If a sample would keep fewer than 2 individuals.
    """
    if is_microsat(data):
        keep = np.ones(len(data.loci), bool)
    else:
        keep = passing_loci(to_counts(data), maf=maf, min_call_rate=0.0)
    populations, names, dropped = [], [], []
    for k, (block, block_names) in enumerate(zip(data.populations, data.names, strict=True)):
        rates = (block[:, keep, 0] == 0).mean(axis=1)
        kept = rates <= threshold
        if kept.sum() < 2:
            raise ValueError(
                f"sample {k + 1} keeps {int(kept.sum())} individual(s) that miss at most "
                f"{threshold:.0%} of their loci: raise missing_cutoff"
            )
        out = np.flatnonzero(~kept)
        if len(out):
            logger.warning(
                "Sample %d: dropping %d individual(s) missing over %.0f%% of their loci (%s)",
                k + 1, len(out), 100 * threshold,
                ", ".join(f"{block_names[i]} {rates[i]:.0%}" for i in out),
            )  # fmt: skip
        populations.append(block[kept])
        names.append([n for n, ok in zip(block_names, kept, strict=True) if ok])
        dropped.append(out.tolist())
    return GenepopData(data.title, data.loci, populations, names, data.microsat), dropped


def missing_fields(
    data: GenepopData | str | Path, gaps: tuple[int, ...] = (), maf: float = 0.0
) -> dict[str, tuple]:
    """`SimulatorConfig` fields for training on a dataset's own missing-data pattern.

    Fits the logistic missingness model (`simulate.missingness`) to the data's mask over the
    loci a model at this MAF counts, and warns about near-empty individuals.

    Args:
        data: GENEPOP data or a path to a GENEPOP file (SNPs).
        gaps: Generations between consecutive populations (temporal data).
        maf: The model's MAF filter.

    Returns:
        `missing_individuals` (each sample's individual effects) and `missing_loci`.

    Raises:
        ValueError: The errors of `describe`, or microsatellite data (SNP-only setting) or
            data without missing genotypes (nothing to fit).
    """
    from neuralne.simulate.missingness import fit_missingness

    if not isinstance(data, GenepopData):
        data = read_genepop(data)
    if is_microsat(data):
        raise ValueError("a fitted missingness pattern is a SNP-only setting")
    describe(data, gaps, maf=maf)  # validates the design, as training does
    samples = to_counts(data)
    keep = passing_loci(samples, maf=maf, min_call_rate=0.0)
    masks = [s[:, keep] < 0 for s in samples]
    if not any(m.any() for m in masks):
        raise ValueError("the data have no missing genotypes: train without a missing pattern")
    for k, mask in enumerate(masks):
        rates = mask.mean(axis=1)
        empty = np.flatnonzero(rates > NEAR_EMPTY)
        if len(empty):
            logger.warning(
                "Sample %d: %d individual(s) miss over %.0f%% of their loci (%s); NPE is trained "
                "on this pattern, but dropping them works better (`drop_near_empty`)",
                k + 1, len(empty), 100 * NEAR_EMPTY,
                ", ".join(f"#{i + 1} {rates[i]:.0%}" for i in empty),
            )  # fmt: skip
    individuals, loci = fit_missingness(masks)
    logger.info("Fitted the missing-data pattern of %d individuals over %d loci",
                sum(len(m) for m in masks), int(keep.sum()))  # fmt: skip
    return {"missing_individuals": individuals, "missing_loci": loci}


# A longer chromosome means that the positions are most likely in base pairs.
MAX_CHROMOSOME_CM = 1000

# What the map gives as the chromosome of a locus that is not placed: nothing, NA as R writes it, or
# 0 as PLINK does.
NOT_PLACED = ("", "NA", "0")


def _map_table(map_file: str | Path):
    """A linkage map file as a table indexed by locus name (see `read_map` for the format).

    Args:
        map_file: The map file.

    Returns:
        pandas DataFrame indexed by locus, with `chromosome` (str) and, if present, `position`
        (float, cM). Loci that are not placed on a chromosome are left out.

    Raises:
        ValueError: If the file is not a table, the columns are missing, a locus appears twice, a
            position is missing or negative, or a chromosome is longer than `MAX_CHROMOSOME_CM`.
    """
    import pandas as pd

    # As in count_chromosomes: comma or tab, names kept as written, but for spaces around them.
    text = StringIO(read_text(Path(map_file)))
    try:
        table = pd.read_csv(text, sep=None, engine="python", dtype=str, keep_default_na=False)
    except (csv.Error, ValueError) as error:
        raise ValueError(f"{map_file} can't be read as a linkage map ({error})") from error
    # A line can end early, which leaves the rest of it missing rather than empty.
    table = table.fillna("").rename(columns=str.strip).apply(lambda column: column.str.strip())
    table = table[(table != "").any(axis=1)]  # a spreadsheet can leave rows of commas alone
    if not {"locus", "chromosome"} <= set(table.columns):
        raise ValueError(f"{map_file} needs a header with columns 'locus' and 'chromosome'")
    if table["locus"].duplicated().any():
        repeated = table["locus"][table["locus"].duplicated()].iloc[0]
        raise ValueError(f"{map_file} lists locus {repeated!r} more than once")
    table = table[~table["chromosome"].isin(NOT_PLACED)]
    if "position" in table.columns:
        table = table.assign(position=pd.to_numeric(table["position"], errors="coerce"))
        if table["position"].isna().any() or (table["position"] < 0).any():
            raise ValueError(f"{map_file}: every position must be a number >= 0 (cM)")
        if (table["position"] > MAX_CHROMOSOME_CM).any():
            raise ValueError(
                f"{map_file} has a position of {table['position'].max():.10g}: positions "
                f"must be in cM, at most {MAX_CHROMOSOME_CM}, not in base pairs"
            )
    return table.set_index("locus")


def locus_arrays(map_file: str | Path, loci: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Each column's map entry, for `NPEEstimator.estimate` (`map_input` models).

    Unlike `read_map`, loci absent from the map are allowed here (marked -1): the estimator
    drops monomorphic and filtered loci first and refuses only kept loci that are absent.

    Args:
        map_file: The linkage map (`read_map` format).
        loci: The data's locus names, in column order.

    Returns:
        (L,) chromosome index (labels in sorted order; -1 = not on the map) and (L,) position
        in Morgans (-1 = absent or no `position` column).

    Raises:
        ValueError: As `read_map` for a malformed map.
    """
    table = _map_table(map_file)
    labels = sorted(table["chromosome"].unique())
    index = {label: i for i, label in enumerate(labels)}
    rows = table.reindex(loci)
    chromosome = np.array([index.get(c, -1) for c in rows["chromosome"]], dtype=np.int64)
    if "position" in table.columns:
        position = (rows["position"].fillna(-100) / 100).to_numpy(dtype=np.float64)
    else:
        position = np.full(len(loci), -1.0)
    logger.info("Linkage map %s: %d of %d loci found", map_file, int((chromosome >= 0).sum()),
                len(loci))  # fmt: skip
    return chromosome, position
