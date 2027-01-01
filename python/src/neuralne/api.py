"""The public functions: estimate Ne, train a model, check data against it, and simulate."""

import logging
import math
import multiprocessing
import os
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Literal, TypeVar

import numpy as np
import pandas as pd
import torch

from neuralne.cache import current_cache, remove_outdated
from neuralne.checks import as_path, choice, number, several, whole
from neuralne.datacheck import prior_predictive_check
from neuralne.datasets import (
    DEFAULT_SNP_MAF,
    Dataset,
    Markers,
    check_maf,
    filter_dataset,
    gaps_between,
    load_datasets,
    read_datasets,
    read_whole,
    sampling_times,
)
from neuralne.design import SamplingDesign
from neuralne.estimators import NPEEstimator
from neuralne.estimators.npe import sizes_in_range
from neuralne.events import Listener, Progress, WorkerStoppedError, about, listening, warn
from neuralne.io import from_alleles, from_counts, is_microsat
from neuralne.io.describe import describe, locus_arrays
from neuralne.results import (
    NeEstimate,
    NeInterval,
    NeModel,
    PopSamples,
    SimulatedPop,
    outside_prior,
    posterior_quantiles,
    separated_peaks,
)
from neuralne.reuse import describe_request, find_model, load_network, save_request
from neuralne.settings import (
    MAX_NE,
    MIN_NE,
    Linkage,
    ModelPlan,
    ModelSettings,
    RunSettings,
    Sampling,
    TrainingOptions,
    check_computer,
    check_seed,
    linkage_fields,
    plan_model,
)
from neuralne.simulate import LogUniformPrior, SimulatorConfig, simulate_dataset
from neuralne.train import CoreBudget
from neuralne.train.fit import fit_design

logger = logging.getLogger(__name__)

Files = str | Path | Sequence[str | Path]
Model = NeModel | str | Path
T = TypeVar("T")

# Reasons to stop training that are limits the user set, not a finished model.
CUT_SHORT = ("max_time", "max_steps")
CHECK_DATASETS = 200  # in estimate_ne; the default of check_data, which says it as a number
CHECK_THREADS = 2  # PyTorch's, in check_data, which has no `cores`: CRAN allows two in its checks

# A mixture of normals always has some probability beyond the prior's limits. From this share in
# the percentage given it is worth a warning.
VISIBLE_TAIL = 0.01


# FIXME_AI
def estimate_ne(
    files: Files,
    *,
    generations: Sequence[int] | None = None,
    markers: Markers = "auto",
    ci: float | Sequence[float] = 0.95,
    sampling: Sampling = "unknown",
    missing_cutoff: float = 0.5,
    missing_range: tuple[float, float] | None = None,
    linkage: Linkage = "unlinked",
    prior: tuple[float, float] = (10, 2000),
    maf: float | None = None,
    min_sample_size: int | Literal["exact"] = "exact",
    max_sims: int | Literal["auto"] | None = "auto",
    founders: str | None = None,
    max_time: float | None = 3600,
    cores: int = 2,
    seed: int = 0,
    training: TrainingOptions | None = None,
    cache: bool = True,
    cache_dir: str | Path | None = None,
    model: Model | Sequence[Model] | None = None,
    check: bool = False,
    progress: Listener | None = None,
) -> list[NeEstimate]:
    """Estimate effective population size (Ne) from genepop files.

    **AI-written draft, awaiting review.**

    A model is trained on simulations that match the data's sample sizes, loci and missing
    genotypes, then gives a posterior for Ne. Training can take up to `max_time` for each
    population. A model already trained with the same settings is used again.

    The posterior is not cut off at the limits of `prior`: a warning says when a visible part of
    it lies outside them, or when it has more than one peak.

    Args:
        files: One genepop file or several.
        generations: For samples taken over time: when each was taken, in whole generations, in
            the order of the files and the populations in them. Convert from years yourself.
            Without it, every population is estimated separately.
        markers: What the loci are: "microsatellites", "snps", or "auto". "auto" goes by a tag in
            the file's title line, "[microsatellites]" or "[SNPs]", and without one by the
            alleles, if they are clear: SNPs if no locus has more than two and the codes are 1 to
            4, microsatellites if at least half the loci have more than two and the codes go above
            4. Anything else is an error that asks you to say which they are.
        ci: Level of the credible interval, or several levels.
        sampling: How samples over time were taken. "I": those sampled could be among the
            parents of the next generation. "II": they could not. Choose one of these if you can.
            "unknown" uses a model that does not look for relatives between samples, since only
            under "I" can they be parents and offspring. It still takes the change in allele
            frequencies to be that of "II". If the samples were "I", that change is smaller, and
            Ne may come out too high, most of all when the samples are only one to three
            generations apart.
        missing_cutoff: Leave out individuals missing more than this fraction of their loci.
        missing_range: Lowest and highest rate of missing genotypes to train over. By default the
            model is trained at the data's own rate.
        linkage: "unlinked", the number of chromosomes, a (low, high) range for that number, or a
            linkage map: a comma- or tab-separated file with columns `locus`, `chromosome` and, if
            known, `position` in cM, at most 1000. The map must have every locus in the data, and
            the model then uses where each one lies. A locus with no chromosome, or chromosome
            `NA` or 0, counts as not in the map. Without positions, only which loci share a
            chromosome counts, and each chromosome is taken to be 100 cM long.
        prior: Smallest and largest population size to simulate, from 2 to 100000. The posterior
            of Ne is not cut off there, but is less reliable outside it, and a warning says when
            1 % or more of the posterior lies beyond either limit. The Ne of a simulated population
            varies a little around its size, so set the limits well beyond the values you think
            likely. A larger upper limit takes more time and memory.
        maf: Leave out loci with a rarer allele below this frequency: by default 0.05 for SNPs,
            and no filter for microsatellites.
        min_sample_size: Smallest sample size the model should also cover, or "exact" to train
            for the data's own sizes only.
        max_sims: Most datasets to simulate for training, None for no limit, or "auto".
        founders: Allele frequencies of the simulated founders: "independent", or "coalescent"
            for linked loci. Chosen to suit `linkage` by default.
        max_time: Longest training time in seconds, or None for no limit. Some datasets are
            simulated before training starts, which takes extra time: those that test the model
            (`n_validation` and `n_calibration` in `training`) and, for microsatellites and linked
            loci while `max_sims` is "auto", a fixed set that it learns from.
        cores: Processor cores to use.
        seed: Seed of the simulations and the network, a whole number from 0 to 2147483647.
        training: Other training options.
        cache: Use a model already trained with these settings, if one suits the data. A model
            trained with `min_sample_size` also suits smaller samples, down to that size, in
            later calls that give the same `min_sample_size`. False trains again.
        cache_dir: Folder for models and simulations. By default the user's cache folder.
        model: Models from `train_ne_model`, or their folders, to use in place of training: one
            for everything, or one for each estimate. Settings that describe training are then
            checked, but not used, except that a model trained on a linkage map needs the same map
            as `linkage`.
        check: Compare the data with simulations too, as `check_data` does, before any training.
            The table is each estimate's `checks`. It takes from a second to a few minutes, more
            with more loci. If `model` is given, the simulations have that model's settings.
        progress: A function to call with a `Progress` as simulation and training go on.

    Returns:
        One estimate over time if `generations` is given, else one for each population.

    Raises:
        FileNotFoundError: If there is no such file, or no model in a folder given as `model`.
        ValueError: If the data or a setting can't be used; the message says why.
        OSError: If a file can't be read or written, or the temporary folder can't be used.
        RuntimeError: If no data like these can be simulated with these settings, or a process
            that simulates them stops.
    """
    _refuse_in_worker()
    levels = _levels(ci)
    # Checked even if a model is given: a mistake in a setting that is ignored is still a mistake.
    settings = ModelSettings(
        sampling, missing_range, linkage, prior, min_sample_size, max_sims, founders
    )
    run = RunSettings(training, max_time, cores, seed, cache, cache_dir)
    if not isinstance(check, bool):
        raise ValueError(f"check must be True or False, got {check!r}")
    with listening(progress), _threads(run.cores):
        if model is not None:
            if maf is not None:
                check_maf(maf)
            ready = _matched(model, files, generations, markers, missing_cutoff, settings.linkage)
            planned = [_as_trained(*each) for each in ready] if check else None
            tables = _check_each(planned, run.seed, progress) if planned else [None] * len(ready)
            estimates = _estimate_with(ready, levels, settings.linkage)
        else:
            datasets = load_datasets(files, generations, maf, missing_cutoff, markers)
            plans = [plan_model(dataset, settings, run.options) for dataset in datasets]
            planned = [Simulations(dataset, plan.design, plan.prior, plan.simulator)
                       for dataset, plan in zip(datasets, plans, strict=True)]  # fmt: skip
            tables = _check_each(planned, run.seed, progress) if check else [None] * len(plans)
            estimates = _train_each(
                datasets,
                plans,
                run,
                lambda dataset, model: _estimate(dataset, model, levels, settings.linkage),
            )
    return [replace(each, checks=table) for each, table in zip(estimates, tables, strict=True)]


# FIXME_AI
def train_ne_model(
    files: Files,
    *,
    generations: Sequence[int] | None = None,
    markers: Markers = "auto",
    sampling: Sampling = "unknown",
    missing_cutoff: float = 0.5,
    missing_range: tuple[float, float] | None = None,
    linkage: Linkage = "unlinked",
    prior: tuple[float, float] = (10, 2000),
    maf: float | None = None,
    min_sample_size: int | Literal["exact"] = "exact",
    max_sims: int | Literal["auto"] | None = "auto",
    founders: str | None = None,
    max_time: float | None = 3600,
    cores: int = 2,
    seed: int = 0,
    training: TrainingOptions | None = None,
    cache: bool = True,
    cache_dir: str | Path | None = None,
    progress: Listener | None = None,
) -> list[NeModel]:
    """Train the model that `estimate_ne` would use, without estimating.

    **AI-written draft, awaiting review.**

    Args:
        files: One genepop file or several.
        generations: As for `estimate_ne`.
        markers: As for `estimate_ne`.
        sampling: As for `estimate_ne`.
        missing_cutoff: As for `estimate_ne`.
        missing_range: As for `estimate_ne`.
        linkage: As for `estimate_ne`.
        prior: As for `estimate_ne`.
        maf: As for `estimate_ne`.
        min_sample_size: As for `estimate_ne`.
        max_sims: As for `estimate_ne`.
        founders: As for `estimate_ne`.
        max_time: As for `estimate_ne`.
        cores: As for `estimate_ne`.
        seed: As for `estimate_ne`.
        training: As for `estimate_ne`.
        cache: As for `estimate_ne`.
        cache_dir: As for `estimate_ne`.
        progress: As for `estimate_ne`.

    Returns:
        One model if `generations` is given, else one for each population.

    Raises:
        FileNotFoundError: If there is no such file.
        ValueError: If the data or a setting can't be used; the message says why.
        OSError: If a file can't be read or written, or the temporary folder can't be used.
        RuntimeError: If no data like these can be simulated with these settings, or a process
            that simulates them stops.
    """
    _refuse_in_worker()
    settings = ModelSettings(
        sampling, missing_range, linkage, prior, min_sample_size, max_sims, founders
    )
    run = RunSettings(training, max_time, cores, seed, cache, cache_dir)
    with listening(progress), _threads(run.cores):
        datasets = load_datasets(files, generations, maf, missing_cutoff, markers)
        plans = [plan_model(dataset, settings, run.options) for dataset in datasets]
        return _train_each(datasets, plans, run, lambda _, model: model)


# FIXME_AI
def check_data(
    files: Files,
    *,
    generations: Sequence[int] | None = None,
    markers: Markers = "auto",
    sampling: Sampling = "unknown",
    missing_cutoff: float = 0.5,
    missing_range: tuple[float, float] | None = None,
    linkage: Linkage = "unlinked",
    prior: tuple[float, float] = (10, 2000),
    maf: float | None = None,
    founders: str | None = None,
    n: int = 200,
    seed: int = 0,
) -> pd.DataFrame:
    """Compare the data with the simulations a model would be trained on.

    **AI-written draft, awaiting review.**

    An estimate is only as good as the match between data and simulations. This needs no
    training. Several statistics are compared, so one or two outside the range are common even
    when nothing is wrong.

    Args:
        files: One genepop file or several.
        generations: As for `estimate_ne`.
        markers: As for `estimate_ne`.
        sampling: As for `estimate_ne`.
        missing_cutoff: As for `estimate_ne`.
        missing_range: As for `estimate_ne`.
        linkage: As for `estimate_ne`.
        prior: As for `estimate_ne`.
        maf: As for `estimate_ne`.
        founders: As for `estimate_ne`.
        n: Datasets to simulate.
        seed: Seed of the simulations, a whole number from 0 to 2147483647.

    Returns:
        A row for each statistic of each dataset: the dataset, the population's number in its file
        (from 1; None for samples over time), the statistic and its value, the fraction of
        simulations below it (`fraction_below`, ties counting half), their 1, 5, 50, 95 and 99 %
        quantiles (`q01` to `q99`), and whether it falls outside them. With two or more samples,
        the number of the sample, or of the two compared, follows a statistic's name, as in
        `he[1]` and `fb[1-2]`; a single sample's statistics have no number:

        - `he`, `ho`: expected and observed heterozygosity; `fis`: 1 - ho / he
        - `missing`: share of genotypes missing
        - `maf`: mean frequency of the rarer allele (SNPs)
        - `r2`: linkage disequilibrium between loci (SNPs)
        - `het_only`: share of loci whose rarer allele is oddly never homozygous (SNPs)
        - `alleles`: alleles per locus (microsatellites)
        - `fb`: change in allele frequencies between samples (SNPs)
        - `kin`: closest relationship to the earlier sample, on average (SNPs)

    Raises:
        FileNotFoundError: If there is no such file.
        ValueError: If the data or a setting can't be used; the message says why.
        RuntimeError: If no data like these can be simulated with these settings.
    """
    seed, n = check_seed(seed), whole("n", n, 1)
    settings = ModelSettings(sampling, missing_range, linkage, prior, founders=founders)
    tables = []
    with listening(), _threads(CHECK_THREADS):
        for dataset in load_datasets(files, generations, maf, missing_cutoff, markers):
            plan = plan_model(dataset, settings)
            table = _check(Simulations(dataset, plan.design, plan.prior, plan.simulator), n, seed)
            table.insert(0, "dataset", dataset.label)
            # As objects, so that a missing number is None and the others stay whole.
            table.insert(
                1, "population", pd.Series([dataset.population] * len(table), dtype=object)
            )
            tables.append(table)
    return pd.concat(tables, ignore_index=True)


@dataclass(frozen=True)
class Simulations:
    """A dataset, and what is simulated to compare it with.

    Attributes:
        dataset: The dataset.
        design: Its sample sizes, loci and sampling times.
        prior: The prior of Ne.
        simulator: Settings of the simulator.
    """

    dataset: Dataset
    design: SamplingDesign
    prior: LogUniformPrior
    simulator: SimulatorConfig


def _as_trained(dataset: Dataset, model: NeModel) -> Simulations:
    """A dataset with the simulations that a model learned from.

    The missing rate is the model's too: whether it suits the data is part of the question.

    Args:
        dataset: The dataset, filtered as the model's simulations were.
        model: The model.

    Returns:
        What to compare.

    Raises:
        ValueError: If this version of the package can't use the model, or can't simulate as it
            was trained.
    """
    load_network(model.directory)  # a model that is no use is refused before the simulations
    recorded = model.meta["simulator"]
    if unknown := recorded.keys() - {field.name for field in fields(SimulatorConfig)}:
        raise ValueError(f"the model in {model.directory} was trained with settings that this "
                         f"version of the package doesn't have ({', '.join(sorted(unknown))}): "
                         "update it, or estimate without the check")  # fmt: skip
    design = describe(dataset.data, dataset.gaps, maf=dataset.maf).design
    prior = LogUniformPrior(**model.meta["prior"])
    return Simulations(dataset, design, prior, SimulatorConfig(**recorded))


def _check(what: Simulations, n: int, seed: int) -> pd.DataFrame:
    """Compare one dataset with simulations.

    Args:
        what: The dataset, and what to simulate.
        n: Datasets to simulate.
        seed: Seed of the simulations.

    Returns:
        A row for each statistic, as `check_data` describes.
    """
    dataset = what.dataset
    samples = [sample[:, dataset.seen] for sample in dataset.samples]
    # Of the data's own sizes, even for a model that also covers smaller samples.
    simulator = replace(what.simulator, min_sample_size=0)
    with about(dataset.label, dataset.population):
        table = prior_predictive_check(samples, what.design, what.prior, simulator, n=n, seed=seed)
    return table.rename(columns={"percentile": "fraction_below"})  # a percentile is out of 100


def _check_each(
    each: Sequence[Simulations], seed: int, progress: Listener | None
) -> list[pd.DataFrame]:
    """Compare each dataset with simulations, for `estimate_ne`.

    Args:
        each: The datasets, and what to simulate for them.
        seed: Seed of the simulations.
        progress: Called as each starts, or None.

    Returns:
        A table for each dataset.
    """
    tables = []
    for i, what in enumerate(each, start=1):
        dataset = what.dataset
        if progress:
            progress(Progress(dataset.label, "checking", 0, population=dataset.population,
                              number=i, count=len(each)))  # fmt: skip
        tables.append(_check(what, CHECK_DATASETS, seed))
    return tables


# FIXME_AI
def read_genepop(path: str | Path, *, markers: Markers = "auto") -> PopSamples:
    """Read a genepop file, with every individual and locus.

    **AI-written draft, awaiting review.**

    Args:
        path: The file.
        markers: As for `estimate_ne`.

    Returns:
        The genotypes, one sample for each population in the file.

    Raises:
        FileNotFoundError: If there is no such file.
        ValueError: If it is not a genepop file, or it isn't clear whether the loci are SNPs.
    """
    with listening():
        data = read_whole(as_path("path", path), markers)
    return PopSamples(
        genotypes=tuple(data.populations),
        individuals=tuple(tuple(names) for names in data.names),
        loci=tuple(data.loci),
        markers="microsatellites" if data.microsat else "snps",
        path=as_path("path", path),
    )


# FIXME_AI
def simulate_pop(
    ne: float,
    sample_size: int | Sequence[int],
    n_loci: int,
    *,
    generations: Sequence[int] | None = None,
    sampling: Literal["I", "II"] = "I",
    markers: Literal["snps", "microsatellites"] = "snps",
    missing_rate: float = 0.0,
    linkage: Linkage = "unlinked",
    maf: float | None = None,
    seed: int = 0,
    progress: Listener | None = None,
) -> SimulatedPop:
    """Simulate samples from a population of known size, to try things on.

    **AI-written draft, awaiting review.**

    Args:
        ne: Population size to simulate, from 2 to 100000. Half are female and half male, so it is
            rounded to the nearest even number, and an odd number up. The realized Ne varies a
            little around it.
        sample_size: Individuals sampled, or one number for each sample over time.
        n_loci: Loci, all of them variable in the sample.
        generations: When each sample is taken, in whole generations, for samples over time.
        sampling: "I" if those sampled can be among the next generation's parents, "II" if not.
        markers: What to simulate: "snps", or "microsatellites", whose number of alleles is left
            to chance.
        missing_rate: Chance that a genotype is missing. A SNP missing in more than half of a
            sample is replaced by another, so with high rates the simulated data miss somewhat
            less than this.
        linkage: "unlinked", the number of chromosomes, or a (low, high) range to draw it from.
        maf: Lowest frequency of a locus's rarer allele: by default 0.05 for SNPs.
        seed: Seed of the simulation, a whole number from 0 to 2147483647.
        progress: A function to call with a `Progress` when the simulation starts.

    Returns:
        The samples and the realized Ne. `write_genepop()` writes them to a genepop file.

    Raises:
        ValueError: If a setting can't be used; the message says why.
        RuntimeError: If no such data can be simulated, such as too few loci left by `maf`.
    """
    seed = check_seed(seed)
    choice("markers", markers, ("snps", "microsatellites"))
    choice("sampling", sampling, ("I", "II"))
    ne = number("ne", ne)
    if not MIN_NE <= ne <= MAX_NE:
        raise ValueError(f"ne must be from {MIN_NE} to {MAX_NE}, got {ne:g}")
    n_loci = whole("n_loci", n_loci, 2)
    sizes = tuple(whole("sample_size", size, 2) for size in several("sample_size", sample_size))
    missing_rate = number("missing_rate", missing_rate)
    if not 0 <= missing_rate < 1:
        raise ValueError(f"missing_rate must be at least 0 and below 1, got {missing_rate:g}")
    if generations is None and len(sizes) > 1:
        raise ValueError("several sample sizes are samples over time: give their generations")
    times = () if generations is None else sampling_times(generations, len(sizes))
    # The numbers of alleles only say that these are microsatellites: the simulator draws its own.
    alleles = (2,) * n_loci if markers == "microsatellites" else ()
    design = SamplingDesign(sizes, n_loci, gaps_between(times), alleles)
    if linkage != "unlinked" and isinstance(linkage, str | os.PathLike):
        raise ValueError("a simulation has no loci to look up in a map: give linkage as a number")
    linked = linkage_fields(linkage, [])
    if linked and design.is_microsat:
        raise ValueError("linkage is for SNPs: microsatellites are simulated unlinked")
    config = SimulatorConfig(
        maf=check_maf(maf) if maf is not None else 0.0 if design.is_microsat else DEFAULT_SNP_MAF,
        missing_rate=missing_rate,
        founders="coalescent" if linked else "independent",
        sampling_plan=sampling,
        **linked,
    )
    with listening(progress):
        if progress:
            progress(Progress("simulated population", "simulating", 0))
        # The simulator itself would round an odd size to a multiple of four.
        size = 2 * math.floor(ne / 2 + 0.5)
        dataset = simulate_dataset(design, size, np.random.default_rng(seed), config)
    data = from_alleles(dataset.alleles) if dataset.alleles else from_counts(dataset.samples)
    return SimulatedPop(
        genotypes=tuple(data.populations),
        individuals=tuple(tuple(names) for names in data.names),
        loci=tuple(data.loci),
        markers=markers,
        generations=times,
        ne=ne,
        realized_ne=dataset.ne,
    )


def _refuse_in_worker() -> None:
    """Refuse to start in a process that another one is starting.

    Raises:
        RuntimeError: If a script is being read again by the first process it started itself.
    """
    if getattr(multiprocessing.current_process(), "_inheriting", False):
        raise RuntimeError(
            "training starts other processes, and each reads your script first. Put the calls in "
            'it under `if __name__ == "__main__":`, so that only the script itself runs them'
        )


@contextmanager
def _threads(cores: int) -> Iterator[None]:
    """Keep PyTorch to some of the cores in this block, and leave it as it was.

    Args:
        cores: Processor cores to use.

    Yields:
        Nothing.
    """
    before = torch.get_num_threads()
    torch.set_num_threads(cores)
    try:
        yield
    finally:
        torch.set_num_threads(before)


def _matched(
    model: Model | Sequence[Model],
    files: Files,
    generations: Sequence[int] | None,
    markers: Markers,
    missing_cutoff: float,
    linkage: Linkage,
) -> list[tuple[Dataset, NeModel]]:
    """Read data for models already trained, and check that they suit them.

    Args:
        model: One model or folder, or one for each dataset.
        files: Genepop files.
        generations: When each sample was taken, or None.
        markers: What the loci are, or "auto".
        missing_cutoff: Largest missing fraction kept.
        linkage: What is said about linkage, for models trained on a map.

    Returns:
        Each dataset with its model.
    """
    datasets = read_datasets(files, generations, markers)
    ready = []
    for dataset, trained in zip(datasets, _given(model, len(datasets)), strict=True):
        _same_markers(dataset, trained)
        # The data must be filtered as the model's simulations were.
        kept = filter_dataset(dataset, trained.meta["simulator"]["maf"], missing_cutoff)
        _same_design(kept, trained)
        _same_map(kept, trained, linkage)
        ready.append((kept, trained))
    return ready


def _estimate_with(
    ready: Sequence[tuple[Dataset, NeModel]], levels: tuple[float, ...], linkage: Linkage
) -> list[NeEstimate]:
    """Estimate Ne with models already trained.

    Args:
        ready: Each dataset with its model.
        levels: Interval levels.
        linkage: What is said about linkage, for models trained on a map.

    Returns:
        One estimate for each dataset.
    """
    out = []
    for dataset, trained in ready:
        with about(dataset.label, dataset.population):
            _warn_if_cut_short(trained)
            out.append(_estimate(dataset, trained, levels, linkage))
    return out


def _same_markers(dataset: Dataset, model: NeModel) -> None:
    """Refuse a model trained on the other type of marker.

    Args:
        dataset: The data, their marker type settled.
        model: The model given for them.

    Raises:
        ValueError: If the types differ.
    """
    kinds = {True: "microsatellites", False: "SNPs"}
    data, trained = is_microsat(dataset.data), bool(model.meta["design"].get("alleles"))
    if data != trained:
        raise ValueError(
            f"{dataset.label}: the loci are taken to be {kinds[data]}, but the model was trained "
            f"on {kinds[trained]}: use another model or, if the loci are {kinds[trained]}, set "
            "markers"
        )


def _same_design(dataset: Dataset, model: NeModel) -> None:
    """Refuse a model trained for other sample sizes, loci or sampling times.

    Args:
        dataset: The data, filtered as the model's simulations were.
        model: The model given for them.

    Raises:
        ValueError: If the model does not take these data.
    """
    trained = model.meta["design"]
    with about(dataset.label, dataset.population):
        data = describe(dataset.data, dataset.gaps, maf=dataset.maf).design
        low = model.meta["simulator"]["min_sample_size"]
        wrong = []
        if not sizes_in_range(data.sample_sizes, trained["sample_sizes"], low):
            smallest = f", or down to {low}" if low else ""
            wrong.append(f"samples of {_listed(trained['sample_sizes'])} individuals{smallest}, "
                         f"not {_listed(data.sample_sizes)}")  # fmt: skip
        if data.n_loci != trained["n_loci"]:
            wrong.append(f"{trained['n_loci']} variable loci, not {data.n_loci}")
        if len(data.gaps) == len(trained["gaps"]) and list(data.gaps) != list(trained["gaps"]):
            wrong.append(f"samples {_listed(trained['gaps'])} generations apart, "
                         f"not {_listed(data.gaps)}")  # fmt: skip
        if wrong:
            raise ValueError(f"{dataset.label}: the model was trained for {'; '.join(wrong)}: "
                             "train a model for these data")  # fmt: skip
        pairs = zip(data.alleles, trained["alleles"], strict=True)
        if fewer := sum(k < expected for k, expected in pairs):
            warn("fewer_alleles", f"{fewer} of {data.n_loci} loci have fewer alleles than the "
                 "model was trained for: if it was trained for other loci, train a model for "
                 "these data")  # fmt: skip


def _same_map(dataset: Dataset, model: NeModel, linkage: Linkage) -> None:
    """Refuse a model trained on a linkage map if the data's own is another, or not given.

    Args:
        dataset: The data, filtered as the model's simulations were.
        model: The model given for them.
        linkage: What is said about linkage.

    Raises:
        ValueError: If the maps differ, there is none, or it lacks a locus.
    """
    if not model.uses_map:
        return
    if not isinstance(linkage, Path):
        raise ValueError(f"{dataset.label}: the model was trained on a linkage map: give the map "
                         "of these data as linkage")  # fmt: skip
    simulator = model.meta["simulator"]
    given = linkage_fields(linkage, dataset.data.loci, dataset.seen)
    if any(list(value) != simulator[name] for name, value in given.items()):
        raise ValueError(f"{dataset.label}: the model was trained on another linkage map than "
                         f"{linkage}: train a model for these data")  # fmt: skip


def _listed(numbers: Sequence[int]) -> str:
    """Numbers as they are written in a sentence.

    Args:
        numbers: One or more.

    Returns:
        Such as "20" or "20, 25 and 30".
    """
    *first, last = map(str, numbers)
    return f"{', '.join(first)} and {last}" if first else last


def _given(model: Model | Sequence[Model], n: int) -> list[NeModel]:
    """The models to use, one for each dataset.

    Args:
        model: One model or folder, or several.
        n: Datasets.

    Returns:
        As many models as datasets.

    Raises:
        ValueError: If there are several models, but not one for each dataset.
    """
    given = several("model", model)
    if wrong := [each for each in given if not isinstance(each, NeModel | str | os.PathLike)]:
        raise ValueError(f"model must be from train_ne_model, or its folder, got {wrong[0]!r}")
    loaded = [each if isinstance(each, NeModel) else NeModel.load(each) for each in given]
    if len(loaded) == 1:
        return loaded * n
    if len(loaded) != n:
        raise ValueError(f"give one model, or one for each estimate: got {len(loaded)} for {n}")
    return loaded


def _levels(ci: float | Sequence[float]) -> tuple[float, ...]:
    """The interval levels asked for.

    Args:
        ci: One level or several.

    Returns:
        The levels.

    Raises:
        ValueError: If a level is not between 0 and 1, or is given twice.
    """
    levels = tuple(number("ci", level) for level in several("ci", ci))
    if not levels or not all(0 < level < 1 for level in levels):
        raise ValueError(f"ci must be between 0 and 1, such as 0.95, got {ci}")
    if len(set(levels)) < len(levels):
        raise ValueError(f"ci has the same level twice: {ci}")
    return levels


def _train_each(
    datasets: Sequence[Dataset],
    plans: Sequence[ModelPlan],
    run: RunSettings,
    use: Callable[[Dataset, NeModel], T],
) -> list[T]:
    """Train a model for each dataset, and use it.

    Args:
        datasets: The datasets.
        plans: The model to train for each. All are made before any training, so that a mistake in
            the last file shows up at once.
        run: How to train, and where models are kept.
        use: What to do with a dataset and its model, before the next one is trained.

    Returns:
        What `use` gives, for each dataset.
    """
    out = []
    for i, (dataset, plan) in enumerate(zip(datasets, plans, strict=True), start=1):
        with about(dataset.label, dataset.population, (i, len(datasets))):
            out.append(use(dataset, _train(dataset, plan, run)))
    return out


def _train(
    dataset: Dataset,
    plan: ModelPlan,
    run: RunSettings,
) -> NeModel:
    """Train the planned model, or find it already trained.

    Args:
        dataset: The dataset, for messages.
        plan: The model to train.
        run: How to train, and where models are kept.

    Returns:
        The model.

    Raises:
        WorkerStoppedError: If a process that simulates data stops.
    """
    options, root = run.options, run.cache_dir
    request = describe_request(plan, options, run.max_time, run.seed)
    remove_outdated(root)
    if run.cache and (found := find_model(root, request)):
        logger.info("%s: using the model already trained in %s", dataset.label, found.directory)
        _warn_if_cut_short(found)
        return found
    check_computer(options, run.cores)
    kept = current_cache(root)
    home = kept / "models" / plan.key(options, run.seed)
    logger.info("%s: training a model", dataset.label)
    try:
        fit = fit_design(
            plan.design,
            plan.network,
            options.train_config(run.max_time, run.seed),
            home,
            seed=run.seed,
            batch_size=options.batch_size,
            n_validation=options.n_validation,
            n_calibration=options.n_calibration,
            prior=plan.prior,
            simulator=plan.simulator,
            budget=CoreBudget.auto(run.cores),
            pool=plan.pool,
            pool_dir=kept / "simulations",
            augment=options.augment,
            checkpoint_dir=kept / "checkpoints" if options.resume else None,
            simulation_cap=plan.simulation_cap,
        )
    except RuntimeError as error:
        if not str(error).startswith("DataLoader worker"):
            raise
        raise WorkerStoppedError(
            "a process that simulates data stopped. If the messages above don't say why, the "
            "computer may have too little memory for these settings"
        ) from error
    save_request(home, request)
    trained = NeModel.load(fit.directory, reused=False)
    _warn_if_cut_short(trained)
    return trained


def _warn_if_cut_short(model: NeModel) -> None:
    """Warn if a limit stopped a model's training before it had finished by itself.

    Args:
        model: The model.
    """
    if model.stop_reason in CUT_SHORT:
        warn("training_cut_short", f"training reached {model.stop_reason} before its loss "
             "levelled off: allowing more may make the estimate more precise")  # fmt: skip


def _warn_if_outside_prior(shares: tuple[float, float], prior: tuple[float, float]) -> None:
    """Warn if a visible part of the posterior lies beyond the prior's limits.

    Args:
        shares: The probability below the lower limit, and above the upper one.
        prior: Smallest and largest Ne.
    """
    below, above = (share >= VISIBLE_TAIL for share in shares)
    low, high = prior
    outside, wider, final = [], [], []
    if below:
        outside.append(f"{shares[0]:.1%} below {low:g}")
        if low > MIN_NE:
            wider.append(f"starts below {low:g}")
        else:
            final.append(f"{MIN_NE} is the smallest Ne there can be")
    if above:
        outside.append(f"{shares[1]:.1%} above {high:g}")
        if high < MAX_NE:
            wider.append(f"ends above {high:g}")
        else:
            final.append(f"{MAX_NE} is the largest Ne that can be simulated")
    if not outside:
        return
    advice = [f"consider running it again with a prior that {' and '.join(wider)}"] if wider else []
    warn("posterior_outside_prior", "part of the posterior lies outside the prior's limits "
         f"({' and '.join(outside)}): {'; '.join(advice + final)}")  # fmt: skip


# FIXME_AI
def _warn_if_not_unimodal(posterior: dict[str, list[float]]) -> None:
    """Warn if the posterior's highest-density region falls into more than one part.

    **AI-written draft, awaiting review.**

    Args:
        posterior: "weights", "means" and "sds" of a normal mixture on log10 Ne.
    """
    shares = separated_peaks(posterior)
    if len(shares) < 2:
        return
    share = 1 - max(shares) / sum(shares)
    amount = "under 1%" if share < 0.01 else f"about {share:.0%}"
    if len(shares) == 2:
        peaks, where = "at least two peaks", "in the smaller one"
    else:
        number = {3: "three", 4: "four"}.get(len(shares), str(len(shares)))
        peaks, where = f"at least {number} peaks", "outside the largest one"
    message = (
        f"the posterior has {peaks}, with {amount} of its 95% highest-density region "
        f"{where}: more loci or individuals may give a single peak"
    )
    warn("posterior_not_unimodal", message)


def _estimate(
    dataset: Dataset, model: NeModel, levels: tuple[float, ...], linkage: Linkage
) -> NeEstimate:
    """Estimate Ne for one dataset with a trained model.

    Args:
        dataset: The dataset.
        model: The model.
        levels: Interval levels.
        linkage: What is said about linkage: a map if the model takes one.

    Returns:
        The estimate.
    """
    locus_map = locus_arrays(linkage, dataset.data.loci) if model.uses_map else None
    estimator = NPEEstimator(load_network(model.directory))
    result = estimator.estimate(dataset.samples, dataset.gaps, locus_map)
    posterior = {
        "weights": result.raw["weights"],
        "means": result.raw["means_log10"],
        "sds": result.raw["sds_log10"],
    }
    outside = outside_prior(posterior, model.prior)
    _warn_if_outside_prior(outside, model.prior)
    _warn_if_not_unimodal(posterior)
    tails = [p for level in levels for p in ((1 - level) / 2, (1 + level) / 2)]
    median, *ends = posterior_quantiles(posterior, [0.5, *tails])
    described = describe(dataset.data, dataset.gaps, maf=dataset.maf)
    simulator = model.meta["simulator"]
    if described.missing_rate and not simulator["missing_rate"] and not simulator["missing_range"]:
        warn("missing_rate_outside_model", f"{described.missing_rate:.1%} of genotypes are "
             "missing, but the model was trained on complete data: treat the estimate with "
             "caution")  # fmt: skip
    return NeEstimate(
        label=dataset.label,
        population=dataset.population,
        files=dataset.files,
        estimate=median,
        intervals=tuple(
            NeInterval(level, ends[2 * i], ends[2 * i + 1]) for i, level in enumerate(levels)
        ),
        posterior=posterior,
        outside_prior=outside,
        sample_sizes=described.design.sample_sizes,
        n_loci=described.design.n_loci,
        generations=dataset.generations,
        missing_rate=described.missing_rate,
        missing_cutoff=dataset.missing_cutoff,
        dropped=dataset.dropped,
        dropped_loci=tuple(
            locus for locus, kept in zip(dataset.data.loci, dataset.seen, strict=True) if not kept
        ),
        model=model,
    )
