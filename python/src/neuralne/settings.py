"""What model to train for a dataset, and how: one typed place for the public API's settings."""

import hashlib
import json
import math
import multiprocessing.util
import os
import re
import sys
import tempfile
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np
import torch

from neuralne.cache import cache_root
from neuralne.checks import as_path, choice, flag, number, pair, several, whole
from neuralne.datasets import Dataset
from neuralne.design import SamplingDesign
from neuralne.events import about, warn
from neuralne.io.describe import describe, read_map
from neuralne.nets import NetConfig, preset
from neuralne.simulate import LogUniformPrior, SimulatorConfig
from neuralne.simulate.linkage import genome_fields
from neuralne.train import TrainConfig
from neuralne.train.data import AUGMENTATIONS, VALIDATION_SEED
from neuralne.train.fit import CALIBRATION_SEED

Sampling = Literal["unknown", "I", "II"]
Linkage = str | Path | int | tuple[int, int]

# Slow simulators (linked loci, microsatellites) simulate this many datasets once and replay them.
AUTO_POOL = 10_000
NETWORKS = ("small", "default", "large")

# "No limit", as the training loop insists on one: 30 years. Infinity could not be saved as JSON.
NO_LIMIT_SECONDS = 1e9

# The largest whole number R has.
MAX_SEED = 2**31 - 1

# The smallest Ne has one of each sex. At the largest, one simulated dataset of 1000 loci already
# takes about 3 GB of memory and ten seconds or more.
MIN_NE = 2
MAX_NE = 100_000

# Simulations are shared between processes through sockets in the temporary folder, and the path of
# a socket can have 103 bytes on macOS, where PyTorch's own part is 34, and 107 on Linux, where
# Python's own part is 32. Windows has none.
MAX_TEMPORARY_FOLDER = {"darwin": 69, "linux": 75}
# From Python 3.13.6 on Linux, /tmp is used in place of a folder with a longer path than this
# (python/cpython#132124). It is over 75, as Python takes its own part to be 28 characters.
LONGEST_KEPT_BY_PYTHON = 80

DEVICES = ("cpu", "cuda", "mps")

# The training options that are whole numbers, and the smallest value of each.
COUNTS = {"lr_cuts": 0, "patience": 1, "eval_every": 1, "max_steps": 1, "batch_size": 1,
          "n_validation": 1, "n_calibration": 1}  # fmt: skip

# Training options that don't change what a model is, only how long and where it trains.
BUDGETS = ("max_steps", "device", "resume")


# FIXME_AI
@dataclass(frozen=True)
class TrainingOptions:
    """How the network is trained. The defaults suit most data.

    **AI-written draft, awaiting review.**

    Attributes:
        network: Network size: "small", "default" or "large".
        learning_rate: Starting learning rate.
        lr_cuts: Times the learning rate is cut before a plateau ends training.
        lr_factor: What each cut multiplies the learning rate by.
        patience: Checks without improvement before a cut, or before stopping.
        eval_every: Training steps between checks on the validation data.
        max_steps: Most training steps, or None for no limit but time.
        grad_clip: Largest gradient norm, or None for no limit.
        batch_size: Simulated datasets per training step.
        n_validation: Simulated datasets that decide when to stop.
        n_calibration: Simulated datasets kept back to measure accuracy and coverage.
        augment: Changes to replayed simulations that leave Ne as it is: "flip", "permute".
        device: "cpu", "cuda" or "mps".
        resume: Continue an interrupted run that had the same settings. If False, training starts
            afresh, and nothing is kept to continue it from if it is interrupted.
    """

    network: str = "default"
    learning_rate: float = 1e-3
    lr_cuts: int = 3
    lr_factor: float = 0.5
    patience: int = 5
    eval_every: int = 100
    max_steps: int | None = None
    grad_clip: float | None = 1.0
    batch_size: int = 64
    n_validation: int = 1024
    n_calibration: int = 1024
    augment: tuple[str, ...] = ()
    device: str = "cpu"
    resume: bool = True

    def __post_init__(self) -> None:
        """Check the options, and make their numbers plain ones.

        Raises:
            ValueError: If an option can't be used.
        """
        choice("network", self.network, NETWORKS)
        if not (
            isinstance(self.device, str) and re.fullmatch(r"cuda:\d+", self.device)
        ):  # one of several GPUs
            choice("device", self.device, DEVICES)
        flag("resume", self.resume)
        for name, low in COUNTS.items():
            if name != "max_steps" or self.max_steps is not None:
                object.__setattr__(self, name, whole(name, getattr(self, name), low))
        for name in ("learning_rate", "lr_factor", "grad_clip"):
            if name != "grad_clip" or self.grad_clip is not None:
                object.__setattr__(self, name, number(name, getattr(self, name)))
        if not 0 < self.learning_rate < math.inf:
            raise ValueError(f"learning_rate must be above 0, got {self.learning_rate}")
        if not 0 < self.lr_factor < 1:
            raise ValueError(f"lr_factor must be between 0 and 1, got {self.lr_factor}")
        if self.grad_clip is not None and not self.grad_clip > 0:
            raise ValueError(f"grad_clip must be above 0, or None, got {self.grad_clip}")
        augment = tuple(several("augment", self.augment))
        for word in augment:
            choice("augment", word, AUGMENTATIONS)
        object.__setattr__(self, "augment", augment)

    def train_config(self, max_time: float | None, seed: int) -> TrainConfig:
        """The training loop's own settings.

        Args:
            max_time: Longest training time in seconds, or None.
            seed: Seed of the network's starting weights.

        Returns:
            The settings.
        """
        return TrainConfig(
            lr=self.learning_rate,
            lr_cuts=self.lr_cuts,
            lr_factor=self.lr_factor,
            patience=self.patience,
            eval_every=self.eval_every,
            max_steps=self.max_steps,
            max_seconds=NO_LIMIT_SECONDS if max_time is None else max_time,
            grad_clip=self.grad_clip,
            device=self.device,
            seed=seed,
        )


@dataclass(frozen=True)
class ModelSettings:
    """The public API's choices about the simulations a model learns from.

    Attributes:
        sampling: Temporal data's sampling plan; "unknown" trains on Plan II simulations, with a
            network that has no branch for relatives between the samples.
        missing_range: Lowest and highest missing rate to train over; None is the data's own rate.
        linkage: "unlinked", a chromosome number, a (low, high) range of them, or a map file.
        prior: Smallest and largest Ne considered.
        min_sample_size: "exact" for the data's own sample sizes, or the smallest size to cover.
        max_sims: "auto", the most datasets to simulate for training, or None for no limit.
        founders: Founders' allele frequencies: "independent", "coalescent", or None to choose.
    """

    sampling: Sampling = "unknown"
    missing_range: tuple[float, float] | None = None
    linkage: Linkage = "unlinked"
    prior: tuple[float, float] = (10, 2000)
    min_sample_size: int | Literal["exact"] = "exact"
    max_sims: int | Literal["auto"] | None = "auto"
    founders: str | None = None

    def __post_init__(self) -> None:
        """Check the choices that don't depend on the data, and make their numbers plain ones.

        Raises:
            ValueError: If a choice can't be used.
        """
        choice("sampling", self.sampling, ("unknown", "I", "II"))
        if self.founders is not None:
            choice("founders", self.founders, ("independent", "coalescent"))
        object.__setattr__(self, "linkage", check_linkage(self.linkage))
        if self.founders == "coalescent" and self.linkage == "unlinked":
            raise ValueError("founders can be 'coalescent' only for linked loci: set linkage too")
        low, high = pair("prior", self.prior)
        if not MIN_NE <= low < high <= MAX_NE:
            raise ValueError(f"prior must be a smaller and a larger Ne, from {MIN_NE} to {MAX_NE}, "
                             f"got {low:g} and {high:g}")  # fmt: skip
        object.__setattr__(self, "prior", (low, high))
        if self.missing_range is not None:
            low, high = pair("missing_range", self.missing_range)
            if not 0 <= low < high < 1:
                raise ValueError("missing_range must be a lower and a higher rate, at least 0 and "
                                 f"below 1, got {low:g} and {high:g}")  # fmt: skip
            object.__setattr__(self, "missing_range", (low, high))
        if self.min_sample_size != "exact":
            if isinstance(self.min_sample_size, str):
                raise ValueError("min_sample_size must be 'exact' or a number, "
                                 f"got {self.min_sample_size!r}")  # fmt: skip
            smallest = whole("min_sample_size", self.min_sample_size, 0)
            object.__setattr__(self, "min_sample_size", smallest)
        if self.max_sims is not None and self.max_sims != "auto":
            if isinstance(self.max_sims, str):
                raise ValueError("max_sims must be 'auto', a number or None, "
                                 f"got {self.max_sims!r}")  # fmt: skip
            object.__setattr__(self, "max_sims", whole("max_sims", self.max_sims, 1))


@dataclass(frozen=True)
class RunSettings:
    """How models are trained and kept, whatever the data.

    Attributes:
        options: Training options.
        max_time: Longest training time in seconds, or None for no limit.
        cores: Processor cores to use.
        seed: Seed of the simulations and the network.
        cache: Whether a model already trained will do.
        cache_dir: Folder for models and simulations, or None for the user's cache folder.
    """

    options: TrainingOptions | None = None
    max_time: float | None = 3600
    cores: int = 2
    seed: int = 0
    cache: bool = True
    cache_dir: str | Path | None = None

    def __post_init__(self) -> None:
        """Check the settings, and make their numbers plain ones.

        Raises:
            ValueError: If a setting can't be used.
        """
        if self.options is None:
            object.__setattr__(self, "options", TrainingOptions())
        if not isinstance(self.options, TrainingOptions):
            raise ValueError(f"training must be a TrainingOptions, got {self.options!r}")
        if self.max_time is not None:
            limit = number("max_time", self.max_time)
            if not limit > 0:  # nor if it is not a number
                raise ValueError(f"max_time must be above 0, or None for no limit, got {limit}")
            object.__setattr__(self, "max_time", None if math.isinf(limit) else limit)
        object.__setattr__(self, "cores", whole("cores", self.cores, 1))
        object.__setattr__(self, "seed", check_seed(self.seed))
        object.__setattr__(self, "cache", flag("cache", self.cache))
        object.__setattr__(self, "cache_dir", cache_root(self.cache_dir))


@dataclass(frozen=True)
class ModelPlan:
    """Everything that decides what a model learns from, for one dataset.

    Attributes:
        design: Sample sizes, loci and gaps.
        network: The network.
        simulator: The simulations it trains on.
        prior: Prior on Ne.
        pool: Datasets to simulate once and replay, or None.
        simulation_cap: Datasets after which training replays what it has seen, or None.
    """

    design: SamplingDesign
    network: NetConfig
    simulator: SimulatorConfig
    prior: LogUniformPrior
    pool: int | None = None
    simulation_cap: int | None = None

    def key(self, options: TrainingOptions, seed: int) -> str:
        """A name for the model these settings give.

        Budgets (time, steps) and the device are left out: a model trained again with a larger
        budget replaces the earlier one.

        Args:
            options: Training options.
            seed: The run's seed.

        Returns:
            16 hexadecimal digits.
        """
        training = asdict(options)
        for budget in BUDGETS:
            del training[budget]
        settings = {**asdict(self), "training": training, "seed": seed}
        text = json.dumps(settings, sort_keys=True)
        return hashlib.sha256(text.encode()).hexdigest()[:16]


def check_linkage(linkage: Linkage) -> Linkage:
    """Check what is said about linkage, before any data are read.

    Args:
        linkage: "unlinked", a chromosome number, a (low, high) range, or a map file.

    Returns:
        The same, with plain numbers and the file as a path.

    Raises:
        ValueError: If it is none of these, or a chromosome number is below 1.
    """
    if isinstance(linkage, str | os.PathLike):
        if linkage == "unlinked":
            return linkage
        file = as_path("linkage", linkage)
        if not file.is_file():
            raise ValueError(f"linkage must be 'unlinked', a number, a range or a map file; "
                             f"there is no file {str(linkage)!r}")  # fmt: skip
        return file
    try:
        ends = [whole("linkage", end, 1) for end in several("linkage", linkage)]
    except ValueError:
        ends = []
    if len(ends) == 1:
        return ends[0]
    if len(ends) != 2 or ends[0] >= ends[1]:
        raise ValueError("linkage must be 'unlinked', a number of chromosomes (at least 1), a "
                         "range of two such numbers, the lower first, or a map file, got "
                         f"{linkage!r}")  # fmt: skip
    return ends[0], ends[1]


def linkage_fields(
    linkage: Linkage, loci: list[str], seen: np.ndarray | slice = slice(None)
) -> dict:
    """The simulator's chromosome settings.

    Args:
        linkage: As for `check_linkage`.
        loci: The data's locus names, all of which a map must have.
        seen: For a map: which of the loci the model sees, by default all.

    Returns:
        `SimulatorConfig` fields; empty for unlinked loci.

    Raises:
        ValueError: If a locus is not in the map, or the map can't be used.
    """
    linkage = check_linkage(linkage)
    if linkage == "unlinked":
        return {}
    if isinstance(linkage, Path):
        chromosome, position = read_map(linkage, loci)
        return genome_fields(chromosome[seen], None if position is None else position[seen])
    if isinstance(linkage, tuple):
        return {"chromosome_range": linkage}
    return {"chromosomes": linkage}


def plan_model(
    dataset: Dataset, settings: ModelSettings, options: TrainingOptions | None = None
) -> ModelPlan:
    """The model to train for a dataset.

    Args:
        dataset: The dataset.
        settings: The user's choices.
        options: Training options.

    Returns:
        The plan.

    Raises:
        ValueError: If the settings don't suit the data.
    """
    options = options or TrainingOptions()
    network = options.network
    with about(dataset.label, dataset.population):
        described = describe(dataset.data, dataset.gaps, maf=dataset.maf)
        # Only the loci the model sees count: others may miss many calls without mattering.
        seen = dataset.seen
        linked = {}
        if not described.design.is_microsat:
            linked = linkage_fields(settings.linkage, dataset.data.loci, seen)
        elif settings.linkage != "unlinked":
            raise ValueError("linkage is for SNPs: microsatellites are treated as unlinked")
        any_missing = any((block[:, seen, 0] == 0).any() for block in dataset.data.populations)
        if any_missing and not described.missing_rate and not settings.missing_range:
            warn("missing_rate_rounded", "very few genotypes are missing, so the model is trained "
                 "on complete data")  # fmt: skip
    design = described.design
    if settings.missing_range:
        low, high = settings.missing_range
        if not low <= described.missing_rate <= high:
            raise ValueError(
                f"{dataset.label}: missing_range goes from {low:g} to {high:g}, which leaves out "
                f"these data, with a rate of {described.missing_rate:g}"
            )
    smallest = 0
    if settings.min_sample_size != "exact":
        smallest = settings.min_sample_size
        if not 2 <= smallest <= min(design.sample_sizes):
            raise ValueError(
                f"min_sample_size must be at least 2 and at most the smallest sample "
                f"({min(design.sample_sizes)}), got {smallest}"
            )
    temporal = design.n_samples > 1
    net = preset(network)
    if temporal and settings.sampling == "unknown" and "cross" in net.temporal:
        # The cross-sample branch sees relatives between samples. Which there can be depends on the
        # plan: only Plan I samples can hold the parents of later ones.
        net = preset(f"{network}-no-cross")
    # A model over a range of sample sizes needs each sample's size as an input.
    net = replace(net, sample_size_input=bool(smallest), map_input="map_chromosome" in linked)
    simulator = SimulatorConfig(
        maf=dataset.maf,
        missing_rate=0.0 if settings.missing_range else described.missing_rate,
        missing_range=settings.missing_range,
        founders=settings.founders or ("coalescent" if linked else "independent"),
        min_sample_size=smallest,
        # The plans differ only in how one sample bears on the next, so one alone is always "I".
        sampling_plan="II" if temporal and settings.sampling != "I" else "I",
        **linked,
    )
    slow = bool(linked) or design.is_microsat
    automatic = settings.max_sims == "auto"
    if options.augment and (settings.max_sims is None or (automatic and not slow)):
        raise ValueError("augment changes simulations that are used again, and for these data each "
                         "is used once: set max_sims to a number")  # fmt: skip
    if "permute" in options.augment and linked:
        raise ValueError("augment can't 'permute' linked loci, whose order matters")
    cap = None if automatic else settings.max_sims
    if cap is not None and cap < options.batch_size:
        raise ValueError(f"max_sims must be at least {options.batch_size}, the datasets simulated "
                         f"for each training step, got {cap}")  # fmt: skip
    return ModelPlan(
        design=design,
        network=net,
        simulator=simulator,
        prior=LogUniformPrior(*settings.prior),
        pool=AUTO_POOL if automatic and slow else None,
        simulation_cap=cap,
    )


def check_seed(seed: int) -> int:
    """The seed as a plain whole number, if it is one that can be used.

    Args:
        seed: The seed given.

    Returns:
        The seed.

    Raises:
        ValueError: If it is not a whole number from 0 to `MAX_SEED`, or is reserved.
    """
    seed = whole("seed", seed, 0, MAX_SEED)
    if seed in (VALIDATION_SEED, CALIBRATION_SEED):
        # Training on the datasets that a model is scored on would hide that it is overfitted.
        raise ValueError(f"seed {seed} is kept for testing models: choose another")
    return seed


def check_computer(options: TrainingOptions, cores: int) -> None:
    """Check that this computer can train a model as asked, before it starts.

    Args:
        options: Training options.
        cores: Processor cores to use.

    Raises:
        ValueError: If it does not have the device.
        OSError: If the temporary folder's path is too long.
    """
    kind, _, index = options.device.partition(":")
    present = {
        "cpu": 1,
        "cuda": torch.cuda.device_count(),
        "mps": torch.backends.mps.is_available(),
    }
    if present[kind] <= int(index or 0):
        raise ValueError(f"device is {options.device!r}, which this computer does not have, or "
                         "which the installed PyTorch can't use")  # fmt: skip
    folder = tempfile.gettempdir()
    longest = MAX_TEMPORARY_FOLDER.get(sys.platform)
    replaces_long = sys.platform == "linux" and hasattr(multiprocessing.util, "_SUN_PATH_MAX")
    if replaces_long and len(folder) > LONGEST_KEPT_BY_PYTHON:
        longest = None
    # With one core there are no other processes to share simulations with.
    if cores > 1 and longest and len(folder.encode()) > longest:
        raise OSError(f"the path of the temporary folder is too long for PyTorch: {folder}. Set "
                      "the environment variable TMPDIR to a folder with a path of at most "
                      f"{longest} characters, or cores to 1")  # fmt: skip
