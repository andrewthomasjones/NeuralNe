"""What model to train for a dataset, and how: one typed place for the public API's settings."""

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from numbers import Integral
from pathlib import Path
from typing import Literal

import numpy as np
import platformdirs

from neuralne.datasets import Dataset
from neuralne.design import SamplingDesign
from neuralne.events import about, warn
from neuralne.io.describe import count_chromosomes, describe
from neuralne.nets import NetConfig, preset
from neuralne.simulate import LogUniformPrior, SimulatorConfig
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
        resume: Continue an interrupted run that had the same settings.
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
        """Check the choices that are words.

        Raises:
            ValueError: If a choice is not one of those allowed.
        """
        if self.network not in NETWORKS:
            raise ValueError(f"network must be 'small', 'default' or 'large', got {self.network!r}")
        if isinstance(self.augment, str):
            raise ValueError(f"augment takes a tuple, such as ('flip',), got {self.augment!r}")
        if unknown := set(self.augment) - set(AUGMENTATIONS):
            raise ValueError(f"augment takes 'flip' and 'permute', got {sorted(unknown)}")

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
        """Check the choices that are words.

        Raises:
            ValueError: If a choice is not one of those allowed.
        """
        if self.sampling not in ("unknown", "I", "II"):
            raise ValueError(f"sampling must be 'unknown', 'I' or 'II', got {self.sampling!r}")
        if isinstance(self.min_sample_size, str) and self.min_sample_size != "exact":
            raise ValueError(f"min_sample_size must be 'exact' or a number, "
                             f"got {self.min_sample_size!r}")  # fmt: skip
        if isinstance(self.max_sims, str) and self.max_sims != "auto":
            raise ValueError(f"max_sims must be 'auto', a number or None, got {self.max_sims!r}")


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


def linkage_fields(linkage: Linkage, loci: list[str]) -> dict:
    """The simulator's chromosome settings.

    Args:
        linkage: "unlinked", a chromosome number, a (low, high) range, or a map file.
        loci: The data's locus names, to look up in a map.

    Returns:
        `SimulatorConfig` fields; empty for unlinked loci.

    Raises:
        ValueError: If it is none of these, or a chromosome number is below 1.
    """
    if linkage == "unlinked":
        return {}
    if isinstance(linkage, str | Path):
        if not Path(linkage).is_file():
            raise ValueError(f"linkage must be 'unlinked', a number, a range or a map file; "
                             f"there is no file {str(linkage)!r}")  # fmt: skip
        return {"chromosomes": count_chromosomes(linkage, loci)}
    if isinstance(linkage, Integral):
        if linkage < 1:
            raise ValueError(f"the chromosome number must be at least 1, got {linkage}")
        return {"chromosomes": int(linkage)}
    ends = tuple(linkage) if isinstance(linkage, Sequence) else ()
    if len(ends) != 2 or not all(isinstance(end, Integral) for end in ends):
        raise ValueError(f"linkage must be 'unlinked', a whole number of chromosomes, a range of "
                         f"two or a map file, got {linkage!r}")  # fmt: skip
    return {"chromosome_range": (int(ends[0]), int(ends[1]))}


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
    network = (options or TrainingOptions()).network
    with about(dataset.label, dataset.population):
        described = describe(dataset.data, dataset.gaps, maf=dataset.maf)
        linked = linkage_fields(settings.linkage, dataset.data.loci)
        # Only the loci the model sees count: others may miss many calls without mattering.
        seen = np.isin(dataset.data.loci, described.loci)
        any_missing = any((block[:, seen, 0] == 0).any() for block in dataset.data.populations)
        if any_missing and not described.missing_rate and not settings.missing_range:
            warn("missing_rate_rounded", "very few genotypes are missing, so the model is trained "
                 "on complete data")  # fmt: skip
    design = described.design
    if linked and design.is_microsat:
        raise ValueError("linkage is for SNPs: microsatellites are treated as unlinked")
    smallest = 0
    if settings.min_sample_size != "exact":
        smallest = int(settings.min_sample_size)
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
    net = replace(net, sample_size_input=bool(smallest))
    # Plain floats, so that 10 and 10.0 name the same model.
    missing_range = settings.missing_range and tuple(float(rate) for rate in settings.missing_range)
    low, high = settings.prior
    if not low < high < math.inf:
        raise ValueError(
            f"prior must be a smaller and a larger Ne, both finite, got {low} and {high}"
        )
    simulator = SimulatorConfig(
        maf=dataset.maf,
        missing_rate=0.0 if settings.missing_range else described.missing_rate,
        missing_range=missing_range,
        founders=settings.founders or ("coalescent" if linked else "independent"),
        min_sample_size=smallest,
        # The plans differ only in how one sample bears on the next, so one alone is always "I".
        sampling_plan="II" if temporal and settings.sampling != "I" else "I",
        **linked,
    )
    slow = bool(linked) or design.is_microsat
    automatic = settings.max_sims == "auto"
    if options and options.augment and (settings.max_sims is None or (automatic and not slow)):
        raise ValueError("augment changes simulations that are used again, and for these data each "
                         "is used once: set max_sims to a number")  # fmt: skip
    return ModelPlan(
        design=design,
        network=net,
        simulator=simulator,
        prior=LogUniformPrior(float(low), float(high)),
        pool=AUTO_POOL if automatic and slow else None,
        simulation_cap=None if automatic or settings.max_sims is None else int(settings.max_sims),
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
    whole = isinstance(seed, Integral) or (isinstance(seed, float) and seed.is_integer())
    if isinstance(seed, bool) or not whole or not 0 <= seed <= MAX_SEED:
        raise ValueError(f"seed must be a whole number from 0 to {MAX_SEED}, got {seed!r}")
    if seed in (VALIDATION_SEED, CALIBRATION_SEED):
        # Training on the datasets that a model is scored on would hide that it is overfitted.
        raise ValueError(f"seed {int(seed)} is kept for testing models: choose another")
    return int(seed)


def cache_root(cache_dir: str | Path | None = None) -> Path:
    """Where models, simulations and checkpoints are kept.

    Args:
        cache_dir: The folder to use ("~" is the home folder), or None for the user's cache folder.

    Returns:
        The folder, which may not exist yet.
    """
    if cache_dir is not None:
        # In full, as the folder of a model is returned and may be used from somewhere else.
        return Path(cache_dir).expanduser().resolve()
    return Path(platformdirs.user_cache_dir("neuralne", appauthor=False))
