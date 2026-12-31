"""What the public functions return: estimates, trained models and simulated data."""

import json
from dataclasses import dataclass, field, fields
from itertools import accumulate
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from neuralne.checks import as_path
from neuralne.datasets import TAGS
from neuralne.io import GenepopData, write_genepop
from neuralne.io.genepop import _POP

if TYPE_CHECKING:
    from neuralne.nets.mixture import Mixture

# With less of the posterior than this within the prior's limits, rounding error decides where its
# quantiles fall, so all of them are put at the limit it lies beyond.
NOTHING_INSIDE = 1e-9

MAX_ALLELE = 999  # a genepop file has three digits for each

# What a model's measures and training history are called here, and in its own record.
CALIBRATION = {
    "rmse": "rmse",
    "bias": "bias",
    "relative_bias": "relative_bias",
    "coverage_90": "coverage_90",
    "coverage_95": "coverage_95",
    "coverage_99": "coverage_99",
    "coverage_gap": "coverage_dev",
    "coverage_gap_noise": "coverage_dev_noise95",
}
HISTORY = {
    "step": "step",
    "elapsed": "elapsed_s",
    "loss": "val_loss",
    "training_loss": "train_loss",
    "learning_rate": "lr",
}


# FIXME_AI
@dataclass(frozen=True)
class NeModel:
    """A trained model on disk.

    **AI-written draft, awaiting review.**

    Attributes:
        directory: Folder holding the model.
        meta: The model's full record. What it holds can change from version to version: use
            `settings` and the other properties where they will do.
        reused: Whether it was already trained, rather than trained by this call.
    """

    directory: Path
    meta: dict[str, Any]
    reused: bool = False

    def __repr__(self) -> str:
        """Without `meta`, which fills several screens.

        Returns:
            One line.
        """
        return f"<NeModel in {self.directory}>"

    def sent_fields(self) -> tuple[str, ...]:
        """What another program is sent: not `meta`, as nothing should depend on its layout.

        Returns:
            The names of the fields.
        """
        return ("directory", "reused", "settings", "calibration", "history", "kept_step",
                "stop_reason")  # fmt: skip

    @classmethod
    def load(cls, directory: str | Path, reused: bool = True) -> "NeModel":
        """Read a model's record.

        Args:
            directory: Folder holding the model.
            reused: Whether it was already trained.

        Returns:
            The model.

        Raises:
            FileNotFoundError: If the folder holds no model.
            ValueError: If its record is damaged.
        """
        directory = as_path("directory", directory)
        record = directory / "meta.json"
        if not record.is_file():
            raise FileNotFoundError(f"there is no trained model in {directory}")
        try:
            meta = json.loads(record.read_text())
        except ValueError as error:
            raise ValueError(f"the model in {directory} is damaged: train it again "
                             f"({error})") from error  # fmt: skip
        return cls(directory, meta, reused)

    @property
    def settings(self) -> dict[str, Any]:
        """What the model was trained for, under the names `estimate_ne` gives its arguments.

        `generations` counts from the first sample. For a model of one sample it is empty and
        `sampling` is None. `missing_rate` is None if a range was trained over. `linkage` is "map"
        if the model was trained on the data's own map. Also here:
        `sample_sizes`, `n_loci`, `network`, `created` and `neuralne_version`.
        """
        meta = self.meta
        design, simulator, network = meta["design"], meta["simulator"], meta["network"]
        temporal = bool(design["gaps"])
        # The network for an unknown plan is the one that does not compare individuals over time.
        sampling = simulator["sampling_plan"] if "cross" in network["temporal"] else "unknown"
        linkage = simulator["chromosome_range"] or simulator["chromosomes"] or "unlinked"
        if simulator["map_chromosome"]:
            linkage = "map"
        missing = simulator["missing_range"]
        return {
            "sample_sizes": tuple(design["sample_sizes"]),
            "min_sample_size": simulator["min_sample_size"] or "exact",
            "n_loci": design["n_loci"],
            "markers": "microsatellites" if design["alleles"] else "snps",
            "generations": tuple(accumulate(design["gaps"], initial=0)) if temporal else (),
            "sampling": sampling if temporal else None,
            "prior": self.prior,
            "maf": simulator["maf"],
            "missing_rate": None if missing else simulator["missing_rate"],
            "missing_range": tuple(missing) if missing else None,
            "linkage": tuple(linkage) if isinstance(linkage, list) else linkage,
            "founders": simulator["founders"],
            "network": network["name"].removesuffix("-no-cross"),
            "seed": meta["training_seed"],
            "created": meta["created"],
            "neuralne_version": meta["neuralne_version"],
        }

    @property
    def uses_map(self) -> bool:
        """Whether the model takes each locus's place on a linkage map."""
        return self.meta["network"].get("map_input", False)

    @property
    def prior(self) -> tuple[float, float]:
        """Smallest and largest Ne the model was trained on."""
        return self.meta["prior"]["low"], self.meta["prior"]["high"]

    @property
    def calibration(self) -> dict[str, float]:
        """Accuracy and interval coverage on simulated data the model never trained on.

        - `datasets`: how many were simulated for this
        - `rmse`, `bias`: of the estimate, on the scale of log10 Ne
        - `relative_bias`: harmonic mean of estimate / true Ne, minus 1
        - `coverage_90`, `coverage_95`, `coverage_99`: share of intervals that hold the true Ne
        - `coverage_gap`: largest difference between the coverage and the level of an interval,
          over all levels, below 0 if intervals are too narrow
        - `coverage_gap_noise`: how large a gap at one level, chosen beforehand, stays by chance
          alone 95 times in 100. The largest of all gaps goes beyond it more often, even for a sound
          model: a scale to judge `coverage_gap` by, not a test

        Measured on posteriors before they are cut off at the prior's limits, with the median put at
        the limit it lies beyond. So for Ne near a limit they differ from what estimates give.
        """
        scores = self.meta["calibration"]
        measures = {name: scores[own] for name, own in CALIBRATION.items()}
        return {"datasets": int(scores["n"]), **measures}

    @property
    def history(self) -> dict[str, list[float]]:
        """The course of training: one value for each check on the validation data.

        `step`; `elapsed`, in seconds; `loss`, on the validation data, and `training_loss` (lower is
        better); and `learning_rate`.
        """
        return {name: self.meta["history"][own] for name, own in HISTORY.items()}

    @property
    def kept_step(self) -> int:
        """The training step whose network was kept: the best on the validation data.

        A later one must be better by more than 0.001 to replace it, except at a check made because
        training stopped between two others. So this may not have the lowest loss in `history`.
        """
        return self.meta["result"]["best_step"]

    @property
    def stop_reason(self) -> str:
        """Why training stopped: "plateau" (it no longer improved), "max_time" or "max_steps"."""
        reason = self.meta["result"]["stop_reason"]
        return "max_time" if reason == "max_seconds" else reason


# FIXME_AI
@dataclass(frozen=True)
class NeInterval:
    """A central credible interval for Ne.

    **AI-written draft, awaiting review.**

    Attributes:
        level: Probability that Ne lies in the interval, such as 0.95.
        lower: Lower end.
        upper: Upper end.
    """

    level: float
    lower: float
    upper: float


# FIXME_AI
@dataclass(frozen=True)
class NeEstimate:
    """An estimate of contemporary effective population size.

    **AI-written draft, awaiting review.**

    The posterior is cut off at the smallest and largest Ne of the model's prior, since the model
    has seen almost no values outside them. A population whose Ne is at a limit is not described
    well: its interval may miss the true value.

    Attributes:
        label: The file or population it is for.
        population: The population's number in its file, from 1; None for samples over time.
        files: The genepop files the data came from.
        estimate: The posterior median of Ne.
        intervals: One credible interval per level asked for.
        posterior: The posterior of log10 Ne before it is cut off, a mixture of normal
            distributions: its "weights", "means" and "sds".
        outside_prior: The shares of the posterior that were cut off, below the prior's smallest
            Ne and above its largest.
        sample_sizes: Individuals used in each sample.
        n_loci: Loci used.
        generations: When each sample was taken (empty for one sample).
        missing_rate: Share of the genotypes used that are missing.
        missing_cutoff: Individuals missing more than this fraction of their loci were left out.
        dropped: Per sample, the names of those individuals.
        dropped_loci: The names of loci left out: they do not vary, or have a rarer allele below
            the frequency filter.
        model: The model that made the estimate.
        checks: How the data compare with simulations, if `check` was asked for: a table as
            `check_data` gives, without its `dataset` and `population`.
    """

    label: str
    population: int | None
    files: tuple[Path, ...]
    estimate: float
    intervals: tuple[NeInterval, ...]
    posterior: dict[str, list[float]]
    outside_prior: tuple[float, float]
    sample_sizes: tuple[int, ...]
    n_loci: int
    generations: tuple[int, ...]
    missing_rate: float
    missing_cutoff: float
    dropped: tuple[tuple[str, ...], ...]
    dropped_loci: tuple[str, ...]
    model: NeModel
    checks: pd.DataFrame | None = field(
        default=None, compare=False
    )  # tables have no one answer to ==

    def __repr__(self) -> str:
        """The estimate and its intervals, as the rest is long.

        Returns:
            One line.
        """
        intervals = ", ".join(f"{100 * each.level:g}% interval {each.lower:.1f} to {each.upper:.1f}"
                              for each in self.intervals)  # fmt: skip
        return f"<NeEstimate for {self.label}: Ne {self.estimate:.1f}, {intervals}>"

    def sent_fields(self) -> tuple[str, ...]:
        """What another program is sent: also the percentiles, to plot the posterior from.

        Returns:
            The names of the fields.
        """
        return (*(field.name for field in fields(self)), "percentiles")

    # FIXME_AI
    @property
    def percentiles(self) -> dict[str, list[float]]:
        """The posterior in steps of half a percent: each `probability`, and the `ne` there.

        **AI-written draft, awaiting review.**
        """
        steps = [step / 200 for step in range(1, 200)]
        return {"probability": steps, "ne": self.quantiles(steps)}

    # FIXME_AI
    def quantiles(self, probabilities: list[float]) -> list[float]:
        """Posterior quantiles of Ne.

        **AI-written draft, awaiting review.**

        Args:
            probabilities: Probabilities between 0 and 1.

        Returns:
            The value of Ne at each probability.
        """
        return posterior_quantiles(self.posterior, probabilities, self.model.prior)


def _reads_back(name: str, line: str) -> bool:
    """Whether a name written to a genepop file is read as the same name.

    Args:
        name: Of a locus or an individual.
        line: How its line in the file begins.

    Returns:
        False if it has spaces around it, a comma or a line break, or would start a population.
    """
    one_line = len(name.splitlines()) <= 1
    return one_line and name == name.strip() and "," not in name and not _POP.match(line)


# FIXME_AI
@dataclass(frozen=True, kw_only=True, eq=False)  # arrays have no single answer to ==
class PopSamples:
    """Genotypes of samples from one population or several.

    **AI-written draft, awaiting review.**

    Attributes:
        genotypes: For each sample, allele codes by individual, locus and copy; 0 is missing.
        individuals: For each sample, the individuals' names.
        loci: The loci's names.
        markers: "snps" or "microsatellites".
        generations: When each sample was taken (empty for one sample, or if that isn't known).
        path: The genepop file they were read from or written to, if any.
    """

    genotypes: tuple[np.ndarray, ...]
    individuals: tuple[tuple[str, ...], ...]
    loci: tuple[str, ...]
    markers: str
    generations: tuple[int, ...] = ()
    path: Path | None = None

    def __repr__(self) -> str:
        """The size of the data, without the genotypes and names.

        Returns:
            One line.
        """
        sizes = " + ".join(str(len(sample)) for sample in self.genotypes)
        return (f"<{type(self).__name__}: {sizes} individuals, {len(self.loci)} loci "
                f"({self.markers})>")  # fmt: skip

    # FIXME_AI
    def write_genepop(self, path: str | Path) -> Path:
        """Write the samples to a genepop file, one population for each.

        **AI-written draft, awaiting review.**

        Args:
            path: File to write. One that exists is replaced.

        Returns:
            The path.

        Raises:
            ValueError: If the genotypes, names and loci don't fit together, or can't be written.
        """
        self._check()
        # The tag tells whoever reads the file what the loci are, since the alleles may not.
        title = f"{self._title()} {TAGS[self.markers]}"
        names = [list(sample) for sample in self.individuals]
        return write_genepop(
            as_path("path", path),
            GenepopData(title, list(self.loci), list(self.genotypes), names),
        )

    def _check(self) -> None:
        """Check what a user may have changed, and a genepop file would not show to be wrong.

        Raises:
            ValueError: If something can't be written, or would not read back the same.
        """
        if self.markers not in TAGS:
            raise ValueError(f"markers must be one of {', '.join(TAGS)}, got {self.markers!r}")
        if not self.loci or not self.genotypes or any(not len(each) for each in self.genotypes):
            raise ValueError("there must be a locus and a sample, and individuals in each sample")
        if len(self.genotypes) != len(self.individuals):
            raise ValueError("there must be names of individuals for each sample of genotypes")
        names = [*self.loci, *(name for sample in self.individuals for name in sample)]
        if not all(isinstance(name, str) for name in names):
            raise ValueError("the names of loci and individuals must be text")
        if not all(isinstance(sample, np.ndarray) for sample in self.genotypes):
            raise ValueError("the genotypes of each sample must be a NumPy array")
        for name in self.loci:
            if not name or not _reads_back(name, name):
                raise ValueError(f"a locus can't be named {name!r} in a genepop file")
        for name in (name for sample in self.individuals for name in sample):
            if not _reads_back(name, f"{name} ,"):
                raise ValueError(f"an individual can't be named {name!r} in a genepop file")
        for sample in self.genotypes:
            whole = np.issubdtype(sample.dtype, np.integer)
            if not whole or (sample.size and not 0 <= sample.min() <= sample.max() <= MAX_ALLELE):
                raise ValueError(f"alleles must be whole numbers from 1 to {MAX_ALLELE}, "
                                 "or 0 where missing")  # fmt: skip
            if sample.shape[1:] != (len(self.loci), 2):
                raise ValueError("the genotypes do not match the loci")
            if ((sample == 0).sum(axis=2) == 1).any():
                raise ValueError("a genotype must have both of its alleles or neither")
        if self.markers == "snps":
            codes = np.concatenate(self.genotypes).transpose(1, 0, 2).reshape(len(self.loci), -1)
            codes = np.sort(codes, axis=1)  # each change along a row is then another allele
            alleles = (codes[:, 0] > 0) + (np.diff(codes, axis=1) > 0).sum(axis=1)
            if (alleles > 2).any():
                name = self.loci[int(alleles.argmax())]
                raise ValueError(f"locus {name!r} has more than two alleles, so it is no SNP")

    def _title(self) -> str:
        """The start of the title line of a file they are written to.

        Returns:
            The text, to which a tag for the marker type is added.
        """
        return "Written by neuralne"


# FIXME_AI
@dataclass(frozen=True, kw_only=True, eq=False)  # arrays have no single answer to ==
class SimulatedPop(PopSamples):
    """Simulated samples from a population, with the Ne they came from.

    **AI-written draft, awaiting review.**

    Has what `PopSamples` has, and:

    Attributes:
        ne: The population size asked for, before any rounding.
        realized_ne: The Ne of the pedigree that was simulated, which varies by chance around
            `ne` and is what a method should recover.
    """

    ne: float
    realized_ne: float

    def __repr__(self) -> str:
        """As for other samples, with the Ne they came from.

        Returns:
            One line.
        """
        return f"{super().__repr__()[:-1]}, realized Ne {self.realized_ne:.1f}>"

    def sent_fields(self) -> tuple[str, ...]:
        """What another program is sent: no genotypes, which can be many, if a file has them.

        Returns:
            The names of the fields.
        """
        names = tuple(field.name for field in fields(self))
        return names if self.path is None else tuple(n for n in names if n != "genotypes")

    def _title(self) -> str:
        """The start of the title line of a file they are written to.

        Returns:
            The text, to which a tag for the marker type is added.
        """
        return "Simulated by neuralne"


def posterior_quantiles(
    posterior: dict[str, list[float]], probabilities: list[float], prior: tuple[float, float]
) -> list[float]:
    """Quantiles, on the scale of Ne, of a posterior cut off at the prior's limits.

    Args:
        posterior: "weights", "means" and "sds" of a normal mixture on log10 Ne.
        probabilities: Probabilities between 0 and 1.
        prior: Smallest and largest Ne.

    Returns:
        The value of Ne at each probability.

    Raises:
        ValueError: If a probability is not between 0 and 1.
    """
    import torch  # here, as listing the cache needs this module but not PyTorch

    if not all(0 < p < 1 for p in probabilities):
        raise ValueError(f"probabilities must be between 0 and 1, got {probabilities}")
    low, high = prior
    below, above = outside_prior(posterior, prior)
    inside = 1 - below - above
    if inside < NOTHING_INSIDE:
        return [float(high if above > below else low)] * len(probabilities)
    # What is left is scaled up to 1, so its quantile p is this one of the whole mixture.
    whole = torch.tensor([below + p * inside for p in probabilities], dtype=torch.float64)
    log10_ne = _mixture(posterior).quantiles(whole)
    return (10 ** log10_ne[0]).clamp(low, high).tolist()


def outside_prior(
    posterior: dict[str, list[float]], prior: tuple[float, float]
) -> tuple[float, float]:
    """How much of a posterior lies outside the prior's limits.

    Args:
        posterior: "weights", "means" and "sds" of a normal mixture on log10 Ne.
        prior: Smallest and largest Ne.

    Returns:
        The probability below the lower limit, and above the upper one.
    """
    import torch

    limits = torch.tensor([prior], dtype=torch.float64).log10()
    below, up_to_high = _mixture(posterior).cdf(limits)[0].tolist()
    return below, max(1 - up_to_high, 0.0)


def _mixture(posterior: dict[str, list[float]]) -> "Mixture":
    """The posterior as the network's own kind of object.

    Args:
        posterior: "weights", "means" and "sds" of a normal mixture on log10 Ne.

    Returns:
        A batch of one mixture.
    """
    import torch

    from neuralne.nets.mixture import Mixture

    # Double precision, as the estimator uses: single is short of digits in the tails.
    weights, means, sds = (
        torch.tensor([posterior[name]], dtype=torch.float64) for name in ("weights", "means", "sds")
    )
    weights /= weights.sum()  # saved in single precision, so they don't quite add up to 1
    return Mixture(weights.log(), means, sds.log())
