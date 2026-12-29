"""What the public functions return: estimates, trained models and simulated data."""

import json
from dataclasses import dataclass
from itertools import accumulate
from pathlib import Path
from typing import Any, ClassVar

import torch

from neuralne.io import GenepopData
from neuralne.nets.mixture import Mixture

# With less of the posterior than this within the prior's limits, rounding error decides where its
# quantiles fall, so all of them are put at the limit it lies beyond.
NOTHING_INSIDE = 1e-9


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

    # What another program is sent: `meta` is left out, as nothing should depend on its layout.
    SENT: ClassVar[tuple[str, ...]] = (
        "directory", "reused", "settings", "calibration", "history", "stop_reason"
    )  # fmt: skip

    directory: Path
    meta: dict[str, Any]
    reused: bool = False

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
        """
        record = Path(directory) / "meta.json"
        if not record.is_file():
            raise FileNotFoundError(f"there is no trained model in {directory}")
        return cls(Path(directory), json.loads(record.read_text()), reused)

    @property
    def settings(self) -> dict[str, Any]:
        """What the model was trained for, under the names `estimate_ne` gives its arguments.

        `generations` counts from the first sample. For a model of one sample it is empty and
        `sampling` is None. `missing_rate` is None if a range was trained over. Also here:
        `sample_sizes`, `n_loci`, `network`, `created` and `neuralne_version`.
        """
        meta = self.meta
        design, simulator, network = meta["design"], meta["simulator"], meta["network"]
        temporal = bool(design["gaps"])
        # The network for an unknown plan is the one that does not compare individuals over time.
        sampling = simulator["sampling_plan"] if "cross" in network["temporal"] else "unknown"
        spread = simulator["chromosome_range"]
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
            "linkage": tuple(spread) if spread else simulator["chromosomes"] or "unlinked",
            "founders": simulator["founders"],
            "network": network["name"].removesuffix("-no-cross"),
            "seed": meta["training_seed"],
            "created": meta["created"],
            "neuralne_version": meta["neuralne_version"],
        }

    @property
    def prior(self) -> tuple[float, float]:
        """Smallest and largest Ne the model was trained on."""
        return self.meta["prior"]["low"], self.meta["prior"]["high"]

    @property
    def calibration(self) -> dict[str, float]:
        """Accuracy and interval coverage on simulated data the model never trained on.

        Measured on posteriors before they are cut off at the prior's limits, with the median put at
        the limit it lies beyond. So for Ne near a limit they differ from what estimates give.
        """
        return self.meta["calibration"]

    @property
    def history(self) -> dict[str, list[float]]:
        """Training and validation loss at each check during training."""
        return self.meta["history"]

    @property
    def stop_reason(self) -> str:
        """Why training stopped: "plateau" (it no longer improved), "max_seconds" or "max_steps"."""
        return self.meta["result"]["stop_reason"]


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
        files: The genepop files the data came from.
        estimate: The posterior median of Ne.
        intervals: One credible interval per level asked for.
        posterior: The posterior of log10 Ne before it is cut off, a mixture of normal
            distributions: its "weights", "means" and "sds".
        sample_sizes: Individuals used in each sample.
        n_loci: Loci used.
        generations: When each sample was taken (empty for one sample).
        missing_rate: Share of the genotypes used that are missing.
        missing_cutoff: Individuals missing more than this fraction of their loci were left out.
        dropped: Per sample, the names of those individuals.
        dropped_loci: The names of loci left out: they do not vary, or have a rarer allele below
            the frequency filter.
        model: The model that made the estimate.
    """

    label: str
    files: tuple[Path, ...]
    estimate: float
    intervals: tuple[NeInterval, ...]
    posterior: dict[str, list[float]]
    sample_sizes: tuple[int, ...]
    n_loci: int
    generations: tuple[int, ...]
    missing_rate: float
    missing_cutoff: float
    dropped: tuple[tuple[str, ...], ...]
    dropped_loci: tuple[str, ...]
    model: NeModel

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


# FIXME_AI
@dataclass(frozen=True)
class SimulatedGenepop:
    """Simulated genotypes with the Ne they came from.

    **AI-written draft, awaiting review.**

    Attributes:
        data: The genotypes, one population per sample.
        ne: The population size asked for, before any rounding.
        realized_ne: The Ne of the pedigree that was simulated, which varies by chance around
            `ne` and is what a method should recover.
        path: The genepop file written, if one was asked for.
    """

    data: GenepopData
    ne: float
    realized_ne: float
    path: Path | None = None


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
    limits = torch.tensor([prior], dtype=torch.float64).log10()
    below, up_to_high = _mixture(posterior).cdf(limits)[0].tolist()
    return below, max(1 - up_to_high, 0.0)


def _mixture(posterior: dict[str, list[float]]) -> Mixture:
    """The posterior as the network's own kind of object.

    Args:
        posterior: "weights", "means" and "sds" of a normal mixture on log10 Ne.

    Returns:
        A batch of one mixture.
    """
    # Double precision, as the estimator uses: single is short of digits in the tails.
    weights, means, sds = (
        torch.tensor([posterior[name]], dtype=torch.float64) for name in ("weights", "means", "sds")
    )
    weights /= weights.sum()  # saved in single precision, so they don't quite add up to 1
    return Mixture(weights.log(), means, sds.log())
