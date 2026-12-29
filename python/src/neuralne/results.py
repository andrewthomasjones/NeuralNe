"""What the public functions return: estimates, trained models and simulated data."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from neuralne.io import GenepopData
from neuralne.nets.mixture import Mixture


# FIXME_AI
@dataclass(frozen=True)
class NeModel:
    """A trained model on disk.

    **AI-written draft, awaiting review.**

    Attributes:
        directory: Folder holding the model.
        meta: The model's record: design, prior, simulator and training settings, and results.
        reused: Whether it was already trained, rather than trained by this call.
    """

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
    def prior(self) -> tuple[float, float]:
        """Smallest and largest Ne the model was trained on."""
        return self.meta["prior"]["low"], self.meta["prior"]["high"]

    @property
    def calibration(self) -> dict[str, float]:
        """Accuracy and interval coverage on simulated data the model never trained on."""
        return self.meta["calibration"]

    @property
    def history(self) -> dict[str, list[float]]:
        """Training and validation loss at each check during training."""
        return self.meta["history"]

    @property
    def stop_reason(self) -> str:
        """Why training stopped: "plateau", or the limit it reached."""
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

    Attributes:
        label: The file or population it is for.
        estimate: The posterior median of Ne.
        intervals: One credible interval per level asked for.
        posterior: The posterior of log10 Ne, a mixture of normal distributions: its "weights",
            "means" and "sds".
        sample_sizes: Individuals used in each sample.
        n_loci: Loci used.
        gaps: Generations between consecutive samples (empty for one sample).
        missing_rate: Share of the genotypes used that are missing.
        dropped: Per sample, the names of individuals left out for missing genotypes.
        model: The model that made the estimate.
    """

    label: str
    estimate: float
    intervals: tuple[NeInterval, ...]
    posterior: dict[str, list[float]]
    sample_sizes: tuple[int, ...]
    n_loci: int
    gaps: tuple[int, ...]
    missing_rate: float
    dropped: tuple[tuple[str, ...], ...]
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
        return posterior_quantiles(self.posterior, probabilities)


# FIXME_AI
@dataclass(frozen=True)
class SimulatedGenepop:
    """Simulated genotypes with the Ne they came from.

    **AI-written draft, awaiting review.**

    Attributes:
        data: The genotypes, one population per sample.
        ne: The realized Ne of the simulated pedigree, which is what a method should recover.
        nominal_ne: The population size that was simulated.
        path: The genepop file written, if one was asked for.
    """

    data: GenepopData
    ne: float
    nominal_ne: int
    path: Path | None = None


def posterior_quantiles(
    posterior: dict[str, list[float]], probabilities: list[float]
) -> list[float]:
    """Quantiles of a posterior on the scale of Ne.

    Args:
        posterior: "weights", "means" and "sds" of a normal mixture on log10 Ne.
        probabilities: Probabilities between 0 and 1.

    Returns:
        The value of Ne at each probability.

    Raises:
        ValueError: If a probability is not between 0 and 1.
    """
    if not all(0 < p < 1 for p in probabilities):
        raise ValueError(f"probabilities must be between 0 and 1, got {probabilities}")
    # Double precision, as the estimator uses: single is short of digits in the tails.
    weights, means, sds = (
        torch.tensor([posterior[name]], dtype=torch.float64) for name in ("weights", "means", "sds")
    )
    mixture = Mixture(weights.log(), means, sds.log())
    log10_ne = mixture.quantiles(torch.tensor(probabilities, dtype=torch.float64))
    return (10 ** log10_ne[0]).tolist()
