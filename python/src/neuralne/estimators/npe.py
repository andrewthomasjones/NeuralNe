"""NPE estimator: a trained network from the registry behind the common interface.

The network gives a posterior on log10 realized Ne. The point estimate is its median, and the
intervals at each level are central posterior intervals (native). Torch stays inside this module:
inputs and outputs are numpy and plain dataclasses, which cross reticulate unchanged.
"""

import logging
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from neuralne.design import SamplingDesign
from neuralne.estimators.base import LEVELS, EstimateResult, Interval, design_of
from neuralne.nets import Mixture, NeNetwork
from neuralne.simulate import SimulatorConfig
from neuralne.simulate.filters import passing_loci
from neuralne.simulate.microsat import allele_indicators, allele_profile, polymorphic_loci
from neuralne.timing import timed
from neuralne.train.registry import TrainedModel, load_model

logger = logging.getLogger(__name__)


def _probabilities() -> torch.Tensor:
    """Quantile probabilities: the median, then the lower and upper bound of each level.

    Returns:
        (1 + 2 * len(LEVELS),) probabilities.
    """
    tails = [p for level in LEVELS for p in ((1 - level) / 2, (1 + level) / 2)]
    return torch.tensor([0.5, *tails], dtype=torch.float64)


def _summaries(mixture: Mixture) -> np.ndarray:
    """Posterior median and interval bounds of a batch of mixtures, on the Ne scale.

    Args:
        mixture: Posteriors on log10 Ne.

    Returns:
        (B, 1 + 2 * len(LEVELS)) array: median, then lower/upper per level.
    """
    mixture = Mixture(*(t.double() for t in (mixture.log_weights, mixture.means, mixture.log_sds)))
    return 10 ** mixture.quantiles(_probabilities()).numpy()


def _intervals(bounds: np.ndarray) -> dict[float, Interval]:
    """Native central intervals from one row of `_summaries` (without the median).

    Args:
        bounds: (2 * len(LEVELS),) lower/upper per level.

    Returns:
        One interval per level.
    """
    return {
        level: Interval(level, float(bounds[2 * i]), float(bounds[2 * i + 1]), "native")
        for i, level in enumerate(LEVELS)
    }


def check_genotypes(samples: list[np.ndarray]) -> list[np.ndarray]:
    """Validate genotype matrices and convert them to int8.

    Args:
        samples: Genotype matrices with values 0/1/2 and -1 for missing.

    Returns:
        The matrices as int8.

    Raises:
        ValueError: If any value is outside {-1, 0, 1, 2}.
    """
    out = []
    for sample in samples:
        arr = np.asarray(sample)
        if not np.isin(arr, (-1, 0, 1, 2)).all():
            raise ValueError("genotypes must be 0/1/2 with -1 for missing")
        out.append(arr.astype(np.int8))
    return out


def sizes_in_range(sizes: tuple[int, ...], model: tuple[int, ...], low: int) -> bool:
    """Whether a model with these sample sizes and range takes data of these sizes.

    Args:
        sizes: The data's individuals per sample.
        model: The model's design sizes (the top of its range).
        low: The model's `min_sample_size` (0: its design sizes only).

    Returns:
        True if every sample's size is in min(low, S_i)..S_i, or equals S_i when low is 0.
    """
    if len(sizes) != len(model):
        return False
    if not low:
        return tuple(sizes) == tuple(model)
    return all(min(low, m) <= s <= m for s, m in zip(sizes, model, strict=True))


class NPEEstimator:
    """A trained NPE network as an `Estimator`.

    Args:
        model: Model loaded from the registry.
        chromosomes: The data's haploid chromosome number, for a model trained with it as an
            input (`known_chromosomes`); ignored by other models.

    Raises:
        ValueError: If the model needs the chromosome number and none (>= 1) is given.
    """

    def __init__(self, model: TrainedModel, chromosomes: int = 0) -> None:
        """Wrap a loaded model (see the class docstring)."""
        if model.network.config.known_chromosomes and chromosomes < 1:
            raise ValueError(
                f"{model.network.config.name} takes the data's chromosome number: give it"
            )
        self.model = model
        self.chromosomes = chromosomes
        trained_range = model.meta.get("simulator", {}).get("chromosome_range")
        if model.network.config.known_chromosomes and trained_range:
            low, high = trained_range
            if not low <= chromosomes <= high:
                # The network then extrapolates its chromosome input, unchecked.
                logger.warning(
                    "%d chromosomes is outside the model's training range %d-%d: treat the "
                    "estimate with caution",
                    chromosomes,
                    low,
                    high,
                )
        self.name = f"npe/{model.network.config.name}"
        # SNP training loci passed this pooled MAF, so real data get the same filter.
        self.maf = float(model.meta.get("simulator", {}).get("maf", 0.0))

    @classmethod
    def from_registry(cls, directory: str | Path, chromosomes: int = 0) -> "NPEEstimator":
        """Load a model directory written by `save_model`.

        Args:
            directory: The model directory.
            chromosomes: The data's chromosome number, for models that take it.

        Returns:
            The estimator.
        """
        return cls(load_model(directory), chromosomes)

    def estimate(
        self,
        samples: list[np.ndarray],
        gaps: tuple[int, ...] = (),
        locus_map: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> EstimateResult:
        """Estimate Ne from one dataset.

        Args:
            samples: One genotype array per sample: SNPs as (S_i, L) 0/1/2 matrices, or
                microsatellites as (S_i, L, 2) allele codes; -1 for missing.
            gaps: Generations between consecutive samples (temporal designs only).
            locus_map: For a `map_input` model (known linkage map): (L,)
                chromosome index of each column (-1 = not on the map) and (L,) position in
                Morgans (-1 = unknown), filtered together with the genotypes. Ignored by other
                models.

        Returns:
            Posterior median and central intervals of realized Ne.

        Raises:
            ValueError: If the data's design differs from the model's (loci monomorphic in the
                pooled samples, or below the model's training MAF, are dropped first; nothing
                else is filtered or resized), no locus passes, the genotypes
                are malformed, SNP data meet a microsatellite model or the reverse, or a
                `map_input` model gets no map, a map of the wrong length or a kept locus
                missing from it.
        """
        if samples and np.asarray(samples[0]).ndim == 3:
            samples, design = self._microsat_columns(samples, gaps)
            return self._estimate_columns(samples, design)
        if self.model.design.is_microsat:
            raise ValueError("this is a microsatellite model: give (S, L, 2) allele arrays")
        design_of(samples, gaps)  # validates shapes before anything else
        samples = check_genotypes(samples)
        map_input = self.model.network.config.map_input
        if map_input:
            if locus_map is None:
                raise ValueError(
                    f"{self.name} takes each locus's chromosome and position: give the map"
                )
            chromosome, position = (np.asarray(a) for a in locus_map)
            if chromosome.shape != (samples[0].shape[1],) or position.shape != chromosome.shape:
                raise ValueError("the map needs one chromosome and position per locus (column)")
        # Training loci are polymorphic in the pooled samples and pass the model's MAF (pooled,
        # as in the simulator), so L counts those loci; a monomorphic or rarer locus would be
        # out of distribution. No call-rate filter here (the simulator's 0.5 seldom bites at
        # the missing rates trained); missing calls are warned about below instead.
        keep = passing_loci(samples, maf=self.maf, min_call_rate=0.0)
        if not keep.any():
            raise ValueError(f"no loci pass the model's filter (polymorphic, MAF >= {self.maf:g})")
        if not keep.all():
            logger.warning(
                "Dropped %d locus/loci (monomorphic, uncalled%s); %d loci remain",
                int((~keep).sum()),
                f" or MAF < {self.maf:g}, the model's" if self.maf else "",
                int(keep.sum()),
            )
            samples = [s[:, keep] for s in samples]
        kept_map = None
        if map_input:
            # The same mask as the genotypes, so each kept column keeps its own map entry.
            chromosome, position = chromosome[keep], position[keep]
            if (chromosome < 0).any():
                raise ValueError(
                    f"{int((chromosome < 0).sum())} kept locus/loci are not on the map"
                )
            kept_map = (chromosome, position)
        design = design_of(samples, gaps)
        model = self.model.design
        if self.sizes_fit(design.sample_sizes) and (design.n_loci, design.gaps) == (
            model.n_loci,
            model.gaps,
        ):
            design = model  # a sample-size-range model pads smaller samples (see sizes_fit)
        if design != self.model.design:
            raise ValueError(
                f"data design {design.key()} (loci passing the model's MAF) does not match "
                f"the model's {self.model.design.key()}{self._size_range()}; train a model for "
                "this design"
                + (
                    f" (a temporal model needs exactly {self.model.design.n_samples} samples,"
                    " e.g. GENEPOP populations, in time order)"
                    if self.model.design.n_samples > 1
                    else ""
                )
            )
        return self._estimate_columns(samples, design, kept_map)

    def sizes_fit(self, sizes: tuple[int, ...]) -> bool:
        """Whether the model takes samples of these sizes.

        A model takes its design's sizes; one trained over a range of sample sizes
        (`SimulatorConfig.min_sample_size`) takes any sizes from the range's low end up to
        its design's, padding the rest as absent individuals as in training.

        Args:
            sizes: Individuals per sample.

        Returns:
            True if the model takes them.
        """
        low = int(self.model.meta.get("simulator", {}).get("min_sample_size", 0))
        return sizes_in_range(sizes, self.model.design.sample_sizes, low)

    def _size_range(self) -> str:
        """The sample sizes a range model takes, for error messages ('' for other models).

        Returns:
            E.g. " (samples of 25-50 individuals)".
        """
        low = int(self.model.meta.get("simulator", {}).get("min_sample_size", 0))
        if not low:
            return ""
        ranges = ", ".join(f"{min(low, m)}-{m}" for m in self.model.design.sample_sizes)
        return f" (samples of {ranges} individuals)"

    def _microsat_columns(
        self, samples: list[np.ndarray], gaps: tuple[int, ...]
    ) -> tuple[list[np.ndarray], SamplingDesign]:
        """Encode microsatellite genotypes with the model's allele profile.

        Simulated test data and the real data a model was trained for are encoded alike: each
        locus gives the copies of its k_j - 1 commonest alleles, k_j from the model (taken from
        the data at training time), so a dataset with more alleles at a locus lumps the extras.

        Args:
            samples: (S_i, L, 2) allele codes per sample, -1 for missing.
            gaps: Generations between consecutive samples.

        Returns:
            The indicator matrices and the model's design.

        Raises:
            ValueError: If the model is not a microsatellite model, the arrays are malformed,
                no locus is polymorphic, or the sizes, loci or gaps differ from the model's.
        """
        model = self.model.design
        if not model.is_microsat:
            raise ValueError("microsatellite data need a microsatellite model (allele profile)")
        samples = [np.asarray(s) for s in samples]
        if any(s.ndim != 3 or s.shape[2] != 2 for s in samples):
            raise ValueError("microsatellite samples must be (individuals, loci, 2) arrays")
        polymorphic = polymorphic_loci(samples)
        if not polymorphic.any():
            raise ValueError("no polymorphic loci: nothing to estimate from")
        if not polymorphic.all():
            logger.warning("Dropped %d monomorphic or uncalled locus/loci; %d remain",
                           int((~polymorphic).sum()), int(polymorphic.sum()))  # fmt: skip
            samples = [s[:, polymorphic] for s in samples]
        shape = (tuple(len(s) for s in samples), samples[0].shape[1], tuple(gaps))
        if not self.sizes_fit(shape[0]) or shape[1:] != (model.n_loci, model.gaps):
            raise ValueError(
                f"data (sizes, polymorphic loci, gaps) {shape} do not match the model's design "
                f"{model.key()}{self._size_range()}; train a model for these data"
            )
        extra = sum(k > m for k, m in zip(allele_profile(samples), model.alleles, strict=True))
        if extra:
            logger.warning("%d locus/loci have more alleles than the model's profile; the "
                           "rarest are lumped together", extra)  # fmt: skip
        return allele_indicators(samples, model.alleles), model

    def _estimate_columns(
        self,
        samples: list[np.ndarray],
        design: SamplingDesign,
        locus_map: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> EstimateResult:
        """Run the network on genotype columns that already match the model's design.

        Args:
            samples: (S_i, n_columns) int8 matrices, -1 for missing.
            design: The model's design.
            locus_map: Each column's chromosome and position, for a `map_input` model.

        Returns:
            Posterior median and central intervals of realized Ne.
        """
        if design.is_microsat:
            # A missing microsat genotype is -1 in all k_j - 1 columns of its locus, so count
            # genotypes through each locus's first column.
            first = np.concatenate([[0], np.cumsum(np.asarray(design.alleles) - 1)[:-1]])
            missing = sum(int((s[:, first] == -1).sum()) for s in samples)
            calls = sum(s.shape[0] for s in samples) * design.n_loci
        else:
            missing = sum(int((s == -1).sum()) for s in samples)
            calls = sum(s.size for s in samples)
        simulator = self.model.meta.get("simulator", {})
        trained = SimulatorConfig(
            missing_rate=simulator.get("missing_rate", 0.0),
            missing_range=simulator.get("missing_range"),
            missing_individuals=simulator.get("missing_individuals", ()),
            missing_loci=simulator.get("missing_loci", ()),
        )
        if missing and not trained.missing_label:
            # Trained on complete data, so missing calls are out of distribution.
            logger.warning(
                "%d missing genotype(s): the model was trained on complete data, so treat this "
                "estimate with caution",
                missing,
            )
        elif trained.missing_label and not trained.covers_missing_rate(missing / calls):
            # NPE is badly biased off its training rate.
            logger.warning(
                "Missing-call rate %.3f is outside the model's training setting (%s): train a "
                "model for the data's rate",
                missing / calls,
                trained.missing_label,
            )
        # Pad samples of unequal size exactly as training data are padded.
        s_max = max(design.sample_sizes)
        genotypes = np.full((1, design.n_samples, s_max, design.n_columns), -1, dtype=np.int8)
        present = np.zeros((1, design.n_samples, s_max), dtype=bool)
        for i, sample in enumerate(samples):
            genotypes[0, i, : sample.shape[0]] = sample
            present[0, i, : sample.shape[0]] = True
        batch = {
            "genotypes": torch.from_numpy(genotypes),
            "present": torch.from_numpy(present),
            "chromosomes": torch.tensor([float(self.chromosomes)]),
        }
        if locus_map is not None:
            chromosome, position = locus_map
            batch["locus_chromosome"] = torch.from_numpy(chromosome.astype(np.int64))[None]
            batch["locus_position"] = torch.from_numpy(position.astype(np.float32))[None]
        with timed(f"estimate/{self.name}", design=design.key()) as timing, torch.no_grad():
            mixture = self.model.network(batch)
            summary = _summaries(mixture)[0]
        return EstimateResult(
            method=self.name,
            estimate=float(summary[0]),
            intervals=_intervals(summary[1:]),
            status="ok",
            timing=timing,
            raw={
                "weights": mixture.log_weights.exp()[0].tolist(),
                "means_log10": mixture.means[0].tolist(),
                "sds_log10": mixture.log_sds.exp()[0].tolist(),
            },
        )


def posterior_table(network: NeNetwork, batches: Iterable[dict[str, torch.Tensor]]) -> pd.DataFrame:
    """Score a network's posteriors on simulated batches with known Ne, for calibration.

    Args:
        network: The network (evaluated without gradients, in eval mode).
        batches: Batches with `genotypes`, `present` and `target` (log10 realized Ne).

    Returns:
        One row per dataset in the layout `benchmark.score` reads: truth, estimate, status,
        lower/upper/kind per level, plus `pit` (posterior CDF at the truth) and `nll`.
    """
    network.eval()
    parts = []
    with torch.no_grad():
        for batch in batches:
            mixture = network(batch)
            target = batch["target"]
            summary = _summaries(mixture)
            part = pd.DataFrame({"truth": 10 ** target.double().numpy(), "estimate": summary[:, 0]})
            for i, level in enumerate(LEVELS):
                tag = f"{round(level * 100)}"
                part[f"lower_{tag}"] = summary[:, 1 + 2 * i]
                part[f"upper_{tag}"] = summary[:, 2 + 2 * i]
                part[f"kind_{tag}"] = "native"
            part["pit"] = mixture.cdf(target).numpy()
            part["nll"] = (-mixture.log_prob(target)).numpy()
            parts.append(part)
    table = pd.concat(parts, ignore_index=True)
    table.insert(2, "status", "ok")
    logger.info("Scored posteriors of %d datasets", len(table))
    return table
