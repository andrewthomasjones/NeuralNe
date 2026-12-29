"""Training data streams: simulate while training, or replay a pre-simulated cache.

Both streams yield ready-made batches (dicts of tensors), so encoding and any per-dataset
precomputation run in the DataLoader worker processes and the trainer only runs forward and
backward passes.

Reproducibility: batch b always holds the same datasets, and worker w of W makes batches
b = w, w + W, w + 2W, ... A DataLoader collects batches from its workers in turn, so the trainer
sees batches 0, 1, 2, ... in order whatever the number of workers.
"""

import logging
from collections.abc import Callable, Iterator, Sequence

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from neuralne.design import SamplingDesign
from neuralne.simulate import (
    LogUniformPrior,
    SimulatedDataset,
    SimulationError,
    SimulatorConfig,
    simulate_indexed,
)

logger = logging.getLogger(__name__)

# Validation data come from this seed by default, so every run on a design scores against the same
# datasets. Training seeds must differ from it (train() warns if they don't).
VALIDATION_SEED = 1_000_003

Featurizer = Callable[[SimulatedDataset, SamplingDesign], dict[str, np.ndarray]]


def encode(dataset: SimulatedDataset, design: SamplingDesign) -> dict[str, np.ndarray]:
    """Encode one dataset as fixed-shape arrays (the default featurizer).

    Samples of a temporal design may differ in size, so every sample is padded to the largest
    sample size with missing genotypes, and `present` marks the real individuals.

    Args:
        dataset: Simulated dataset.
        design: Its sampling design.

    Returns:
        `genotypes` (k, S_max, L) int8 with 0/1/2 and -1 for missing or padding; `present`
        (k, S_max) bool; `target` () float32, log10 of the realized Ne; `chromosomes` ()
        float32, the dataset's chromosome number (0 if unlinked; used only by networks with
        `known_chromosomes`); for datasets simulated on a known map, also `locus_chromosome`
        (L,) int64 and `locus_position` (L,) float32 (used only by `map_input` networks).
    """
    s_max = max(design.sample_sizes)
    genotypes = np.full((design.n_samples, s_max, design.n_columns), -1, dtype=np.int8)
    present = np.zeros((design.n_samples, s_max), dtype=bool)
    for i, sample in enumerate(dataset.samples):
        genotypes[i, : sample.shape[0]] = sample
        present[i, : sample.shape[0]] = True
    target = np.float32(np.log10(dataset.ne))
    encoded = {
        "genotypes": genotypes,
        "present": present,
        "target": np.asarray(target),
        "chromosomes": np.asarray(np.float32(dataset.chromosomes)),
    }
    if dataset.locus_chromosome is not None:
        encoded["locus_chromosome"] = dataset.locus_chromosome.astype(np.int64)
        encoded["locus_position"] = dataset.locus_position.astype(np.float32)
    return encoded


def collate(items: Sequence[dict[str, np.ndarray]]) -> dict[str, torch.Tensor]:
    """Stack encoded datasets into one batch of tensors.

    Args:
        items: Encoded datasets with the same keys and shapes.

    Returns:
        One tensor per key, with a leading batch dimension.
    """
    return {key: torch.from_numpy(np.stack([item[key] for item in items])) for key in items[0]}


class BatchStream(IterableDataset):
    """Base class: yields batch numbers assigned to this worker, made by `make_batch`.

    Attributes:
        n_batches: Number of batches (the end, counted from batch 0), or None for an endless
            stream.
        start: First batch to yield; a resumed run sets it to the batches already used
            (batches are made by number, so the rest of the stream is unchanged).
    """

    n_batches: int | None = None
    start: int = 0

    def make_batch(self, number: int) -> dict[str, torch.Tensor]:
        """Make batch `number`.

        Args:
            number: Batch number (>= 0).

        Returns:
            The batch.
        """
        raise NotImplementedError

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        """Yield this worker's share of the batches, in order.

        Returns:
            An iterator over batches start + w, start + w + W, ... for worker w of W.
        """
        info = get_worker_info()
        worker, n_workers = (0, 1) if info is None else (info.id, info.num_workers)
        number = self.start + worker
        while self.n_batches is None or number < self.n_batches:
            yield self.make_batch(number)
            number += n_workers


class SimulationStream(BatchStream):
    """Fresh simulations for every batch: dataset i is `simulate_indexed(design, seed, i)`.

    Args:
        design: Sampling design.
        seed: Root seed of the stream.
        batch_size: Datasets per batch.
        prior: Prior on the nominal Ne; defaults to `LogUniformPrior()`.
        config: Simulator settings; defaults to `SimulatorConfig()`.
        featurize: Encodes one dataset; defaults to `encode`.
        n_batches: Number of batches, or None (default) for an endless stream.
    """

    def __init__(
        self,
        design: SamplingDesign,
        seed: int,
        batch_size: int,
        prior: LogUniformPrior | None = None,
        config: SimulatorConfig | None = None,
        featurize: Featurizer = encode,
        n_batches: int | None = None,
    ) -> None:
        """Store the stream settings (see the class docstring)."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        self.design = design
        self.seed = seed
        self.batch_size = batch_size
        self.prior = prior or LogUniformPrior()
        self.config = config or SimulatorConfig()
        self.featurize = featurize
        self.n_batches = n_batches

    def make_batch(self, number: int) -> dict[str, torch.Tensor]:
        """Simulate and encode batch `number`.

        A dataset whose simulation fails (too few loci pass the filters) is left out with a
        warning, so that batch is smaller. Which datasets fail is fixed by the seed.

        Args:
            number: Batch number (>= 0).

        Returns:
            The batch, with an extra `index` tensor giving each dataset's stream position.

        Raises:
            SimulationError: If every dataset in the batch fails.
        """
        items, indices = [], []
        for index in range(number * self.batch_size, (number + 1) * self.batch_size):
            try:
                dataset = simulate_indexed(self.design, self.seed, index, self.prior, self.config)
            except SimulationError as error:
                logger.warning("Skipping dataset %d of seed %d: %s", index, self.seed, error)
                continue
            items.append(self.featurize(dataset, self.design))
            indices.append(index)
        if not items:
            raise SimulationError(f"every dataset in batch {number} failed (seed {self.seed})")
        batch = collate(items)
        batch["index"] = torch.tensor(indices)
        return batch


class CachedStream(BatchStream):
    """Replays pre-simulated datasets in epochs, reshuffled every epoch.

    Epoch e uses the permutation from SeedSequence(seed, spawn_key=(e,)), so the order is
    reproducible. The last partial batch of an epoch is dropped, so every batch is full. The
    datasets are copied into every worker process, so the cache must fit in memory once per
    worker; larger caches need a memory-mapped store.

    Args:
        datasets: Pre-simulated datasets (e.g. `load_batch(path).datasets`).
        design: Their sampling design.
        seed: Seed for the shuffling.
        batch_size: Datasets per batch (at most the number of datasets).
        featurize: Encodes one dataset; defaults to `encode`.
        n_epochs: Number of epochs, or None (default) to repeat endlessly.
    """

    def __init__(
        self,
        datasets: Sequence[SimulatedDataset],
        design: SamplingDesign,
        seed: int,
        batch_size: int,
        featurize: Featurizer = encode,
        n_epochs: int | None = None,
    ) -> None:
        """Store the datasets and settings (see the class docstring)."""
        if not 1 <= batch_size <= len(datasets):
            raise ValueError(
                f"batch_size must be between 1 and the {len(datasets)} datasets, got {batch_size}"
            )
        self.datasets = list(datasets)
        self.design = design
        self.seed = seed
        self.batch_size = batch_size
        self.featurize = featurize
        self.per_epoch = len(self.datasets) // batch_size
        self.n_batches = None if n_epochs is None else n_epochs * self.per_epoch
        self._epoch_order: tuple[int, np.ndarray] | None = None  # (epoch, permutation)

    def _order(self, epoch: int) -> np.ndarray:
        """The dataset order of an epoch, cached because a worker's batches come epoch by epoch.

        Args:
            epoch: Epoch number (>= 0).

        Returns:
            A permutation of the dataset positions.
        """
        if self._epoch_order is None or self._epoch_order[0] != epoch:
            rng = np.random.default_rng(np.random.SeedSequence(self.seed, spawn_key=(epoch,)))
            self._epoch_order = (epoch, rng.permutation(len(self.datasets)))
        return self._epoch_order[1]

    def make_batch(self, number: int) -> dict[str, torch.Tensor]:
        """Encode batch `number` of the shuffled replay.

        Args:
            number: Batch number (>= 0).

        Returns:
            The batch, with an extra `index` tensor giving each dataset's cache position.
        """
        epoch, position = divmod(number, self.per_epoch)
        indices = self._order(epoch)[position * self.batch_size : (position + 1) * self.batch_size]
        batch = collate([self.featurize(self.datasets[i], self.design) for i in indices])
        batch["index"] = torch.from_numpy(indices)
        return batch


AUGMENTATIONS = ("flip", "permute")


def flip_alleles(genotypes: torch.Tensor, flip: torch.Tensor) -> torch.Tensor:
    """Recode the counted allele at chosen loci (g -> 2 - g), leaving missing (-1) alone.

    Which allele is counted is arbitrary, so this leaves Ne unchanged; the same loci are
    flipped in every sample of a dataset (a temporal dataset's samples share their coding).

    Args:
        genotypes: (B, k, S, L) int8 genotypes, -1 missing or padding.
        flip: (B, L) bool, the loci to recode per dataset.

    Returns:
        The recoded genotypes (a new tensor).
    """
    mask = flip[:, None, None, :] & (genotypes >= 0)
    return torch.where(mask, 2 - genotypes, genotypes)


def permute_loci(genotypes: torch.Tensor, order: torch.Tensor) -> torch.Tensor:
    """Reorder each dataset's loci (the same order in every sample of a dataset).

    Unlinked loci have no order, so this leaves Ne unchanged; but the network's LD branch pairs
    loci within fixed position blocks, so a new order shows it new pairs.

    Args:
        genotypes: (B, k, S, L) genotypes.
        order: (B, L) int64, a permutation of 0..L-1 per dataset.

    Returns:
        The reordered genotypes.
    """
    index = order[:, None, None, :].expand_as(genotypes)
    return torch.gather(genotypes, 3, index)


class PoolStream(BatchStream):
    """Replays a fixed pool of encoded datasets in epochs, regrouped into new batches each epoch.

    For simulators too slow to simulate afresh for every batch (linked loci, with msprime
    founders): the pool is simulated once (`fit_design(pool=...)`) and every epoch shuffles all
    its datasets into new batches, from SeedSequence(seed, spawn_key=(epoch,)). Run it with no
    loader workers: the pool is already in memory and each batch is a cheap gather.

    Augmentation: each replayed batch can be transformed
    in ways that leave Ne unchanged, so a pool acts more like fresh data: "flip" recodes the
    counted allele at random loci (each with probability 1/2), "permute" shuffles the order of
    the loci. Both are drawn afresh for every batch from SeedSequence(seed, spawn_key=(epoch,
    position, 1)). "permute" is for unlinked pools only: linked or map pools carry position.

    Args:
        batches: Encoded batches (e.g. `materialize` output), all with the same keys.
        seed: Seed for the shuffling (and the augmentation).
        batch_size: Datasets per batch (at most the pool size).
        augment: Augmentations to apply, from `AUGMENTATIONS` (none by default).

    Raises:
        ValueError: If batch_size is out of range, an augmentation is unknown, or "permute" is
            asked of a linked or map pool.
    """

    def __init__(
        self,
        batches: Sequence[dict[str, torch.Tensor]],
        seed: int,
        batch_size: int,
        augment: Sequence[str] = (),
    ):
        """Concatenate the pool (see the class docstring)."""
        self.pool = {key: torch.cat([b[key] for b in batches]) for key in batches[0]}
        size = len(self.pool["target"])
        if not 1 <= batch_size <= size:
            raise ValueError(
                f"batch_size must be between 1 and the pool's {size}, got {batch_size}"
            )
        unknown = set(augment) - set(AUGMENTATIONS)
        if unknown:
            raise ValueError(f"unknown augmentation {sorted(unknown)}; use {AUGMENTATIONS}")
        chromosomes = self.pool.get("chromosomes", torch.zeros(1))
        linked = "locus_chromosome" in self.pool or bool((chromosomes > 0).any())
        if "permute" in augment and linked:
            raise ValueError("locus permutation needs unlinked loci; this pool has positions")
        self.seed = seed
        self.batch_size = batch_size
        self.augment = tuple(augment)
        self.per_epoch = size // batch_size
        self._epoch_order: tuple[int, torch.Tensor] | None = None

    def make_batch(self, number: int) -> dict[str, torch.Tensor]:
        """Gather batch `number` of the shuffled replay, augmented if asked.

        Args:
            number: Batch number (>= 0).

        Returns:
            The batch.
        """
        epoch, position = divmod(number, self.per_epoch)
        if self._epoch_order is None or self._epoch_order[0] != epoch:
            rng = np.random.default_rng(np.random.SeedSequence(self.seed, spawn_key=(epoch,)))
            order = torch.from_numpy(rng.permutation(len(self.pool["target"])))
            self._epoch_order = (epoch, order)
            logger.info("Pool replay: epoch %d", epoch)
        chosen = self._epoch_order[1][position * self.batch_size : (position + 1) * self.batch_size]
        batch = {key: value[chosen] for key, value in self.pool.items()}
        if self.augment:
            rng = np.random.default_rng(
                np.random.SeedSequence(self.seed, spawn_key=(epoch, position, 1))
            )
            n, n_loci = len(chosen), batch["genotypes"].shape[-1]
            if "flip" in self.augment:
                flip = torch.from_numpy(rng.random((n, n_loci)) < 0.5)
                batch["genotypes"] = flip_alleles(batch["genotypes"], flip)
            if "permute" in self.augment:
                order = torch.from_numpy(np.argsort(rng.random((n, n_loci)), axis=1))
                batch["genotypes"] = permute_loci(batch["genotypes"], order)
        return batch
