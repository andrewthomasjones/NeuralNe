"""Save and load simulation batches (the pre-simulated cache mode).

A batch is one compressed `.npz` file: genotypes stacked per sample (a design fixes every
shape; microsatellite batches also keep the raw allele arrays as `alleles_<i>`), the targets,
and a JSON metadata record (design, config, prior, seed, timing, environment) so that a cached
batch can always be traced and reproduced.
"""

import json
import logging
from dataclasses import asdict
from pathlib import Path

import numpy as np

from neuralne import __version__
from neuralne.design import SamplingDesign
from neuralne.simulate.prior import LogUniformPrior
from neuralne.simulate.wright_fisher import (
    SimulatedDataset,
    SimulationBatch,
    SimulatorConfig,
)
from neuralne.timing import TimingRecord, environment_info

logger = logging.getLogger(__name__)

FORMAT_VERSION = 2  # bump when the file layout changes (2: two-sex simulator, padded transitions)
# Truth of age-structured batches: realized Ne by Hill's (1972, eq. 15) formula, over the
# cohorts that are the parents of the sampled individuals. Batches marked otherwise (or not at
# all) are refused
# on load.
AGE_TRUTH = "realized-hill-sample-parents"


def _pad(rows: list[np.ndarray]) -> np.ndarray:
    """Stack rows of different lengths, padding with NaN (durations differ between datasets).

    Args:
        rows: 1-D float arrays.

    Returns:
        (len(rows), longest) array.
    """
    out = np.full((len(rows), max(len(r) for r in rows)), np.nan)
    for i, row in enumerate(rows):
        out[i, : len(row)] = row
    return out


def save_batch(path: str | Path, batch: SimulationBatch) -> Path:
    """Write a batch to a compressed `.npz` file.

    Args:
        path: Output file; ".npz" is appended by numpy if missing.
        batch: The batch.

    Returns:
        The path written.
    """
    path = Path(path)
    if path.suffix != ".npz":
        path = path.with_suffix(".npz")
    arrays = {
        f"sample_{i}": np.stack([d.samples[i] for d in batch.datasets])
        for i in range(batch.design.n_samples)
    }
    if batch.datasets and batch.datasets[0].locus_chromosome is not None:
        # Known-map datasets: each kept locus's chromosome and position.
        arrays |= {
            "locus_chromosome": np.stack([d.locus_chromosome for d in batch.datasets]),
            "locus_position": np.stack([d.locus_position for d in batch.datasets]),
        }
    if batch.design.is_microsat:
        arrays |= {
            f"alleles_{i}": np.stack([d.alleles[i] for d in batch.datasets])
            for i in range(batch.design.n_samples)
        }
    meta = {
        "format_version": FORMAT_VERSION,
        "neuralne_version": __version__,
        "design": asdict(batch.design),
        "config": asdict(batch.config),
        "prior": asdict(batch.prior),
        "seed": batch.seed,
        "timing": asdict(batch.timing),
        "environment": environment_info(),
    }
    if batch.config.life_table:
        # Age batches written before this marker hold AgeNe's expected Ne as truth.
        meta["age_truth"] = AGE_TRUTH
    np.savez_compressed(
        path,
        ne=np.array([d.ne for d in batch.datasets]),
        nominal_ne=np.array([d.nominal_ne for d in batch.datasets]),
        transition_ne=_pad([d.transition_ne for d in batch.datasets]),
        loci_simulated=np.array([d.loci_simulated for d in batch.datasets]),
        chromosomes=np.array([d.chromosomes for d in batch.datasets]),
        meta=np.array(json.dumps(meta)),
        **arrays,
    )
    logger.info("Wrote %d datasets to %s", len(batch.datasets), path)
    return path


def load_batch(path: str | Path) -> SimulationBatch:
    """Read a batch written by `save_batch`.

    Args:
        path: The `.npz` file.

    Returns:
        The batch.

    Raises:
        ValueError: If the file was written in an unsupported format version, or is an
            age-structured batch written before its truth became realized Hill Ne.
    """
    with np.load(path, allow_pickle=False) as f:
        meta = json.loads(str(f["meta"]))
        if meta["format_version"] != FORMAT_VERSION:
            raise ValueError(
                f"unsupported batch format version {meta['format_version']} (this package reads "
                f"version {FORMAT_VERSION}); regenerate the data with the current simulator"
            )
        if meta["config"].get("life_table") and meta.get("age_truth") != AGE_TRUTH:
            raise ValueError(
                f"{path} is an age-structured batch with an older truth (AgeNe's expected Ne, "
                f"or realized Hill Ne over another window), not {AGE_TRUTH}; regenerate it"
            )
        design = SamplingDesign(**meta["design"])
        stacks = [f[f"sample_{i}"] for i in range(design.n_samples)]
        raw = [f[f"alleles_{i}"] for i in range(design.n_samples)] if design.is_microsat else None
        ne, nominal, simulated = f["ne"], f["nominal_ne"], f["loci_simulated"]
        per_transition = [row[~np.isnan(row)] for row in f["transition_ne"]]
        # Files written before datasets recorded their chromosome number hold fixed-Chr cells.
        chromosomes = (
            f["chromosomes"]
            if "chromosomes" in f
            else np.full(len(ne), meta["config"].get("chromosomes", 0))
        )
        on_map = "locus_chromosome" in f
        locus_chromosome = f["locus_chromosome"] if on_map else None
        locus_position = f["locus_position"] if on_map else None
    config_fields = dict(meta["config"])
    datasets = [
        SimulatedDataset(
            [s[j] for s in stacks],
            float(ne[j]),
            int(nominal[j]),
            per_transition[j],
            int(simulated[j]),
            alleles=[r[j] for r in raw] if raw is not None else None,
            chromosomes=int(chromosomes[j]),
            locus_chromosome=locus_chromosome[j] if on_map else None,
            locus_position=locus_position[j] if on_map else None,
        )
        for j in range(len(ne))
    ]
    logger.info("Loaded %d datasets from %s", len(datasets), path)
    return SimulationBatch(
        design=design,
        datasets=datasets,
        config=SimulatorConfig(**config_fields),
        prior=LogUniformPrior(**meta["prior"]),
        seed=meta["seed"],
        timing=TimingRecord(**meta["timing"]),
    )
