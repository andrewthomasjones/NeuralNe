"""The target Ne of samples over time is that of the generations whose drift they show."""

import numpy as np
import pytest

from neuralne.design import SamplingDesign
from neuralne.simulate.wright_fisher import Pedigree, draw_pedigree, target_ne, transition_ne
from neuralne.stats import harmonic_mean

PER_TRANSITION = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])


def _pedigree(plan: str, sample_generations: list[int], sizes: list[int] | None = None) -> Pedigree:
    """A pedigree of six transitions, for its sampling plan and dates only.

    Args:
        plan: "I" or "II".
        sample_generations: When the samples were taken.
        sizes: Breeders in each generation, if they change.

    Returns:
        The pedigree.
    """
    extra = [2 if t in sample_generations else 0 for t in range(7)] if plan == "II" else []
    members = [np.arange(2) for _ in sample_generations]
    return Pedigree(4, [4] * 7, [np.zeros((4, 2), int)] * 6, sample_generations, members,
                    breeders_by_generation=sizes or [], extra=extra)  # fmt: skip


@pytest.mark.parametrize(
    ("plan", "generations", "expected"),
    [
        ("I", [2, 5], [30, 40, 50]),
        ("II", [2, 5], [20, 30, 40]),
        ("I", [2, 3], [30]),
        ("II", [2, 3], [20]),
        ("I", [4], [40]),
        ("II", [4], [40]),
    ],
)
def test_the_generations_a_target_covers(plan, generations, expected):
    target = target_ne(_pedigree(plan, generations), PER_TRANSITION)
    assert target == pytest.approx(harmonic_mean(expected))


@pytest.mark.parametrize(
    ("sizes", "expected"),
    [
        ([4, 4, 4, 8, 8, 8, 8], [30, 40, 50]),  # the samples' parents differ in number
        ([8, 4, 4, 4, 4, 4, 4], [20, 30, 40]),  # changed before the first sample's parents
        ([4, 4, 8, 8, 4, 4, 4], [20, 30, 40]),  # changed and changed back
    ],
)
def test_the_generations_a_target_covers_when_the_size_changes(sizes, expected):
    target = target_ne(_pedigree("II", [2, 5], sizes=sizes), PER_TRANSITION)
    assert target == pytest.approx(harmonic_mean(expected))


@pytest.mark.parametrize("plan", ["I", "II"])
def test_the_target_follows_the_drift_between_samples(plan):
    """Regression: under Plan II the target was of the next generation, unrelated to the drift."""
    rng = np.random.default_rng(3)
    design = SamplingDesign.temporal((40, 40), 1000, (1,))
    drift, target = [], []
    for _ in range(300):
        pedigree = draw_pedigree(20, design, 3, rng, sampling_plan=plan)
        drift.append(_drift(pedigree, design.n_loci, rng))
        target.append(1 / target_ne(pedigree, transition_ne(pedigree)))
    assert np.corrcoef(drift, target)[0, 1] > 0.35  # about 0.5; without the fix 0 for Plan II


def _drift(pedigree: Pedigree, n_loci: int, rng: np.random.Generator) -> float:
    """Pass unlinked alleles down a pedigree and measure the change between its two samples.

    Args:
        pedigree: The pedigree.
        n_loci: Number of loci, all at frequency 0.5 in the founders.
        rng: Random generator.

    Returns:
        The squared change in allele frequency over its expected size, summed over loci.
    """
    genes = rng.integers(0, 2, (pedigree.sizes[0], 2, n_loci))
    frequencies = []
    for t, parents in enumerate(pedigree.parents, 1):
        first_copy = rng.random((pedigree.sizes[t], 2, n_loci)) < 0.5
        genes = np.where(first_copy, genes[parents, 0], genes[parents, 1])
        if t in pedigree.sample_generations:
            members = pedigree.sample_members[pedigree.sample_generations.index(t)]
            frequencies.append(genes[members].mean((0, 1)))
    first, second = frequencies
    mean = (first + second) / 2
    return ((first - second) ** 2).sum() / (mean * (1 - mean)).sum()
