import warnings

import numpy as np
import pytest

import neuralne
from neuralne.datasets import load_datasets
from neuralne.events import NeWarning
from neuralne.individuals import unusual_individuals
from neuralne.io import from_alleles, write_genepop


def population(markers="snps", n_loci=300, ne=200, seed=1, **settings):
    """Allele codes of 40 individuals of a simulated population."""
    simulated = neuralne.simulate_pop(ne, 40, n_loci, markers=markers, seed=seed, **settings)
    return np.maximum(np.asarray(simulated.genotypes[0]), 0).astype(int)


def names(sample):
    return [f"fish{i + 1}" for i in range(len(sample))]


def all_homozygous(sample, i):
    """The sample with only the first copy of individual `i`, twice."""
    out = sample.copy()
    out[i, :, 1] = out[i, :, 0]
    return out


def more_heterozygous(sample, i, other):
    """The sample with every allele of `other` seen in `i` too, two at most."""
    out = sample.copy()
    for j, (mine, theirs) in enumerate(zip(sample[i], sample[other], strict=True)):
        both = np.unique(np.concatenate([mine, theirs]))
        out[i, j] = both[[0, -1]]
    return out


@pytest.mark.parametrize("markers", ["snps", "microsatellites"])
def test_an_individual_without_heterozygous_genotypes_is_found(markers):
    sample = all_homozygous(population(markers, 300 if markers == "snps" else 20), 6)
    (odd,) = unusual_individuals(sample, names(sample))
    assert (odd.name, odd.observed) == ("fish7", 0.0)
    assert odd.expected > 0.2


def test_an_individual_with_many_heterozygous_genotypes_is_found_with_its_figures():
    sample = more_heterozygous(population(), 3, 20)
    (odd,) = unusual_individuals(sample, names(sample))
    assert odd.name == "fish4"
    assert odd.observed == pytest.approx(np.mean(sample[3, :, 0] != sample[3, :, 1]))
    assert odd.observed > 1.5 * odd.expected


def test_missing_genotypes_do_not_count():
    sample = more_heterozygous(population(), 3, 20)
    sample[3, ::2] = 0
    (odd,) = unusual_individuals(sample, names(sample))
    typed = sample[3, 1::2]
    assert odd.observed == pytest.approx(np.mean(typed[:, 0] != typed[:, 1]))
    assert odd.observed > 1.5 * odd.expected > 0.3


@pytest.mark.parametrize(
    ("markers", "n_loci", "linkage", "most"),
    # Few chromosomes are inherited in few pieces, so by chance a rare individual is unusual.
    [("snps", 300, "unlinked", 0), ("snps", 1000, 5, 4), ("microsatellites", 13, "unlinked", 0)],
)
def test_individuals_of_a_small_population_are_rarely_unusual(markers, n_loci, linkage, most):
    found = []
    for seed in range(10):
        sample = population(markers, n_loci, ne=40, seed=seed, linkage=linkage)
        found += unusual_individuals(sample, names(sample))
    assert len(found) <= most  # of 400


def test_individuals_without_genotypes_and_loci_without_variation_are_harmless():
    sample = np.ones((3, 4, 2), dtype=int)
    sample[0] = 0
    assert unusual_individuals(sample, names(sample)) == []


def test_the_warning_names_the_individual_and_its_sample_and_keeps_it(tmp_path):
    first, second = population(seed=1), population(seed=2)
    people = [names(first), [f"late{i + 1}" for i in range(len(second))]]
    path = tmp_path / "a.gen"
    write_genepop(
        path, from_alleles([first, all_homozygous(second, 1)], names=people, title="[SNPs]")
    )
    with warnings.catch_warnings(record=True) as found:
        warnings.simplefilter("always")
        (dataset,) = load_datasets(path, generations=[0, 5])
    odd = [w.message for w in found if isinstance(w.message, NeWarning)]
    (message,) = [str(w) for w in odd if w.code == "unusual_heterozygosity"]
    assert "in sample 2: late2 (0% of genotypes heterozygous, " in message
    assert "fish" not in message
    assert [len(s) for s in dataset.samples] == [40, 40]


def test_the_warning_counts_those_that_it_does_not_name(tmp_path):
    sample = population(n_loci=600)
    for i in range(12):
        sample = all_homozygous(sample, i)
    path = tmp_path / "a.gen"
    write_genepop(path, from_alleles([sample], names=[names(sample)], title="[SNPs]"))
    with pytest.warns(NeWarning, match=r"fish10 \([^)]*\), and 2 more\. "):
        load_datasets(path)


def test_the_expected_heterozygosity_allows_for_the_size_of_the_sample():
    """Two individuals with 3 copies of one allele and 1 of the other: 1 - 10/16, times 4/3."""
    sample = np.tile([[[1, 1]], [[1, 2]]], (1, 100, 1))
    found = unusual_individuals(sample, names(sample))
    assert [one.expected for one in found] == pytest.approx([0.5, 0.5])
    assert [one.observed for one in found] == [0.0, 1.0]


def test_individuals_left_out_for_missing_genotypes_are_not_named(tmp_path):
    sample = all_homozygous(all_homozygous(population(), 1), 5)
    sample[1, 60:] = -1
    path = tmp_path / "a.gen"
    write_genepop(path, from_alleles([sample], names=[names(sample)], title="[SNPs]"))
    with warnings.catch_warnings(record=True) as found:
        warnings.simplefilter("always")
        load_datasets(path)
    said = {w.message.code: str(w.message) for w in found if isinstance(w.message, NeWarning)}
    assert "fish2" in said["individuals_dropped"]
    assert "fish6 (" in said["unusual_heterozygosity"]
    assert "fish2" not in said["unusual_heterozygosity"]
