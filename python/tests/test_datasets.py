import numpy as np
import pytest

from neuralne.datasets import load_datasets
from neuralne.io import GenepopData, from_alleles, from_counts, write_genepop


def counts(n, n_loci, seed):
    return np.random.default_rng(seed).integers(0, 3, (n, n_loci)).astype(np.int8)


def write(path, samples, loci=None):
    return write_genepop(path, from_counts(samples, loci=loci))


def test_each_population_is_its_own_dataset_without_generations(tmp_path):
    one = write(tmp_path / "a.gen", [counts(5, 6, 1), counts(7, 6, 2)])
    two = write(tmp_path / "b.gen", [counts(4, 6, 3)])
    datasets = load_datasets([one, two])
    assert [d.label for d in datasets] == ["a.gen, population 1", "a.gen, population 2", "b.gen"]
    assert [d.samples[0].shape for d in datasets] == [(5, 6), (7, 6), (4, 6)]
    assert all(d.gaps == () for d in datasets)


def test_generations_join_every_population_in_order(tmp_path):
    one = write(tmp_path / "a.gen", [counts(5, 6, 1), counts(7, 6, 2)])
    two = write(tmp_path / "b.gen", [counts(4, 6, 3)])
    (dataset,) = load_datasets([one, two], generations=[3, 5, 12])
    assert dataset.gaps == (2, 7)
    assert [len(s) for s in dataset.samples] == [5, 7, 4]


def test_files_are_matched_by_locus_name(tmp_path):
    a, b = counts(5, 3, 1), counts(5, 3, 2)
    one = write(tmp_path / "a.gen", [a], loci=["x", "y", "z"])
    two = write(tmp_path / "b.gen", [b[:, [2, 0, 1]]], loci=["z", "x", "y"])
    (dataset,) = load_datasets([one, two], generations=[0, 1])
    assert dataset.data.loci == ["x", "y", "z"]
    np.testing.assert_array_equal(dataset.data.populations[1], from_counts([b]).populations[0])


def test_files_with_different_loci_are_refused(tmp_path):
    one = write(tmp_path / "a.gen", [counts(5, 2, 1)], loci=["x", "y"])
    two = write(tmp_path / "b.gen", [counts(5, 2, 2)], loci=["x", "w"])
    with pytest.raises(ValueError, match=r"b\.gen and a\.gen have different loci \(2 are in"):
        load_datasets([one, two], generations=[0, 1])


@pytest.mark.parametrize(
    ("generations", "message"),
    [
        ([0], "one value per sample: got 1 for 2"),
        ([0, 1.5], "whole numbers"),
        ([4, 4], "must increase"),
        ([4, 1], "must increase"),
    ],
)
def test_bad_generations_are_explained(tmp_path, generations, message):
    path = write(tmp_path / "a.gen", [counts(5, 4, 1), counts(5, 4, 2)])
    with pytest.raises(ValueError, match=message):
        load_datasets(path, generations)


def test_generations_need_two_samples(tmp_path):
    path = write(tmp_path / "a.gen", [counts(5, 4, 1)])
    with pytest.raises(ValueError, match="at least two"):
        load_datasets(path, [3])


def test_individuals_missing_too_much_are_dropped_and_named(tmp_path):
    sample = counts(6, 10, 4)
    sample[2, :6] = -1  # 60 % missing
    sample[4, :3] = -1  # 30 % missing
    path = write(tmp_path / "a.gen", [sample])
    (default,) = load_datasets(path, maf=0.0)
    assert default.dropped == (("s1_3",),)
    assert len(default.samples[0]) == 5
    assert load_datasets(path, maf=0.0, missing_cutoff=0.2)[0].dropped == (("s1_3", "s1_5"),)
    assert load_datasets(path, maf=0.0, missing_cutoff=1)[0].dropped == ((),)


@pytest.mark.parametrize("cutoff", [0, 1.1])
def test_missing_cutoff_out_of_range(tmp_path, cutoff):
    with pytest.raises(ValueError, match="missing_cutoff"):
        load_datasets(tmp_path / "unread.gen", missing_cutoff=cutoff)


def test_default_maf_follows_the_marker_and_can_be_set(tmp_path):
    snps = write(tmp_path / "a.gen", [counts(5, 4, 1)])
    codes = np.random.default_rng(5).integers(100, 106, (8, 4, 2))
    microsats = write_genepop(tmp_path / "m.gen", from_alleles([codes]))
    assert load_datasets(snps)[0].maf == 0.05
    assert load_datasets(snps, maf=0.01)[0].maf == 0.01
    assert load_datasets(microsats)[0].maf == 0.0
    np.testing.assert_array_equal(load_datasets(microsats)[0].samples[0], codes)


def test_no_files():
    with pytest.raises(ValueError, match="no genepop files"):
        load_datasets([])


def test_repeated_locus_names_cannot_be_matched_between_files(tmp_path):
    alleles = from_counts([counts(5, 2, 1)]).populations
    names = [[f"i{k}" for k in range(5)]]
    paths = [
        write_genepop(tmp_path / f"{x}.gen", GenepopData("t", ["x", "x"], alleles, names))
        for x in "ab"
    ]
    with pytest.raises(ValueError, match="repeats locus names"):
        load_datasets(paths, [0, 1])
