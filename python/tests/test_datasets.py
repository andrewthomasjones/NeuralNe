import re
import sys
import warnings

import numpy as np
import pytest

from neuralne.datasets import load_datasets, sampling_times
from neuralne.events import NeWarning
from neuralne.io import GenepopData, from_alleles, from_counts, is_microsat, write_genepop
from neuralne.io.describe import describe
from neuralne.settings import ModelSettings, plan_model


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
    assert all(d.gaps == d.generations == () for d in datasets)
    assert [d.files for d in datasets] == [(one,), (one,), (two,)]


def test_generations_join_every_population_in_order(tmp_path):
    one = write(tmp_path / "a.gen", [counts(5, 6, 1), counts(7, 6, 2)])
    two = write(tmp_path / "b.gen", [counts(4, 6, 3)])
    (dataset,) = load_datasets([one, two], generations=[3, 5, 12])
    assert (dataset.generations, dataset.gaps) == ((3, 5, 12), (2, 7))
    assert dataset.files == (one, two)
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
    path = write(tmp_path / "a.gen", [counts(5, 4, 1)])
    with pytest.raises(ValueError, match="missing_cutoff"):
        load_datasets(path, missing_cutoff=cutoff)


def test_default_maf_follows_the_marker_and_can_be_set(tmp_path):
    snps = write(tmp_path / "a.gen", [counts(5, 4, 1)])
    codes = np.random.default_rng(5).integers(100, 106, (8, 4, 2))
    microsats = write_genepop(tmp_path / "m.gen", from_alleles([codes]))
    assert load_datasets(snps)[0].maf == 0.05
    assert load_datasets(snps, maf=0.01)[0].maf == 0.01
    assert load_datasets(microsats)[0].maf == 0.0
    np.testing.assert_array_equal(load_datasets(microsats)[0].samples[0], codes)


def test_a_population_with_few_alleles_is_still_microsatellites(tmp_path):
    """Regression: a population with two alleles per locus was read as SNPs."""
    rng = np.random.default_rng(6)
    many, few = rng.integers(100, 106, (10, 6, 2)), rng.integers(100, 102, (10, 6, 2))
    path = write_genepop(tmp_path / "m.gen", from_alleles([many, few]))
    datasets = load_datasets(path)
    assert [d.samples[0].shape for d in datasets] == [(10, 6, 2)] * 2
    assert [d.maf for d in datasets] == [0.0, 0.0]
    assert plan_model(datasets[1], ModelSettings()).design.alleles == (2,) * 6


def test_alleles_are_counted_over_all_the_files_of_one_population(tmp_path):
    """Regression: two alleles in each file, but four together, are microsatellites."""
    rng = np.random.default_rng(7)
    paths = [
        write_genepop(
            tmp_path / f"{low}.gen", from_alleles([rng.choice([low, low + 2], (8, 5, 2))])
        )
        for low in (100, 104)
    ]
    (dataset,) = load_datasets(paths, [0, 2])
    assert [s.shape for s in dataset.samples] == [(8, 5, 2)] * 2
    assert plan_model(dataset, ModelSettings()).design.alleles == (4,) * 5


def test_dropping_individuals_does_not_change_the_marker(tmp_path):
    codes = np.random.default_rng(6).integers(100, 102, (10, 6, 2))
    codes[0] = 105  # the only one with a third allele, and it misses most loci
    codes[0, 1:] = -1
    path = write_genepop(tmp_path / "m.gen", from_alleles([codes]))
    (dataset,) = load_datasets(path, markers="microsatellites")
    assert dataset.dropped == (("s1_1",),)
    assert dataset.samples[0].shape == (9, 6, 2)


def test_too_few_individuals_left(tmp_path):
    sample = counts(3, 10, 4)
    sample[:2, :8] = -1
    path = write(tmp_path / "a.gen", [sample, counts(5, 10, 5)])
    with pytest.raises(ValueError, match=r"a\.gen, population 1: keeps 1 .* missing_cutoff"):
        load_datasets(path, maf=0.0)


def says(call, *args, **kwargs):
    """The codes of the warnings a call gives, and what it returns."""
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        out = call(*args, **kwargs)
    return [w.message.code for w in seen if isinstance(w.message, NeWarning)], out


def titled(path, samples, title):
    return write_genepop(path, from_alleles(samples, title=title))


BIALLELIC = np.random.default_rng(6).integers(1, 3, (10, 6, 2))
SEVERAL = np.random.default_rng(6).integers(100, 106, (10, 6, 2))


@pytest.mark.parametrize(
    ("title", "markers", "microsat", "codes"),
    [
        ("x", "auto", False, []),
        ("x", "snps", False, []),
        ("x", "microsatellites", True, ["all_biallelic"]),
        ("x [microsatellites]", "auto", True, ["all_biallelic"]),
        ("x [snps]", "auto", False, []),
        ("x [microsatellite]", "auto", True, ["all_biallelic"]),
        ("[ Microsats ] x", "auto", True, ["all_biallelic"]),
        ("x [SNP]", "microsatellites", True, ["marker_tag_ignored", "all_biallelic"]),
        ("x, microsatellites", "auto", False, []),
        ("x [SNPs]", "microsatellites", True, ["marker_tag_ignored", "all_biallelic"]),
        ("x [Microsatellites]", "snps", False, ["marker_tag_ignored"]),
        ("x [SNPs]", "snps", False, []),
    ],
)
def test_biallelic_loci_are_what_they_are_said_to_be(tmp_path, title, markers, microsat, codes):
    path = titled(tmp_path / "a.gen", [BIALLELIC], title)
    got, (dataset,) = says(load_datasets, path, markers=markers)
    assert (got, dataset.data.microsat) == (codes, microsat)
    assert dataset.samples[0].shape == ((10, 6, 2) if microsat else (10, 6))
    assert dataset.maf == (0.0 if microsat else 0.05)


@pytest.mark.parametrize(("title", "markers"), [("x", "snps"), ("x [SNPs]", "auto")])
def test_snps_with_more_than_two_alleles_are_refused(tmp_path, title, markers):
    codes = BIALLELIC.copy()
    codes[0, 3] = 4
    path = titled(tmp_path / "a.gen", [codes], title)
    with pytest.raises(
        ValueError, match=r"^a.gen: .* SNPs, but 1 of 6 loci have more than two .* 'loc4'"
    ):
        load_datasets(path, markers=markers)


def test_microsatellites_with_several_alleles_need_no_warning(tmp_path):
    path = titled(tmp_path / "a.gen", [SEVERAL, BIALLELIC], "x")
    codes, datasets = says(load_datasets, path, markers="microsatellites")
    assert codes == []
    assert [d.data.microsat for d in datasets] == [True, True]


def test_tags_of_several_files(tmp_path):
    # Two alleles at most, so that only a tag can make them microsatellites.
    one = titled(tmp_path / "a.gen", [BIALLELIC], "x [microsatellites]")
    two = titled(tmp_path / "b.gen", [BIALLELIC], "x")
    codes, (dataset,) = says(load_datasets, [two, one], [0, 1])
    assert (codes, dataset.data.microsat) == (["all_biallelic"], True)
    three = titled(tmp_path / "c.gen", [BIALLELIC], "x [SNPs]")
    with pytest.raises(
        ValueError,
        match=r"^a.gen, c.gen: .* say both \[microsatellites\] and \[SNPs\]: set markers",
    ):
        load_datasets([one, three], [0, 1])


def test_unknown_markers(tmp_path):
    with pytest.raises(ValueError, match="markers must be 'auto', 'microsatellites' or 'snps'"):
        load_datasets(titled(tmp_path / "a.gen", [SEVERAL], "x"), markers="SNP")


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


@pytest.mark.parametrize("n_loci", [1, 4, 10])
@pytest.mark.parametrize("how", ["argument", "tag"])
def test_any_locus_of_three_alleles_is_an_error_in_data_said_to_be_snps(tmp_path, how, n_loci):
    codes = np.random.default_rng(3).integers(1, 3, (20, 10, 2))
    codes[0, :n_loci, 0] = 3
    data = from_alleles([codes])
    if how == "tag":
        data.title = "x [SNPs]"
    path = write_genepop(tmp_path / "s.gen", data)
    with pytest.raises(ValueError, match=rf"^s.gen: .* said to be SNPs, but {n_loci} of 10 loci "
                       rf"have more than two alleles, such as '{data.loci[0]}'"):  # fmt: skip
        load_datasets(path, markers="snps" if how == "argument" else "auto")


@pytest.mark.parametrize(("largest", "n_loci"), [(2, 1), (2, 4), (4, 10), (101, 4)])
def test_data_that_may_be_snps_with_mistakes_are_not_guessed_at(tmp_path, largest, n_loci):
    """Regression: one locus of three alleles made a whole file of SNPs microsatellites."""
    codes = np.random.default_rng(3).integers(largest - 1, largest + 1, (20, 10, 2))
    codes[0, :n_loci, 0] = largest - 2 or 3
    path = write_genepop(tmp_path / "s.gen", from_alleles([codes]))
    with pytest.raises(ValueError, match=rf"^s.gen: can't tell .* {n_loci} of 10 loci have more "
                       "than two alleles.* set markers to 'microsatellites'"):  # fmt: skip
        load_datasets(path)
    (dataset,) = load_datasets(path, markers="microsatellites")
    assert is_microsat(dataset.data)


def test_ordinary_microsatellites_need_not_be_named(tmp_path):
    codes = np.random.default_rng(3).integers(100, 106, (20, 10, 2))
    codes[:, :5] = np.minimum(codes[:, :5], 101)  # up to half the loci may have only two alleles
    (dataset,) = load_datasets(write_genepop(tmp_path / "m.gen", from_alleles([codes])))
    assert is_microsat(dataset.data)


def test_files_of_one_name_are_told_apart(tmp_path):
    """Regression: both were "x.gen", and a warning about the second was lost."""
    sample = counts(8, 10, 4)
    sample[3] = -1
    paths = []
    for folder in ("a/z", "b/z", "c"):
        (tmp_path / folder).mkdir(parents=True)
        paths.append(write(tmp_path / folder / "x.gen", [sample]))
    codes, datasets = says(load_datasets, paths, markers="snps")
    assert [d.label for d in datasets] == ["a/z/x.gen", "b/z/x.gen", "c/x.gen"]
    assert codes == ["individuals_dropped"] * 3
    assert load_datasets(paths[0], markers="snps")[0].label == "x.gen"
    with pytest.raises(ValueError, match="twice"):
        load_datasets([paths[0], paths[0].parent / ".." / "z" / "x.gen"])


@pytest.mark.skipif(sys.platform == "win32", reason="making links needs a privilege there")
def test_links_of_one_name_to_different_files_are_told_apart(tmp_path):
    for folder, name in (("a", "one.gen"), ("b", "two.gen")):
        (tmp_path / folder).mkdir()
        write(tmp_path / name, [counts(8, 10, 4)])
        (tmp_path / folder / "x.gen").symlink_to(tmp_path / name)
    links = [tmp_path / "a" / "x.gen", tmp_path / "b" / "x.gen"]
    assert [d.label for d in load_datasets(links, markers="snps")] == ["a/x.gen", "b/x.gen"]
    with pytest.raises(ValueError, match="twice"):
        load_datasets([links[0], tmp_path / "one.gen"])
    # Regression: these two looked the same without the "..", and the search never ended.
    (tmp_path / "real" / "sub").mkdir(parents=True)
    write(tmp_path / "real" / "x.gen", [counts(8, 10, 5)])
    write(tmp_path / "x.gen", [counts(8, 10, 6)])
    (tmp_path / "link").symlink_to(tmp_path / "real" / "sub")
    around = [tmp_path / "x.gen", tmp_path / "link" / ".." / "x.gen"]
    first, second = (d.label for d in load_datasets(around, markers="snps"))
    assert (first, second) == (f"{tmp_path.name}/x.gen", "../x.gen")


def test_a_file_in_the_home_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    write(tmp_path / "x.gen", [counts(8, 10, 4)])
    assert load_datasets("~/x.gen", markers="snps")[0].label == "x.gen"


def test_one_individual_is_too_few(tmp_path):
    path = write(tmp_path / "a.gen", [counts(8, 10, 4), counts(1, 10, 5)])
    with pytest.raises(ValueError, match="population 2: there is only one individual: at least"):
        load_datasets(path, maf=0.0, markers="snps")
    with pytest.raises(ValueError, match=r"a\.gen: sample 2 has only one individual"):
        load_datasets(path, generations=[0, 1], maf=0.0, markers="snps")


def test_samples_very_far_apart_are_refused():
    assert sampling_times([5, 1005], 2) == (5, 1005)
    assert sampling_times(np.array([1.0, 3.0]), 2) == (1, 3)
    with pytest.raises(ValueError, match="at most 1000 generations apart"):
        sampling_times([5, 1006], 2)
    with pytest.raises(ValueError, match="whole numbers from -1000000 to 1000000, got"):
        sampling_times([2_000_000, 2_000_001], 2)
    with pytest.raises(ValueError, match="one value per sample: got 1 for 2"):
        sampling_times(3, 2)


@pytest.mark.parametrize("maf", [-0.1, 0.5, float("nan"), "low"])
def test_impossible_frequency_filters_are_refused(tmp_path, maf):
    path = write(tmp_path / "a.gen", [counts(8, 10, 4)])
    with pytest.raises(ValueError, match="maf must be"):
        load_datasets(path, maf=maf, markers="snps")


def test_files_in_utf_16_and_haploid_ones(tmp_path):
    path = write(tmp_path / "a.gen", [counts(8, 10, 4)])
    text = path.read_text()
    for encoding in ("utf-16-le", "utf-16-be"):
        path.write_bytes(("\ufeff" + text).encode(encoding))
        assert len(load_datasets(path, markers="snps")[0].data.loci) == 10
    path.write_text("t\nL1\nPop\na , 01\n")
    with pytest.raises(ValueError, match="haploid data can't be used"):
        load_datasets(path)


def damaged(path, rows):
    """Genotypes of 0, 1 or 2 copies as dartR writes them if alleles are numbered, not lettered."""
    written = {0: "00", 1: "0201", 2: "0000"}
    lines = [f"i{k} , " + " ".join(written[int(g)] for g in row) for k, row in enumerate(rows)]
    path.write_text(
        "\n".join(["t", *(f"L{j}" for j in range(rows.shape[1])), "Pop", *lines]) + "\n"
    )
    return path


def test_a_file_with_homozygotes_written_as_00_is_refused_as_damaged(tmp_path):
    path = damaged(tmp_path / "a.gen", counts(8, 10, 4))
    with pytest.raises(ValueError, match="may have lost genotypes") as error:
        load_datasets(path)
    assert re.search(r"a\.gen:\d+: a genotype is '00'", str(error.value))


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
def test_damage_is_seen_in_a_single_individual_with_any_line_ends(tmp_path, newline):
    path = tmp_path / "a.gen"
    path.write_bytes(newline.join(["t", "L1", "L2", "Pop", "a , 0201 00", ""]).encode())
    with pytest.raises(ValueError, match="may have lost genotypes"):
        load_datasets(path)


@pytest.mark.parametrize("title", ["t", "Pop genetics"])
def test_haploid_data_with_missing_genotypes_are_not_called_damaged(tmp_path, title):
    path = tmp_path / "a.gen"
    path.write_text(f"{title}\n1001, 1002\nPop\na , 00 01\n2002 , 02 01\n")
    with pytest.raises(ValueError, match="haploid data can't be used"):
        load_datasets(path)


def test_another_mistake_is_not_taken_for_damaged_genotypes(tmp_path):
    path = tmp_path / "a.gen"
    path.write_text("t\nL1\nL2\nPop\na , 0102\nb , 00 0102\n")
    with pytest.raises(ValueError, match=r":5: 1 genotypes for 2 loci$"):
        load_datasets(path)


def codes_of(path, **settings):
    with warnings.catch_warnings(record=True) as found:
        warnings.simplefilter("always")
        load_datasets(path, **settings)
    return [w.message.code for w in found if isinstance(w.message, NeWarning)]


def test_snps_with_hardly_any_homozygotes_get_a_warning(tmp_path):
    rows = counts(40, 10, 4)
    whole = write(tmp_path / "whole.gen", [rows])
    assert "few_homozygotes" not in codes_of(whole)
    lost = damaged(tmp_path / "lost.gen", rows)
    lost.write_text(re.sub(r"\b00\b", "0000", lost.read_text()))
    assert "few_homozygotes" in codes_of(lost, missing_cutoff=1.0)


@pytest.mark.parametrize(("homozygotes", "warned"), [(19, True), (20, False)])
def test_the_warning_starts_below_a_tenth_of_the_genotypes(tmp_path, homozygotes, warned):
    rows = np.ones(200, dtype=np.int8)
    rows[:homozygotes] = np.arange(homozygotes) % 2 * 2
    path = write(tmp_path / "a.gen", [np.random.default_rng(1).permutation(rows).reshape(20, 10)])
    assert ("few_homozygotes" in codes_of(path)) is warned


def test_too_few_genotypes_to_judge_get_no_warning(tmp_path):
    path = write(tmp_path / "a.gen", [np.ones((3, 5), dtype=np.int8)])
    assert "few_homozygotes" not in codes_of(path)


def test_variable_microsatellites_may_have_hardly_any_homozygotes(tmp_path):
    alleles = np.stack([np.arange(200) % 7, np.arange(200) % 7 + 7], axis=1).reshape(20, 10, 2)
    path = write_genepop(tmp_path / "a.gen", from_alleles([alleles + 1]))
    assert "few_homozygotes" not in codes_of(path, markers="microsatellites")


@pytest.mark.parametrize("markers", ["snps", "microsatellites"])
def test_the_loci_seen_are_those_that_are_described(tmp_path, markers):
    """Copied code decides this for itself too, so the two must agree."""
    rng = np.random.default_rng(4)
    if markers == "snps":
        block = rng.choice([1, 2], p=[0.8, 0.2], size=(30, 12, 2))
        block[:, 3] = 1
        block[1:, 5] = 1  # the rarer allele is below the filter
        block[0, 5] = 2
    else:
        block = rng.integers(100, 108, (30, 12, 2))
        block[:, 3] = 102
    block[4, 6:9] = 0
    dropped = [3, 5] if markers == "snps" else [3]
    names = [f"L{j}" for j in range(12)]
    names[4] = "L3"  # a name can be repeated, once for a locus that is seen
    data = GenepopData("t", names, [block.astype(np.int16)], [[f"i{k}" for k in range(30)]])
    path = write_genepop(tmp_path / "a.gen", data)
    (dataset,) = load_datasets(path, markers=markers)
    assert np.flatnonzero(~dataset.seen).tolist() == dropped
    described = describe(dataset.data, maf=dataset.maf)
    kept = [name for name, seen in zip(names, dataset.seen, strict=True) if seen]
    assert list(described.loci) == kept
    assert described.design.n_loci == dataset.seen.sum()


@pytest.mark.parametrize(
    ("markers", "lack"),
    [
        ("microsatellites", "has more than one allele"),
        ("snps", "has a minor allele at a frequency of 0.05 or more"),
    ],
)
def test_data_without_variation_are_refused(tmp_path, markers, lack):
    """Also when the only individuals with another allele are left out for missing genotypes."""
    path = tmp_path / "same.gen"
    path.write_text("t\nl1\nl2\nl3\nPop\na, 0101 0202 0101\nb, 0101 0202 0101\n")
    with pytest.raises(ValueError, match=rf"^same\.gen: none of the 3 loci {lack}$"):
        load_datasets(path, markers=markers)

    path.write_text(path.read_text() + "c, 0102 0000 0000\nd, 0000 0102 0000\n")
    left_out = f"none of the 3 loci {lack} without the 2 left out for missing genotypes$"
    with (
        pytest.warns(NeWarning, match="left out 2 individuals"),
        pytest.raises(ValueError, match=left_out),
    ):
        load_datasets(path, markers=markers, missing_cutoff=0.3)
