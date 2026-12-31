"""Tests for GENEPOP reading and writing."""

import numpy as np
import pytest

from neuralne.design import SamplingDesign
from neuralne.io import GenepopData, from_counts, read_genepop, to_counts, write_genepop

EXAMPLE = """Example microsatellite file
locA, locB
locC
Pop
ind1 , 0102 0303 000000
ind2 ,  0202 0304 0000
POP
x1 , 0101 0404 1011
"""


def test_read_example_with_mixed_layout(tmp_path):
    """Comma-separated and one-per-line locus names, any-case Pop, missing as 0000/000000."""
    path = tmp_path / "ex.gen"
    path.write_text(EXAMPLE)
    data = read_genepop(path)
    assert data.title == "Example microsatellite file"
    assert data.loci == ["locA", "locB", "locC"]
    assert [p.shape for p in data.populations] == [(2, 3, 2), (1, 3, 2)]
    assert data.names == [["ind1", "ind2"], ["x1"]]
    assert data.populations[0][0].tolist() == [[1, 2], [3, 3], [0, 0]]
    assert data.populations[1][0, 2].tolist() == [10, 11]


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("t\nl1\n", "no 'Pop'"),
        ("t\nl1\nPop\nind 0101\n", "missing ','"),
        ("t\nl1\nl2\nPop\nind , 0101\n", "1 genotypes for 2 loci"),
        ("t\nl1\nPop\nind , 01x1\n", "not 4 or 6 digits"),
        ("", "empty"),
    ],
)
def test_read_rejects_malformed_files(tmp_path, body, message):
    """Malformed files name the problem (and the line)."""
    path = tmp_path / "bad.gen"
    path.write_text(body)
    with pytest.raises(ValueError, match=message):
        read_genepop(path)


def test_a_genotype_with_one_missing_allele_is_missing(tmp_path):
    """Whichever allele is missing, with 2 digits or 3; the other genotypes are kept."""
    path = tmp_path / "partial.gen"
    path.write_text("t\nl1\nl2\nl3\nPop\na , 0200 0010 0102\nb , 0202 0101 0000\n"
                    "c , 0102 0110 0101\n")  # fmt: skip
    first = read_genepop(path).populations[0]
    assert first[0].tolist() == [[0, 0], [0, 0], [1, 2]]
    assert first[1:].tolist() == [[[2, 2], [1, 1], [0, 0]], [[1, 2], [1, 10], [1, 1]]]
    path.write_text("t\nl1\nl2\nPop\na , 120000 000120\nb , 120124 124124\n")
    assert read_genepop(path).populations[0].tolist() == [
        [[0, 0], [0, 0]],
        [[120, 124], [124, 124]],
    ]


def test_counts_round_trip_through_a_file(tmp_path):
    """0/1/2 matrices written as A/C alleles read back identically, missing included."""
    rng = np.random.default_rng(0)
    samples = [
        rng.integers(0, 3, (6, 5)).astype(np.int8),
        rng.integers(0, 3, (4, 5)).astype(np.int8),
    ]
    samples[0][:2] = [[0] * 5, [2] * 5]  # both alleles at every locus, so counts are exact
    samples[1][1, 3] = -1
    path = write_genepop(tmp_path / "snps.gen", from_counts(samples))
    text = path.read_text().splitlines()
    assert text[1] == "loc1" and text[6] == "Pop" and text[7].startswith("s1_1 , ")
    back = to_counts(read_genepop(path))
    for a, b in zip(samples, back, strict=True):
        np.testing.assert_array_equal(a, b)
    assert back[1][1, 3] == -1


def test_to_counts_monomorphic_and_multiallelic():
    """A one-allele locus is all 0; a third allele is refused."""
    alleles = np.array([[[3, 3], [1, 2]], [[3, 3], [2, 2]]], dtype=np.int16)
    data = GenepopData("t", ["m", "p"], [alleles], [["a", "b"]])
    counts = to_counts(data)[0]
    assert counts[:, 0].tolist() == [0, 0] and counts[:, 1].tolist() == [1, 2]
    alleles[1, 1] = [3, 3]
    with pytest.raises(ValueError, match="3 alleles"):
        to_counts(data)


def test_write_uses_three_digits_for_large_codes(tmp_path):
    """Codes above 99 switch the whole file to 3 digits per allele."""
    data = GenepopData("t", ["m"], [np.array([[[101, 120]], [[0, 0]]], np.int16)], [["a", "b"]])
    lines = write_genepop(tmp_path / "m.gen", data).read_text().splitlines()
    assert lines[-2:] == ["a , 101120", "b , 000000"]
    assert read_genepop(tmp_path / "m.gen").populations[0].tolist() == [[[101, 120]], [[0, 0]]]


def test_write_rejects_mismatched_shapes(tmp_path):
    """Populations whose loci or names don't match are refused."""
    data = GenepopData("t", ["m", "n"], [np.zeros((2, 1, 2), np.int16)], [["a", "b"]])
    with pytest.raises(ValueError, match="do not match"):
        write_genepop(tmp_path / "x.gen", data)


def test_read_tolerates_crlf_tabs_and_labelled_pop_lines(tmp_path):
    """Windows line endings, tabs, trailing spaces and 'Pop 2' style lines all parse."""
    body = "t\r\nl1\r\nl2  \r\npop\r\na ,\t0101\t0102  \r\nPop 2\r\nb , 0202 0101\r\n"
    path = tmp_path / "w.gen"
    path.write_bytes(body.encode())
    data = read_genepop(path)
    assert data.loci == ["l1", "l2"]
    assert [p.shape[0] for p in data.populations] == [1, 1]


def test_read_rejects_loci_on_title_line_and_empty_populations(tmp_path):
    """Locus names must follow the title; an empty Pop block is an error, not a 0-row sample."""
    path = tmp_path / "x.gen"
    path.write_text("title, l1, l2\nPop\na , 0101 0101\n")
    with pytest.raises(ValueError, match="no locus names"):
        read_genepop(path)
    path.write_text("t\nl1\nPop\nPop\na , 0101\n")
    with pytest.raises(ValueError, match="empty population"):
        read_genepop(path)


def test_pop_like_locus_names_are_loci(tmp_path):
    """A locus called 'pop1' is not a population separator."""
    path = tmp_path / "p.gen"
    path.write_text("t\npop1\nPop\na , 0101\n")
    assert read_genepop(path).loci == ["pop1"]


def test_write_rejects_names_that_would_not_read_back(tmp_path):
    """Commas or line breaks in individual names are refused."""
    data = GenepopData("t", ["m"], [np.ones((1, 1, 2), np.int16)], [["a,b"]])
    with pytest.raises(ValueError, match="must not contain"):
        write_genepop(tmp_path / "n.gen", data)


def test_microsatellite_files_are_detected_and_round_trip(tmp_path):
    """More than two alleles at a locus means microsatellites; codes survive write/read."""
    from neuralne.io import from_alleles, is_microsat, to_alleles

    sample = np.array([[[101, 103], [7, 7]], [[105, 101], [-1, -1]], [[103, 103], [7, 9]]])
    data = from_alleles([sample])
    assert is_microsat(data)
    back = to_alleles(read_genepop(write_genepop(tmp_path / "m.gen", data)))
    assert np.array_equal(back[0], sample)
    with pytest.raises(ValueError, match="microsatellite"):
        to_counts(data)
    with pytest.raises(ValueError, match="1-999"):
        from_alleles([np.array([[[1000, 1], [1, 1]]])])
    snp = from_counts([np.array([[0, 1], [2, 1]])])
    assert not is_microsat(snp)


def test_describe_takes_the_design_from_the_data(tmp_path):
    """Sizes, polymorphic loci, allele profile and missing rate come from the file."""
    from neuralne.io import from_alleles
    from neuralne.io.describe import describe

    first = np.array([[[1, 2], [5, 5], [3, 3]], [[2, 3], [5, 5], [-1, -1]]])
    second = np.array([[[1, 1], [5, 5], [3, 4]]] * 3)
    path = write_genepop(tmp_path / "m.gen", from_alleles([first, second]))
    description = describe(path, (2,))
    # Locus 1 is monomorphic (allele 5 only): dropped; loci 0 and 2 have 3 and 2 alleles.
    assert description.design == SamplingDesign((2, 3), 2, (2,), alleles=(3, 2))
    assert description.missing_rate == round(1 / 10, 3)
    snp = describe(write_genepop(tmp_path / "s.gen", from_counts([np.array([[0, 1], [2, 1]])])))
    assert snp.design == SamplingDesign((2,), 2) and snp.missing_rate == 0.0


def test_biallelic_repeat_sizes_are_read_as_snps_with_a_warning(caplog):
    """At most two alleles per locus means SNPs, but repeat-size codes draw a warning."""
    from neuralne.io.genepop import is_microsat

    genotypes = np.array([[[100, 102], [100, 100]], [[102, 102], [100, 102]]])
    data = GenepopData(title="t", loci=["a", "b"], populations=[genotypes], names=[["i1", "i2"]])
    assert not is_microsat(data)
    assert "look like microsatellite repeat sizes" in caplog.text


def test_describe_warns_when_missing_calls_round_to_zero(tmp_path, caplog):
    """A few missing calls that round to a rate of 0 are flagged, not silently dropped."""
    from neuralne.io.describe import describe

    counts = np.tile(np.array([[0, 1], [2, 1]], np.int8), (550, 1))
    counts[0, 0] = -1  # 1 of 2,200 calls
    description = describe(write_genepop(tmp_path / "s.gen", from_counts([counts])))
    assert description.missing_rate == 0.0
    assert "round to a missing rate of 0" in caplog.text


def test_describe_counts_loci_passing_the_maf(tmp_path):
    """With a MAF, L and the missing rate cover only the loci a model at that MAF will see.

    Regression test: `train --like FILE --maf 0.05` used to count every polymorphic
    locus, so the model's L exceeded the loci its estimate keeps.
    """
    from neuralne.io.describe import describe

    counts = np.zeros((20, 3), np.int8)
    counts[:10, 0] = 1  # MAF 0.25
    counts[:4, 1] = 1  # MAF 0.10
    counts[0, 2] = 1  # MAF 0.025
    counts[19, 2] = -1  # the one missing call is on the rare locus
    path = write_genepop(tmp_path / "s.gen", from_counts([counts]))
    assert describe(path).design.n_loci == 3
    filtered = describe(path, maf=0.05)
    assert filtered.design.n_loci == 2 and filtered.missing_rate == 0.0
    with pytest.raises(ValueError, match="pass the filter"):
        describe(path, maf=0.3)


def test_describe_refuses_a_maf_for_microsatellites(tmp_path):
    """The MAF filter is SNP-only, as in the simulator."""
    from neuralne.io import from_alleles
    from neuralne.io.describe import describe

    alleles = np.array([[[1, 2], [3, 3]], [[2, 3], [3, 4]]])
    path = write_genepop(tmp_path / "m.gen", from_alleles([alleles]))
    with pytest.raises(ValueError, match="SNP-only"):
        describe(path, maf=0.05)


def test_describe_maf_is_pooled_over_temporal_samples(tmp_path):
    """The MAF is computed on the pooled samples, as the simulator and the estimator do."""
    from neuralne.io.describe import describe

    first = np.zeros((10, 3), np.int8)
    second = np.zeros((10, 3), np.int8)
    first[:, :2] = 1  # loci 0-1: MAF 0.5 in the first sample, 0.25 pooled: kept
    first[:2, 2] = 1  # locus 2: MAF 0.1 in the first sample, 0.05 pooled: dropped at 0.06
    path = write_genepop(tmp_path / "t.gen", from_counts([first, second]))
    assert describe(path, (1,), maf=0.06).design.n_loci == 2
    assert describe(path, (1,), maf=0.05).design.n_loci == 3
