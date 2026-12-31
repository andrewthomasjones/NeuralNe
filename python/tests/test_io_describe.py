"""Tests for neuralne.io.describe: reading a linkage map."""


def test_count_chromosomes_reads_a_map(tmp_path, caplog):
    """Distinct chromosomes of the data's loci; loci missing from the map are warned about."""
    import pytest

    from neuralne.io.describe import count_chromosomes

    path = tmp_path / "map.tsv"
    path.write_text("locus\tchromosome\tcm\na\t01\t3\nb\t1\t5\nc\t01\t9\nz\t7\t1\n")
    with caplog.at_level("WARNING"):
        assert count_chromosomes(path, ["a", "b", "c", "x"]) == 2  # "01" and "1" differ
    assert "1 of 4 loci are not in" in caplog.text
    with pytest.raises(ValueError, match="none of the data's"):
        count_chromosomes(path, ["x"])
    (tmp_path / "bad.csv").write_text("name,chr\na,1\n")
    with pytest.raises(ValueError, match="'locus' and 'chromosome'"):
        count_chromosomes(tmp_path / "bad.csv", ["a"])


def test_read_map_orders_loci_and_reads_positions(tmp_path):
    """Chromosomes and cM positions come back in the order asked for; errors are named."""
    import numpy as np
    import pytest

    from neuralne.io.describe import read_map

    path = tmp_path / "map.csv"
    path.write_text("locus,chromosome,position\na,01,3.5\nb,1,5\nc,01,9\n")
    chromosome, position = read_map(path, ["c", "a"])
    assert chromosome.tolist() == ["01", "01"]
    np.testing.assert_allclose(position, [9.0, 3.5])
    with pytest.raises(ValueError, match=r"1 of 2 loci are not in .* \(first: 'x'\)"):
        read_map(path, ["a", "x"])
    (tmp_path / "plain.tsv").write_text("locus\tchromosome\na\t2\n")
    chromosome, position = read_map(tmp_path / "plain.tsv", ["a"])
    assert chromosome.tolist() == ["2"] and position is None
    (tmp_path / "twice.csv").write_text("locus,chromosome\na,1\na,2\n")
    with pytest.raises(ValueError, match="more than once"):
        read_map(tmp_path / "twice.csv", ["a"])
    (tmp_path / "blank.csv").write_text("locus,chromosome,position\na,1,\n")
    with pytest.raises(ValueError, match="every position"):
        read_map(tmp_path / "blank.csv", ["a"])


def test_read_map_takes_loci_without_a_chromosome_as_not_placed(tmp_path):
    """They are an error only if they are asked for."""
    import pytest

    from neuralne.io.describe import read_map

    path = tmp_path / "map.csv"
    for line in ("b,,", "b, ,", "b,NA,", "b,0,", "b"):
        path.write_text(f"locus,chromosome,position\na,1,2\n{line}\n,,\n,,\n")
        assert read_map(path, ["a"])[0].tolist() == ["1"]
        with pytest.raises(ValueError, match=r"1 of 2 loci .* no chromosome there \(first: 'b'\)"):
            read_map(path, ["a", "b"])


def test_read_map_ignores_spaces_but_keeps_names_as_written(tmp_path):
    """Regression (review): ' 1' and '1' were two chromosomes."""
    from neuralne.io.describe import read_map

    path = tmp_path / "map.csv"
    path.write_text("locus, chromosome, position\na , 1, 2.5\nNA,1 ,3\nnull,None,4\nd,01,5\n")
    chromosome, position = read_map(path, ["a", "NA", "null", "d"])
    assert chromosome.tolist() == ["1", "1", "None", "01"]
    assert position.tolist() == [2.5, 3.0, 4.0, 5.0]


def test_read_map_refuses_base_pairs_and_files_that_are_not_tables(tmp_path):
    """1000 cM is the longest chromosome taken."""
    import pytest

    from neuralne.io.describe import read_map

    path = tmp_path / "map.csv"
    path.write_text("locus,chromosome,position\na,1,1000\n")
    assert read_map(path, ["a"])[1].tolist() == [1000.0]
    for far, said in (("1000.5", "1000.5"), ("48123456", "48123456"), ("inf", "inf")):
        path.write_text(f"locus,chromosome,position\na,1,5\nb,1,{far}\n")
        with pytest.raises(ValueError, match=f"position of {said}: positions must be in cM"):
            read_map(path, ["a"])
    for text in ("", "nothing\n"):
        path.write_text(text)
        with pytest.raises(ValueError, match=r"can't be read as a linkage map|needs a header"):
            read_map(path, ["a"])


def test_drop_near_empty_keeps_individuals_at_or_below_the_threshold():
    """Rates count only the loci the MAF filter keeps; too few left is an error."""
    import numpy as np
    import pytest

    from neuralne.io import from_counts
    from neuralne.io.describe import drop_near_empty

    counts = np.random.default_rng(2).integers(0, 3, (6, 10)).astype(np.int8)
    counts[:, -2:] = 0  # monomorphic: not counted at MAF 0.05
    counts[0, :4] = -1  # 4 of 8 counted loci: exactly 50%, kept
    counts[1, :5] = -1  # 62.5%, dropped
    counts[1, -2:] = -1  # missing at uncounted loci does not count
    data = from_counts([counts])
    kept, dropped = drop_near_empty(data, maf=0.05, threshold=0.5)
    assert dropped == [[1]]
    assert kept.populations[0].shape[0] == 5 and kept.names[0] == [
        n for i, n in enumerate(data.names[0]) if i != 1
    ]
    assert drop_near_empty(data, maf=0.05, threshold=1.0)[1] == [[]]
    with pytest.raises(ValueError, match="keeps 1"):
        pair = np.array([[0, 1, 2, 1], [1, -1, -1, -1]], np.int8)  # second: 75% missing
        drop_near_empty(from_counts([pair]), threshold=0.5)


def test_drop_near_empty_works_per_sample():
    """In a temporal file each sample drops its own near-empty individuals."""
    import numpy as np

    from neuralne.io import from_counts
    from neuralne.io.describe import drop_near_empty

    rng = np.random.default_rng(5)
    first, second = (rng.integers(0, 3, (5, 8)).astype(np.int8) for _ in range(2))
    second[2, :6] = -1  # 75% missing in the second sample only
    kept, dropped = drop_near_empty(from_counts([first, second]))
    assert dropped == [[], [2]]
    assert [p.shape[0] for p in kept.populations] == [5, 4]
