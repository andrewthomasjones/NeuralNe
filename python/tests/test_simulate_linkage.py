"""Tests for the linkage map, crossing over and the linkage bias correction."""

import math

import numpy as np
import pytest

from neuralne.design import SamplingDesign
from neuralne.simulate import SimulatorConfig, simulate_dataset
from neuralne.simulate.linkage import gamete_choice, linkage_corrected_ne, place_loci


def test_place_loci_orders_by_chromosome_and_position():
    """Loci come sorted by chromosome, then position, within the genome's bounds."""
    linkage = place_loci(500, 4, 0.5, np.random.default_rng(0))
    assert linkage.n_loci == 500
    assert np.all(np.diff(linkage.chromosome) >= 0)
    assert set(linkage.chromosome) == {0, 1, 2, 3}
    for c in range(4):
        assert np.all(np.diff(linkage.position[linkage.chromosome == c]) >= 0)
    assert linkage.position.min() >= 0 and linkage.position.max() < 0.5


@pytest.mark.parametrize(("chromosomes", "length"), [(0, 1.0), (2, 0.0)])
def test_place_loci_rejects_bad_genomes(chromosomes, length):
    """No chromosomes or zero length is refused."""
    with pytest.raises(ValueError):
        place_loci(10, chromosomes, length, np.random.default_rng(0))


def test_recombination_fraction_follows_haldane():
    """Two loci d Morgans apart differ in a gamete with probability (1 - exp(-2d)) / 2."""
    rng = np.random.default_rng(1)
    linkage = place_loci(300, 1, 2.0, rng)
    choice = gamete_choice(linkage, 20_000, rng)
    for i, j in [(0, 1), (0, 30), (0, 150), (0, 299)]:
        d = linkage.position[j] - linkage.position[i]
        expected = (1 - math.exp(-2 * d)) / 2
        assert np.mean(choice[:, i] != choice[:, j]) == pytest.approx(expected, abs=0.015)


def test_chromosomes_assort_independently():
    """Loci on different chromosomes recombine freely even on very short chromosomes."""
    rng = np.random.default_rng(2)
    linkage = place_loci(40, 2, 1e-6, rng)
    choice = gamete_choice(linkage, 20_000, rng)
    first = linkage.chromosome == 0
    a, b = np.flatnonzero(first)[0], np.flatnonzero(~first)[0]
    assert np.mean(choice[:, a] != choice[:, b]) == pytest.approx(0.5, abs=0.015)
    # Within a chromosome of almost zero length every locus follows the same haplotype.
    assert np.all(choice[:, first] == choice[:, [a]])


def test_linkage_correction_matches_the_paper():
    """Eq. 1a of Waples, Larson & Waples 2016: 29 chromosomes give a ratio of about 0.83."""
    assert linkage_corrected_ne(83.5, 29) == pytest.approx(83.5 / (0.098 + 0.219 * math.log(29)))
    assert 0.098 + 0.219 * math.log(29) == pytest.approx(0.835, abs=0.001)
    assert math.isinf(linkage_corrected_ne(math.inf, 10))
    with pytest.raises(ValueError, match="2-64"):
        linkage_corrected_ne(100.0, 1)


def _mean_r2(genotypes: np.ndarray) -> float:
    """Mean squared correlation of genotypes over all locus pairs."""
    r = np.corrcoef(genotypes.T.astype(float))
    return float(np.nanmean(r[np.triu_indices_from(r, 1)] ** 2))


def test_linked_loci_carry_more_ld():
    """Tightly linked loci accumulate more LD than unlinked ones in the same small population."""
    design = SamplingDesign.one_sample(40, 100)
    r2 = {}
    for chromosomes in (0, 1):
        config = SimulatorConfig(duration=(8, 8), chromosomes=chromosomes, chromosome_morgans=0.05)
        values = [
            _mean_r2(simulate_dataset(design, 10, np.random.default_rng(k), config).samples[0])
            for k in range(10)
        ]
        r2[chromosomes] = np.mean(values)
    assert r2[1] > 2 * r2[0]


def test_linked_dataset_has_the_requested_loci():
    """A linked dataset keeps exactly L passing loci in every sample of a temporal design."""
    design = SamplingDesign((20, 20), 50, (2,))
    config = SimulatorConfig(chromosomes=5, maf=0.05)
    data = simulate_dataset(design, 30, np.random.default_rng(3), config)
    assert [s.shape for s in data.samples] == [(20, 50), (20, 50)]
    assert data.loci_simulated >= 50


def test_config_rejects_bad_linkage():
    """Negative chromosome counts or non-positive lengths are refused."""
    with pytest.raises(ValueError):
        SimulatorConfig(chromosomes=-1)
    with pytest.raises(ValueError):
        SimulatorConfig(chromosomes=2, chromosome_morgans=0)


def _pedigree(n: int, sizes: tuple[int, ...], gaps: tuple[int, ...] = (), seed: int = 0):
    """A two-sex pedigree with the first sample at generation 5.

    Args:
        n: Population size N.
        sizes: Sample sizes.
        gaps: Generations between samples.
        seed: Seed.

    Returns:
        The pedigree and a generator for the next draws.
    """
    from neuralne.simulate.wright_fisher import draw_pedigree

    rng = np.random.default_rng(seed)
    design = SamplingDesign(sizes, 10, gaps)
    return draw_pedigree(n, design, 5, rng), rng


def test_sample_genotypes_shape_map_and_spectrum():
    """One genotype matrix per sample, an ordered map, and a neutral spectrum of kept sites."""
    pytest.importorskip("msprime")
    from neuralne.simulate.linkage import sample_genotypes

    pedigree, rng = _pedigree(60, (25, 20), (2,))
    linkage = place_loci(400, 4, 1.0, rng)
    genotypes = sample_genotypes(pedigree, linkage, rng)
    assert [g.shape for g in genotypes] == [(25, 400), (20, 400)]
    assert linkage.n_loci == 400 and np.all(np.diff(linkage.chromosome) >= 0)
    assert all(g.min() >= 0 and g.max() <= 2 for g in genotypes)
    counts = np.concatenate(genotypes).sum(axis=0)
    kept = counts > 0
    # Sites not kept (weighting) are returned monomorphic; a kept site's mutation sits below
    # its genealogy's root, so it segregates in the samples.
    assert 0.2 < kept.mean() < 1 and counts[kept].max() < 90
    # Standard neutral spectrum: singletons are the commonest class (P(i) ~ 1/i).
    assert np.mean(counts == 1) > np.mean(counts == 2) > np.mean(counts == 10)


def test_sample_genotypes_carry_linkage_ld():
    """Loci on one short chromosome are in more LD than loci on different ones."""
    pytest.importorskip("msprime")
    from neuralne.simulate.linkage import sample_genotypes

    pedigree, rng = _pedigree(20, (40,), seed=5)
    linkage = place_loci(300, 2, 0.05, rng)
    (genotypes,) = sample_genotypes(pedigree, linkage, rng)
    poly = genotypes.std(axis=0) > 0
    r = np.corrcoef(genotypes[:, poly].T.astype(float)) ** 2
    chromosome = linkage.chromosome[poly]
    same = chromosome[:, None] == chromosome[None, :]
    off = ~np.eye(len(r), dtype=bool)
    assert np.nanmean(r[same & off]) > 2 * np.nanmean(r[~same])


def test_sample_genotypes_recombine_between_neighbouring_loci():
    """Two loci on a long chromosome recombine freely; on a tiny one they stay together.

    Regression: msprime takes the breakpoint between sites j - 1 and j from the rate on
    [j, j + 1), so their genealogies must differ (r² near zero); rates shifted one interval left
    would leave them on one tree (high r²).
    """
    pytest.importorskip("msprime")
    from neuralne.simulate.linkage import sample_genotypes

    def mean_r2(length: float) -> float:
        values = []
        for seed in range(80):
            pedigree, rng = _pedigree(30, (30,), seed=seed)
            linkage = place_loci(2, 1, length, rng)
            (genotypes,) = sample_genotypes(pedigree, linkage, rng)
            if genotypes.sum(axis=0).min() >= 3:  # r² of very rare alleles is too noisy
                values.append(np.corrcoef(genotypes.T.astype(float))[0, 1] ** 2)
        return float(np.mean(values))

    loose, tight = mean_r2(20.0), mean_r2(1e-6)
    assert loose < 0.1 < tight


def test_founder_era_mutations_only_above_the_founders():
    """Mutations fall only on branch length older than the founders (none inside the pedigree).

    Each site's carriers must be the samples below a branch that reaches above the founder
    time, and each site's weight is the genealogy's branch length above it.
    """
    msprime = pytest.importorskip("msprime")
    from neuralne.simulate.linkage import _founder_era_mutations

    ts = msprime.sim_ancestry(10, population_size=50, sequence_length=40, random_seed=3)
    tree = ts.first()
    founder_time = float(np.median(ts.nodes_time[ts.nodes_time > 0]))
    allowed = {
        frozenset(tree.samples(u))
        for u in tree.nodes()
        if u != tree.root and ts.nodes_time[tree.parent(u)] > founder_time
    }
    weight, carriers = _founder_era_mutations(ts, founder_time, np.random.default_rng(1))
    for site in range(40):
        assert frozenset(np.flatnonzero(carriers[:, site])) in allowed
    clipped = sum(
        max(0.0, ts.nodes_time[tree.parent(u)] - max(ts.nodes_time[u], founder_time))
        for u in tree.nodes()
        if u != tree.root
    )
    assert np.allclose(weight, clipped)


def test_simulate_dataset_with_coalescent_founders():
    """The linkage scenario end to end: msprime through the pedigree, exact L loci."""
    pytest.importorskip("msprime")
    config = SimulatorConfig(chromosomes=3, founders="coalescent")
    data = simulate_dataset(SamplingDesign.one_sample(30, 80), 60, np.random.default_rng(6), config)
    assert data.samples[0].shape == (30, 80)
    assert 55 < data.ne < 70  # realized pedigree Ne around N, as for ideal data


def test_coalescent_founders_need_linkage():
    """Coalescent founders without a genetic map, or an unknown founder model, are refused."""
    with pytest.raises(ValueError, match="linked"):
        SimulatorConfig(founders="coalescent")
    with pytest.raises(ValueError, match="founders"):
        SimulatorConfig(chromosomes=2, founders="msprime")


def test_linked_simulation_retries_and_gives_up():
    """A linked chunk with too few passing loci is redrawn bigger; an impossible one fails fast."""
    from neuralne.simulate import SimulationError
    from neuralne.simulate.wright_fisher import LINKED_FIRST_PASS_RATE

    design = SamplingDesign.one_sample(6, 40)
    config = SimulatorConfig(chromosomes=2, maf=0.3, duration=(8, 8))
    data = simulate_dataset(design, 4, np.random.default_rng(7), config)
    assert data.samples[0].shape == (6, 40)
    first_chunk = math.ceil(1.2 * 40 / LINKED_FIRST_PASS_RATE)
    assert data.loci_simulated > first_chunk  # the first genome was too small: redrawn
    strict = SimulatorConfig(chromosomes=2, maf=0.45, duration=(8, 8), max_loci_factor=5)
    with pytest.raises(SimulationError, match="linked loci"):
        simulate_dataset(design, 4, np.random.default_rng(7), strict)


def test_gamete_choice_skips_empty_chromosomes():
    """Chromosomes without loci are allowed (few loci on many chromosomes)."""
    rng = np.random.default_rng(8)
    linkage = place_loci(3, 10, 1.0, rng)
    assert gamete_choice(linkage, 5, rng).shape == (5, 3)


def test_sample_genotypes_when_lineages_meet_in_one_founder():
    """A genealogy with no founder-era branch gives a site that is never kept, not a crash.

    Regression: with N 10, two samples two generations after the founders, every sample
    lineage at a site can trace to one founder, so the founder-era length is 0 and the branch
    draw divided by zero (NaN probabilities).
    """
    pytest.importorskip("msprime")
    from neuralne.simulate.linkage import sample_genotypes
    from neuralne.simulate.wright_fisher import draw_pedigree

    rng = np.random.default_rng(116)
    pedigree = draw_pedigree(10, SamplingDesign((2,), 10, ()), 2, rng)
    linkage = place_loci(5, 1, 0.5, rng)
    (genotypes,) = sample_genotypes(pedigree, linkage, rng)
    assert genotypes.shape == (2, 5)


def test_pedigree_tables_map_samples_to_their_individuals():
    """Sample nodes come first sample first, in sample_members order, two per individual.

    The pedigree has unsampled generations, an extra sampled-only individual (sample larger
    than N) and a first-sample individual that is also an ancestor of the second sample.
    """
    msprime = pytest.importorskip("msprime")
    import tskit

    from neuralne.simulate.linkage import _pedigree_tables
    from neuralne.simulate.wright_fisher import Pedigree

    breeders = 4
    parents = [
        np.array([[0, 2], [1, 3], [0, 3], [1, 2]]),  # generation 1
        np.array([[0, 2], [1, 3], [0, 2], [1, 3], [0, 3]]),  # generation 2: 5 > N
        np.array([[0, 2], [1, 3], [0, 2], [1, 2]]),  # generation 3
    ]
    members = [np.array([1, 4]), np.array([0, 3])]  # gen 2 (incl. the extra one), gen 3
    pedigree = Pedigree(breeders, [4, 4, 5, 4], parents, [2, 3], members)
    tables, n_samples = _pedigree_tables(pedigree, msprime)
    assert n_samples == 8
    nodes = np.flatnonzero(tables.nodes.flags & tskit.NODE_IS_SAMPLE)
    individuals = tables.nodes.individual[nodes]
    assert np.all(individuals[0::2] == individuals[1::2])  # two nodes per individual
    # Kept rows, by generation: 0: all 4 (rows 0-3); 1: all 4 (4-7); 2: individuals 0, 1, 2, 4
    # (rows 8-11: sampled 1 and 4, and the parents 0, 1, 2 of generation 3's samples); 3: the
    # samples 0 and 3 (rows 12, 13).
    assert list(individuals[0::2]) == [9, 11, 12, 13]
    assert list(tables.nodes.time[nodes][0::2]) == [1.0, 1.0, 0.0, 0.0]  # time T - g
    parent_rows = tables.individuals.parents.reshape(-1, 2)
    assert list(parent_rows[13]) == [9, 10]  # sampled individual 1 is also a parent of 3


def test_sample_genotypes_with_sparse_chromosomes():
    """Many tiny chromosomes: some get no locus."""
    pytest.importorskip("msprime")
    from neuralne.simulate.linkage import sample_genotypes

    pedigree, rng = _pedigree(6, (5,), seed=9)
    linkage = place_loci(30, 40, 0.01, rng)
    (genotypes,) = sample_genotypes(pedigree, linkage, rng)
    assert genotypes.shape == (5, 30) and len(set(linkage.chromosome)) < 40


def test_genome_fields_sort_loci_and_convert_to_morgans():
    """Labels become sorted indices, cM become Morgans, lengths are the last positions."""
    from neuralne.simulate.linkage import genome_fields

    fields = genome_fields(np.array(["b", "a", "b", "a"]), np.array([50.0, 10.0, 20.0, 0.0]))
    assert fields == {
        "map_chromosome": (0, 0, 1, 1),
        "map_position": (0.0, 0.1, 0.2, 0.5),
        "map_lengths": (0.1, 0.5),
    }
    plain = genome_fields(np.array(["2", "1", "2"]), None, morgans=0.5)
    assert plain == {"map_chromosome": (0, 1, 1), "map_position": (), "map_lengths": (0.5, 0.5)}


def test_place_on_map_keeps_candidates_in_their_loci_cells():
    """With positions: candidates fall up to half of the way to the nearer midpoint."""
    from neuralne.simulate.linkage import place_on_map

    chromosome = np.array([0, 0, 0, 1])
    position = np.array([0.1, 0.3, 0.3, 0.2])  # a tie on chromosome 0
    lengths = np.array([0.6, 0.2])
    linkage = place_on_map(chromosome, position, lengths, 500, np.random.default_rng(0))
    assert linkage.n_loci == 2000 and np.all(np.diff(linkage.chromosome) >= 0)
    cells = linkage.position.reshape(4, 500)
    # A gap of 0.2 between the first two, so 0.05 each side of the first; none between the tied
    # two, though the other side is empty. The last is alone, so where it lies does not matter.
    ends = np.array([[0.05, 0.15], [0.3, 0.3], [0.3, 0.3]])
    np.testing.assert_allclose(cells[:3].min(axis=1), ends[:, 0], atol=0.001)
    np.testing.assert_allclose(cells[:3].max(axis=1), ends[:, 1], atol=0.001)
    assert np.ptp(cells[3]) == pytest.approx(1, abs=0.02) and cells[3].min() >= 0
    assert np.all(linkage.position <= linkage.lengths[linkage.chromosome])
    plain = place_on_map(chromosome, None, np.array([1.0, 2.0]), 400, np.random.default_rng(1))
    assert np.bincount(plain.chromosome).tolist() == [1200, 400]
    assert plain.position[plain.chromosome == 1].max() > 1.5  # uniform over its 2 Morgans


def test_where_positions_start_on_a_chromosome_does_not_matter():
    """Regression (review): the first cell reached down to 0, the last none beyond."""
    from neuralne.simulate.linkage import place_on_map

    chromosome, position = np.array([0, 0, 0, 1, 1]), np.array([0.0, 0.1, 0.4, 0.0, 0.3])
    gaps = []
    for start in (0.0, 0.8):
        lengths = np.array([0.4, 0.3]) + start
        linkage = place_on_map(chromosome, position + start, lengths, 50, np.random.default_rng(0))
        assert linkage.position.min() >= 0
        gaps.append(np.diff(linkage.position)[np.diff(linkage.chromosome) == 0])
    np.testing.assert_allclose(gaps[0], gaps[1], atol=1e-12)


def test_closest_passing_takes_the_closest_left_on_the_chromosome():
    """Each data locus's own closest candidate that passes; without one, the closest free one."""
    from neuralne.simulate.linkage import LinkageMap
    from neuralne.simulate.wright_fisher import _closest_passing

    # Three loci at 1, 2 and 9 on one chromosome, and one at 9 on another, four candidates each.
    around = np.array([-0.4, -0.1, 0.2, 0.3])
    near = np.array([1.0, 2.0, 9.0, 9.0])
    position = (near[:, None] + around).ravel()
    linkage = LinkageMap(np.repeat([0, 0, 0, 1], 4), position, np.array([10.0, 10.0]), near)

    def closest(passing, seed=0):
        mask = np.zeros(16, bool)
        mask[passing] = True
        return _closest_passing(mask, linkage, np.random.default_rng(seed)).tolist()

    assert closest(range(16)) == [1, 5, 9, 13]
    assert closest([0, 2, 3, 6, 7, 8, 12]) == [2, 6, 8, 12]
    # The third has none: the closest free one is the second's, not one across at 12, or 5 or 6.
    assert closest([1, 5, 6, 7, 12, 13]) == [1, 5, 7, 13]
    # The second has none: closest by distance, not by place in the row, where 8 is nearer than 0.
    assert closest([0, 1, 8, 9, 10, 12]) == [1, 0, 9, 12]
    # The last two of the first chromosome have none, and share what the first leaves.
    for seed in range(5):
        chosen = closest([0, 1, 2, 12, 13], seed)
        assert chosen[0] == 1 and set(chosen[1:3]) == {0, 2} and chosen[3] == 13


@pytest.mark.parametrize("positions", [(0.0, 5.0, 12.0, 20.0), (0.0, 0.05, 0.1, 150.0)])
def test_linkage_on_a_map_is_as_at_the_datas_positions(positions):
    """Regression (review): bunched together, r2 was twice as high; in groups, half as high."""
    pytest.importorskip("msprime")
    from neuralne.simulate import wright_fisher
    from neuralne.simulate.linkage import LinkageMap, genome_fields

    def excess(seed):
        rng, found = np.random.default_rng(seed), []
        for _ in range(60):
            dataset = simulate_dataset(SamplingDesign((40,), 40, ()), 100, rng, config)
            r2 = np.corrcoef(dataset.samples[0].T) ** 2
            same = dataset.locus_chromosome[:, None] == dataset.locus_chromosome
            pairs = np.triu(np.ones_like(same), 1)
            found.append(r2[same & pairs].mean() - r2[~same & pairs].mean())
        return np.mean(found)

    fields = genome_fields(np.repeat(np.arange(10), 4), np.tile(positions, 10))
    config = SimulatorConfig(founders="coalescent", maf=0.05, **fields)
    placed = excess(1)

    def exactly(chromosome, position, lengths, per_locus, rng):
        at = np.repeat(position, per_locus)
        return LinkageMap(np.repeat(chromosome, per_locus), at, lengths, position)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(wright_fisher, "place_on_map", exactly)
        assert placed / excess(2) == pytest.approx(1.05, abs=0.35)


def test_a_chromosome_that_falls_short_gets_more_candidates(monkeypatch):
    """Regression (review): the second try took what was left of the budget, and was the last."""
    pytest.importorskip("msprime")
    from neuralne.simulate import wright_fisher
    from neuralne.simulate.linkage import genome_fields

    tried = []

    def passing(samples, *_):
        tried.append(samples[0].shape[1] // 40)
        mask = np.ones(samples[0].shape[1], bool)
        mask[: tried[-1]] = len(tried) == 4  # none on the first chromosome until the fourth try
        return mask

    monkeypatch.setattr(wright_fisher, "passing_loci", passing)
    config = SimulatorConfig(
        founders="coalescent", maf=0.05, **genome_fields(np.arange(40), np.zeros(40))
    )
    dataset = simulate_dataset(SamplingDesign((5,), 40, ()), 50, np.random.default_rng(0), config)
    assert tried == [16, 32, 64, 128]  # 50 for each locus was the most
    assert dataset.loci_simulated == 40 * sum(tried)


def test_config_with_a_map_sets_the_chromosome_number_and_round_trips():
    """The map fields fix `chromosomes`, survive JSON, and get their own registry label."""
    import json
    from dataclasses import asdict

    fields = {"map_chromosome": (0, 0, 1), "map_position": (0.1, 0.4, 0.2),
              "map_lengths": (0.4, 0.2)}  # fmt: skip
    config = SimulatorConfig(founders="coalescent", **fields)
    assert config.chromosomes == 2 and config.has_map and config.linked
    again = SimulatorConfig(**json.loads(json.dumps(asdict(config))))
    assert again == config
    assert config.linkage_label.startswith("map-positions-")
    chromosomes_only = SimulatorConfig(founders="coalescent", map_chromosome=(0, 0, 1),
                              map_lengths=(1.0, 1.0))  # fmt: skip
    assert chromosomes_only.linkage_label.startswith("map-chromosomes-")


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"founders": "independent"}, "coalescent founders"),
        ({"chromosomes": 3}, "leave chromosomes at 0"),
        ({"map_chromosome": (1, 0, 0)}, "sorted indices"),
        ({"map_position": (0.4, 0.1, 0.2)}, "ascend"),
        ({"map_position": (0.1, 0.5, 0.2)}, "within 0..length"),
        ({"map_lengths": ()}, "needs map_chromosome and map_lengths"),
    ],
)
def test_config_refuses_malformed_maps(changes, message):
    """Bad map fields or combinations are refused with a reason."""
    fields = {"founders": "coalescent", "map_chromosome": (0, 0, 1),
              "map_position": (0.1, 0.4, 0.2), "map_lengths": (0.4, 0.2)}  # fmt: skip
    with pytest.raises(ValueError, match=message):
        SimulatorConfig(**(fields | changes))


def test_simulate_dataset_on_a_known_map_keeps_the_data_counts_per_chromosome():
    """Every dataset keeps the map's loci per chromosome, at positions within the genome."""
    pytest.importorskip("msprime")
    from neuralne.simulate.linkage import genome_fields

    rng = np.random.default_rng(3)
    chromosome = np.repeat(["1", "2", "3"], [20, 8, 2])
    position = np.concatenate([np.sort(rng.random(20)) * 80, [5, 6, 7, 8, 9, 10, 11, 90], [0, 0]])
    config = SimulatorConfig(founders="coalescent", **genome_fields(chromosome, position))
    design = SamplingDesign((20,), 30, ())
    dataset = simulate_dataset(design, 80, rng, config)
    assert dataset.samples[0].shape == (20, 30) and dataset.chromosomes == 3
    assert np.bincount(dataset.locus_chromosome).tolist() == [20, 8, 2]
    assert dataset.locus_position.dtype == np.float32
    assert np.all(dataset.locus_position >= 0)
    # In the data's order the loci are close to its positions, but for where a chromosome starts.
    for c, atol in ((0, 0.05), (1, 0.05), (2, 0)):
        placed = np.sort(dataset.locus_position[dataset.locus_chromosome == c])
        gaps = np.diff(np.sort(position[chromosome == str(c + 1)])) / 100
        np.testing.assert_allclose(np.diff(placed), gaps, atol=atol)

    plain = SimulatorConfig(founders="coalescent", **genome_fields(chromosome, None))
    dataset = simulate_dataset(design, 80, rng, plain)
    assert np.all(dataset.locus_position == -1)
    with pytest.raises(ValueError, match="the known map has 30 loci but the design 40"):
        simulate_dataset(SamplingDesign((20,), 40, ()), 80, rng, plain)


def test_known_map_datasets_survive_storage(tmp_path):
    """Batches of known-map datasets keep each locus's chromosome and position."""
    pytest.importorskip("msprime")
    from neuralne.simulate import load_batch, save_batch, simulate_batch
    from neuralne.simulate.linkage import genome_fields
    from neuralne.simulate.prior import LogUniformPrior

    chromosome = np.repeat(["a", "b"], 10)
    config = SimulatorConfig(founders="coalescent", **genome_fields(chromosome, None))
    batch = simulate_batch(SamplingDesign((10,), 20, ()), 2, 0, LogUniformPrior(20, 60), config)
    loaded = load_batch(save_batch(tmp_path / "b.npz", batch))
    for before, after in zip(batch.datasets, loaded.datasets, strict=True):
        np.testing.assert_array_equal(before.locus_chromosome, after.locus_chromosome)
        np.testing.assert_array_equal(before.locus_position, after.locus_position)
    assert loaded.config == config


def test_candidates_per_locus_cover_the_worst_chromosome():
    """Few loci or a low pass rate on any chromosome raise the candidates for every locus."""
    from neuralne.simulate.wright_fisher import _candidates_per_locus

    assert _candidates_per_locus(np.array([400]), np.array([0.25])) == 5  # margin 1.2
    # Two loci need a margin of 1 + 3 / sqrt(2) = 3.12 over their rate 0.5.
    assert _candidates_per_locus(np.array([400, 2]), np.array([0.25, 0.5])) == 7
    assert _candidates_per_locus(np.array([10]), np.array([1e-9])) == 98  # rate floored at 0.02
