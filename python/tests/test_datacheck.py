"""Tests for the prior-predictive data check."""

import numpy as np
import pandas as pd
import pytest

from neuralne.datacheck import (
    compare_statistics,
    cross_kinship,
    dataset_statistics,
    prior_predictive_check,
    sample_statistics,
    simulated_statistics,
)
from neuralne.design import SamplingDesign
from neuralne.simulate import simulate_dataset
from neuralne.simulate.filters import passing_loci
from neuralne.simulate.wright_fisher import SimulatorConfig


def test_snp_statistics_on_known_values():
    """He (unbiased), Ho, FIS, MAF and missingness of a hand-made sample."""
    sample = np.array([[0, 1], [1, 1], [2, 1], [-1, 0]], np.int8)
    stats = sample_statistics(sample)
    # Locus 0: p = 3/6, He = 0.5 * 6/5; locus 1: p = 3/8, He = 2 * 3/8 * 5/8 * 8/7.
    he = (0.5 * 6 / 5 + 2 * 3 / 8 * 5 / 8 * 8 / 7) / 2
    assert stats["he"] == pytest.approx(he)
    assert stats["ho"] == pytest.approx((1 / 3 + 3 / 4) / 2)
    assert stats["fis"] == pytest.approx(1 - stats["ho"] / he)
    assert stats["maf"] == pytest.approx((0.5 + 3 / 8) / 2)
    assert stats["missing"] == pytest.approx(1 / 8)


def test_microsatellite_statistics():
    """Alleles per locus and heterozygosity from allele codes; no SNP-only statistics."""
    alleles = np.array([[[1, 2], [5, 5]], [[2, 3], [5, 6]], [[1, 1], [-1, -1]]])
    stats = sample_statistics(alleles)
    assert stats["alleles"] == pytest.approx((3 + 2) / 2)
    assert stats["ho"] == pytest.approx((2 / 3 + 1 / 2) / 2)
    assert "r2" not in stats and "maf" not in stats


def test_temporal_statistics_include_frequency_change():
    """Each sample gets its own statistics and consecutive samples a frequency change."""
    design = SamplingDesign((20, 20, 20), 30, (1, 2))
    data = simulate_dataset(design, 50.0, np.random.default_rng(0))
    stats = dataset_statistics(data.samples)
    assert {"he[1]", "he[3]", "r2[2]", "fb[1-2]", "fb[2-3]", "kin[1-2]", "kin[2-3]"} <= set(stats)
    assert stats["fb[2-3]"] > 0


def test_check_flags_structure_and_ties_sit_mid_rank():
    """Two pooled populations fail on FIS; a statistic shared by all simulations is not flagged."""
    rng = np.random.default_rng(1)
    design = SamplingDesign.one_sample(40, 150)
    a = simulate_dataset(SamplingDesign.one_sample(20, 300), 300.0, rng).samples[0]
    b = simulate_dataset(SamplingDesign.one_sample(20, 300), 300.0, rng).samples[0]
    mixed = np.concatenate([a, b])
    mixed = mixed[:, passing_loci([mixed], 0.0, 0.0)][:, :150]
    table = prior_predictive_check([mixed], design, n=60, seed=2).set_index("statistic")
    assert table.loc["fis", "outside"] and table.loc["fis", "percentile"] > 0.99
    assert table.loc["missing", "percentile"] == 0.5
    assert not table.loc["missing", "outside"]


def test_a_single_sample_statistics_carry_no_index():
    """One sample's statistics are named as in the documentation, without `[1]`."""
    design = SamplingDesign.one_sample(20, 30)
    data = simulate_dataset(design, 50.0, np.random.default_rng(0))
    stats = dataset_statistics(data.samples)
    assert {"he", "ho", "fis", "missing", "maf", "r2", "het_only"} <= set(stats)
    assert not any("[" in name for name in stats)


def test_frequency_change_on_known_values():
    """F_b is the mean of (p1 - p2)² / (p̄(1 - p̄)) over loci, between consecutive samples."""
    first = np.array([[0, 2], [0, 2]], np.int8)  # p = 0, 1
    second = np.array([[2, 1], [0, 1]], np.int8)  # p = 0.5, 0.5
    # Locus 0: 0.25 / (0.25 * 0.75); locus 1: 0.25 / (0.75 * 0.25).
    assert dataset_statistics([first, second])["fb[1-2]"] == pytest.approx(4 / 3)


def test_uncalled_microsatellite_locus_is_left_out():
    """A locus with no calls in a sample counts in none of He, Ho and alleles."""
    alleles = np.array([[[1, 2], [-1, -1]], [[2, 3], [-1, -1]], [[1, 1], [-1, -1]]])
    full = sample_statistics(alleles[:, :1])
    stats = sample_statistics(alleles)
    assert stats["he"] == pytest.approx(full["he"]) and stats["alleles"] == full["alleles"]
    assert stats["ho"] == pytest.approx(full["ho"])


def test_check_on_temporal_microsatellites(caplog):
    """Microsatellite data run end to end; a temporal design has no F_b, with a warning."""
    pytest.importorskip("msprime")
    design = SamplingDesign((10, 10), 4, (2,), alleles=(4, 4, 4, 4))
    data = simulate_dataset(design, 100.0, np.random.default_rng(4))
    table = prior_predictive_check(data.alleles, design, n=8, seed=1)
    assert {"alleles[1]", "he[2]"} <= set(table.statistic)
    assert not table.statistic.str.startswith("fb").any()
    assert "No frequency-change statistic" in caplog.text


def test_one_set_of_simulations_serves_several_datasets_of_a_design():
    """`compare_statistics` against shared simulations gives `prior_predictive_check`'s table."""
    design = SamplingDesign.one_sample(10, 20)
    simulated = simulated_statistics(design, n=12, seed=5)
    assert len(simulated) == 12
    for ne, seed in ((50.0, 1), (800.0, 2)):
        data = simulate_dataset(design, ne, np.random.default_rng(seed))
        shared = compare_statistics(data.samples, simulated)
        pd.testing.assert_frame_equal(
            shared, prior_predictive_check(data.samples, design, n=12, seed=5)
        )


def test_simulations_of_another_design_are_refused():
    """A dataset compared with simulations lacking its statistics (another design) raises."""
    simulated = simulated_statistics(SamplingDesign.one_sample(10, 20), n=4, seed=5)
    data = simulate_dataset(SamplingDesign((10, 10), 20, (1,)), 100.0, np.random.default_rng(1))
    with pytest.raises(ValueError, match="simulate the data's design"):
        compare_statistics(data.samples, simulated)


def test_het_only_share_counts_minor_alleles_never_homozygous_where_expected():
    """A locus counts when its minor allele has no homozygote but n q² >= 2; others do not."""
    from neuralne.datacheck import het_only_share

    n = 40
    # Locus 0: q = 0.25 all as heterozygotes (20 of 40), none homozygous: n q² = 2.5, counts.
    # Locus 1: same q with Hardy-Weinberg homozygotes: does not count.
    # Locus 2: q = 0.1 (8 heterozygotes): n q² = 0.4, too rare to count.
    # Locus 3: the counted allele is the major one (coded 2 = major homozygote), as locus 0.
    sample = np.zeros((n, 4), np.int8)
    sample[:20, 0] = 1
    sample[:3, 1], sample[3:17, 1] = 2, 1
    sample[:8, 2] = 1
    sample[:, 3] = 2
    sample[:20, 3] = 1
    assert het_only_share(sample) == pytest.approx(2 / 4)
    assert np.isnan(het_only_share(np.full((3, 2), -1, np.int8)))
    assert "het_only" in sample_statistics(sample)


def test_het_only_rises_with_the_genotype_artifact():
    """Heterozygote miscalls raise `het_only` over the same clean datasets."""
    from neuralne.simulate import simulate_indexed

    design = SamplingDesign.one_sample(50, 200)
    clean, dirty = [
        np.mean([dataset_statistics(simulate_indexed(design, 5, i, None, config).samples)
                 ["het_only"] for i in range(20)])
        for config in (SimulatorConfig(maf=0.05),
                       SimulatorConfig(maf=0.05, het_artifact_loci=0.2))
    ]  # fmt: skip
    assert dirty > 2 * clean


def test_cross_kinship_on_known_relationships():
    """A sample against itself scores about 1 (self), unrelated random samples about 0."""
    rng = np.random.default_rng(0)
    p = rng.uniform(0.1, 0.9, 400)
    sample = rng.binomial(2, p, (30, 400)).astype(np.int8)
    assert cross_kinship(sample, sample) == pytest.approx(1.0, abs=0.15)
    other = rng.binomial(2, p, (30, 400)).astype(np.int8)
    assert abs(cross_kinship(sample, other)) < 0.25  # the largest of 30 noisy values near 0
    sample[:, 0] = -1  # missing calls are left out of each pair's loci
    assert np.isfinite(cross_kinship(sample, other))
    assert np.isnan(cross_kinship(np.zeros((3, 5), np.int8), np.zeros((3, 5), np.int8)))


def test_cross_kinship_separates_the_sampling_plans():
    """Plan I samples hold parents of the next sample, so they score higher than Plan II."""
    design = SamplingDesign.temporal((30, 30), 200, (1,))

    def score(plan: str) -> float:
        """Mean statistic over a few datasets of N = 50 under one plan."""
        config = SimulatorConfig(maf=0.05, sampling_plan=plan)
        values = [cross_kinship(*simulate_dataset(design, 50, np.random.default_rng(s),
                                                  config).samples) for s in range(5)]  # fmt: skip
        return float(np.mean(values))

    assert score("I") > score("II") + 0.15


def test_cross_kinship_skips_an_uncalled_individual():
    """Regression: a later individual called at no kept locus is left out, without a warning."""
    import warnings

    rng = np.random.default_rng(1)
    earlier = rng.binomial(2, 0.5, (10, 50)).astype(np.int8)
    later = rng.binomial(2, 0.5, (10, 50)).astype(np.int8)
    later[0] = -1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        value = cross_kinship(earlier, later)
    assert value == pytest.approx(cross_kinship(earlier, later[1:]))
