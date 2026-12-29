"""Tests for the basic Wright-Fisher simulator, including checks against theory."""

import math

import numpy as np
import pytest

from neuralne.design import SamplingDesign
from neuralne.simulate import (
    LogUniformPrior,
    SimulationError,
    SimulatorConfig,
    simulate_batch,
    simulate_dataset,
    simulate_indexed,
)
from neuralne.simulate.filters import passing_loci
from neuralne.simulate.wright_fisher import (
    Pedigree,
    draw_pedigree,
    neutral_frequencies,
    pack,
    realized_ne,
    target_ne,
    transition_ne,
    transmit,
    unpack,
)
from neuralne.stats import harmonic_mean

ONE = SamplingDesign.one_sample(40, 120)
TWO = SamplingDesign.temporal((30, 50), 100, (3,))


def _mean_r2(genotypes: np.ndarray) -> float:
    """Mean squared Pearson correlation of genotype dosages over all locus pairs.

    Args:
        genotypes: (S, L) genotypes without missing data.

    Returns:
        Mean r^2.
    """
    g = genotypes.astype(float)
    z = (g - g.mean(0)) / g.std(0)
    r = z.T @ z / g.shape[0]
    upper = np.triu_indices(g.shape[1], 1)
    return float(np.mean(r[upper] ** 2))


def _het(haplotypes: np.ndarray) -> float:
    """Mean expected heterozygosity 2p(1-p) over loci.

    Args:
        haplotypes: (2N, L) haplotypes.

    Returns:
        Mean heterozygosity.
    """
    p = haplotypes.mean(axis=0)
    return float(np.mean(2 * p * (1 - p)))


# ---- output shape, filters, reproducibility ------------------------------------------------


def test_shapes_dtype_and_targets_one_sample():
    """One-sample output: (S, L) int8 genotypes in 0..2; realized target near nominal N."""
    ds = simulate_dataset(ONE, 87.4, np.random.default_rng(0))
    assert len(ds.samples) == 1
    assert ds.samples[0].shape == (40, 120)
    assert ds.samples[0].dtype == np.int8
    assert set(np.unique(ds.samples[0])) <= {0, 1, 2}
    assert ds.nominal_ne == 88  # rounded to an even size: 44 females, 44 males
    low, high = SimulatorConfig().duration
    assert low <= len(ds.transition_ne) <= high
    assert ds.ne == ds.transition_ne[-1]  # parents of the sampled generation
    assert ds.ne != 88  # realized, not nominal
    assert 0.5 * 88 < ds.ne < 2 * 88
    assert ds.loci_simulated >= 120


def test_every_returned_locus_passes_the_filters():
    """Exactly L loci are returned and all pass the MAF filter on the pooled samples."""
    cfg = SimulatorConfig(maf=0.1)
    ds = simulate_dataset(TWO, 50, np.random.default_rng(1), cfg)
    assert [s.shape for s in ds.samples] == [(30, 100), (50, 100)]
    assert passing_loci(ds.samples, cfg.maf, cfg.min_call_rate).all()


def test_default_keeps_every_polymorphic_locus_without_a_maf_threshold():
    """Default config: no filtering, so rare (MAF < 0.05) but polymorphic loci are kept."""
    ds = simulate_dataset(ONE, 200, np.random.default_rng(5))
    pooled = np.concatenate(ds.samples)
    freq = pooled.mean(axis=0) / 2
    minor = np.minimum(freq, 1 - freq)
    assert (minor > 0).all()
    assert (minor < 0.05).any()
    assert (pooled >= 0).all()  # complete data


def test_sample_may_exceed_nominal_size():
    """A sampled generation holds max(N, S), so S > N works and no individual repeats."""
    design = SamplingDesign.one_sample(60, 50)
    ds = simulate_dataset(design, 10, np.random.default_rng(2))
    assert ds.samples[0].shape == (60, 50)
    ped = draw_pedigree(10, design, first_generation=5, rng=np.random.default_rng(0))
    assert ped.sizes == [10, 10, 10, 10, 10, 60]
    assert ped.breeders == 10
    assert len(set(ped.sample_members[0].tolist())) == 60
    assert all(p.max() < 10 for p in ped.parents)  # only breeders are parents


def test_realized_ne_stays_n_after_enlarged_sampled_generation():
    """Realized Ne stays about N + 0.5 even after an enlarged (S > N) sampled generation.

    Regression: the transition leaving the enlarged generation was scored with S parents (about
    113 for N = 20, S = 100), biasing temporal targets up. Every transition and the temporal
    target must stay about N + 0.5 (two sexes, separate-sex Crow & Denniston).
    """
    rng = np.random.default_rng(7)
    design = SamplingDesign.temporal((100, 100), 50, (3,))
    per_transition, targets = [], []
    for _ in range(300):
        ped = draw_pedigree(20, design, first_generation=5, rng=rng)
        values = transition_ne(ped)
        per_transition.append(values)
        targets.append(target_ne(ped, values))
    per_transition = np.array(per_transition)
    for t in range(per_transition.shape[1]):
        assert harmonic_mean(per_transition[:, t]) == pytest.approx(20.5, rel=0.03)
    assert harmonic_mean(targets) == pytest.approx(20.5, rel=0.03)


def test_missing_data_applied_and_filtered():
    """With missingness, -1 appears and every locus still meets the call-rate filter."""
    cfg = SimulatorConfig(missing_rate=0.2, min_call_rate=0.7)
    ds = simulate_dataset(ONE, 200, np.random.default_rng(3), cfg)
    g = ds.samples[0]
    assert (g == -1).any()
    assert ((g >= 0).mean(axis=0) >= 0.7).all()


def test_same_seed_same_data_and_batch_reproducible():
    """A seed fixes the dataset; batch dataset i does not depend on the batch size."""
    a = simulate_dataset(ONE, 100, np.random.default_rng(5))
    b = simulate_dataset(ONE, 100, np.random.default_rng(5))
    np.testing.assert_array_equal(a.samples[0], b.samples[0])
    assert a.ne == b.ne
    small = simulate_batch(ONE, 2, seed=9)
    large = simulate_batch(ONE, 4, seed=9)
    for x, y in zip(small.datasets, large.datasets[:2], strict=True):
        assert x.ne == y.ne
        np.testing.assert_array_equal(x.samples[0], y.samples[0])


def test_indexed_dataset_matches_the_same_position_in_a_batch():
    """simulate_indexed(i) reproduces dataset i of simulate_batch with the same seed."""
    batch = simulate_batch(TWO, 4, seed=11)
    for i in (0, 3):
        single = simulate_indexed(TWO, 11, i)
        assert single.ne == batch.datasets[i].ne
        for a, b in zip(single.samples, batch.datasets[i].samples, strict=True):
            np.testing.assert_array_equal(a, b)


def test_batch_draws_nominal_ne_from_prior_and_is_timed():
    """Nominal Ne lies in the prior range; the batch carries its timing and settings."""
    prior = LogUniformPrior(20, 60)
    batch = simulate_batch(ONE, 5, seed=1, prior=prior)
    assert all(20 <= d.nominal_ne <= 60 for d in batch.datasets)
    assert batch.timing.wall_s > 0
    assert batch.timing.meta == {"design": ONE.key(), "n": 5}
    assert batch.prior == prior


def test_raises_when_loci_budget_exhausted():
    """If almost nothing can pass the filters, a SimulationError is raised, not a hang."""
    cfg = SimulatorConfig(maf=0.49, max_loci_factor=1)
    with pytest.raises(SimulationError, match="passed"):
        simulate_dataset(SamplingDesign.one_sample(20, 200), 10, np.random.default_rng(0), cfg)


def test_rejects_nominal_ne_below_two():
    """Ne below 2 is not a population."""
    with pytest.raises(ValueError, match="nominal_ne must be"):
        simulate_dataset(ONE, 1.2, np.random.default_rng(0))


@pytest.mark.parametrize(
    "kwargs",
    [{"duration": (0, 3)}, {"duration": (5, 3)}, {"max_loci_factor": 0}],
)
def test_config_validation(kwargs):
    """Invalid settings are rejected."""
    with pytest.raises(ValueError):
        SimulatorConfig(**kwargs)


def test_prior_validation_and_scalar_draw():
    """Prior bounds are checked; a single draw is a float in range."""
    with pytest.raises(ValueError):
        LogUniformPrior(100, 50)
    x = LogUniformPrior(10, 20).sample(np.random.default_rng(0))
    assert isinstance(x, float)
    assert 10 <= x <= 20


# ---- pedigree, packing and transmission ----------------------------------------------------


def test_pedigree_sampling_generations_follow_gaps():
    """Samples come from the first generation and then after each gap."""
    design = SamplingDesign.temporal((5, 6, 7), 10, (2, 4))
    ped = draw_pedigree(30, design, first_generation=8, rng=np.random.default_rng(0))
    assert ped.sample_generations == [8, 10, 14]
    assert len(ped.parents) == 14
    assert [m.shape for m in ped.sample_members] == [(5,), (6,), (7,)]
    assert all(p.shape == (30, 2) for p in ped.parents)


@pytest.mark.parametrize("n_loci", [1, 63, 64, 65, 200])
def test_pack_unpack_round_trip(n_loci):
    """Packing is lossless for any number of loci, including partial words."""
    haps = np.random.default_rng(0).integers(0, 2, size=(6, n_loci), dtype=np.uint8)
    packed = pack(haps)
    assert packed.dtype == np.uint64
    assert packed.shape == (6, math.ceil(n_loci / 64))
    np.testing.assert_array_equal(unpack(packed, n_loci), haps)


def test_transmit_passes_parental_alleles():
    """Offspring of homozygous parents inherit exactly their alleles."""
    haps = np.zeros((4, 70), dtype=np.uint8)
    haps[2:] = 1  # parent 0 is all 0, parent 1 is all 1
    child = unpack(transmit(pack(haps), np.array([[0, 1], [1, 1]]), np.random.default_rng(0)), 70)
    assert (child[0] == 0).all()
    assert (child[1:] == 1).all()


def test_transmit_is_a_fair_coin_per_locus():
    """A heterozygous parent passes each allele half the time, independently across loci."""
    haps = np.zeros((2, 4000), dtype=np.uint8)
    haps[1] = 1
    child = unpack(transmit(pack(haps), np.zeros((500, 2), int), np.random.default_rng(1)), 4000)
    assert child.mean() == pytest.approx(0.5, abs=0.005)


# ---- realized Ne (Jones, Ovenden & Wang 2016 principle) ------------------------------------


def test_realized_ne_known_values():
    """Separate-sex Crow & Denniston (Jones et al. 2016, eq. 5) on hand-built transitions."""
    # Breeders 0, 1 female and 2, 3 male; 4 offspring; each parent has exactly 2: Vk = 0.
    even = np.array([[0, 2], [1, 3], [0, 2], [1, 3]])
    assert realized_ne(4, even) == pytest.approx((2 * 4 - 2) / (2 - 1 + 0) + 0.5)
    # One mother and one father produce everything: k = (4, 0, 4, 0), mean 2, var 4.
    one = np.array([[0, 2]] * 4)
    assert realized_ne(4, one) == pytest.approx((2 * 4 - 2) / (2 - 1 + 4 / 2) + 0.5)


@pytest.mark.parametrize("n", [10, 50])
def test_realized_ne_harmonic_mean_matches_theory_for_two_sex_wright_fisher(n):
    """Over many generations, the harmonic mean of realized Ne is N + 0.5.

    With N/2 of each sex mating at random, k = 2 and E[Vk] = 2 - 4/N, so eq. 5 gives N + 0.5
    (ONeSAMP: Ne slightly exceeds the number of adults). 1/Ne (not Ne) is what averages
    correctly: the arithmetic mean sits above, one more reason Ne is only averaged harmonically.
    """
    rng = np.random.default_rng(4)
    design = SamplingDesign.one_sample(2, 2)
    values = np.array(
        [realized_ne(n, draw_pedigree(n, design, 1, rng).parents[0]) for _ in range(8000)]
    )
    assert harmonic_mean(values) == pytest.approx(n + 0.5, rel=0.005)
    assert np.mean(values) > n + 0.5  # the arithmetic mean is biased upwards
    assert np.std(values) > 0.01 * n  # and realized Ne does vary between generations


def test_targets_are_realized_one_sample_and_harmonic_temporal():
    """One sample: transition into the sampled generation. Temporal: harmonic mean between."""
    sizes = [5] * 7
    ped = Pedigree(5, sizes, [np.zeros((5, 2), int)] * 6, [2, 5], [np.arange(2), np.arange(2)])
    per = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
    assert target_ne(ped, per) == pytest.approx(harmonic_mean([30.0, 40.0, 50.0]))
    ped_one = Pedigree(5, sizes, [np.zeros((5, 2), int)] * 6, [4], [np.arange(2)])
    assert target_ne(ped_one, per) == 40.0
    assert transition_ne(ped_one).shape == (6,)


def test_temporal_dataset_target_matches_its_transitions():
    """A simulated temporal dataset's target is the harmonic mean of its own transitions."""
    ds = simulate_dataset(TWO, 80, np.random.default_rng(6))
    expected = harmonic_mean(ds.transition_ne[-TWO.span :])
    assert ds.ne == pytest.approx(expected)


def test_temporal_dataset_simulates_duration_plus_gaps_generations():
    """Total generations = ONeSAMP-style duration t ~ U{2..8} before the first sample + gaps."""
    rng = np.random.default_rng(8)
    totals = {len(simulate_dataset(TWO, 40, rng).transition_ne) for _ in range(60)}
    assert totals == set(range(2 + TWO.span, 8 + TWO.span + 1))


def test_fixed_duration():
    """duration=(t, t) fixes the generation of the first sample."""
    ds = simulate_dataset(ONE, 40, np.random.default_rng(0), SimulatorConfig(duration=(5, 5)))
    assert len(ds.transition_ne) == 5


def test_two_sexes_mate_at_random_without_selfing():
    """Mothers are the first N/2 breeders, fathers the rest; odd or tiny N is refused."""
    ped = draw_pedigree(30, ONE, first_generation=3, rng=np.random.default_rng(1))
    for parents in ped.parents:
        assert (parents[:, 0] < 15).all()
        assert (parents[:, 1] >= 15).all()
        assert (parents[:, 1] < 30).all()
    for bad in (31, 0):
        with pytest.raises(ValueError, match="even"):
            draw_pedigree(bad, ONE, first_generation=3, rng=np.random.default_rng(1))


def test_founder_frequencies_follow_the_neutral_spectrum():
    """P(i copies of 2N) is proportional to 1/i (standard neutral site-frequency spectrum)."""
    n_copies = 40
    freq = neutral_frequencies(n_copies, 200_000, np.random.default_rng(3))
    counts = np.bincount(np.rint(freq * n_copies).astype(int), minlength=n_copies)
    harmonic = sum(1 / i for i in range(1, n_copies))
    assert counts[0] == 0
    assert counts[n_copies - 1] > 0
    assert counts[1] / len(freq) == pytest.approx(1 / harmonic, rel=0.02)
    assert counts[4] / len(freq) == pytest.approx(1 / (4 * harmonic), rel=0.05)


# ---- agreement with population-genetic theory ----------------------------------------------


def test_heterozygosity_decays_at_wright_fisher_rate():
    """Theory: E[H_t] = H_0 (1 - 1/(2 Ne))^t with Ne = N + 0.5 (two sexes). Many pedigrees."""
    rng = np.random.default_rng(2)
    n, t, n_loci = 20, 20, 300
    design = SamplingDesign.one_sample(2, 2)
    ratios = []
    for _ in range(120):
        ped = draw_pedigree(n, design, first_generation=t, rng=rng)
        haps = (rng.random((2 * n, n_loci)) < rng.beta(1, 1, n_loci)).astype(np.uint8)
        h0 = _het(haps)
        packed = pack(haps)
        for parents in ped.parents:
            packed = transmit(packed, parents, rng)
        ratios.append(_het(unpack(packed, n_loci)) / h0)
    assert np.mean(ratios) == pytest.approx((1 - 1 / (2 * (n + 0.5))) ** t, rel=0.03)


@pytest.mark.parametrize("ne", [25, 100])
def test_ld_drift_signal_recovers_realized_ne(ne):
    """Theory: drift LD among unlinked loci gives back Ne through the LD-method relation.

    The sampling part of r^2 is removed by permuting each locus across individuals; the rest
    is converted with Waples (2006): Ne = (1/3 + sqrt(1/9 - 2.76 r'^2)) / (2 r'^2), and
    compared with the harmonic mean of the datasets' realized targets. As in practice with the
    LD method, only loci with sample MAF >= 0.05 enter the estimate: rare alleles bias it upwards
    (Waples & Do 2010), and the unfiltered neutral spectrum has many (128 vs 103 at Ne = 100
    without the restriction). This is the estimator's choice; the simulated data stay unfiltered.
    """
    rng = np.random.default_rng(11)
    design = SamplingDesign.one_sample(100, 300)
    drift_r2, targets = [], []
    for _ in range(6):
        ds = simulate_dataset(design, ne, rng)
        g = ds.samples[0]
        freq = g.mean(axis=0) / 2
        g = g[:, np.minimum(freq, 1 - freq) >= 0.05]
        permuted = np.column_stack([rng.permutation(g[:, j]) for j in range(g.shape[1])])
        drift_r2.append(_mean_r2(g) - _mean_r2(permuted))
        targets.append(ds.ne)
    r2p = float(np.mean(drift_r2))
    ne_hat = (1 / 3 + math.sqrt(max(1 / 9 - 2.76 * r2p, 0))) / (2 * r2p)
    assert ne_hat == pytest.approx(harmonic_mean(targets), rel=0.2)


def test_tiny_sample_from_tiny_population_stays_within_the_loci_budget(caplog):
    """S = 2 from N = 10 keeps only polymorphic loci but needs at most ~8x, well under 50x."""
    design = SamplingDesign.one_sample(2, 100)
    rng = np.random.default_rng(0)
    factors = [simulate_dataset(design, 10, rng).loci_simulated / 100 for _ in range(30)]
    assert max(factors) < 10
    assert "few loci pass" not in caplog.text


def test_warns_when_many_loci_are_needed(caplog):
    """A dataset needing more than 10x the target loci logs a warning (but still succeeds)."""
    cfg = SimulatorConfig(maf=0.45)  # about 25x the target loci are needed
    simulate_dataset(SamplingDesign.one_sample(10, 50), 20, np.random.default_rng(1), cfg)
    assert "few loci pass" in caplog.text


def test_founder_scale_shifts_the_founder_spectrum():
    """A larger historical population leaves more rare alleles; a smaller one fewer."""
    from neuralne.simulate import SimulatorConfig, simulate_dataset

    design = SamplingDesign.one_sample(50, 300)

    def rare_fraction(scale: float) -> float:
        """Fraction of loci whose minor allele has fewer than 5 copies in the sample."""
        config = SimulatorConfig(founder_scale=scale, duration=(2, 2))
        sample = simulate_dataset(design, 200, np.random.default_rng(13), config).samples[0]
        counts = sample.sum(axis=0)
        return float(np.mean(np.minimum(counts, 100 - counts) < 5))

    assert rare_fraction(10) > rare_fraction(1) > rare_fraction(0.1)
    with pytest.raises(ValueError, match="founder_scale"):
        SimulatorConfig(founder_scale=0)
    with pytest.raises(ValueError, match="independent founders"):
        SimulatorConfig(chromosomes=2, founders="coalescent", founder_scale=2)


def test_founder_power_gives_a_rare_variant_excess():
    """Power 2 lowers heterozygosity and shifts loci to MAF 0.05-0.10 after a MAF 0.05 filter."""
    from neuralne.simulate import SimulatorConfig, simulate_dataset

    design = SamplingDesign.one_sample(50, 300)

    def spectrum(power: float) -> tuple[float, float]:
        """Mean heterozygosity and share of loci at MAF 0.05-0.10 (MAF 0.05 data)."""
        # About 1% of power-2 founder loci pass MAF 0.05: a bigger loci budget.
        config = SimulatorConfig(founder_power=power, maf=0.05, max_loci_factor=500)
        maf = []
        for seed in range(5):
            genotypes = simulate_dataset(design, 500, np.random.default_rng(seed), config)
            p = np.nanmean(genotypes.samples[0], axis=0) / 2
            maf.append(np.minimum(p, 1 - p))
        maf = np.concatenate(maf)
        return float(np.mean(2 * maf * (1 - maf))), float(np.mean(maf <= 0.10))

    (he1, rare1), (he2, rare2) = spectrum(1), spectrum(2)
    # Training's spectrum: about 0.30 and 25%.
    assert he1 > 0.27 and rare1 < 0.35
    assert he2 < 0.24 and rare2 > 0.45
    with pytest.raises(ValueError, match="founder_power"):
        SimulatorConfig(founder_power=0)
    with pytest.raises(ValueError, match="independent founders"):
        SimulatorConfig(chromosomes=2, founders="coalescent", founder_power=2)


def test_prior_allows_a_fixed_ne():
    """Equal bounds give a point mass (fixed-Ne benchmark cells); low > high is refused."""
    prior = LogUniformPrior(150, 150)
    assert prior.sample(np.random.default_rng(0)) == pytest.approx(150)
    with pytest.raises(ValueError):
        LogUniformPrior(200, 100)


def test_missing_range_draws_one_rate_per_dataset():
    """Each dataset of a range-trained batch has its own missing rate, inside the range."""
    from neuralne.simulate import SimulatorConfig, simulate_batch

    config = SimulatorConfig(missing_range=(0.0, 0.3))
    batch = simulate_batch(SamplingDesign.one_sample(30, 100), 12, seed=1, config=config)
    rates = [float((d.samples[0] == -1).mean()) for d in batch.datasets]
    assert max(rates) < 0.33 and np.std(rates) > 0.03  # spread across the range
    assert config.missing_label == "missing0-0.3"
    assert config.covers_missing_rate(0.25) and not config.covers_missing_rate(0.4)


def test_missing_range_validation():
    """A range needs 0 <= low < high < 1 and no fixed rate alongside it."""
    import pytest

    from neuralne.simulate import SimulatorConfig

    with pytest.raises(ValueError, match="missing_range"):
        SimulatorConfig(missing_range=(0.3, 0.1))
    with pytest.raises(ValueError, match="missing_range"):
        SimulatorConfig(missing_rate=0.1, missing_range=(0.0, 0.3))
    assert SimulatorConfig(missing_rate=0.1).missing_label == "missing0.1"
    assert SimulatorConfig().missing_label == ""


def test_chromosome_range_draws_one_genome_per_dataset(monkeypatch):
    """Each dataset draws its own chromosome number, log-uniform over low..high inclusive."""
    import neuralne.simulate.wright_fisher as wf

    drawn = []

    def record(pedigree, n_loci, config, rng):
        drawn.append(config.chromosomes)
        assert config.chromosome_range is None
        return original(pedigree, n_loci, config, rng)

    original = wf.simulate_loci
    monkeypatch.setattr(wf, "simulate_loci", record)
    config = SimulatorConfig(chromosome_range=(2, 8))
    rng = np.random.default_rng(12)
    for _ in range(60):
        simulate_dataset(SamplingDesign.one_sample(10, 20), 40, rng, config)
    assert set(drawn) <= set(range(2, 9)) and {2, 8} <= set(drawn)
    # Log-uniform: the lower half of the range (2-4) is drawn more often than the upper (5-8).
    assert sum(c <= 4 for c in drawn) > sum(c >= 5 for c in drawn)


def test_chromosome_range_validation_and_labels():
    """The range needs 1 <= low < high and no fixed number; labels name the linkage setting."""
    with pytest.raises(ValueError, match="chromosome_range"):
        SimulatorConfig(chromosome_range=(5, 5))
    with pytest.raises(ValueError, match="chromosome_range"):
        SimulatorConfig(chromosomes=4, chromosome_range=(2, 8))
    with pytest.raises(ValueError, match="migration"):
        SimulatorConfig(chromosome_range=(2, 8), migration=0.1)
    ranged = SimulatorConfig(chromosome_range=[4, 64], founders="coalescent")  # list from JSON
    assert ranged.chromosome_range == (4, 64) and ranged.linked
    assert ranged.linkage_label == "chr4-64"
    assert SimulatorConfig(chromosomes=10).linkage_label == "chr10"
    assert SimulatorConfig(chromosomes=10, chromosome_morgans=0.5).linkage_label == "chr10x0.5M"
    assert SimulatorConfig().linkage_label == "" and not SimulatorConfig().linked


def test_breeding_sizes_follow_growth_decline_and_crash():
    """Sizes are anchored at N on the last sample's parents; the change starts `since` before."""
    from neuralne.simulate.wright_fisher import breeding_sizes

    grow = SimulatorConfig(growth=0.1, since=2)
    # T = 6: parents are generation 5, generation 3 the first after the change.
    assert breeding_sizes(100, grow, 6) == [76, 76, 76, 82, 90, 100, 110]
    decline = SimulatorConfig(growth=-0.5, since=1)
    assert breeding_sizes(100, decline, 4) == [400, 400, 200, 100, 50]
    crash = SimulatorConfig(crash=0.1, since=0)
    assert breeding_sizes(100, crash, 4) == [1000, 1000, 1000, 100, 100]
    tiny = SimulatorConfig(growth=-0.9, since=0)
    assert breeding_sizes(3, tiny, 2) == [30, 4, 2]  # rounded to even sizes, at least 2


def test_size_change_settings_are_validated():
    """Growth and crash are exclusive, ranges are checked, and other scenarios are refused."""
    for kwargs, message in [
        ({"growth": -1.0}, "growth must be"),
        ({"crash": 1.0}, "crash must be"),
        ({"crash": 0.1, "since": -1}, "since must be"),
        ({"growth": 0.1, "crash": 0.1}, "not both"),
        ({"since": 2}, "since needs"),
        ({"growth": 0.1, "migration": 0.1}, "not combined"),
        ({"crash": 0.5, "founder_scale": 2.0}, "not combined"),
    ]:
        with pytest.raises(ValueError, match=message):
            SimulatorConfig(**kwargs)
    assert SimulatorConfig(growth=0.05).changes_size
    assert not SimulatorConfig().changes_size


def test_pedigree_with_changing_size_breeds_from_each_generation():
    """Parents come from each parental generation's own breeders; realized Ne tracks them."""
    rng = np.random.default_rng(3)
    design = SamplingDesign.temporal((20, 20), 10, (2,))
    breeding = [400, 400, 40, 40, 80, 160]
    per_transition = []
    for _ in range(200):
        ped = draw_pedigree(0, design, 3, rng, breeders_by_generation=breeding)
        assert ped.breeders == 400 and ped.breeders_by_generation == breeding[:-1]
        assert ped.sizes == breeding
        for t, parents in enumerate(ped.parents):
            assert parents.max() < breeding[t]
        per_transition.append(transition_ne(ped))
    realized = 1 / np.mean(1 / np.array(per_transition), axis=0)
    # Random mating keeps realized Ne near the parents' number whether the size grows or not.
    assert realized == pytest.approx(np.array(breeding[:-1]) + 0.5, rel=0.05)
    with pytest.raises(ValueError, match="needs 6 sizes"):
        draw_pedigree(0, design, 3, rng, breeders_by_generation=breeding[:-1])
    with pytest.raises(ValueError, match="even"):
        draw_pedigree(0, design, 3, rng, breeders_by_generation=[401, *breeding[1:]])


def test_constant_breeders_match_the_scalar_path():
    """Regression guard: a constant per-generation size draws the same pedigree as no trajectory.

    Constant-size cells must stay bit-identical to those simulated before size changes existed.
    """
    design = SamplingDesign((10, 10), 20, (2,))
    scalar = draw_pedigree(40, design, 3, np.random.default_rng(9))
    listed = draw_pedigree(40, design, 3, np.random.default_rng(9), breeders_by_generation=[40] * 6)
    assert scalar.sizes == listed.sizes
    assert all(np.array_equal(a, b) for a, b in zip(scalar.parents, listed.parents, strict=True))
    assert all(
        np.array_equal(a, b)
        for a, b in zip(scalar.sample_members, listed.sample_members, strict=True)
    )


def test_size_change_dataset_targets_the_last_parents():
    """A crash dataset's one-sample truth is the drawn N's realized Ne, not the old size."""
    rng = np.random.default_rng(5)
    config = SimulatorConfig(crash=0.1, since=3)
    targets = [simulate_dataset(ONE, 50, rng, config).ne for _ in range(60)]
    assert harmonic_mean(targets) == pytest.approx(50.5, rel=0.05)
    # A temporal design whose span is shorter than since + 1 pushes the first sample later,
    # so the constant stretch before the change keeps the training duration.
    late = SimulatorConfig(growth=0.2, since=6, duration=(2, 2))
    data = simulate_dataset(TWO, 50, np.random.default_rng(6), late)
    assert len(data.transition_ne) == 2 + 1 + 6


def test_min_sample_size_draws_each_samples_size_and_filters_on_it():
    """Each sample gets its own size in min..S_i; every kept locus passes in those individuals."""
    from neuralne.simulate import SimulatorConfig, simulate_batch

    config = SimulatorConfig(min_sample_size=10, maf=0.05)
    design = SamplingDesign.temporal((20, 16), 40, (3,))
    batch = simulate_batch(design, 20, seed=2, config=config)
    sizes = [tuple(s.shape[0] for s in d.samples) for d in batch.datasets]
    assert all(10 <= a <= 20 and 10 <= b <= 16 for a, b in sizes)
    assert len({a for a, _ in sizes}) > 3  # spread across the range, drawn per sample
    assert all(passing_loci(d.samples, maf=0.05, min_call_rate=0.5).all() for d in batch.datasets)
    assert config.sample_size_label == "minS10" and SimulatorConfig().sample_size_label == ""
    # A sample smaller than the range's low end keeps its own size.
    small = simulate_batch(SamplingDesign.temporal((20, 8), 40, (3,)), 5, seed=2, config=config)
    assert all(d.samples[1].shape[0] == 8 for d in small.datasets)


@pytest.mark.parametrize("value", [1, -3])
def test_min_sample_size_validation(value):
    """0 turns it off; otherwise at least two individuals."""
    from neuralne.simulate import SimulatorConfig

    with pytest.raises(ValueError, match="min_sample_size"):
        SimulatorConfig(min_sample_size=value)


def test_het_artifact_changes_only_the_last_sample_of_the_same_dataset():
    """The clean data are those of the dataset without the artifact; only the last sample moves."""
    from neuralne.simulate import SimulatorConfig, simulate_indexed

    clean = simulate_indexed(TWO, 7, 0, None, SimulatorConfig())
    dirty = simulate_indexed(TWO, 7, 0, None, SimulatorConfig(het_artifact_loci=0.2))
    assert np.array_equal(clean.samples[0], dirty.samples[0])
    changed = clean.samples[1] != dirty.samples[1]
    assert changed.any() and (dirty.samples[1][changed] == 1).all()
    assert clean.ne == dirty.ne


def test_het_artifact_validation():
    """Fractions in [0, 1]; not with microsatellites."""
    from neuralne.simulate import SimulatorConfig, simulate_dataset

    with pytest.raises(ValueError, match="het_artifact"):
        SimulatorConfig(het_artifact_loci=1.2)
    msat = SamplingDesign((20,), 5, (), alleles=(4,) * 5)
    with pytest.raises(ValueError, match="SNP designs"):
        simulate_dataset(msat, 50, np.random.default_rng(0), SimulatorConfig(het_artifact_loci=0.1))
    assert not SimulatorConfig(het_artifact_loci=0.1, het_artifact_rate=0).het_artifact


def _cross_sample_parents(ped: Pedigree) -> int:
    """Number of second-sample individuals with a parent in the first sample (gap 1)."""
    first, second = ped.sample_members[0], ped.sample_members[1]
    parents = ped.parents[ped.sample_generations[1] - 1][second]
    return int(np.isin(parents, first).any(axis=1).sum())


def test_plan_ii_samples_extra_offspring_who_never_breed():
    """Plan II samples are appended non-breeders, so no sampled individual parents a later one.

    Plan I (the default) samples among the breeders: in a population of 20 with samples of 20 a
    generation apart, the second sample always holds offspring of the first.
    """
    design = SamplingDesign.temporal((20, 20), 10, (1,))
    plan_i = draw_pedigree(20, design, 3, np.random.default_rng(0))
    plan_ii = draw_pedigree(20, design, 3, np.random.default_rng(0), sampling_plan="II")
    assert _cross_sample_parents(plan_i) > 0
    assert _cross_sample_parents(plan_ii) == 0
    assert plan_ii.extra == [0, 0, 0, 20, 20]
    assert plan_ii.sizes == [20, 20, 20, 40, 40]
    for g, members in zip(plan_ii.sample_generations, plan_ii.sample_members, strict=True):
        np.testing.assert_array_equal(members, np.arange(20, 40))
        assert (plan_ii.parents[g - 1][members] < 20).all()  # offspring of the breeders
    assert all((p < 20).all() for p in plan_ii.parents)  # appended individuals never breed


def test_plan_ii_leaves_the_extra_offspring_out_of_realized_ne():
    """The realized Ne of Plan II counts only the offspring that join the population."""
    design = SamplingDesign.temporal((30, 30), 10, (2,))
    ped = draw_pedigree(40, design, 2, np.random.default_rng(1), sampling_plan="II")
    expected = [realized_ne(40, p[:40]) for p in ped.parents]
    np.testing.assert_allclose(transition_ne(ped), expected)


def test_plan_ii_dataset_has_the_design_shape():
    """A Plan II dataset is simulated end to end, with the design's samples and loci."""
    design = SamplingDesign.temporal((12, 15), 40, (1,))
    config = SimulatorConfig(sampling_plan="II")
    data = simulate_dataset(design, 30, np.random.default_rng(2), config)
    assert [s.shape for s in data.samples] == [(12, 40), (15, 40)]


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"sampling_plan": "III"}, "sampling_plan must be one of"),
    ],
)
def test_sampling_plan_validation(settings, message):
    """Unknown plans are refused."""
    with pytest.raises(ValueError, match=message):
        SimulatorConfig(**settings)
