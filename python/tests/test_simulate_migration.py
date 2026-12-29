"""Tests for the migration test scenario of the Wright-Fisher simulator."""

import hashlib

import numpy as np
import pytest

from neuralne.design import SamplingDesign
from neuralne.simulate import SimulatorConfig, simulate_dataset
from neuralne.simulate.wright_fisher import draw_pedigree, realized_ne, transition_ne

ONE = SamplingDesign.one_sample(50, 200)


def mean_r2(genotypes: np.ndarray) -> float:
    """Mean squared genotype correlation over all pairs of polymorphic loci.

    Args:
        genotypes: (S, L) 0/1/2 genotypes.

    Returns:
        Mean off-diagonal r^2.
    """
    kept = genotypes[:, genotypes.std(axis=0) > 0].astype(float)
    r = np.corrcoef(kept, rowvar=False)
    return float(np.mean(r[np.triu_indices_from(r, 1)] ** 2))


def test_migration_settings_are_validated():
    """Rates in [0, 1), F_ST in (0, 1), and only supported combinations."""
    assert not SimulatorConfig().migrates
    assert SimulatorConfig(migration=0.1).migrates
    assert SimulatorConfig(pulse=0.2, migrant_fst=0.1).migrates
    for bad in ({"migration": 1.0}, {"migration": -0.1}, {"pulse": 1.0}):
        with pytest.raises(ValueError, match="migration, pulse"):
            SimulatorConfig(**bad)
    with pytest.raises(ValueError, match="migrant_fst"):
        SimulatorConfig(migration=0.1, migrant_fst=1.0)
    with pytest.raises(ValueError, match="needs migration or a pulse"):
        SimulatorConfig(migrant_fst=0.1)  # would otherwise be silently ignored
    with pytest.raises(ValueError, match="needs migrant_fst"):
        SimulatorConfig(pulse=0.2)
    with pytest.raises(ValueError, match="2 generations"):
        SimulatorConfig(pulse=0.2, migrant_fst=0.1, duration=(1, 3))
    with pytest.raises(ValueError, match="not combined"):
        SimulatorConfig(migration=0.1, founder_scale=10)
    with pytest.raises(ValueError, match="not combined"):
        SimulatorConfig(migration=0.1, chromosomes=4)


def test_closed_population_is_unchanged():
    """No migration keeps the training random stream: the same seed gives the same dataset."""
    default = simulate_dataset(ONE, 120, np.random.default_rng(4))
    closed = simulate_dataset(ONE, 120, np.random.default_rng(4), SimulatorConfig(migration=0))
    assert np.array_equal(default.samples[0], closed.samples[0])
    assert default.ne == closed.ne
    # Golden value from the simulator before migration existed, so a change to
    # the closed-population stream is caught, not only a difference between two configs.
    sample = simulate_dataset(ONE, 200, np.random.default_rng(3)).samples[0]
    assert hashlib.md5(sample.tobytes()).hexdigest() == "1bdaa7903eceeaf1c2df733d1fe0056c"


def test_pedigree_flags_immigrants_at_the_set_rates():
    """About m of each generation are immigrants, more in the pulse generation, none parented."""
    rng = np.random.default_rng(2)
    design = SamplingDesign.one_sample(50, 10)
    pedigree = draw_pedigree(2000, design, 6, rng, migration=0.1, pulse=0.5)
    rates = [flags.mean() for flags in pedigree.immigrants]
    pulse_generation = 5  # the generation before the first sample (6)
    for t, rate in enumerate(rates, start=1):
        expected = 1 - 0.9 * 0.5 if t == pulse_generation else 0.1
        assert rate == pytest.approx(expected, abs=0.03)
    for flags, parents in zip(pedigree.immigrants, pedigree.parents, strict=True):
        assert np.all(parents[flags] == -1) and np.all(parents[~flags] >= 0)
    closed = draw_pedigree(100, design, 6, np.random.default_rng(2))
    assert closed.immigrants == []


def test_local_realized_ne_leaves_out_immigrants():
    """Truth is the local Ne: Crow & Denniston over the locally born offspring only."""
    parents = np.array([[0, 2], [1, 3], [-1, -1], [0, 3]])
    assert realized_ne(4, parents) == realized_ne(4, parents[[0, 1, 3]])
    pedigree = draw_pedigree(400, ONE, 5, np.random.default_rng(8), migration=0.2)
    assert np.mean(transition_ne(pedigree)) == pytest.approx(400, rel=0.05)


def test_divergent_immigrants_add_mixture_ld():
    """A pulse of strongly diverged migrants raises sample LD above the closed population's."""
    closed, pulsed = [], []
    for seed in range(6):
        config = SimulatorConfig(pulse=0.5, migrant_fst=0.3, duration=(4, 4))
        rng_closed, rng_pulsed = np.random.default_rng(seed), np.random.default_rng(seed)
        closed.append(mean_r2(simulate_dataset(ONE, 2000, rng_closed).samples[0]))
        pulsed.append(mean_r2(simulate_dataset(ONE, 2000, rng_pulsed, config).samples[0]))
    assert min(pulsed) > max(closed)  # every seed: about 0.025 vs 0.020 (1/S sampling floor)


def test_founders_diverge_from_the_pool_by_migrant_fst():
    """Immigrants from a strongly diverged pool lift sample diversity at low local diversity.

    With F_ST near 1 the deme's founders are nearly fixed at most loci, so immigrants bring in
    alleles the residents lack: heavier migration means more polymorphic sample loci.
    """
    design = SamplingDesign.one_sample(50, 100)

    def polymorphic_rate(migration: float) -> float:
        """Fraction of simulated loci that are polymorphic in the sample."""
        config = SimulatorConfig(migration=migration, migrant_fst=0.9, duration=(3, 3))
        data = simulate_dataset(design, 200, np.random.default_rng(21), config)
        return design.n_loci / data.loci_simulated

    assert polymorphic_rate(0.3) > polymorphic_rate(0.01)
