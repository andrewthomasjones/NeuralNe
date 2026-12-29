"""Tests for missing-data patterns fitted to data (simulate.missingness)."""

import logging

import numpy as np
import pytest

from neuralne.design import SamplingDesign
from neuralne.io import from_counts, write_genepop
from neuralne.io.describe import missing_fields
from neuralne.simulate import SimulatorConfig, simulate_dataset
from neuralne.simulate.microsat import simulate_microsat_dataset
from neuralne.simulate.missingness import (
    apply_missingness,
    draw_individuals,
    fit_missingness,
    pattern_rate,
)


def _pattern(rng: np.random.Generator, n: int = 40, loci: int = 300) -> tuple:
    """A mask with ordinary individuals, two near-empty ones, and varied loci.

    Args:
        rng: Random generator.
        n: Individuals.
        loci: Loci.

    Returns:
        (mask, true individual effects, true locus effects).
    """
    a = np.r_[rng.normal(-2.5, 0.5, n - 2), [3.0, 1.5]]
    b = rng.normal(0, 0.6, loci)
    p = 1 / (1 + np.exp(-(a[:, None] + b[None, :])))
    return rng.random(p.shape) < p, a, b


def test_fit_recovers_individual_effects_and_overall_rate():
    """Individual effects are recovered closely, and the fitted rate is the observed one."""
    rng = np.random.default_rng(0)
    mask, a, _ = _pattern(rng)
    individuals, loci = fit_missingness([mask[:25], mask[25:]])
    assert [len(e) for e in individuals] == [25, 15]
    fitted = np.r_[individuals[0], individuals[1]]
    assert np.corrcoef(fitted, a)[0, 1] > 0.95
    assert abs(np.mean(loci)) < 1e-9  # locus effects centred
    assert pattern_rate(individuals, loci) == pytest.approx(mask.mean(), abs=1e-3)


def test_fit_handles_complete_and_empty_rows():
    """Individuals with no (or only) missing calls get clipped, finite effects."""
    mask = np.zeros((5, 20), bool)
    mask[0] = True
    mask[1, :3] = True
    individuals, loci = fit_missingness([mask])
    assert np.isfinite(individuals[0]).all() and np.isfinite(loci).all()
    assert individuals[0][0] > 5 and individuals[0][4] < -5
    with pytest.raises(ValueError, match="same loci"):
        fit_missingness([mask, mask[:, :10]])


def test_draws_keep_near_empty_individuals_without_copying_the_mask():
    """Drawn masks keep the data's spread of individual rates, but differ from the data's mask."""
    rng = np.random.default_rng(1)
    mask, _, _ = _pattern(rng)
    individuals, loci = fit_missingness([mask])
    complete = [np.zeros((40, 500), np.int8)]
    near_empty, rates = [], []
    for _ in range(200):
        drawn = draw_individuals(individuals, rng)
        assert [len(e) for e in drawn] == [40]
        masked = apply_missingness(complete, drawn, loci, rng)[0] < 0
        per_individual = masked.mean(axis=1)
        near_empty.append((per_individual > 0.5).sum())
        rates.append(masked.mean())
    # The data have 2 of 40 individuals over half missing; draws average about that many.
    assert np.mean(near_empty) == pytest.approx(2, abs=0.6)
    assert np.mean(rates) == pytest.approx(mask.mean(), rel=0.15)
    assert np.std(near_empty) > 0  # resampled, not the data's fixed individuals


def test_apply_checks_sizes():
    """Effects must match every sample's individuals."""
    rng = np.random.default_rng(2)
    with pytest.raises(ValueError, match="one individual effect"):
        apply_missingness([np.zeros((3, 4), np.int8)], ((0.0, 0.0),), (0.0,), rng)


def test_config_validates_and_labels_the_pattern():
    """A pattern needs both effect sets, replaces rates, and names its own folder."""
    pattern = {"missing_individuals": ((-2.0, 1.0),), "missing_loci": (0.1, -0.1)}
    config = SimulatorConfig(**pattern)
    assert config.has_missing_pattern
    assert config.missing_label.startswith("missingdata-")
    assert SimulatorConfig(missing_individuals=[[-2, 1]], missing_loci=[0.1, -0.1]) == config
    assert config.covers_missing_rate(pattern_rate(*pattern.values()))
    assert not config.covers_missing_rate(0.9)
    for bad, message in [
        ({"missing_individuals": ((0.0,),)}, "go together"),
        ({**pattern, "missing_rate": 0.1}, "replaces"),
        ({**pattern, "missing_range": (0.0, 0.3)}, "replaces"),
    ]:
        with pytest.raises(ValueError, match=message):
            SimulatorConfig(**bad)


def test_simulated_datasets_follow_the_pattern():
    """A dataset simulated with a pattern has near-empty and nearly complete individuals."""
    design = SamplingDesign.one_sample(20, 100)
    # Half near-empty, so resampling (with replacement) all but surely draws some of each.
    individuals = (tuple([-3.0] * 10 + [4.0] * 10),)
    config = SimulatorConfig(missing_individuals=individuals, missing_loci=(0.0,) * 50)
    data = simulate_dataset(design, 200, np.random.default_rng(3), config)
    rates = np.sort((data.samples[0] < 0).mean(axis=1))
    assert rates[-1] > 0.9 and rates[0] < 0.3
    with pytest.raises(ValueError, match="SNP-only"):
        simulate_microsat_dataset(
            SamplingDesign((20,), 10, alleles=(5,) * 10), 100, np.random.default_rng(0), config
        )


def test_missing_fields_fit_the_data_and_warn_about_near_empty_individuals(tmp_path, caplog):
    """The fields come from the counted loci; individuals over half missing are named."""
    rng = np.random.default_rng(4)
    genotypes = rng.integers(0, 3, (30, 200)).astype(np.int8)
    mask, _, _ = _pattern(rng, 30, 200)
    path = write_genepop(tmp_path / "d.gen", from_counts([np.where(mask, -1, genotypes)]))
    with caplog.at_level(logging.WARNING):
        fields = missing_fields(path)
    assert set(fields) == {"missing_individuals", "missing_loci"}
    assert len(fields["missing_individuals"][0]) == 30
    assert "2 individual(s) miss over 50%" in caplog.text
    SimulatorConfig(**fields)  # valid settings
    complete = write_genepop(tmp_path / "c.gen", from_counts([genotypes]))
    with pytest.raises(ValueError, match="no missing genotypes"):
        missing_fields(complete)
