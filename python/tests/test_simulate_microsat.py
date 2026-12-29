"""Tests for the microsatellite simulator (original ONeSAMP model, realized-Ne truth)."""

import numpy as np
import pytest

from neuralne.design import SamplingDesign
from neuralne.simulate import SimulatorConfig, simulate_indexed
from neuralne.simulate.microsat import (
    MISSING,
    add_missing_alleles,
    allele_indicators,
    microsat_founders,
    polymorphic_loci,
    simulate_microsat_dataset,
    transmit_alleles,
)
from neuralne.simulate.wright_fisher import draw_pedigree, target_ne, transition_ne

pytest.importorskip("msprime")

ONE = SamplingDesign((30,), 15, (), alleles=(6,) * 15)
TWO = SamplingDesign((20, 20), 10, (2,), alleles=(4, 5, 6, 7, 8, 4, 5, 6, 7, 8))


def heterozygosity(copies: np.ndarray) -> float:
    """Mean expected heterozygosity over loci of a (copies, L) repeat-number array.

    Args:
        copies: Gene copies as rows.

    Returns:
        Mean of 1 - sum p^2 over loci.
    """
    values = []
    for column in copies.T:
        _, counts = np.unique(column, return_counts=True)
        p = counts / counts.sum()
        values.append(1 - (p**2).sum())
    return float(np.mean(values))


@pytest.mark.parametrize("theta", [2.0, 12.0])
def test_founders_match_stepwise_mutation_heterozygosity(theta):
    """Founder He matches the SMM expectation 1 - 1/sqrt(1 + 2 theta) (Ohta & Kimura 1973)."""
    founders = microsat_founders(300, 400, theta, np.random.default_rng(1))
    assert founders.shape == (600, 400) and founders.dtype == np.int16
    expected = 1 - 1 / np.sqrt(1 + 2 * theta)
    assert heterozygosity(founders) == pytest.approx(expected, abs=0.03)


def test_transmitted_alleles_come_from_the_assigned_parents():
    """Each offspring copy j at each locus is one of parent j's two copies."""
    rng = np.random.default_rng(2)
    copies = rng.integers(1, 100, (8, 50)).astype(np.int16)  # 4 parents
    parents = np.array([[0, 2], [1, 3], [0, 3]])
    child = transmit_alleles(copies, parents, rng)
    assert child.shape == (6, 50)
    for k, (mother, father) in enumerate(parents):
        for j, parent in ((0, mother), (1, father)):
            own = copies[2 * parent : 2 * parent + 2]
            assert np.all((child[2 * k + j] == own[0]) | (child[2 * k + j] == own[1]))


def test_dataset_has_polymorphic_loci_and_realized_ne_truth():
    """Raw int16 repeat numbers, indicator columns, polymorphic loci, truth = realized Ne."""
    seed = np.random.SeedSequence(5)
    data = simulate_microsat_dataset(TWO, 300, np.random.default_rng(seed))
    assert [s.shape for s in data.alleles] == [(20, 10, 2), (20, 10, 2)]
    assert all(s.dtype == np.int16 for s in data.alleles)
    assert polymorphic_loci(data.alleles).all()
    assert [s.shape for s in data.samples] == [(20, TWO.n_columns)] * 2
    assert all(s.dtype == np.int8 and s.max() <= 2 for s in data.samples)
    assert data.nominal_ne == 300

    # Replay the same random stream up to the pedigree: the truth is its realized Ne.
    rng = np.random.default_rng(seed)
    rng.uniform(2, 12)
    first = int(rng.integers(2, 9))
    pedigree = draw_pedigree(300, TWO, first, rng)
    assert data.ne == pytest.approx(target_ne(pedigree, transition_ne(pedigree)))
    assert data.ne != 300  # realized, not nominal


def test_indexed_datasets_dispatch_on_the_design_and_are_reproducible():
    """`simulate_indexed` sends allele-profile designs here; dataset i depends on (seed, i)."""
    a = simulate_indexed(ONE, 11, 3)
    b = simulate_indexed(ONE, 11, 3)
    assert a.alleles is not None and a.samples[0].shape == (30, ONE.n_columns)
    assert a.ne == b.ne and np.array_equal(a.alleles[0], b.alleles[0])
    c = simulate_indexed(ONE, 11, 4)
    assert not np.array_equal(a.alleles[0], c.alleles[0])


def test_allele_indicators_rank_alleles_and_mark_missing():
    """Columns count copies of the k - 1 commonest alleles; missing rows are -1."""
    first = np.array([[[5, 5], [1, 2]], [[5, 7], [2, 2]], [[7, 9], [MISSING, MISSING]]])
    second = np.array([[[5, 9], [1, 1]]])
    (a, b) = allele_indicators([first, second], (3, 2))
    # Locus 0 counts: 5 x4, 7 x2, 9 x2 -> columns for 5 and 7 (7 beats 9 on the tie by value).
    # Locus 1 counts: 1 x3, 2 x3 -> one column, allele 1 (tie by value).
    assert a.tolist() == [[2, 0, 1], [1, 1, 0], [0, 1, -1]]
    assert b.tolist() == [[1, 0, 2]]
    with pytest.raises(ValueError, match="allele counts"):
        allele_indicators([first], (3,))


def test_design_allele_profile_sets_columns_and_key():
    """n_columns = sum(k - 1); the key marks microsatellites; bad profiles are refused."""
    assert TWO.n_columns == sum(k - 1 for k in TWO.alleles) and TWO.is_microsat
    assert SamplingDesign((30,), 15).n_columns == 15
    assert TWO.key().startswith("S20-20_L10_g2_msatK8-")
    assert TWO.key() != SamplingDesign((20, 20), 10, (2,), alleles=(8,) * 10).key()
    with pytest.raises(ValueError, match="alleles"):
        SamplingDesign((30,), 3, (), alleles=(4, 4))
    with pytest.raises(ValueError, match="alleles"):
        SamplingDesign((30,), 2, (), alleles=(4, 1))


def test_network_trains_on_microsatellite_batches():
    """Encoded microsatellite datasets run through the network (sized by n_columns)."""
    import torch

    from neuralne.nets import NeNetwork, preset
    from neuralne.train.data import collate, encode

    items = [encode(simulate_indexed(TWO, 2, i), TWO) for i in range(3)]
    batch = collate(items)
    assert batch["genotypes"].shape == (3, 2, 20, TWO.n_columns)
    loss = NeNetwork(preset("small"), TWO).loss(batch)
    assert torch.isfinite(loss)


def test_missing_calls_blank_whole_genotypes():
    """Missingness blanks both copies of a genotype; polymorphism ignores missing calls."""
    rng = np.random.default_rng(6)
    genotypes = np.full((200, 5, 2), 50, dtype=np.int16)
    genotypes[0, :, 1] = 52
    out = add_missing_alleles(genotypes, 0.3, rng)
    missing = out == MISSING
    assert np.array_equal(missing[..., 0], missing[..., 1])
    assert 0.2 < missing[..., 0].mean() < 0.4
    assert add_missing_alleles(genotypes, 0.0, rng) is genotypes
    blank_first = out.copy()
    blank_first[0] = MISSING  # the only variant individual is now missing
    assert not polymorphic_loci([blank_first]).any()

    config = SimulatorConfig(missing_rate=0.1)
    data = simulate_microsat_dataset(ONE, 100, np.random.default_rng(7), config)
    assert (data.alleles[0] == MISSING).any() and (data.samples[0] == -1).any()


@pytest.mark.parametrize("kwargs", [{"theta": (0.0, 2.0)}, {"theta": (5.0, 2.0)},
                                    {"missing_rate": 1.0}])  # fmt: skip
def test_config_rejects_bad_theta_and_missing_rate(kwargs):
    """Empty or out-of-range settings are refused."""
    with pytest.raises(ValueError):
        SimulatorConfig(**kwargs)


def test_bad_inputs_are_refused():
    """Too small a population, an SNP design, or SNP-only settings."""
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="nominal_ne"):
        simulate_microsat_dataset(ONE, 1, rng)
    with pytest.raises(ValueError, match="allele profile"):
        simulate_microsat_dataset(SamplingDesign((30,), 15), 100, rng)
    with pytest.raises(ValueError, match="SNP-only"):
        simulate_microsat_dataset(ONE, 100, rng, SimulatorConfig(maf=0.05))
    # Migration and founder rescaling are not modelled for microsatellites (regression: they
    # were silently ignored after the migration scenario was merged).
    for config in (
        SimulatorConfig(migration=0.1),
        SimulatorConfig(founder_scale=10),
        SimulatorConfig(crash=0.1),
    ):
        with pytest.raises(ValueError, match="SNP-only"):
            simulate_microsat_dataset(ONE, 100, rng, config)
