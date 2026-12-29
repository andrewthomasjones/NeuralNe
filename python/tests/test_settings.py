from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from neuralne.datasets import Dataset
from neuralne.io import from_alleles, from_counts
from neuralne.settings import (
    ModelSettings,
    TrainingOptions,
    cache_root,
    linkage_fields,
    plan_model,
)


@pytest.fixture
def snps():
    g = np.random.default_rng(1).integers(0, 3, (20, 30)).astype(np.int8)
    g[0, :6] = -1  # 6 of 600 genotypes
    return Dataset("one", from_counts([g]), (), 0.05)


@pytest.fixture
def temporal():
    rng = np.random.default_rng(2)
    samples = [rng.integers(0, 3, (n, 30)).astype(np.int8) for n in (20, 15)]
    return Dataset("two", from_counts(samples), (0, 4), 0.05)


@pytest.fixture
def microsats():
    codes = np.random.default_rng(3).integers(100, 106, (20, 8, 2))
    return Dataset("m", from_alleles([codes]), (), 0.0)


def test_defaults_match_the_data(snps):
    plan = plan_model(snps, ModelSettings())
    assert (plan.design.sample_sizes, plan.design.n_loci, plan.design.gaps) == ((20,), 30, ())
    assert (plan.simulator.maf, plan.simulator.missing_rate) == (0.05, 0.01)
    assert (plan.prior.low, plan.prior.high) == (10, 2000)
    assert plan.simulator.founders == "independent"
    assert not plan.simulator.linked
    assert (plan.pool, plan.simulation_cap) == (None, None)
    assert plan.network.name == "default"
    assert not plan.network.sample_size_input


@pytest.mark.parametrize(
    ("sampling", "simulated", "network"),
    [("unknown", "II", "default-no-cross"), ("I", "I", "default"), ("II", "II", "default")],
)
def test_sampling_plan_of_temporal_data(temporal, sampling, simulated, network):
    plan = plan_model(temporal, ModelSettings(sampling=sampling))
    assert (plan.simulator.sampling_plan, plan.network.name) == (simulated, network)
    assert ("cross" in plan.network.temporal) == (sampling != "unknown")


@pytest.mark.parametrize("sampling", ["unknown", "I", "II"])
def test_sampling_plan_does_not_matter_for_one_sample(snps, sampling):
    assert plan_model(snps, ModelSettings(sampling=sampling)) == plan_model(snps, ModelSettings())


def test_missing_range_replaces_the_datas_rate(snps):
    simulator = plan_model(snps, ModelSettings(missing_range=(0.0, 0.2))).simulator
    assert (simulator.missing_rate, simulator.missing_range) == (0.0, (0.0, 0.2))


def test_linked_loci_use_coalescent_founders_and_a_pool(snps):
    plan = plan_model(snps, ModelSettings(linkage=12))
    assert (plan.simulator.chromosomes, plan.simulator.founders) == (12, "coalescent")
    assert plan.pool == 10_000
    ranged = plan_model(snps, ModelSettings(linkage=(8, 30))).simulator
    assert (ranged.chromosomes, ranged.chromosome_range) == (0, (8, 30))


def test_linkage_from_a_map_counts_chromosomes(snps, tmp_path):
    path = tmp_path / "map.csv"
    rows = [f"loc{j + 1},{'ABC'[j % 3]}" for j in range(30)]
    path.write_text("\n".join(["locus,chromosome", *rows]))
    assert plan_model(snps, ModelSettings(linkage=path)).simulator.chromosomes == 3


def test_max_sims(snps, microsats):
    assert plan_model(microsats, ModelSettings()).pool == 10_000
    unlimited = plan_model(microsats, ModelSettings(max_sims=None))
    assert (unlimited.pool, unlimited.simulation_cap) == (None, None)
    capped = plan_model(snps, ModelSettings(max_sims=5000))
    assert (capped.pool, capped.simulation_cap) == (None, 5000)


def test_min_sample_size_trains_over_a_range(snps):
    plan = plan_model(snps, ModelSettings(min_sample_size=12))
    assert plan.simulator.min_sample_size == 12
    assert plan.network.sample_size_input


@pytest.mark.parametrize("size", [1, 21, 25])
def test_min_sample_size_out_of_range(snps, size):
    with pytest.raises(ValueError, match=r"at most the smallest sample \(20\)"):
        plan_model(snps, ModelSettings(min_sample_size=size))


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        ({"sampling": "III"}, "sampling must be"),
        ({"min_sample_size": "any"}, "min_sample_size must be"),
        ({"max_sims": "lots"}, "max_sims must be"),
    ],
)
def test_unknown_words_are_refused(bad, message):
    with pytest.raises(ValueError, match=message):
        ModelSettings(**bad)


def test_linkage_errors(microsats):
    with pytest.raises(ValueError, match="there is no file 'linked'"):
        linkage_fields("linked", [])
    with pytest.raises(ValueError, match="at least 1"):
        linkage_fields(0, [])
    with pytest.raises(ValueError, match="linkage is for SNPs"):
        plan_model(microsats, ModelSettings(linkage=5))
    for bad in (5.0, (2, 3, 4), (2, 3.5)):
        with pytest.raises(ValueError, match="linkage must be 'unlinked', a whole number"):
            linkage_fields(bad, [])


def test_training_options_are_checked(snps):
    with pytest.raises(ValueError, match="network must be 'small', 'default' or 'large'"):
        TrainingOptions(network="huge")
    with pytest.raises(ValueError, match=r"augment takes 'flip' and 'permute', got \['spin'\]"):
        TrainingOptions(augment=("spin",))
    with pytest.raises(ValueError, match=r"augment takes a tuple, such as \('flip',\)"):
        TrainingOptions(augment="flip")
    flip = TrainingOptions(augment=("flip",))
    for unlimited in ("auto", None):
        with pytest.raises(ValueError, match="set max_sims to a number"):
            plan_model(snps, ModelSettings(max_sims=unlimited), flip)
    assert plan_model(snps, ModelSettings(max_sims=640), flip).simulation_cap == 640
    assert plan_model(snps, ModelSettings(linkage=4), flip).pool == 10_000


def test_key_changes_with_what_the_model_learns_but_not_with_its_budget(snps):
    options = TrainingOptions()
    plan = plan_model(snps, ModelSettings())
    key = plan.key(options, 0)
    assert key == plan_model(snps, ModelSettings()).key(options, 0)
    assert key == plan.key(replace(options, max_steps=10, device="cuda", resume=False), 0)
    others = [
        plan.key(options, 1),
        plan.key(replace(options, learning_rate=0.01), 0),
        plan_model(snps, ModelSettings(prior=(10, 500))).key(options, 0),
        plan_model(snps, ModelSettings(linkage=3)).key(options, 0),
        plan_model(snps, ModelSettings(max_sims=5000)).key(options, 0),
    ]
    assert len({key, *others}) == 6


def test_whole_and_decimal_numbers_name_the_same_model(snps):
    whole = plan_model(snps, ModelSettings(prior=(10, 500), missing_range=(0, 0.5)))
    decimal = ModelSettings(prior=(np.float64(10), 500.0), missing_range=(0.0, 0.5))
    assert whole.key(TrainingOptions(), 0) == plan_model(snps, decimal).key(TrainingOptions(), 0)


def test_cache_root(tmp_path, monkeypatch):
    assert cache_root(tmp_path) == tmp_path.resolve()
    assert cache_root("~/models") == Path.home().resolve() / "models"
    monkeypatch.chdir(tmp_path)
    assert cache_root("models") == tmp_path.resolve() / "models"
    assert cache_root().name in ("neuralne", "Cache")  # Windows adds a Cache folder
