import sys
from dataclasses import replace
from multiprocessing.connection import arbitrary_address
from pathlib import Path

import numpy as np
import pytest
import torch

import neuralne
from neuralne.datasets import Dataset
from neuralne.io import from_alleles, from_counts
from neuralne.settings import (
    MAX_TEMPORARY_FOLDER,
    ModelSettings,
    RunSettings,
    TrainingOptions,
    cache_root,
    check_computer,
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


def write_map(path, rows, header="locus,chromosome,position"):
    path.write_text("\n".join([header, *(",".join(map(str, row)) for row in rows)]))
    return path


def test_a_map_is_used_in_full_and_a_number_is_only_a_count(snps, tmp_path):
    rows = [(f"loc{j + 1}", "ABC"[j % 3], j) for j in range(30)]
    plan = plan_model(snps, ModelSettings(linkage=write_map(tmp_path / "map.csv", rows)))
    seen = [row for row, kept in zip(rows, snps.seen, strict=True) if kept]
    assert plan.design.n_loci == len(seen)
    assert plan.simulator.map_chromosome == tuple(sorted("ABC".index(c) for _, c, _ in seen))
    assert plan.simulator.map_position[:3] == (0.0, 0.03, 0.06)  # A's, from cM to Morgans
    assert (plan.simulator.founders, plan.pool) == ("coalescent", 10_000)
    assert plan.network.map_input
    counted = plan_model(snps, ModelSettings(linkage=3))
    assert (counted.simulator.chromosomes, counted.simulator.map_chromosome) == (3, ())
    assert not counted.network.map_input


def test_a_map_without_positions_gives_each_locus_its_chromosome(snps, tmp_path):
    rows = [(f"loc{j + 1}", "ABC"[j % 3]) for j in range(30)]
    path = write_map(tmp_path / "map.csv", rows, "locus,chromosome")
    simulator = plan_model(snps, ModelSettings(linkage=path)).simulator
    assert (simulator.map_position, simulator.map_lengths) == ((), (1.0, 1.0, 1.0))
    assert len(simulator.map_chromosome) == snps.seen.sum()


@pytest.mark.parametrize("last", [[], [("loc30", "", 4)]])
def test_every_locus_must_be_in_the_map_even_one_that_is_filtered_out(snps, tmp_path, last):
    snps.data.populations[0][:, 29] = 1  # does not vary, so the model would not see it
    rows = [(f"loc{j + 1}", 1, j) for j in range(29)]
    settings = ModelSettings(linkage=write_map(tmp_path / "map.csv", rows + last))
    with pytest.raises(ValueError, match=r"1 of 30 loci are not in .*\(first: 'loc30'\)"):
        plan_model(snps, settings)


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
        ({"max_sims": 0}, "max_sims must be a whole number of at least 1"),
        ({"max_sims": 640.5}, "max_sims must be a whole number"),
        ({"min_sample_size": 8.5}, "min_sample_size must be a whole number"),
        ({"founders": "many"}, "founders must be"),
        ({"prior": (1, 100)}, "a larger Ne, from 2 to 100000, got 1 and 100"),
        ({"prior": (10, 1e9)}, r"from 2 to 100000, got 10 and 1e\+09"),
        ({"linkage": "lnked"}, "there is no file 'lnked'"),
        ({"linkage": True}, "linkage must be"),
        ({"linkage": 0}, "linkage must be"),
        ({"prior": 100}, "prior must be two numbers"),
        ({"prior": (10, float("nan"))}, "prior must be"),
        ({"missing_range": (0.2, 0.1)}, "missing_range must be a lower and a higher rate"),
        ({"missing_range": (0, 1)}, "missing_range must be"),
    ],
)
def test_settings_that_make_no_sense_are_refused(bad, message):
    with pytest.raises(ValueError, match=message):
        ModelSettings(**bad)


def test_a_missing_range_must_hold_the_datas_own_rate(snps):
    """Regression: training went on for an hour, for a model that didn't suit the data."""
    for bad in ((0.02, 0.2), (0, 0.005)):
        with pytest.raises(ValueError, match=r"^one: missing_range .* with a rate of 0.01$"):
            plan_model(snps, ModelSettings(missing_range=bad))
    assert plan_model(snps, ModelSettings(missing_range=(0.01, 0.2))).simulator.missing_range


def test_founders_and_max_sims_that_do_not_suit_the_rest(snps):
    with pytest.raises(ValueError, match="only for linked loci: set linkage"):
        ModelSettings(founders="coalescent")
    with pytest.raises(ValueError, match="max_sims must be at least 64, the datasets simulated"):
        plan_model(snps, ModelSettings(max_sims=63))
    assert plan_model(snps, ModelSettings(max_sims=64)).simulation_cap == 64


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        ({"cores": 0}, "cores must be a whole number of at least 1"),
        ({"cores": 1.5}, "cores must be a whole number"),
        ({"cache": 1}, "cache must be True or False"),
        ({"cache_dir": ""}, "cache_dir must be a path"),
        ({"max_time": "long"}, "max_time must be a number"),
        ({"options": {"batch_size": 8}}, "training must be a TrainingOptions"),
    ],
)
def test_run_settings_that_make_no_sense_are_refused(bad, message):
    with pytest.raises(ValueError, match=message):
        RunSettings(**bad)


def test_what_the_computer_lacks_is_said_before_training(monkeypatch):
    for n in (0, 2):
        monkeypatch.setattr("torch.cuda.device_count", lambda n=n: n)
        for device, enough in (("cuda", n >= 1), ("cuda:1", n >= 2), ("cuda:2", False)):
            options = TrainingOptions(device=device)
            if enough:
                check_computer(options, 2)
            else:
                with pytest.raises(ValueError, match=f"device is '{device}', which this computer"):
                    check_computer(options, 2)


@pytest.mark.parametrize(
    ("platform", "newer_python", "fits", "refused"),
    [
        ("darwin", True, [69], [70, 81, 200]),
        ("linux", False, [75], [76, 80, 81, 200]),
        # Newer versions of Python use /tmp by themselves, but only for paths over 80 characters.
        ("linux", True, [75, 81, 200], [76, 80]),
        ("win32", False, [75, 81, 200], []),
    ],
)
def test_a_temporary_folder_with_a_long_path_is_refused(
    monkeypatch, platform, newer_python, fits, refused
):
    """Regression: no socket could be made there, and training hung or failed."""
    monkeypatch.setattr("sys.platform", platform)
    monkeypatch.delattr("multiprocessing.util._SUN_PATH_MAX", raising=False)
    if newer_python:
        monkeypatch.setattr("multiprocessing.util._SUN_PATH_MAX", 108, raising=False)

    def use_folder(length):
        monkeypatch.setattr("tempfile.gettempdir", lambda: "/" + "x" * (length - 1))

    for length in fits:
        use_folder(length)
        check_computer(TrainingOptions(), 2)
    for length in refused:
        use_folder(length)
        check_computer(TrainingOptions(), 1)  # no other processes
        with pytest.raises(OSError, match="Set the environment variable TMPDIR"):
            check_computer(TrainingOptions(), 2)


def test_a_temporary_folder_is_measured_in_bytes_though_python_counts_characters(monkeypatch):
    monkeypatch.setattr("sys.platform", "linux")
    monkeypatch.setattr("multiprocessing.util._SUN_PATH_MAX", 108, raising=False)
    monkeypatch.setattr("tempfile.gettempdir", lambda: "/" + "é" * 50)  # 51 characters, 101 bytes
    with pytest.raises(OSError, match="Set the environment variable TMPDIR"):
        check_computer(TrainingOptions(), 2)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no such sockets")
def test_the_longest_temporary_folder_leaves_room_for_pythons_socket():
    address = Path(arbitrary_address("AF_UNIX"))
    own = len(str(address)) - len(str(address.parents[1]))  # its folder is Python's too
    assert own > 20
    assert MAX_TEMPORARY_FOLDER["linux"] + own <= 107


def test_linkage_errors(microsats):
    with pytest.raises(ValueError, match="there is no file 'linked'"):
        linkage_fields("linked", [])
    with pytest.raises(ValueError, match="at least 1"):
        linkage_fields(0, [])
    with pytest.raises(ValueError, match="linkage is for SNPs"):
        plan_model(microsats, ModelSettings(linkage=5))
    for bad in (5.5, True, None, (2, 3, 4), (2, 3.5), (8, 8), (9, 8), (0, 5)):
        with pytest.raises(ValueError, match="linkage must be 'unlinked', a number of chromo"):
            linkage_fields(bad, [])
    assert linkage_fields(5.0, []) == linkage_fields([5], []) == {"chromosomes": 5}


def test_training_options_are_checked(snps):
    with pytest.raises(ValueError, match="network must be 'small', 'default' or 'large'"):
        TrainingOptions(network="huge")
    with pytest.raises(ValueError, match="augment must be 'flip' or 'permute', got 'spin'"):
        TrainingOptions(augment=("spin",))
    for name, bad in (("n_calibration", 0), ("n_validation", 0), ("max_steps", 0), ("patience", 0),
                      ("eval_every", 1.5), ("batch_size", 0), ("lr_cuts", -1), ("lr_factor", 1),
                      ("learning_rate", 0), ("learning_rate", "fast"), ("grad_clip", 0),
                      ("device", "gpu"), ("device", torch.device("cuda:0")),
                      ("resume", "no")):  # fmt: skip
        with pytest.raises(ValueError, match=f"^{name} must be"):
            TrainingOptions(**{name: bad})
    with pytest.raises(ValueError, match="can't 'permute' linked loci"):
        plan_model(snps, ModelSettings(linkage=4), TrainingOptions(augment="permute"))
    assert TrainingOptions(augment="flip") == TrainingOptions(augment=["flip"])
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
    assert neuralne.cache_dir() == cache_root()
