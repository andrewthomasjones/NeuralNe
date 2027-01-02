import json
import os
import re
import shutil
import subprocess
import sys
import warnings
from dataclasses import asdict, replace
from inspect import signature
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.stats import norm

import neuralne
from neuralne import api, provenance, results
from neuralne.cache import current_cache
from neuralne.estimators import NPEEstimator
from neuralne.events import WorkerStoppedError
from neuralne.io import from_alleles, read_genepop, to_counts, write_genepop
from neuralne.results import NeModel, outside_prior, posterior_quantiles, separated_peaks
from neuralne.settings import check_seed
from neuralne.simulate import SimulationError
from neuralne.train import CoreBudget
from neuralne.train.data import VALIDATION_SEED
from neuralne.train.fit import CALIBRATION_SEED

QUICK = {
    "network": "small",
    "max_steps": 6,
    "eval_every": 3,
    "batch_size": 8,
    "n_validation": 16,
    "n_calibration": 16,
}


def written(path, *args, **options):
    """Simulate samples, write them to a genepop file, and return them with its path."""
    simulated = neuralne.simulate_pop(*args, **options)
    return replace(simulated, path=simulated.write_genepop(path))


@pytest.fixture(scope="module")
def options():
    return neuralne.TrainingOptions(**QUICK)


@pytest.fixture(scope="module")
def simulated(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "one.gen"
    return written(path, 100, 12, 40, missing_rate=0.02, seed=3)


@pytest.fixture(scope="module")
def estimated(simulated, options, tmp_path_factory):
    folder = tmp_path_factory.mktemp("cache")
    (estimate,) = neuralne.estimate_ne(
        simulated.path, ci=(0.5, 0.95), training=options, cores=1, cache_dir=folder
    )
    return estimate, folder


def test_estimate_agrees_with_the_estimator(simulated, estimated):
    estimate, _ = estimated
    direct = NPEEstimator.from_registry(estimate.model.directory).estimate(
        to_counts(read_genepop(simulated.path))
    )
    half, most = estimate.intervals
    assert (half.level, most.level) == (0.5, 0.95)

    def share_below(ne):
        raw = direct.raw
        parts = norm.cdf(np.log10(ne), raw["means_log10"], raw["sds_log10"])
        return float(np.dot(raw["weights"], parts))

    # The estimator's own posterior, whole: not cut off at the prior (10 to 2000).
    for ne, p in ((most.lower, 0.025), (estimate.estimate, 0.5), (most.upper, 0.975)):
        assert share_below(ne) == pytest.approx(p, abs=1e-6)
    assert most.lower < half.lower < estimate.estimate < half.upper < most.upper
    assert estimate.quantiles([0.25, 0.75]) == [half.lower, half.upper]
    percentiles = estimate.percentiles
    assert percentiles["probability"][0::99] == [0.005, 0.5, 0.995]
    assert percentiles["ne"][99] == estimate.estimate
    assert percentiles["ne"] == sorted(percentiles["ne"])
    assert "percentiles" in estimate.sent_fields()


def test_estimate_describes_the_data_and_the_model(estimated):
    estimate, folder = estimated
    assert (estimate.label, estimate.sample_sizes, estimate.n_loci) == ("one.gen", (12,), 40)
    assert estimate.missing_rate == estimate.model.meta["simulator"]["missing_rate"] > 0
    assert estimate.model.prior == (10, 2000)
    history = estimate.model.history
    assert list(history) == ["step", "elapsed", "loss", "training_loss", "learning_rate"]
    assert history["step"] == [3, 6]
    assert history["loss"] == estimate.model.meta["history"]["val_loss"]
    assert estimate.population == 1
    assert estimate.model.stop_reason == "max_steps"
    calibration = estimate.model.calibration
    assert list(calibration) == [
        "datasets", "rmse", "bias", "relative_bias", "coverage_90", "coverage_95", "coverage_99",
        "coverage_gap", "coverage_gap_noise",
    ]  # fmt: skip
    assert calibration["datasets"] == 16
    assert calibration["coverage_gap"] == estimate.model.meta["calibration"]["coverage_dev"]
    assert not estimate.model.reused
    assert folder in estimate.model.directory.parents


def test_a_model_reads_its_measures_from_its_record():
    calibration = {
        "n": 500, "rmse": 0.1, "bias": -0.2, "relative_bias": 0.3, "coverage_90": 0.4,
        "coverage_95": 0.5, "coverage_99": 0.6, "coverage_dev": -0.7, "coverage_dev_noise95": 0.8,
        "coverage_dev_level": 0.9,
    }  # fmt: skip
    history = {"step": [1], "elapsed_s": [2], "val_loss": [3], "train_loss": [4], "lr": [5]}
    model = NeModel(Path("m"), {"calibration": calibration, "history": history})
    assert model.calibration == {
        "datasets": 500, "rmse": 0.1, "bias": -0.2, "relative_bias": 0.3, "coverage_90": 0.4,
        "coverage_95": 0.5, "coverage_99": 0.6, "coverage_gap": -0.7, "coverage_gap_noise": 0.8,
    }  # fmt: skip
    assert model.history == {
        "step": [1], "elapsed": [2], "loss": [3], "training_loss": [4], "learning_rate": [5],
    }  # fmt: skip


def test_a_trained_model_is_used_again_unless_told_not_to(simulated, estimated, options):
    estimate, folder = estimated
    record = estimate.model.directory / "meta.json"
    written = record.stat().st_mtime_ns
    settings = {"training": options, "cores": 1, "cache_dir": folder}
    (again,) = neuralne.estimate_ne(simulated.path, **settings)
    assert again.model.reused
    assert record.stat().st_mtime_ns == written
    assert again.estimate == estimate.estimate
    (retrained,) = neuralne.train_ne_model(simulated.path, cache=False, **settings)
    assert not retrained.reused
    assert record.stat().st_mtime_ns > written


@pytest.mark.parametrize("as_path", [True, False])
def test_a_given_model_is_used_without_training(simulated, estimated, monkeypatch, as_path):
    estimate, _ = estimated
    monkeypatch.setattr("neuralne.api.fit_design", None)  # calling it would fail
    model = str(estimate.model.directory) if as_path else estimate.model
    (again,) = neuralne.estimate_ne(simulated.path, model=model, maf=0.4, cores=1)
    assert again.estimate == estimate.estimate


def test_one_model_for_each_population(tmp_path, options, monkeypatch):
    rng = np.random.default_rng(8)
    samples = [rng.integers(0, 3, (n, 20)).astype(np.int8) for n in (8, 10)]
    path = neuralne.io.write_genepop(tmp_path / "two.gen", neuralne.io.from_counts(samples))
    seen = []
    models = neuralne.train_ne_model(path, training=options, cache_dir=tmp_path, cores=1,
                                     progress=seen.append)  # fmt: skip
    # The first says how many models there will be, before any time is spent.
    assert (seen[0].population, seen[0].number, seen[0].count) == (1, 1, 2)
    assert (seen[-1].population, seen[-1].number, seen[-1].count) == (2, 2, 2)
    monkeypatch.setattr("neuralne.api.fit_design", None)  # calling it would fail
    estimates = neuralne.estimate_ne(path, model=models, cores=1)
    assert [e.model.directory for e in estimates] == [m.directory for m in models]
    assert [e.sample_sizes for e in estimates] == [(8,), (10,)]
    assert [e.population for e in estimates] == [1, 2]
    table = neuralne.check_data(path, n=5)
    assert table.groupby("dataset")["population"].unique().map(list).tolist() == [[1], [2]]
    with pytest.raises(ValueError, match="one for each estimate: got 3 for 2"):
        neuralne.estimate_ne(path, model=[*models, models[0]], cores=1)


def test_every_setting_reaches_training(simulated, tmp_path, monkeypatch):
    options = neuralne.TrainingOptions(
        network="small", learning_rate=0.002, lr_cuts=1, lr_factor=0.3, patience=4, eval_every=7,
        max_steps=9, grad_clip=2.0, batch_size=16, n_validation=24, n_calibration=40,
        augment=("flip",), resume=False,
    )  # fmt: skip
    asked = {}

    def spy(*args, **kwargs):
        asked.update(kwargs, train=args[2])
        raise InterruptedError

    monkeypatch.setattr("neuralne.api.fit_design", spy)
    settings = {"prior": (20, 900), "max_time": 77, "cores": 3, "seed": 5, "training": options}
    with pytest.raises(InterruptedError):
        neuralne.train_ne_model(simulated.path, max_sims=640, cache_dir=tmp_path, **settings)
    train = asked["train"]
    assert (train.lr, train.lr_cuts, train.lr_factor, train.patience) == (0.002, 1, 0.3, 4)
    assert (train.eval_every, train.max_steps, train.grad_clip) == (7, 9, 2.0)
    assert (train.max_seconds, train.seed, asked["seed"]) == (77, 5, 5)
    assert (asked["prior"].low, asked["prior"].high) == (20, 900)
    assert (asked["batch_size"], asked["n_validation"], asked["n_calibration"]) == (16, 24, 40)
    assert (asked["simulation_cap"], asked["pool"], asked["augment"]) == (640, None, ("flip",))
    assert asked["checkpoint_dir"] is None
    assert asked["budget"] == CoreBudget.auto(3)
    assert asked["simulator"].maf == 0.05
    with pytest.raises(InterruptedError):
        neuralne.train_ne_model(simulated.path, linkage=3, cache_dir=tmp_path, cores=1)
    assert (asked["pool"], asked["simulation_cap"]) == (10_000, None)
    assert asked["simulator"].chromosomes == 3
    assert asked["pool_dir"] == current_cache(tmp_path) / "simulations"
    assert asked["checkpoint_dir"] == current_cache(tmp_path) / "checkpoints"


def test_a_folder_without_a_model(tmp_path):
    with pytest.raises(FileNotFoundError, match="no fitted model"):
        NeModel.load(tmp_path)


def test_nothing_is_trained_when_a_later_file_is_unusable(simulated, tmp_path, monkeypatch):
    monkeypatch.setattr("neuralne.api.fit_design", None)
    same = np.zeros((6, 5), dtype=np.int8)
    neuralne.io.write_genepop(tmp_path / "bad.gen", neuralne.io.from_counts([same]))
    with pytest.raises(ValueError, match=r"bad\.gen: none of the 5 loci has a minor allele"):
        neuralne.estimate_ne([simulated.path, tmp_path / "bad.gen"], cache_dir=tmp_path, cores=1)


def test_samples_over_time_give_one_estimate(tmp_path, options):
    data = written(tmp_path / "two.gen", 100, (10, 8), 30, generations=(2, 5))
    (estimate,) = neuralne.estimate_ne(
        data.path, generations=(2, 5), training=options, cores=1, cache_dir=tmp_path
    )
    assert (estimate.sample_sizes, estimate.generations) == ((10, 8), (2, 5))
    assert (estimate.files, estimate.population) == ((tmp_path / "two.gen",), None)
    table = neuralne.check_data(data.path, generations=(2, 5), n=5)
    assert set(table["population"]) == {None}
    assert estimate.model.meta["design"]["gaps"] == [3]
    assert estimate.model.meta["network"]["name"] == "small-no-cross"
    settings = estimate.model.settings
    assert (settings["generations"], settings["sampling"]) == ((0, 3), "unknown")
    assert (settings["sample_sizes"], settings["network"]) == ((10, 8), "small")


@pytest.mark.parametrize("ci", [0, 1, 95, (), (0.9, 1.5)])
def test_bad_interval_levels(ci):
    with pytest.raises(ValueError, match="ci must be between 0 and 1"):
        neuralne.estimate_ne("unread.gen", ci=ci, cores=1)


@pytest.mark.parametrize("max_time", [0, -5, float("nan")])
def test_a_time_limit_must_be_positive(simulated, tmp_path, max_time):
    with pytest.raises(ValueError, match="max_time must be above 0, or None"):
        neuralne.train_ne_model(simulated.path, max_time=max_time, cache_dir=tmp_path, cores=1)


@pytest.mark.parametrize("max_time", [None, float("inf"), "Inf"])
def test_training_without_a_time_limit(simulated, tmp_path, options, max_time):
    """Regression: None was an error, and infinity was saved, which JSON does not have."""
    unlimited = replace(options, max_steps=None, patience=1, lr_cuts=0, eval_every=1)
    (model,) = neuralne.train_ne_model(simulated.path, max_time=max_time, training=unlimited,
                                       cache_dir=tmp_path, cores=1)  # fmt: skip
    assert model.stop_reason == "plateau"
    for record in tmp_path.rglob("*.json"):
        assert "Infinity" not in record.read_text()


def test_cores_must_be_positive(simulated, tmp_path):
    with pytest.raises(ValueError, match="cores"):
        neuralne.train_ne_model(simulated.path, cores=0, cache_dir=tmp_path)


def test_posterior_quantiles_of_a_normal():
    posterior = {"weights": [0.3, 0.7], "means": [2.0, 2.0], "sds": [0.1, 0.1]}
    got = posterior_quantiles(posterior, [0.025, 0.5, 0.975])
    np.testing.assert_allclose(got, 10 ** (2 + 0.1 * np.array([-1.959964, 0, 1.959964])), rtol=1e-6)
    with pytest.raises(ValueError, match="between 0 and 1"):
        posterior_quantiles(posterior, [0.0])


@pytest.mark.parametrize("prior", [(80, 150), (10, 90), (120, 2000), (130, 131)])
def test_the_posterior_is_not_cut_at_the_prior(prior):
    posterior = {"weights": [1.0], "means": [2.0], "sds": [0.1]}
    low, high = (np.log10(prior) - 2) / 0.1
    p = [0.001, 0.3, 0.5, 0.999]
    expected = 10 ** norm.ppf(p, loc=2, scale=0.1)
    np.testing.assert_allclose(posterior_quantiles(posterior, p), expected, rtol=1e-6)
    np.testing.assert_allclose(outside_prior(posterior, prior), [norm.cdf(low), norm.sf(high)],
                               atol=1e-12)  # fmt: skip


@pytest.mark.parametrize(("mean", "limit"), [(6.0, 2000), (-3.0, 10)])
def test_a_posterior_wholly_outside_the_prior_follows_it(mean, limit):
    posterior = {"weights": [1.0], "means": [mean], "sds": [0.05]}
    got = posterior_quantiles(posterior, [0.025, 0.5, 0.975])
    expected = 10 ** norm.ppf([0.025, 0.5, 0.975], loc=mean, scale=0.05)
    np.testing.assert_allclose(got, expected, rtol=1e-6)
    assert all(value > limit for value in got) if mean > 0 else all(value < limit for value in got)


def test_a_model_for_other_data_is_refused_before_any_estimate(estimated, tmp_path, monkeypatch):
    model = estimated[0].model  # for 12 individuals and 40 loci
    rng = np.random.default_rng(2)
    samples = [np.vstack([np.ones((n - 2, 40)), rng.integers(0, 3, (2, 40))]).astype(np.int8)
               for n in (12, 9)]  # fmt: skip
    path = neuralne.io.write_genepop(tmp_path / "two.gen", neuralne.io.from_counts(samples))
    monkeypatch.setattr(api, "_estimate", None)  # calling it would fail
    with pytest.raises(ValueError, match=r"^two.gen, population 2: the model was fitted for "
                       r"samples of 12 individuals, not 9: fit a model"):  # fmt: skip
        neuralne.estimate_ne(path, model=model, cores=1)
    path = written(path, 60, (12, 12), 30, generations=(0, 2)).path
    with pytest.raises(ValueError, match=r"of 12 individuals, not 12 and 12; 40 variable loci, "
                       "not 30"):  # fmt: skip
        neuralne.estimate_ne(path, model=model, generations=(0, 2), cores=1)


def test_a_model_for_other_sampling_times_is_refused(tmp_path, options):
    path = written(tmp_path / "a", 60, (8, 8), 20, generations=(0, 2)).path
    (model,) = neuralne.train_ne_model(path, generations=(0, 2), training=options, prior=(10, 500),
                                       min_sample_size=5, cache_dir=tmp_path, cores=1)  # fmt: skip
    with pytest.raises(ValueError, match="samples 2 generations apart, not 3: fit"):
        neuralne.estimate_ne(path, generations=(1, 4), model=model, cores=1)
    with pytest.raises(ValueError, match=r"of 8 and 8 individuals, or down to 5, not 8[;:]"):
        neuralne.estimate_ne(path, model=model, cores=1)


def test_a_model_for_a_range_of_sample_sizes_takes_smaller_samples(tmp_path, options):
    path = written(tmp_path / "a", 60, 8, 20).path
    (model,) = neuralne.train_ne_model(path, training=options, min_sample_size=5,
                                       cache_dir=tmp_path, cores=1)  # fmt: skip
    fewer = written(tmp_path / "b", 60, 6, 20).path
    assert neuralne.estimate_ne(fewer, model=model, cores=1)[0].model.directory == model.directory
    too_few = written(tmp_path / "c", 60, 4, 20).path
    with pytest.raises(ValueError, match=r"of 8 individuals, or down to 5, not 4: fit"):
        neuralne.estimate_ne(too_few, model=model, cores=1)


def test_datasets_that_cannot_be_simulated_are_left_out_with_a_warning(
    options, tmp_path, monkeypatch
):
    """Regression: one such dataset stopped check_data(), while training left it out silently."""
    data = written(tmp_path / "a.gen", 80, 10, 24, seed=5)
    file = tmp_path / "map.csv"
    rows = [f"{locus},{i + 1}" for i, locus in enumerate(data.loci)]
    file.write_text("\n".join(["locus,chromosome", *rows]))
    asked = {"linkage": file, "prior": (2, 5)}

    def skipped(call):
        with pytest.warns(neuralne.NeWarning) as raised:
            made = call()
        (warning,) = [w.message for w in raised if w.message.code == "simulations_skipped"]
        found = re.search(r"could not simulate (\d+) of (\d+) datasets", str(warning))
        return made, int(found[1]), int(found[2])

    table, missing, n = skipped(lambda: neuralne.check_data(data.path, **asked, n=40))
    assert 0 < missing < n == 40
    # Quantiles of those left, so finite.
    assert np.isfinite(table[["q01", "q99"]].to_numpy(float)).all()
    train = {"training": options, "max_sims": 16, "cache_dir": tmp_path, "cores": 1}
    _, missing, n = skipped(lambda: neuralne.train_ne_model(data.path, **asked, **train))
    assert 0 < missing < n == QUICK["n_validation"] + QUICK["n_calibration"]

    def never(*_):
        raise SimulationError("none passed")

    monkeypatch.setattr("neuralne.datacheck.simulate_indexed", never)
    with pytest.raises(RuntimeError, match="none passed"):
        neuralne.check_data(data.path, **asked, n=3)


@pytest.fixture(scope="module")
def mapped(options, tmp_path_factory):
    """Data, the map of their loci, and an estimate with the model trained on it.

    The map is in another order than the data and irregular, and one locus in the middle does not
    vary, so that a place given to the wrong locus shows.
    """
    folder = tmp_path_factory.mktemp("map")
    whole = written(folder / "all.gen", 80, 10, 24, linkage=3, seed=5)
    (counts,) = to_counts(read_genepop(whole.path))
    counts[:, 11] = 2
    path = neuralne.io.write_genepop(folder / "a.gen", neuralne.io.from_counts([counts]))
    data = neuralne.read_genepop(path)
    rng = np.random.default_rng(8)
    place = rng.choice([0, 0, 0, 1, 1, 2], 24), rng.uniform(0, 90, 24).round(2)
    rows = [f"{data.loci[j]},{'XYZ'[place[0][j]]},{place[1][j]}" for j in rng.permutation(24)]
    file = folder / "map.csv"
    file.write_text("\n".join(["locus,chromosome,position", *rows]))
    asked = {"linkage": file, "training": options, "max_sims": 16, "cache_dir": folder, "cores": 1}
    (estimate,) = neuralne.estimate_ne(path, **asked)
    return data, file, estimate, asked, place


def test_an_estimate_on_a_linkage_map(mapped):
    data, file, estimate, asked, (chromosome, position) = mapped
    model = estimate.model
    assert (model.settings["linkage"], model.settings["founders"]) == ("map", "coalescent")
    samples = to_counts(read_genepop(data.path))
    direct = NPEEstimator.from_registry(model.directory)
    right = direct.estimate(samples, locus_map=(chromosome, position / 100)).raw["means_log10"]
    assert estimate.posterior["means"] == pytest.approx(right, rel=1e-6)
    shifted = np.roll(chromosome, 1), np.roll(position, 1) / 100
    wrong = direct.estimate(samples, locus_map=shifted).raw["means_log10"]
    assert wrong != pytest.approx(right, rel=1e-6)
    # It is trained on the map of the loci it sees.
    seen = np.arange(24) != 11
    assert estimate.dropped_loci == (data.loci[11],)
    order = np.lexsort((position[seen], chromosome[seen]))
    simulator = model.meta["simulator"]
    assert simulator["map_chromosome"] == chromosome[seen][order].tolist()
    assert simulator["map_position"] == pytest.approx(position[seen][order] / 100)
    (again,) = neuralne.estimate_ne(data.path, **asked)
    assert again.model.reused and again.estimate == estimate.estimate
    (given,) = neuralne.estimate_ne(data.path, model=model, linkage=file, cores=1)
    assert given.estimate == estimate.estimate


def test_a_model_trained_on_a_map_is_used_only_with_that_map(mapped, tmp_path):
    data, file, estimate, asked, _ = mapped

    def kept_for(linkage):
        (dataset,) = api.load_datasets(data.path)
        settings = api.ModelSettings(linkage=linkage, max_sims=16)
        plan = api.plan_model(dataset, settings, asked["training"])
        request = api.describe_request(plan, asked["training"], 3600, 0)
        return api.find_model(asked["cache_dir"], request)

    for linkage in ("unlinked", 3, (2, 5)):
        with pytest.raises(ValueError, match=r"^a.gen: the model was fitted on a linkage map: "):
            neuralne.estimate_ne(data.path, model=estimate.model, linkage=linkage, cores=1)
    other = tmp_path / "map.csv"
    text = file.read_text()
    lines = text.splitlines()
    without = "\n".join(line.rpartition(",")[0] for line in lines)
    moved = "\n".join([*lines[:-1], lines[-1].rpartition(",")[0] + ",95"])
    for changed in (moved, text.replace(",Z,", ",Y,"), without):
        assert changed != text
        other.write_text(changed)
        with pytest.raises(ValueError, match="was fitted on another linkage map than"):
            neuralne.estimate_ne(data.path, model=estimate.model, linkage=other, cores=1)
        assert kept_for(other) is None
    assert kept_for(file).directory == estimate.model.directory
    other.write_text("\n".join(lines[:-1]))
    for asked_for in ({"model": estimate.model}, {"training": asked["training"]}):
        with pytest.raises(ValueError, match="1 of 24 loci are not in"):
            neuralne.estimate_ne(data.path, linkage=other, cores=1, **asked_for)
    with pytest.raises(ValueError, match="1 of 24 loci are not in"):
        neuralne.check_data(data.path, linkage=other, n=5)


def test_the_check_simulates_on_the_map(tmp_path):
    """Loci close together are inherited together, which shows in the simulations' r2."""
    data = written(tmp_path / "a.gen", 60, 40, 40, seed=5)
    middle = []
    for name, place in (
        ("apart", lambda j: (j % 10, 25 * (j // 10))),
        ("together", lambda j: (1, j / 4)),
    ):
        rows = ["{},c{},{}".format(locus, *place(j)) for j, locus in enumerate(data.loci)]
        file = tmp_path / f"{name}.csv"
        file.write_text("\n".join(["locus,chromosome,position", *rows]))
        table = neuralne.check_data(data.path, linkage=file, prior=(30, 200), n=40)
        middle.append(table.set_index("statistic").loc["r2", "q50"])
    apart, together = middle
    assert together > 2 * apart


def test_saved_mixture_weights_add_up_to_one():
    """Regression: saved in single precision, they gave a posterior not quite of probability 1."""
    weights = np.float32([0.1, 0.2, 0.7001]).tolist()
    mixture = results._mixture({"weights": weights, "means": [1, 2, 3], "sds": [0.1, 0.2, 0.3]})
    assert mixture.log_weights.exp().sum().item() == pytest.approx(1, abs=1e-14)


def test_microsatellites_with_fewer_alleles_than_the_models(tmp_path, options, monkeypatch):
    monkeypatch.setattr("neuralne.settings.AUTO_POOL", 16)

    def write(name, alleles):
        codes = 100 + np.stack([np.arange(20) % k for k in alleles], axis=1).reshape(10, 2, -1)
        data = neuralne.io.from_alleles([codes.transpose(0, 2, 1)])
        return neuralne.io.write_genepop(tmp_path / name, data)

    (model,) = neuralne.train_ne_model(write("a.gen", (4, 5, 3)), training=options,
                                       cache_dir=tmp_path, cores=1)  # fmt: skip
    with pytest.warns(neuralne.NeWarning, match="1 of 3 loci have fewer alleles") as seen:
        neuralne.estimate_ne(write("b.gen", (4, 3, 3)), model=model, cores=1)
    assert "fewer_alleles" in [w.message.code for w in seen]


@pytest.mark.parametrize("prior", [(10, 10), (2000, 10), (10, np.inf)])
def test_the_prior_needs_two_limits_in_order(simulated, tmp_path, prior):
    with pytest.raises(ValueError, match="prior must be a smaller and a larger Ne"):
        neuralne.train_ne_model(simulated.path, prior=prior, cache_dir=tmp_path, cores=1)


@pytest.mark.parametrize("ne", [1, 1.4, -5, 0, 1e9, float("inf"), float("nan")])
def test_population_sizes_that_cannot_be_simulated(ne):
    with pytest.raises(ValueError, match="ne must be from 2 to 100000, got"):
        neuralne.simulate_pop(ne, 5, 10)


def test_a_posterior_outside_the_prior_is_noted(simulated, estimated, tmp_path):
    folder = shutil.copytree(estimated[0].model.directory, tmp_path / "model")
    record = json.loads((folder / "meta.json").read_text())
    for low, high, outside, advice in (
        (10.0, 40.0, r"part of the posterior lies outside the prior's limits "
         r"\([\d.]+% below 10 and [\d.]+% above 40\)",
         "consider running it again with a prior that starts below 10 and ends above 40$"),
        (1500.0, 1e5, r"part of the posterior lies outside the prior's limits "
         r"\([\d.]+% below 1500\)",
         "consider running it again with a prior that starts below 1500$"),
    ):  # fmt: skip
        prior = {"low": low, "high": high}
        (folder / "meta.json").write_text(json.dumps({**record, "prior": prior}))
        with pytest.warns(neuralne.NeWarning, match=f"{outside}: {advice}") as seen:
            (estimate,) = neuralne.estimate_ne(simulated.path, model=folder, cores=1)
        codes = [w.message.code for w in seen if isinstance(w.message, neuralne.NeWarning)]
        assert codes.count("posterior_outside_prior") == 1
        (interval,) = estimate.intervals
        median, lower, upper = posterior_quantiles(estimate.posterior, [0.5, 0.025, 0.975])
        assert (estimate.estimate, interval.lower, interval.upper) == pytest.approx(
            (median, lower, upper)
        )
        assert not (low <= interval.lower and interval.upper <= high)
        below, above = estimate.outside_prior
        assert (below, above) == outside_prior(estimate.posterior, (low, high))
        assert f"{below:.1%} below" in str([w.message for w in seen])


@pytest.mark.parametrize(
    ("shares", "prior", "words"),
    [
        ((0.011, 0), (2, 50), r"\(1.1% below 2\): 2 is the smallest Ne there can be$"),
        ((0, 0.2), (2, 1e5), r"\(20.0% above 100000\): 100000 is the largest Ne that can be sim"),
        ((0.1, 0.2), (2, 50), r"a prior that ends above 50; 2 is the smallest Ne there can be$"),
    ],
)
def test_a_limit_that_cannot_be_moved_is_said_to_be_final(shares, prior, words):
    with pytest.warns(neuralne.NeWarning, match=words) as seen:
        api._warn_if_outside_prior(shares, prior)
    assert ("running it again" in str(seen[0].message)) == ("ends above" in words)


def test_a_posterior_within_the_prior_gives_no_warning(recwarn):
    api._warn_if_outside_prior((0.0099, 0.0099), (10, 2000))
    assert not recwarn.list


def test_a_posterior_outside_the_prior_from_one_percent_is_noted():
    with pytest.warns(neuralne.NeWarning, match=r"1\.0% below 10") as seen:
        api._warn_if_outside_prior((0.01, 0), (10, 2000))
    assert seen[0].message.code == "posterior_outside_prior"


def test_separated_peaks_finds_a_second_peak():
    unimodal = {"weights": [0.3, 0.7], "means": [2.0, 2.05], "sds": [0.1, 0.1]}
    (one,) = separated_peaks(unimodal)
    assert one == pytest.approx(0.95, abs=1e-4)
    two = {"weights": [0.7, 0.3], "means": [1.5, 2.5], "sds": [0.15, 0.15]}
    shares = separated_peaks(two)
    assert len(shares) == 2
    assert sum(shares) == pytest.approx(0.95, abs=1e-3)
    assert shares[0] > shares[1] and shares[1] == pytest.approx(0.27, abs=0.02)
    assert len(separated_peaks(two, mass=0.9999)) == 1  # the valley is filled in at the edges
    with pytest.raises(ValueError, match="between 0 and 1"):
        separated_peaks(two, mass=1.0)


def test_an_estimate_with_two_peaks_is_noted(simulated, estimated, monkeypatch):
    class Fake:
        """An estimator whose posterior is two separate peaks."""

        def __init__(self, *_):
            pass

        def estimate(self, *_):
            raw = {"weights": [0.6, 0.4], "means_log10": [1.5, 2.5], "sds_log10": [0.1, 0.1]}
            return SimpleNamespace(raw=raw)

    monkeypatch.setattr(api, "NPEEstimator", Fake)
    monkeypatch.setattr(api, "load_network", lambda directory: None)
    match = r"the posterior has at least two peaks, with about "
    with pytest.warns(neuralne.NeWarning, match=match) as seen:
        (estimate,) = neuralne.estimate_ne(simulated.path, model=estimated[0].model, cores=1)
    codes = [w.message.code for w in seen if isinstance(w.message, neuralne.NeWarning)]
    assert codes.count("posterior_not_unimodal") == 1
    assert estimate.estimate == pytest.approx(posterior_quantiles(estimate.posterior, [0.5])[0])


def test_a_posterior_that_is_not_unimodal_is_noted():
    two = {"weights": [0.7, 0.3], "means": [1.5, 2.5], "sds": [0.15, 0.15]}
    with pytest.warns(
        neuralne.NeWarning,
        match=r"the posterior has at least two peaks, with about 29% of its 95% "
        r"highest-density region in the smaller one: more loci or individuals may give "
        r"a single peak",
    ) as seen:
        api._warn_if_not_unimodal(two)
    assert seen[0].message.code == "posterior_not_unimodal"
    three = {"weights": [0.5, 0.3, 0.2], "means": [1.0, 2.5, 4.0], "sds": [0.1, 0.1, 0.1]}
    away = 1 - max(separated_peaks(three)) / sum(separated_peaks(three))
    with pytest.warns(
        neuralne.NeWarning,
        match=rf"the posterior has at least three peaks, with about "
        rf"{away:.0%} of its 95% highest-density region outside the largest one",
    ) as seen:
        api._warn_if_not_unimodal(three)
    assert seen[0].message.code == "posterior_not_unimodal"
    almost = {"weights": [0.96, 0.04], "means": [2.0, 6.0], "sds": [0.1, 0.06]}
    assert len(separated_peaks(almost)) == 2
    with pytest.warns(
        neuralne.NeWarning,
        match=r"the posterior has at least two peaks, with under 1% of its 95% "
        r"highest-density region in the smaller one",
    ):
        api._warn_if_not_unimodal(almost)
    # Three modes whose smallest sits below the region's threshold still give two parts.
    small_mode = {
        "weights": [0.496, 0.496, 0.008],
        "means": [1.0, 3.0, 5.0],
        "sds": [0.15, 0.15, 0.02],
    }
    assert len(separated_peaks(small_mode)) == 2
    with pytest.warns(neuralne.NeWarning, match=r"the posterior has at least two peaks"):
        api._warn_if_not_unimodal(small_mode)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        api._warn_if_not_unimodal({"weights": [0.3, 0.7], "means": [2.0, 2.05], "sds": [0.1, 0.1]})


def test_repeated_levels_and_wrong_types_are_refused():
    for ci, message in (((0.9, 0.9), "same level twice"), (None, "ci must be"), ("a", "ci must")):
        with pytest.raises(ValueError, match=message):
            neuralne.estimate_ne("unread.gen", ci=ci, cores=1)
    assert api._levels(np.float32(0.5)) == (0.5,)


def test_settings_are_checked_though_a_model_is_given(simulated, estimated):
    for bad in ({"sampling": "III"}, {"max_time": 0}, {"cores": 0}, {"prior": (5, 1)},
                {"linkage": "lnked"}, {"linkage": True}, {"maf": 0.5},
                {"maf": "none"}):  # fmt: skip
        with pytest.raises(ValueError, match=f"{next(iter(bad))} must be"):
            neuralne.estimate_ne(simulated.path, model=estimated[0].model, **bad)
    with pytest.raises(ValueError, match="model must be from train_ne_model"):
        neuralne.estimate_ne(simulated.path, model=5, cores=1)


def test_the_computer_is_checked_before_training(simulated, tmp_path, monkeypatch):
    monkeypatch.setattr("torch.cuda.device_count", lambda: 0)
    options = neuralne.TrainingOptions(**{**QUICK, "device": "cuda"})
    with pytest.raises(ValueError, match="device is 'cuda', which this computer does not have"):
        neuralne.train_ne_model(simulated.path, training=options, cache_dir=tmp_path, cores=1)


def test_a_worker_that_stops_is_explained(simulated, tmp_path, monkeypatch):
    def killed(*args, **kwargs):
        raise RuntimeError("DataLoader worker (pid 5) is killed by signal: Killed.")

    monkeypatch.setattr(api, "fit_design", killed)
    with pytest.raises(WorkerStoppedError, match="a process that simulates data stopped"):
        neuralne.train_ne_model(simulated.path, cache_dir=tmp_path, cores=1)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows does not use TMPDIR")
def test_training_with_a_long_temporary_folder(tmp_path):
    """It works, or is refused at once: it must not hang."""
    path = written(tmp_path / "a.gen", 60, 6, 10).path
    long = tmp_path / ("x" * 100)
    long.mkdir()
    script = tmp_path / "script.py"
    script.write_text(
        "import neuralne\n"
        'if __name__ == "__main__":\n'
        f"    neuralne.train_ne_model({str(path)!r}, cache_dir={str(tmp_path)!r},\n"
        f"        training=neuralne.TrainingOptions(**{QUICK}))\n"
    )
    done = subprocess.run([sys.executable, script], capture_output=True, text=True, timeout=120,
                          env={**os.environ, "TMPDIR": str(long)})  # fmt: skip
    if sys.platform == "darwin" or (sys.platform == "linux" and sys.version_info < (3, 13, 6)):
        assert "Set the environment variable TMPDIR" in done.stderr
    else:
        assert done.returncode == 0, done.stderr


def test_a_model_and_a_file_in_the_home_folder(simulated, estimated, tmp_path, monkeypatch):
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(tmp_path))
    shutil.copytree(estimated[0].model.directory, tmp_path / "model")
    assert neuralne.NeModel.load("~/model").directory == tmp_path / "model"
    assert simulated.write_genepop("~/b.gen") == tmp_path / "b.gen"
    assert (tmp_path / "b.gen").is_file()


def test_estimating_keeps_to_the_cores_and_leaves_pytorch_as_it_was(
    simulated, estimated, monkeypatch
):
    before, used = torch.get_num_threads(), []
    estimate = api._estimate
    monkeypatch.setattr(api, "_estimate", lambda *given: (
        used.append(torch.get_num_threads()), estimate(*given))[1])  # fmt: skip
    for cores in (1, 3):
        neuralne.estimate_ne(simulated.path, model=estimated[0].model, cores=cores)
    assert used == [1, 3]
    assert torch.get_num_threads() == before


def test_a_script_without_a_guard_is_told_so(tmp_path):
    """Regression: only an error of Python's own, about "bootstrapping", said why."""
    path = written(tmp_path / "a.gen", 60, 6, 10).path
    script = tmp_path / "script.py"
    script.write_text(
        "import neuralne\n"
        f"neuralne.estimate_ne({str(path)!r}, cache_dir={str(tmp_path)!r},\n"
        f"    training=neuralne.TrainingOptions(**{QUICK}))\n"
    )
    done = subprocess.run([sys.executable, script], capture_output=True, text=True, timeout=120)
    assert done.returncode == 1
    assert 'Put the calls in it under `if __name__ == "__main__":`' in done.stderr
    assert "WorkerStoppedError: a process that simulates data stopped" in done.stderr


def test_odd_names_that_a_genepop_file_can_hold_read_back_the_same(tmp_path):
    codes = np.array([[[1, 2], [0, 0]], [[7, 120], [3, 3]], [[1, 1], [3, 4]]])
    samples = neuralne.PopSamples(
        genotypes=(codes,), individuals=(("", "pop1", "a b"),), loci=("popular", "Loc 2"),
        markers="microsatellites",
    )  # fmt: skip
    back = neuralne.read_genepop(samples.write_genepop(tmp_path / "odd.gen"))
    assert (back.individuals, back.loci) == (samples.individuals, samples.loci)
    np.testing.assert_array_equal(back.genotypes[0], codes)


def test_the_step_kept_is_the_best_and_not_the_last():
    meta = {"result": {"best_step": 200}, "history": {"step": [100, 200, 300]}}
    assert neuralne.NeModel(Path("m"), meta).kept_step == 200


def test_check_data_keeps_pytorch_to_two_threads(simulated, monkeypatch):
    used = []
    check = api.prior_predictive_check
    monkeypatch.setattr(
        api, "prior_predictive_check",
        lambda *a, **k: used.append(torch.get_num_threads()) or check(*a, **k),
    )  # fmt: skip
    before = torch.get_num_threads()
    torch.set_num_threads(3)
    try:
        neuralne.check_data(simulated.path, n=5)
        assert (used, torch.get_num_threads()) == ([2], 3)
    finally:
        torch.set_num_threads(before)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"loci": ("a", "Pop")}, "can't be named 'Pop'"),
        ({"loci": ("a", "b,c")}, "can't be named 'b,c'"),
        ({"loci": ("a", "b", "c")}, "do not match"),
        ({"loci": ("a", "pop a")}, "can't be named 'pop a'"),
        ({"loci": ("a", " b")}, "can't be named ' b'"),
        ({"loci": ("a", "")}, "can't be named ''"),
        ({"loci": ("a", "b\u2028c")}, "can't be named"),
        ({"loci": ()}, "must be a locus"),
        ({"loci": ("a", 5)}, "must be text"),
        ({"individuals": (("i", None),)}, "must be text"),
        ({"genotypes": ([[[1, 1], [1, 1]]] * 2,)}, "must be a NumPy array"),
        ({"individuals": ()}, "names of individuals"),
        ({"individuals": (("i", "Pop 3"),)}, "individual can't be named 'Pop 3'"),
        ({"individuals": (("i", "pop"),)}, "individual can't be named 'pop'"),
        ({"individuals": (("i", "j "),)}, "individual can't be named 'j '"),
        ({"individuals": (("i", "j\rk"),)}, "individual can't be named"),
        ({"genotypes": (np.ones((0, 2, 2), int),), "individuals": ((),)}, "individuals in each"),
        ({"genotypes": (np.array([[[1, 0], [1, 1]]] * 2),)}, "both of its alleles"),
        ({"genotypes": (np.array([[[1, 2], [1, 1]], [[1, 3], [1, 1]]]),)}, "locus 'a' has more"),
        ({"markers": "SNP"}, "markers must be"),
        ({"genotypes": (np.full((2, 2, 2), 1000),)}, "from 1 to 999"),
        ({"genotypes": (np.full((2, 2, 2), -1),)}, "from 1 to 999"),
        ({"genotypes": (np.full((2, 2, 2), 1.5),)}, "whole numbers"),
    ],
)
def test_samples_that_would_not_read_back_are_not_written(tmp_path, change, message):
    samples = neuralne.PopSamples(
        genotypes=(np.ones((2, 2, 2), int),), individuals=(("i", "j"),), loci=("a", "b"),
        markers="snps",
    )  # fmt: skip
    assert samples.write_genepop(tmp_path / "good.gen").exists()
    missing = np.array([[[0, 0], [2, 1]], [[1, 2], [0, 0]]])  # is not a third allele
    assert replace(samples, genotypes=(missing,)).write_genepop(tmp_path / "good.gen").exists()
    with pytest.raises(ValueError, match=message):
        replace(samples, **change).write_genepop(tmp_path / "bad.gen")
    assert not (tmp_path / "bad.gen").exists()


def test_check_data_compares_with_matching_simulations(simulated):
    table = neuralne.check_data(simulated.path, n=30, seed=1)
    assert set(table["dataset"]) == {"one.gen"}
    assert table["fraction_below"].between(0, 1).all()
    row = table.set_index("statistic").loc["missing"]
    counts = to_counts(read_genepop(simulated.path))[0]
    assert row["observed"] == pytest.approx((counts < 0).mean())
    assert row["q01"] < 0.02 < row["q99"]
    assert not table["outside"].all()


def test_an_estimate_can_come_with_the_data_check(simulated, options, tmp_path, monkeypatch):
    monkeypatch.setattr(api, "CHECK_DATASETS", 10)
    asked = {"prior": (20, 900), "missing_range": (0.0, 0.1), "seed": 4}
    alone = neuralne.check_data(simulated.path, **asked, n=10)
    alone = alone.drop(columns=["dataset", "population"])
    seen = []
    (trained,) = neuralne.estimate_ne(
        simulated.path, **asked, check=True, training=options, cores=1, cache_dir=tmp_path,
        progress=seen.append,
    )  # fmt: skip
    pd.testing.assert_frame_equal(trained.checks, alone)
    assert seen[0].stage == "checking"
    assert [p.stage for p in seen].count("checking") == 1
    # With a model that is given, what it was trained for counts and not the arguments.
    (given,) = neuralne.estimate_ne(
        simulated.path, model=trained.model, seed=4, check=True, cores=1
    )
    pd.testing.assert_frame_equal(given.checks, alone)
    (without,) = neuralne.estimate_ne(simulated.path, model=trained.model, cores=1)
    assert without.checks is None
    assert without == given


def with_simulator(model, **changes):
    """A model whose record says that it was trained with other simulations."""
    return replace(model, meta={**model.meta, "simulator": {**model.meta["simulator"], **changes}})


def test_the_check_simulates_what_a_given_model_was_trained_on(simulated, estimated, monkeypatch):
    monkeypatch.setattr(api, "CHECK_DATASETS", 20)
    model = estimated[0].model
    # About 2% of the genotypes are missing: none in one model's simulations, more in the other's.
    for changes in (
        {"missing_rate": 0.0, "missing_range": None},
        {"missing_rate": 0.0, "missing_range": [0.2, 0.3]},
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", neuralne.NeWarning)
            (estimate,) = neuralne.estimate_ne(
                simulated.path, model=with_simulator(model, **changes), check=True, cores=1
            )
        missing = estimate.checks.set_index("statistic").loc["missing"]
        assert missing["outside"], changes


def test_a_given_models_simulator_is_read_back_whole(estimated):
    model = estimated[0].model
    (dataset,) = api.load_datasets(estimated[0].files[0])
    changed = with_simulator(model, chromosome_range=[18, 24], founders="coalescent",
                             min_sample_size=5)  # fmt: skip
    what = api._as_trained(dataset, changed)
    assert json.loads(json.dumps(asdict(what.simulator))) == changed.meta["simulator"]
    assert (what.prior.low, what.prior.high) == model.prior


def test_the_check_is_of_the_datas_own_sizes(simulated, estimated, monkeypatch):
    """As in check_data(), even if the model also covers smaller samples."""
    monkeypatch.setattr(api, "CHECK_DATASETS", 10)
    model = estimated[0].model
    tables = [
        neuralne.estimate_ne(simulated.path, model=each, check=True, cores=1)[0].checks
        for each in (model, with_simulator(model, min_sample_size=3))
    ]
    pd.testing.assert_frame_equal(*tables)


def test_a_model_with_a_setting_this_version_lacks_can_estimate_but_not_be_checked(
    simulated, estimated
):
    newer = with_simulator(estimated[0].model, new_setting=1)
    (estimate,) = neuralne.estimate_ne(simulated.path, model=newer, cores=1)
    assert estimate.estimate > 0
    seen = []
    with pytest.raises(ValueError, match=r"doesn't have \(new_setting\): update it"):
        neuralne.estimate_ne(simulated.path, model=newer, check=True, progress=seen.append)
    assert seen == []


@pytest.mark.parametrize("wrong", [{"min_sample_size": 50}, {"max_sims": 2}])
def test_a_setting_that_cannot_be_used_is_found_before_the_check(simulated, wrong):
    seen = []
    with pytest.raises(ValueError, match=next(iter(wrong))):
        neuralne.estimate_ne(simulated.path, check=True, progress=seen.append, **wrong)
    assert seen == []


def test_each_population_is_checked_before_any_training(tmp_path, monkeypatch):
    counts = np.random.default_rng(2).integers(0, 3, (2, 8, 20)).astype(np.int8)
    path = write_genepop(tmp_path / "two.gen", neuralne.io.from_counts(list(counts)))
    seen = []

    def stop(*_):
        raise RuntimeError("training starts")

    monkeypatch.setattr(api, "_train", stop)
    monkeypatch.setattr(api, "CHECK_DATASETS", 10)
    with pytest.raises(RuntimeError, match="training starts"):
        neuralne.estimate_ne(path, check=True, cache_dir=tmp_path, cores=1, progress=seen.append)
    assert [(p.stage, p.population, p.number, p.count) for p in seen] == [
        ("checking", 1, 1, 2), ("checking", 2, 2, 2)]  # fmt: skip


def test_an_estimate_is_checked_with_as_many_simulations_as_by_itself():
    assert signature(neuralne.check_data).parameters["n"].default == api.CHECK_DATASETS


def test_check_must_be_true_or_false():
    with pytest.raises(ValueError, match="check must be True or False"):
        neuralne.estimate_ne("unread.gen", check="yes")


def test_check_data_flags_data_unlike_the_simulations(tmp_path):
    # Every individual heterozygous at every locus: impossible under random mating.
    mixed = np.ones((12, 40), dtype=np.int8)
    neuralne.io.write_genepop(tmp_path / "odd.gen", neuralne.io.from_counts([mixed]))
    table = neuralne.check_data(tmp_path / "odd.gen", n=30).set_index("statistic")
    assert table.loc["ho", "observed"] == 1
    assert table.loc["ho", "outside"]


def test_simulated_snps(simulated):
    counts = to_counts(read_genepop(simulated.path))[0]
    assert counts.shape == (12, 40)
    assert 0 < (counts < 0).mean() < 0.06
    assert simulated.target_ne == 100
    assert 60 < simulated.realized_ne < 160
    assert simulated.realized_ne != 100
    np.testing.assert_array_equal(read_genepop(simulated.path).populations[0],
                                  simulated.genotypes[0])  # fmt: skip
    called = np.ma.masked_less(counts, 0)
    share = called.mean(axis=0) / 2
    assert np.minimum(share, 1 - share).min() >= 0.05


def test_simulations_follow_the_seed():
    first, same, other = (neuralne.simulate_pop(50, 5, 10, seed=s) for s in (1, 1, 2))
    np.testing.assert_array_equal(first.genotypes[0], same.genotypes[0])
    assert not np.array_equal(first.genotypes[0], other.genotypes[0])


@pytest.mark.parametrize("markers", ["snps", "microsatellites"])
def test_a_simulated_population_can_be_written_later(tmp_path, markers):
    ask = {"generations": (3, 5), "markers": markers, "missing_rate": 0.1, "seed": 2}
    simulated = neuralne.simulate_pop(60, (5, 7), 8, **ask)
    assert (simulated.path, simulated.generations, simulated.markers) == (None, (3, 5), markers)
    path = simulated.write_genepop(tmp_path / "later.gen")
    assert path.read_text().startswith("Simulated by neuralne")
    data = read_genepop(path)
    assert (tuple(data.loci), tuple(map(tuple, data.names))) == (
        simulated.loci, simulated.individuals)  # fmt: skip
    for written, genotypes in zip(data.populations, simulated.genotypes, strict=True):
        np.testing.assert_array_equal(written, genotypes)


def test_an_odd_population_size_is_rounded_up():
    """Regression: 101 was simulated as 100, and 103 as 104."""
    for ne in (101, 103):
        odd, even = (neuralne.simulate_pop(n, 5, 10, seed=1) for n in (ne, ne + 1))
        assert (odd.target_ne, odd.realized_ne) == (ne, even.realized_ne)
        np.testing.assert_array_equal(odd.genotypes[0], even.genotypes[0])


def test_simulated_microsatellites():
    simulated = neuralne.simulate_pop(50, 10, 6, markers="microsatellites")
    assert simulated.genotypes[0].shape == (10, 6, 2)
    assert simulated.markers == "microsatellites"
    with pytest.raises(ValueError, match="linkage is for SNPs"):
        neuralne.simulate_pop(50, 10, 6, markers="microsatellites", linkage=3)


def test_simulated_files_say_what_the_loci_are(tmp_path):
    path = tmp_path / "m.gen"
    written(path, 50, 10, 6, markers="microsatellites")
    assert path.read_text().startswith("Simulated by neuralne [microsatellites]\n")
    written(path, 50, 10, 6)
    assert path.read_text().startswith("Simulated by neuralne [SNPs]\n")


def test_markers_reach_every_function(tmp_path, options, monkeypatch):
    path = written(tmp_path / "a.gen", 80, 8, 5).path
    asked = {"markers": "microsatellites"}
    with pytest.warns(neuralne.NeWarning, match="no locus has more than two alleles"):
        neuralne.check_data(path, n=10, **asked)
    monkeypatch.setattr("neuralne.settings.AUTO_POOL", 16)
    (model,) = neuralne.train_ne_model(path, training=options, cache_dir=tmp_path, **asked, cores=1)
    assert model.meta["design"]["alleles"] == [2] * 5
    (estimate,) = neuralne.estimate_ne(path, model=model, **asked, cores=1)
    assert estimate.n_loci == 5
    (same,) = neuralne.estimate_ne(path, training=options, cache_dir=tmp_path, **asked, cores=1)
    assert (same.model.reused, same.estimate) == (True, estimate.estimate)


def test_a_model_of_the_other_marker_type_is_refused(tmp_path, options, monkeypatch):
    path = written(tmp_path / "a.gen", 80, 8, 5).path
    monkeypatch.setattr("neuralne.settings.AUTO_POOL", 16)
    keep = {"training": options, "cache_dir": tmp_path}
    (snps,) = neuralne.train_ne_model(path, **keep, cores=1)
    (microsats,) = neuralne.train_ne_model(path, markers="microsatellites", **keep, cores=1)
    with pytest.raises(ValueError, match=r"a.gen: .* to be SNPs, .* are microsatellites, set mark"):
        neuralne.estimate_ne(path, model=microsats, cores=1)
    with pytest.raises(ValueError, match=r"to be microsatellites, .* are SNPs, set markers"):
        neuralne.estimate_ne(path, model=snps, markers="microsatellites", cores=1)


def test_simulated_linked_loci():
    simulated = neuralne.simulate_pop(30, 8, 10, linkage=2, sampling="II")
    assert simulated.genotypes[0].shape == (8, 10, 2)


@pytest.mark.parametrize("seed", [-1, 2**31, 1.5, float("nan"), True, "1", None])
def test_seeds_that_cannot_be_used(seed):
    for call in (neuralne.estimate_ne, neuralne.train_ne_model, neuralne.check_data):
        with pytest.raises(ValueError, match="seed must be a whole number from 0 to 2147483647"):
            call("unread.gen", seed=seed)
    with pytest.raises(ValueError, match="seed must be a whole number"):
        neuralne.simulate_pop(50, 5, 10, seed=seed)


def test_seeds_that_can_be_used():
    assert [check_seed(s) for s in (0, 2**31 - 1, 7.0, np.int64(3))] == [0, 2**31 - 1, 7, 3]
    assert type(check_seed(7.0)) is type(check_seed(np.int64(3))) is int


def test_the_seeds_of_the_test_datasets_are_refused():
    """Regression: training with one of them used the datasets that the model is scored on."""
    for seed in (VALIDATION_SEED, CALIBRATION_SEED):
        with pytest.raises(ValueError, match="kept for testing models"):
            neuralne.train_ne_model("unread.gen", seed=seed, cores=1)


def test_simulation_arguments():
    with pytest.raises(ValueError, match="markers must be 'snps' or 'microsatellites'"):
        neuralne.simulate_pop(50, 10, 5, markers="auto")
    sized = neuralne.simulate_pop(50, np.int64(10), 5)
    assert sized.genotypes[0].shape == (10, 5, 2)
    for bad in ({"sample_size": 1}, {"sample_size": 8.5}, {"n_loci": 20.5}, {"n_loci": 1},
                {"missing_rate": 1}, {"sampling": "unknown"}, {"maf": 0.6}):  # fmt: skip
        with pytest.raises(ValueError, match=f"^{next(iter(bad))} must be"):
            neuralne.simulate_pop(**{"ne": 50, "sample_size": 8, "n_loci": 10, **bad})
    with pytest.raises(ValueError, match="no loci to look up in a map"):
        neuralne.simulate_pop(50, 10, 5, linkage="map.csv")


def test_simulated_samples_over_time_need_generations():
    with pytest.raises(ValueError, match="give their generations"):
        neuralne.simulate_pop(50, (5, 5), 10)


def test_public_names():
    assert all(hasattr(neuralne, name) for name in neuralne.__all__)
    with pytest.raises(AttributeError, match="nothing_here"):
        _ = neuralne.nothing_here


def test_an_estimate_says_what_was_left_out(tmp_path, estimated):
    counts = np.random.default_rng(1).integers(0, 3, (13, 43)).astype(np.int8)
    counts[:, [0, 7, 20]] = 0  # no variation
    counts[4, 1:20] = -1
    data = neuralne.io.from_counts([counts])
    data.loci[20] = data.loci[21]  # a name used twice, once for a locus that is kept
    path = neuralne.io.write_genepop(tmp_path / "gaps.gen", data)
    model = estimated[0].model
    (estimate,) = neuralne.estimate_ne(path, model=model, missing_cutoff=0.4, cores=1)
    assert estimate.files == (path,)
    assert (estimate.missing_cutoff, estimate.dropped) == (0.4, (("s1_5",),))
    assert estimate.dropped_loci == (data.loci[0], data.loci[7], data.loci[21])
    assert estimate.n_loci == 40


def test_the_settings_of_a_model(tmp_path, monkeypatch):
    monkeypatch.setattr("neuralne.settings.AUTO_POOL", 16)
    options = neuralne.TrainingOptions(**QUICK)
    snps = written(tmp_path / "s.gen", 80, (9, 8), 12, generations=(0, 2))
    keep = {"training": options, "cache_dir": tmp_path}
    (linked,) = neuralne.train_ne_model(
        snps.path, generations=(4, 6), sampling="I", linkage=(3, 5), missing_range=(0, 0.1),
        prior=(20, 900), min_sample_size=6, maf=0.1, seed=4, **keep, cores=1)  # fmt: skip
    settings = linked.settings
    assert settings.pop("created").startswith("20")
    assert settings == {
        "sample_sizes": (9, 8), "min_sample_size": 6, "n_loci": linked.meta["design"]["n_loci"],
        "markers": "snps", "generations": (0, 2), "sampling": "I", "prior": (20, 900), "maf": 0.1,
        "missing_rate": None, "missing_range": (0, 0.1), "linkage": (3, 5),
        "founders": "coalescent", "network": "small", "seed": 4,
        "neuralne_version": neuralne.__version__,
    }  # fmt: skip
    msats = written(tmp_path / "m.gen", 80, 9, 5, markers="microsatellites")
    (single,) = neuralne.train_ne_model(msats.path, **keep, cores=1)
    settings = single.settings
    assert (settings["markers"], settings["generations"]) == ("microsatellites", ())
    assert (settings["sampling"], settings["min_sample_size"]) == (None, "exact")
    assert (settings["linkage"], settings["missing_rate"]) == ("unlinked", 0)
    assert settings["missing_range"] is None


def test_results_print_as_one_short_line(simulated, estimated):
    intervals = (neuralne.NeInterval(0.5, 80.04, 120.0), neuralne.NeInterval(0.95, 60.0, 1234.56))
    assert repr(replace(estimated[0], estimate=99.96, intervals=intervals)) == (
        "<NeEstimate for one.gen: Ne 100.0, 50% interval 80.0 to 120.0, "
        "95% interval 60.0 to 1234.6>"
    )
    model = estimated[0].model
    assert repr(model) == f"<NeModel in {model.directory}>"
    assert repr(neuralne.read_genepop(simulated.path)) == (
        "<PopSamples: 12 individuals, 40 loci (snps)>"
    )
    two = neuralne.simulate_pop(50, (5, 6), 7, generations=(0, 2), markers="microsatellites")
    assert repr(two) == (
        "<SimulatedPop: 5 + 6 individuals, 7 loci (microsatellites), "
        f"realized Ne {two.realized_ne:.1f}>"
    )


def test_nothing_copied_is_public():
    own = {
        "neuralne.api",
        "neuralne.cache",
        "neuralne.events",
        "neuralne.results",
        "neuralne.settings",
    }
    homes = {
        getattr(neuralne, name).__module__
        for name in neuralne.__all__
        if name[0] != "_" and not name.endswith("_CODES")
    }
    assert homes == own


def test_importing_the_package_does_not_load_pytorch():
    code = "import sys, neuralne; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_an_installed_copy_does_not_record_the_users_own_commit(tmp_path, monkeypatch):
    """Regression: a package installed inside a user's repository recorded that repository."""
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-C", str(tmp_path)]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "theirs"], check=True)
    installed = tmp_path / "site-packages" / "neuralne"
    installed.mkdir(parents=True)
    shutil.copy(provenance.__file__, installed)
    monkeypatch.setattr(provenance, "PACKAGE_DIR", Path(installed))
    monkeypatch.delenv(provenance.COMMIT_ENV, raising=False)
    assert provenance.git_commit() == {"commit": None, "dirty": None}


def test_the_model_record_is_plain_json(estimated):
    estimate, _ = estimated
    assert json.loads(json.dumps(estimate.model.meta)) == estimate.model.meta


def test_read_genepop_gives_back_what_simulate_pop_wrote(tmp_path):
    path = tmp_path / "a.gen"
    simulated = written(path, 60, (5, 7), 9, generations=(0, 3), missing_rate=0.1, seed=2)
    read = neuralne.read_genepop(path)
    assert type(read) is neuralne.PopSamples
    for one, other in zip(read.genotypes, simulated.genotypes, strict=True):
        np.testing.assert_array_equal(one, other)
    assert [len(sample) for sample in read.genotypes] == [5, 7]
    assert (read.individuals, read.loci) == (simulated.individuals, simulated.loci)
    assert (read.markers, read.generations, read.path) == ("snps", (), path)
    assert read != neuralne.read_genepop(path)  # an answer, where arrays would give an error
    copy = read.write_genepop(tmp_path / "b.gen")
    assert copy.read_text().splitlines()[0] == "Written by neuralne [SNPs]"
    assert copy.read_text().splitlines()[1:] == path.read_text().splitlines()[1:]


def test_read_genepop_settles_the_marker_type_as_the_others_do(tmp_path):
    codes = np.random.default_rng(3).integers(100, 102, (6, 4, 2))
    path = write_genepop(tmp_path / "m.gen", from_alleles([codes]))
    with pytest.raises(ValueError, match="can't tell whether the loci are SNPs"):
        neuralne.read_genepop(path)
    assert neuralne.read_genepop(path, markers="snps").markers == "snps"


@pytest.mark.parametrize("function", ["read_genepop", "estimate_ne", "check_data"])
def test_a_file_that_is_not_there_is_named(function, tmp_path):
    missing = tmp_path / "none.gen"
    with pytest.raises(FileNotFoundError, match=r"^there is no file .*none\.gen$"):
        getattr(neuralne, function)(missing)
