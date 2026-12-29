import json
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import neuralne
from neuralne import provenance
from neuralne.estimators import NPEEstimator
from neuralne.io import is_microsat, read_genepop, to_counts
from neuralne.results import NeModel, posterior_quantiles
from neuralne.train import CoreBudget

QUICK = {
    "network": "small",
    "max_steps": 6,
    "eval_every": 3,
    "batch_size": 8,
    "n_validation": 16,
    "n_calibration": 16,
}


@pytest.fixture(scope="module")
def options():
    return neuralne.TrainingOptions(**QUICK)


@pytest.fixture(scope="module")
def simulated(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "one.gen"
    return neuralne.simulate_genepop(100, 12, 40, missing_rate=0.02, seed=3, path=path)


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
    assert estimate.estimate == direct.estimate
    half, most = estimate.intervals
    assert (half.level, most.level) == (0.5, 0.95)
    assert most.lower == pytest.approx(direct.intervals[0.95].lower, rel=1e-6)
    assert most.upper == pytest.approx(direct.intervals[0.95].upper, rel=1e-6)
    assert most.lower < half.lower < estimate.estimate < half.upper < most.upper
    assert estimate.quantiles([0.25, 0.75]) == [half.lower, half.upper]


def test_estimate_describes_the_data_and_the_model(estimated):
    estimate, folder = estimated
    assert (estimate.label, estimate.sample_sizes, estimate.n_loci) == ("one.gen", (12,), 40)
    assert estimate.missing_rate == estimate.model.meta["simulator"]["missing_rate"] > 0
    assert estimate.model.prior == (10, 2000)
    assert estimate.model.history["step"] == [3, 6]
    assert estimate.model.stop_reason == "max_steps"
    assert estimate.model.calibration["n"] == 16
    assert not estimate.model.reused
    assert folder in estimate.model.directory.parents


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
    (again,) = neuralne.estimate_ne(simulated.path, model=model, maf=0.4)
    assert again.estimate == estimate.estimate


def test_one_model_for_each_population(tmp_path, options, monkeypatch):
    rng = np.random.default_rng(8)
    samples = [rng.integers(0, 3, (n, 20)).astype(np.int8) for n in (8, 10)]
    path = neuralne.io.write_genepop(tmp_path / "two.gen", neuralne.io.from_counts(samples))
    models = neuralne.train_ne_model(path, training=options, cache_dir=tmp_path)
    monkeypatch.setattr("neuralne.api.fit_design", None)  # calling it would fail
    estimates = neuralne.estimate_ne(path, model=models)
    assert [e.model.directory for e in estimates] == [m.directory for m in models]
    assert [e.sample_sizes for e in estimates] == [(8,), (10,)]
    with pytest.raises(ValueError, match="one for each estimate: got 3 for 2"):
        neuralne.estimate_ne(path, model=[*models, models[0]])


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
        neuralne.train_ne_model(simulated.path, linkage=3, cache_dir=tmp_path)
    assert (asked["pool"], asked["simulation_cap"]) == (10_000, None)
    assert asked["simulator"].chromosomes == 3
    assert asked["pool_dir"] == tmp_path / "simulations"
    assert asked["checkpoint_dir"] == tmp_path / "checkpoints"


def test_a_folder_without_a_model(tmp_path):
    with pytest.raises(FileNotFoundError, match="no trained model"):
        NeModel.load(tmp_path)


def test_nothing_is_trained_when_a_later_file_is_unusable(simulated, tmp_path, monkeypatch):
    monkeypatch.setattr("neuralne.api.fit_design", None)
    same = np.zeros((6, 5), dtype=np.int8)
    neuralne.io.write_genepop(tmp_path / "bad.gen", neuralne.io.from_counts([same]))
    with pytest.raises(ValueError, match=r"bad\.gen: none of the 5 loci has a minor allele"):
        neuralne.estimate_ne([simulated.path, tmp_path / "bad.gen"], cache_dir=tmp_path)


def test_samples_over_time_give_one_estimate(tmp_path, options):
    data = neuralne.simulate_genepop(
        100, (10, 8), 30, generations=(0, 3), path=tmp_path / "two.gen"
    )
    (estimate,) = neuralne.estimate_ne(
        data.path, generations=(0, 3), training=options, cores=1, cache_dir=tmp_path
    )
    assert (estimate.sample_sizes, estimate.gaps) == ((10, 8), (3,))
    assert estimate.model.meta["network"]["name"] == "small-no-cross"


@pytest.mark.parametrize("ci", [0, 1, 95, (), (0.9, 1.5)])
def test_bad_interval_levels(ci):
    with pytest.raises(ValueError, match="ci must be between 0 and 1"):
        neuralne.estimate_ne("unread.gen", ci=ci)


@pytest.mark.parametrize("max_time", [0, -5, float("nan")])
def test_a_time_limit_must_be_positive(simulated, tmp_path, max_time):
    with pytest.raises(ValueError, match="max_time must be above 0, or None"):
        neuralne.train_ne_model(simulated.path, max_time=max_time, cache_dir=tmp_path)


@pytest.mark.parametrize("max_time", [None, float("inf"), "Inf"])
def test_training_without_a_time_limit(simulated, tmp_path, options, max_time):
    """Regression: None was an error, and infinity was saved, which JSON does not have."""
    unlimited = replace(options, max_steps=None, patience=1, lr_cuts=0, eval_every=1)
    (model,) = neuralne.train_ne_model(simulated.path, max_time=max_time, training=unlimited,
                                       cache_dir=tmp_path)  # fmt: skip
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


def test_check_data_compares_with_matching_simulations(simulated):
    table = neuralne.check_data(simulated.path, n=30, seed=1)
    assert set(table["dataset"]) == {"one.gen"}
    row = table.set_index("statistic").loc["missing[1]"]
    counts = to_counts(read_genepop(simulated.path))[0]
    assert row["observed"] == pytest.approx((counts < 0).mean())
    assert row["q01"] < 0.02 < row["q99"]
    assert not table["outside"].all()


def test_check_data_flags_data_unlike_the_simulations(tmp_path):
    # Every individual heterozygous at every locus: impossible under random mating.
    mixed = np.ones((12, 40), dtype=np.int8)
    neuralne.io.write_genepop(tmp_path / "odd.gen", neuralne.io.from_counts([mixed]))
    table = neuralne.check_data(tmp_path / "odd.gen", n=30).set_index("statistic")
    assert table.loc["ho[1]", "observed"] == 1
    assert table.loc["ho[1]", "outside"]


def test_simulated_snps(simulated):
    counts = to_counts(simulated.data)[0]
    assert counts.shape == (12, 40)
    assert 0 < (counts < 0).mean() < 0.06
    assert simulated.nominal_ne == 100
    assert 60 < simulated.ne < 160
    np.testing.assert_array_equal(to_counts(read_genepop(simulated.path))[0], counts)
    called = np.ma.masked_less(counts, 0)
    share = called.mean(axis=0) / 2
    assert np.minimum(share, 1 - share).min() >= 0.05


def test_simulations_follow_the_seed():
    first, same, other = (neuralne.simulate_genepop(50, 5, 10, seed=s) for s in (1, 1, 2))
    np.testing.assert_array_equal(first.data.populations[0], same.data.populations[0])
    assert not np.array_equal(first.data.populations[0], other.data.populations[0])


def test_simulated_microsatellites():
    data = neuralne.simulate_genepop(50, 10, 6, alleles=5).data
    assert data.populations[0].shape == (10, 6, 2)
    assert is_microsat(data)
    with pytest.raises(ValueError, match="linkage is for SNPs"):
        neuralne.simulate_genepop(50, 10, 6, alleles=5, linkage=3)


def test_simulated_files_say_what_the_loci_are(tmp_path):
    path = tmp_path / "m.gen"
    neuralne.simulate_genepop(50, 10, 6, alleles=2, path=path)
    assert path.read_text().startswith("Simulated by neuralne [microsatellites]\n")
    neuralne.simulate_genepop(50, 10, 6, path=path)
    assert path.read_text().startswith("Simulated by neuralne [SNPs]\n")


def test_markers_reach_every_function(tmp_path, options, monkeypatch):
    path = neuralne.simulate_genepop(80, 8, 5, path=tmp_path / "a.gen").path
    asked = {"markers": "microsatellites"}
    with pytest.warns(neuralne.NeWarning, match="no locus has more than two alleles"):
        neuralne.check_data(path, n=10, **asked)
    monkeypatch.setattr("neuralne.settings.AUTO_POOL", 16)
    (model,) = neuralne.train_ne_model(path, training=options, cache_dir=tmp_path, **asked)
    assert model.meta["design"]["alleles"] == [2] * 5
    (estimate,) = neuralne.estimate_ne(path, model=model, **asked)
    assert estimate.n_loci == 5
    (same,) = neuralne.estimate_ne(path, training=options, cache_dir=tmp_path, **asked)
    assert (same.model.reused, same.estimate) == (True, estimate.estimate)


def test_a_model_of_the_other_marker_type_is_refused(tmp_path, options, monkeypatch):
    path = neuralne.simulate_genepop(80, 8, 5, path=tmp_path / "a.gen").path
    monkeypatch.setattr("neuralne.settings.AUTO_POOL", 16)
    keep = {"training": options, "cache_dir": tmp_path}
    (snps,) = neuralne.train_ne_model(path, **keep)
    (microsats,) = neuralne.train_ne_model(path, markers="microsatellites", **keep)
    with pytest.raises(ValueError, match=r"a.gen: .* to be SNPs, .* are microsatellites, set mark"):
        neuralne.estimate_ne(path, model=microsats)
    with pytest.raises(ValueError, match=r"to be microsatellites, .* are SNPs, set markers"):
        neuralne.estimate_ne(path, model=snps, markers="microsatellites")


def test_simulated_linked_loci():
    data = neuralne.simulate_genepop(30, 8, 10, linkage=2, sampling="II").data
    assert data.populations[0].shape == (8, 10, 2)


def test_simulation_arguments():
    sized = neuralne.simulate_genepop(50, np.int64(10), 5)
    assert sized.data.populations[0].shape == (10, 5, 2)
    with pytest.raises(ValueError, match="no loci to look up in a map"):
        neuralne.simulate_genepop(50, 10, 5, linkage="map.csv")


def test_simulated_samples_over_time_need_generations():
    with pytest.raises(ValueError, match="give their generations"):
        neuralne.simulate_genepop(50, (5, 5), 10)


def test_public_names():
    assert all(hasattr(neuralne, name) for name in neuralne.__all__)
    with pytest.raises(AttributeError, match="nothing_here"):
        _ = neuralne.nothing_here


def test_nothing_copied_is_public():
    own = {
        "neuralne.api",
        "neuralne.cache",
        "neuralne.events",
        "neuralne.results",
        "neuralne.settings",
    }
    homes = {getattr(neuralne, name).__module__ for name in neuralne.__all__ if name[0] != "_"}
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
