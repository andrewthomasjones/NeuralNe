"""Tests for the estimator interface and the NPE estimator, plus registry and fit_design."""

import json
import math
import shutil
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from neuralne.design import SamplingDesign
from neuralne.estimators import LEVELS, EstimateResult, Interval, NPEEstimator, design_of
from neuralne.estimators.base import derive_intervals
from neuralne.estimators.npe import check_genotypes, posterior_table
from neuralne.nets import NeNetwork, preset
from neuralne.simulate import LogUniformPrior, SimulatorConfig, simulate_dataset
from neuralne.timing import TimingRecord
from neuralne.train import CoreBudget, SimulationStream, TrainConfig
from neuralne.train.data import VALIDATION_SEED
from neuralne.train.fit import CALIBRATION_SEED, fit_design
from neuralne.train.registry import REGISTRY_FORMAT, load_model, model_dir

DESIGN = SamplingDesign.one_sample(12, 24)
IN_PROCESS = CoreBudget(sim_workers=0, trainer_threads=1)  # no worker start-up in unit tests


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    """A tiny network trained for a few steps, calibrated and saved to a temporary registry."""
    return fit_design(
        DESIGN,
        preset("small"),
        TrainConfig(max_steps=4, max_seconds=None, eval_every=2),
        tmp_path_factory.mktemp("models"),
        seed=1,
        batch_size=8,
        n_validation=8,
        n_calibration=16,
        budget=IN_PROCESS,
    )


def test_design_of_reads_shapes():
    """The design comes from the matrices' shapes and the gaps."""
    samples = [np.zeros((5, 7), np.int8), np.zeros((6, 7), np.int8)]
    assert design_of(samples, (3,)) == SamplingDesign((5, 6), 7, (3,))


@pytest.mark.parametrize(
    "samples",
    [[], [np.zeros(4)], [np.zeros((3, 4)), np.zeros((3, 5))]],
)
def test_design_of_rejects_malformed_input(samples):
    """No samples, a 1-D matrix or mismatched loci are refused."""
    with pytest.raises(ValueError):
        design_of(samples, (1,) * max(0, len(samples) - 1))


def test_check_genotypes_casts_and_validates():
    """Valid codes become int8; anything else is refused."""
    (out,) = check_genotypes([np.array([[0, 1], [2, -1]], dtype=np.int64)])
    assert out.dtype == np.int8
    with pytest.raises(ValueError, match="0/1/2"):
        check_genotypes([np.array([[0, 3]])])


def test_result_row_fills_unavailable_levels():
    """Levels a method doesn't report appear as NaN and 'unavailable' in the row."""
    result = EstimateResult(
        method="x",
        estimate=100.0,
        intervals={0.95: Interval(0.95, 50.0, math.inf, "native")},
        status="ok",
        timing=TimingRecord("x", 1.0, 0.5),
    )
    row = result.row()
    assert row["lower_95"] == 50.0 and row["upper_95"] == math.inf
    assert row["kind_95"] == "native"
    assert math.isnan(row["lower_90"]) and row["kind_90"] == "unavailable"
    assert row["wall_s"] == 1.0


def test_fit_design_saves_model_with_metadata(fitted):
    """The model directory holds weights and meta with provenance, calibration and history."""
    assert fitted.directory == model_dir(fitted.directory.parents[1], DESIGN, "small")
    meta = json.loads((fitted.directory / "meta.json").read_text())
    assert meta["registry_format"] == REGISTRY_FORMAT
    assert meta["design"] == {"sample_sizes": [12], "n_loci": 24, "gaps": [], "alleles": []}
    assert meta["training"]["max_steps"] == 4
    assert meta["result"]["steps"] == 4
    assert meta["calibration"]["n"] == 16
    assert {"commit", "dirty", "environment", "history", "prior", "simulator"} <= set(meta)
    assert 0 <= fitted.calibration["coverage_90"] <= fitted.calibration["coverage_99"] <= 1
    assert meta["held_out_s"] > 0 and "pool_s" not in meta  # simulation cost


def test_fit_design_records_pool_time(tmp_path):
    """A pooled run records the time to get its pool, beside the held-out time."""
    result = fit_design(DESIGN, preset("small"), TrainConfig(max_steps=2, max_seconds=None,
                        eval_every=1), tmp_path / "models", seed=1, batch_size=8,
                        n_validation=8, n_calibration=8, budget=IN_PROCESS, pool=16,
                        pool_dir=tmp_path / "pools", checkpoint_dir=None)  # fmt: skip
    meta = json.loads((result.directory / "meta.json").read_text())
    assert meta["pool_s"] > 0 and meta["held_out_s"] > 0 and meta["pool"] == 16


def test_fit_design_augments_a_pool_and_records_it(tmp_path):
    """An augmented pool run records its augmentation; augmentation needs a pool."""
    result = fit_design(DESIGN, preset("small"), TrainConfig(max_steps=2, max_seconds=None,
                        eval_every=1), tmp_path / "models", seed=1, batch_size=8,
                        n_validation=8, n_calibration=8, budget=IN_PROCESS, pool=16,
                        pool_dir=tmp_path / "pools", augment=["flip", "permute"],
                        checkpoint_dir=tmp_path / "ckpt")  # fmt: skip
    meta = json.loads((result.directory / "meta.json").read_text())
    assert meta["augment"] == ["flip", "permute"]
    with pytest.raises(ValueError, match="pool"):
        fit_design(DESIGN, preset("small"), TrainConfig(max_steps=1), tmp_path, seed=1,
                   augment=["flip"])  # fmt: skip


def test_fit_design_caps_simulations_then_replays_and_caches_them(tmp_path, caplog):
    """A capped run replays its first 16 datasets and caches them as the pool of that size."""
    from neuralne.train.fit import pool_path

    settings = {"root": tmp_path / "models", "seed": 1, "batch_size": 8, "n_validation": 8,
                "n_calibration": 8, "budget": IN_PROCESS, "pool_dir": tmp_path / "pools",
                "checkpoint_dir": None}  # fmt: skip
    config = TrainConfig(max_steps=5, max_seconds=None, eval_every=1)
    result = fit_design(DESIGN, preset("small"), config, simulation_cap=16, **settings)
    meta = json.loads((result.directory / "meta.json").read_text())
    assert meta["simulation_cap"] == 16 and "pool" not in meta
    assert meta["result"]["replay_from_step"] == 2 and result.result.steps == 5
    path = pool_path(DESIGN, 1, 8, 16, LogUniformPrior(), SimulatorConfig(), tmp_path / "pools")
    assert path.exists()
    # The cached batches are the pool `--pool 16` would simulate: read, not simulated again.
    with caplog.at_level("INFO"):
        fit_design(DESIGN, preset("small"), config, pool=16, **settings)
    assert f"Read 2 cached batches from {path}" in caplog.text


def test_fit_design_refuses_a_cap_with_a_pool_or_below_a_batch(tmp_path):
    """A cap replaces a pool, and must hold at least one batch."""
    config = TrainConfig(max_steps=1)
    with pytest.raises(ValueError, match="not both"):
        fit_design(DESIGN, preset("small"), config, tmp_path, seed=1, pool=16, simulation_cap=16)
    with pytest.raises(ValueError, match="below one batch"):
        fit_design(DESIGN, preset("small"), config, tmp_path, seed=1, batch_size=8,
                   simulation_cap=4)  # fmt: skip


def test_fit_design_checks_augmentation_before_training(tmp_path, monkeypatch):
    """An unknown augmentation, or permute on linked loci, fails at once, not at the cap."""
    import neuralne.train.fit as fit

    monkeypatch.setattr(fit, "train", lambda *args: pytest.fail("trained before the check"))
    config = TrainConfig(max_steps=1)
    with pytest.raises(ValueError, match="unknown augmentation"):
        fit_design(DESIGN, preset("small"), config, tmp_path, seed=1, batch_size=8,
                   simulation_cap=16, augment=["bogus"], checkpoint_dir=None)  # fmt: skip
    linked = SimulatorConfig(chromosomes=4, founders="coalescent")
    with pytest.raises(ValueError, match="unlinked"):
        fit_design(DESIGN, preset("small"), config, tmp_path, seed=1, batch_size=8,
                   simulator=linked, simulation_cap=16, augment=["permute"],
                   checkpoint_dir=None)  # fmt: skip


def test_fit_design_augments_the_capped_replay(tmp_path):
    """With a cap, augmentation applies to the replay and is recorded."""
    result = fit_design(DESIGN, preset("small"), TrainConfig(max_steps=4, max_seconds=None,
                        eval_every=1), tmp_path / "models", seed=1, batch_size=8,
                        n_validation=8, n_calibration=8, budget=IN_PROCESS, simulation_cap=16,
                        pool_dir=tmp_path / "pools", augment=["flip"],
                        checkpoint_dir=None)  # fmt: skip
    meta = json.loads((result.directory / "meta.json").read_text())
    assert meta["augment"] == ["flip"] and meta["result"]["replay_from_step"] == 2


def test_fit_design_records_commit_from_training_start(tmp_path, monkeypatch):
    """Regression: a commit made during a long run was recorded as the model's provenance."""
    start = {"commit": "at-start", "dirty": False}
    monkeypatch.setattr("neuralne.train.fit.git_commit", lambda: start)
    monkeypatch.setattr(
        "neuralne.train.registry.git_commit", lambda: {"commit": "x", "dirty": True}
    )
    result = fit_design(DESIGN, preset("small"), TrainConfig(max_steps=1, max_seconds=None),
                        tmp_path, seed=1, batch_size=8, n_validation=8, n_calibration=8,
                        budget=IN_PROCESS)  # fmt: skip
    meta = json.loads((result.directory / "meta.json").read_text())
    assert (meta["commit"], meta["dirty"]) == ("at-start", False)


def test_fit_design_warns_on_a_dirty_checkout(tmp_path, monkeypatch, caplog):
    """Training from uncommitted code warns: such a model can't be traced to its code."""
    monkeypatch.setattr("neuralne.train.fit.git_commit", lambda: {"commit": "abc", "dirty": True})
    with caplog.at_level("WARNING"):
        fit_design(DESIGN, preset("small"), TrainConfig(max_steps=1, max_seconds=None), tmp_path,
                   seed=1, batch_size=8, n_validation=8, n_calibration=8,
                   budget=IN_PROCESS)  # fmt: skip
    assert "uncommitted changes" in caplog.text and "abc" in caplog.text


def test_simulator_settings_leave_out_a_default_founder_power():
    """founder_power came later: at its default it stays out of cache keys (old pools valid)."""
    from neuralne.train.fit import simulator_settings

    assert "founder_power" not in simulator_settings(SimulatorConfig())
    assert simulator_settings(SimulatorConfig(founder_power=2))["founder_power"] == 2


def test_fit_design_refuses_reserved_seeds(tmp_path):
    """Training on the validation or calibration seed would leak held-out data."""
    for seed in (VALIDATION_SEED, CALIBRATION_SEED):
        with pytest.raises(ValueError, match="reserved"):
            fit_design(DESIGN, preset("small"), TrainConfig(max_steps=1), tmp_path, seed=seed)


def test_loaded_model_reproduces_the_trained_network(fitted):
    """Weights, config and design survive the round trip; outputs are identical."""
    loaded = load_model(fitted.directory)
    assert loaded.design == DESIGN
    assert loaded.network.config == fitted.network.config
    assert not loaded.network.training
    batch = SimulationStream(DESIGN, seed=5, batch_size=4).make_batch(0)
    fitted.network.eval()
    with torch.no_grad():
        a, b = fitted.network(batch), loaded.network(batch)
    torch.testing.assert_close(a.means, b.means)
    torch.testing.assert_close(a.log_weights, b.log_weights)


def test_load_model_errors(tmp_path, fitted):
    """A missing model or an unsupported registry format gives a clear error."""
    with pytest.raises(FileNotFoundError, match=r"meta\.json"):
        load_model(tmp_path)
    meta = json.loads((fitted.directory / "meta.json").read_text())
    meta["registry_format"] = REGISTRY_FORMAT + 1
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="retrain"):
        load_model(tmp_path)


def test_npe_estimate_matches_posterior_table(fitted):
    """estimate() and posterior_table() give the same median and bounds for a dataset."""
    estimator = NPEEstimator.from_registry(fitted.directory)
    assert estimator.name == "npe/small"
    dataset = simulate_dataset(DESIGN, 300.0, np.random.default_rng(3))
    result = estimator.estimate(dataset.samples)
    assert result.status == "ok" and result.timing.wall_s >= 0
    assert math.isclose(sum(result.raw["weights"]), 1.0, rel_tol=1e-5)

    batch = {
        "genotypes": torch.from_numpy(np.stack(dataset.samples)[None]),
        "present": torch.ones(1, 1, 12, dtype=torch.bool),
        "target": torch.tensor([math.log10(dataset.ne)]),
    }
    row = posterior_table(estimator.model.network, [batch]).iloc[0]
    assert math.isclose(row["estimate"], result.estimate, rel_tol=1e-6)
    for level in LEVELS:
        interval = result.intervals[level]
        tag = f"{round(level * 100)}"
        assert interval.kind == "native"
        assert math.isclose(row[f"lower_{tag}"], interval.lower, rel_tol=1e-6)
        assert math.isclose(row[f"upper_{tag}"], interval.upper, rel_tol=1e-6)
    # Wider levels nest the narrower ones around the median.
    bounds = [(result.intervals[lv].lower, result.intervals[lv].upper) for lv in LEVELS]
    assert bounds[2][0] < bounds[1][0] < bounds[0][0] < result.estimate
    assert result.estimate < bounds[0][1] < bounds[1][1] < bounds[2][1]


def test_npe_estimate_refuses_other_designs(fitted):
    """Data of another design are refused, not resized."""
    estimator = NPEEstimator.from_registry(fitted.directory)
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="does not match"):
        estimator.estimate([rng.integers(0, 3, (12, 25)).astype(np.int8)])
    with pytest.raises(ValueError, match="does not match"):
        estimator.estimate([rng.integers(0, 3, (12, 24)).astype(np.int8)] * 2, (2,))


def test_npe_estimate_drops_monomorphic_loci(fitted, caplog):
    """Monomorphic loci are dropped with a warning, so L counts polymorphic loci as in training.

    Regression test: real data used to be estimated with monomorphic
    columns counted in L, which the network never saw in training.
    """
    estimator = NPEEstimator.from_registry(fitted.directory)
    genotypes = simulate_dataset(DESIGN, 100.0, np.random.default_rng(5)).samples[0]
    fixed = np.zeros((genotypes.shape[0], 3), np.int8)
    fixed[:, 1] = 2  # all homozygous for the other allele: also monomorphic
    padded = np.concatenate([fixed[:, :2], genotypes, fixed[:, 2:]], axis=1)
    assert estimator.estimate([padded]).estimate == estimator.estimate([genotypes]).estimate
    assert "Dropped 3 locus/loci (monomorphic, uncalled)" in caplog.text
    # Counting a monomorphic column towards L is refused: only L - 1 loci are polymorphic.
    short = np.concatenate([fixed[:, :1], genotypes[:, 1:]], axis=1)
    with pytest.raises(ValueError, match="loci passing the model's MAF"):
        estimator.estimate([short])
    with pytest.raises(ValueError, match="no loci pass"):
        estimator.estimate([np.zeros_like(genotypes)])


def test_npe_estimate_explains_temporal_sample_count():
    """A temporal model given the wrong number of samples says how many it needs."""
    # Weights are never used before the refusal, so an untrained network is enough.
    design = SamplingDesign((10, 8), 20, (2,))
    model = SimpleNamespace(design=design, network=NeNetwork(preset("small"), design), meta={})
    with pytest.raises(ValueError, match="needs exactly 2 samples"):
        # Every locus polymorphic, so no locus is dropped before the design check.
        genotypes = np.tile(np.array([[0], [1]], np.int8), (5, 20))
        NPEEstimator(model).estimate([genotypes])


def test_posterior_table_layout_and_pit(fitted):
    """One row per dataset, with PIT in [0, 1] and the columns benchmark.score reads."""
    batches = [SimulationStream(DESIGN, seed=9, batch_size=6).make_batch(i) for i in range(2)]
    table = posterior_table(fitted.network, batches)
    assert len(table) == 12
    assert (table["status"] == "ok").all()
    assert table["pit"].between(0, 1).all()
    assert np.isfinite(table["nll"]).all()
    assert {"truth", "estimate", "lower_99", "upper_99", "kind_99"} <= set(table)
    prior = LogUniformPrior()
    assert (table["truth"] > prior.low / 2).all() and (table["truth"] < prior.high * 2).all()


def test_design_of_accepts_nested_lists():
    """Plain nested lists work like arrays (reticulate may pass either)."""
    assert design_of([[[0, 1, 2], [2, 1, 0]]]) == SamplingDesign((2,), 3)


def test_npe_estimate_warns_on_missing_genotypes(fitted, caplog):
    """Missing calls are out of the training distribution, so they draw a warning."""
    estimator = NPEEstimator.from_registry(fitted.directory)
    genotypes = simulate_dataset(DESIGN, 100.0, np.random.default_rng(4)).samples[0].copy()
    genotypes[0, :3] = -1
    result = estimator.estimate([genotypes])
    assert result.status == "ok"
    assert "3 missing genotype(s)" in caplog.text


def test_derived_intervals_keep_native_95_and_nest():
    """The 95% interval is the native one; 90% sits inside and 99% outside it."""
    out = derive_intervals(100.0, 60.0, 250.0)
    assert (out[0.95].lower, out[0.95].upper, out[0.95].kind) == (60.0, 250.0, "native")
    assert out[0.90].kind == out[0.99].kind == "derived"
    assert out[0.99].lower < 60.0 < out[0.90].lower < 100.0 < out[0.90].upper < 250.0
    assert out[0.99].upper > 250.0


def test_derived_intervals_with_infinite_values():
    """An infinite upper bound stays infinite at wider levels; an infinite estimate too."""
    out = derive_intervals(500.0, 200.0, math.inf)
    assert math.isinf(out[0.99].upper) and math.isinf(out[0.95].upper)
    assert out[0.99].lower < 200.0
    out = derive_intervals(math.inf, 800.0, math.inf)
    assert math.isinf(out[0.90].upper) and 800.0 < out[0.90].lower < math.inf


def _microsat_estimator(alleles: tuple[int, ...], missing_rate: float = 0.0) -> NPEEstimator:
    """An NPE estimator with an untrained one-sample microsatellite network.

    Args:
        alleles: The model's allele profile (k_j per locus).
        missing_rate: Training missing rate recorded in the model's metadata.

    Returns:
        The estimator; its estimates are meaningless, only encoding and checks are tested.
    """
    design = SamplingDesign((10,), len(alleles), (), alleles=alleles)
    meta = {"simulator": {"missing_rate": missing_rate}}
    model = SimpleNamespace(design=design, network=NeNetwork(preset("small"), design), meta=meta)
    return NPEEstimator(model)


def _microsat_sample(n_loci: int, codes: tuple[int, ...]) -> np.ndarray:
    """Ten individuals whose alleles cycle through ``codes`` at every locus.

    Args:
        n_loci: Number of loci.
        codes: Allele codes to cycle through.

    Returns:
        A (10, n_loci, 2) int16 allele array.
    """
    flat = np.resize(np.asarray(codes, np.int16), 10 * 2)
    return np.repeat(flat.reshape(10, 1, 2), n_loci, axis=1)


def test_microsat_estimate_lumps_extra_alleles_with_a_warning(caplog, monkeypatch):
    """A locus with more alleles than the profile is encoded by the profile, with a warning."""
    from neuralne.simulate.microsat import allele_indicators

    estimator = _microsat_estimator((3, 3))
    sample = _microsat_sample(2, (10, 11, 12))
    sample[0, 1] = (13, 14)  # locus 1 now has five alleles
    seen = {}
    monkeypatch.setattr(estimator, "_estimate_columns",
                        lambda columns, design: seen.setdefault("columns", columns))  # fmt: skip
    estimator.estimate([sample])
    assert "1 locus/loci have more alleles" in caplog.text
    np.testing.assert_array_equal(seen["columns"][0], allele_indicators([sample], (3, 3))[0])
    assert seen["columns"][0].shape == (10, 4)


def test_microsat_estimate_refuses_mismatches_and_monomorphic_data():
    """Wrong loci counts and all-monomorphic data are refused with a clear error."""
    estimator = _microsat_estimator((3, 3))
    with pytest.raises(ValueError, match="do not match the model's design"):
        estimator.estimate([_microsat_sample(3, (10, 11, 12))])
    with pytest.raises(ValueError, match="no polymorphic loci"):
        estimator.estimate([_microsat_sample(2, (10,))])


def test_microsat_missing_genotypes_counted_once_per_locus(caplog):
    """A missing microsat genotype spans k_j - 1 columns but is reported as one genotype."""
    estimator = _microsat_estimator((3, 3))
    sample = _microsat_sample(2, (10, 11, 12))
    sample[0, 0] = -1
    result = estimator.estimate([sample])
    assert result.status == "ok"
    assert "1 missing genotype(s)" in caplog.text


def test_npe_estimate_applies_the_models_training_maf(fitted, caplog):
    """Loci below the model's training MAF are dropped, as the simulator dropped them.

    Regression test: a model trained at MAF 0.05 used to see every polymorphic
    locus of real data, so rare loci it never saw in training counted in L.
    """
    model = load_model(fitted.directory)
    model.meta["simulator"]["maf"] = 0.05
    estimator = NPEEstimator(model)
    assert estimator.maf == 0.05
    config = SimulatorConfig(maf=0.05)
    genotypes = simulate_dataset(DESIGN, 100.0, np.random.default_rng(5), config).samples[0]
    rare = np.zeros((genotypes.shape[0], 2), np.int8)
    rare[0] = 1  # one heterozygote in 12 individuals: MAF 1/24 < 0.05
    padded = np.concatenate([genotypes, rare], axis=1)
    assert estimator.estimate([padded]).estimate == estimator.estimate([genotypes]).estimate
    assert "or MAF < 0.05, the model's" in caplog.text


def test_cached_batches_are_written_whole_and_an_unreadable_file_is_simulated_again(
    tmp_path, caplog
):
    """`simulated_pool` caches by settings; a corrupt cache is warned about and replaced."""
    from neuralne.train.fit import simulated_pool

    args = (SamplingDesign.one_sample(10, 20), 3, 4, 8, LogUniformPrior(), SimulatorConfig(),
            CoreBudget(sim_workers=0, trainer_threads=1), tmp_path)  # fmt: skip
    first = simulated_pool(*args)
    (path,) = tmp_path.iterdir()
    assert path.suffix == ".pt" and len(first) == 2
    path.write_bytes(b"truncated")
    with caplog.at_level("WARNING"):
        again = simulated_pool(*args)
    assert "unreadable" in caplog.text
    assert all(torch.equal(a["target"], b["target"]) for a, b in zip(first, again, strict=True))
    assert [p.suffix for p in tmp_path.iterdir()] == [".pt"]  # no partial file left behind


def test_simulated_pool_gives_the_trainer_threads_to_simulation(tmp_path, monkeypatch):
    """A pool is simulated on every core of the budget, not on the training split's workers."""
    import neuralne.train.fit as fit

    used = []

    def record(stream, budget, data=None):
        """Stand-in for `materialize` that records the budget it was given."""
        used.append(budget)
        return [{}] * (stream.n_batches - stream.start)

    monkeypatch.setattr(fit, "materialize", record)
    fit.simulated_pool(SamplingDesign.one_sample(10, 20), 3, 4, 8, LogUniformPrior(),
                       SimulatorConfig(), CoreBudget(sim_workers=2, trainer_threads=5),
                       tmp_path)  # fmt: skip
    assert used == [CoreBudget(sim_workers=7, trainer_threads=1)]


def test_simulated_pool_refuses_a_short_part(tmp_path, monkeypatch):
    """A part with fewer batches than asked for is an error, not an endless retry."""
    import neuralne.train.fit as fit

    monkeypatch.setattr(fit, "materialize", lambda stream, budget, data=None: [])
    with pytest.raises(RuntimeError, match="expected 2"):
        fit.simulated_pool(SamplingDesign.one_sample(10, 20), 3, 4, 8, LogUniformPrior(),
                           SimulatorConfig(), IN_PROCESS, tmp_path)  # fmt: skip


def test_fit_design_checkpoints_and_removes_the_checkpoint_when_saved(tmp_path, monkeypatch):
    """Training checkpoints under the run's key; the file goes once the model is saved."""
    import neuralne.train.fit as fit

    seen = []

    def spy(*args):
        """Record the checkpoint path `train` was given, then train as usual."""
        seen.append(args[5])
        return train(*args)

    from neuralne.train.loop import train

    monkeypatch.setattr(fit, "train", spy)
    checkpoints = tmp_path / "ck"
    kwargs = {"seed": 1, "batch_size": 8, "n_validation": 8, "n_calibration": 8,
              "budget": IN_PROCESS, "checkpoint_dir": checkpoints}  # fmt: skip
    fit_design(DESIGN, preset("small"), TrainConfig(max_steps=2, max_seconds=None, eval_every=1),
               tmp_path / "m", **kwargs)  # fmt: skip
    fit_design(DESIGN, preset("small"), TrainConfig(max_steps=9, max_seconds=None, eval_every=1),
               tmp_path / "m2", **kwargs)  # fmt: skip
    assert seen[0] == seen[1]  # budgets are not part of the key: a longer run resumes
    assert seen[0].parent == checkpoints and seen[0].name.startswith(DESIGN.key())
    assert list(checkpoints.iterdir()) == []


def test_checkpoint_key_has_patience_only_with_learning_rate_cuts(tmp_path, monkeypatch):
    """Without cuts patience only stops a run; with cuts it shapes it, so it joins the key."""
    import neuralne.train.fit as fit
    from neuralne.train.loop import train

    seen = []

    def spy(*args):
        """Record the checkpoint path `train` was given, then train as usual."""
        seen.append(args[5].name)
        return train(*args)

    monkeypatch.setattr(fit, "train", spy)
    kwargs = {"seed": 1, "batch_size": 8, "n_validation": 8, "n_calibration": 8,
              "budget": IN_PROCESS, "checkpoint_dir": tmp_path / "ck"}  # fmt: skip
    configs = [{"patience": 3, "lr_cuts": 0}, {"patience": 5, "lr_cuts": 0},
               {"patience": 3, "lr_cuts": 2}, {"patience": 5, "lr_cuts": 2}]  # fmt: skip
    for i, config in enumerate(configs):
        fit_design(DESIGN, preset("small"),
                   TrainConfig(max_steps=1, max_seconds=None, eval_every=1, **config),
                   tmp_path / f"m{i}", **kwargs)  # fmt: skip
    assert seen[0] == seen[1]
    assert len({seen[1], seen[2], seen[3]}) == 3


def test_same_seed_gives_the_same_model_in_fresh_torch_states(tmp_path):
    """The initial weights follow the seed, not whatever state torch's generator is in."""
    kwargs = {"seed": 1, "batch_size": 8, "n_validation": 8, "n_calibration": 8,
              "budget": IN_PROCESS, "checkpoint_dir": None}  # fmt: skip
    config = TrainConfig(max_steps=1, max_seconds=None, eval_every=1, seed=1)
    weights = []
    for i, state in enumerate((0, 12345)):
        torch.manual_seed(state)  # what an earlier step in the process left behind
        fit = fit_design(DESIGN, preset("small"), config, tmp_path / f"m{i}", **kwargs)
        weights.append(fit.network.state_dict())
    assert all(torch.equal(weights[0][k], weights[1][k]) for k in weights[0])


def test_interrupted_pool_resumes_from_its_saved_parts(tmp_path, monkeypatch, caplog):
    """A pool simulation stopped after its first part reuses that part and ends identical."""
    import neuralne.train.fit as fit

    args = (DESIGN, 3, 4, 40, LogUniformPrior(), SimulatorConfig(), IN_PROCESS)  # 10 batches
    whole = fit.simulated_pool(*args, tmp_path / "whole")
    calls = []
    real = fit.materialize

    def stop_after_one(stream, budget, data=None):
        """Simulate the first part, then fail as an interruption would."""
        calls.append(stream.start)
        if len(calls) > 1:
            raise KeyboardInterrupt
        return real(stream, budget, data)

    monkeypatch.setattr(fit, "materialize", stop_after_one)
    with pytest.raises(KeyboardInterrupt):
        fit.simulated_pool(*args, tmp_path / "cut")
    monkeypatch.setattr(fit, "materialize", real)
    with caplog.at_level("INFO"):
        again = fit.simulated_pool(*args, tmp_path / "cut")
    assert "Read pool batches 0-3" in caplog.text  # 4 rounds x 1 in-process "worker"
    assert len(again) == len(whole) == 10
    assert all(torch.equal(a["target"], b["target"]) for a, b in zip(whole, again, strict=True))
    assert [p.suffix for p in (tmp_path / "cut").iterdir()] == [".pt"]  # parts removed


def test_map_model_filters_the_map_with_the_genotype_columns():
    """Regression: map entries are dropped with their filtered columns.

    The monomorphic column 0 is dropped before the network runs, so its map entry must go
    too; it is not on the map (-1), which would be refused if it were kept.
    """
    from dataclasses import replace

    from neuralne.nets import NeNetwork
    from neuralne.train.registry import TrainedModel

    design = SamplingDesign.one_sample(10, 6)
    network = NeNetwork(replace(preset("small"), map_input=True), design).eval()
    trained = {"simulator": {"map_chromosome": [0] * 6, "map_position": [0.1] * 6}}
    estimator = NPEEstimator(TrainedModel(network, design, trained))
    genotypes = np.random.default_rng(0).integers(0, 3, (10, 7)).astype(np.int8)
    genotypes[:, 0] = 0
    genotypes[0, 1:] = 1  # every other column polymorphic
    chromosome = np.array([-1, 0, 0, 1, 1, 2, 2])
    position = np.array([-1.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    seen = []
    network.register_forward_pre_hook(lambda module, args: seen.append(args[0]))
    result = estimator.estimate([genotypes], (), (chromosome, position))
    assert result.status == "ok"
    assert seen[0]["locus_chromosome"].tolist() == [[0, 0, 1, 1, 2, 2]]
    np.testing.assert_allclose(seen[0]["locus_position"][0], position[1:], rtol=1e-6)
    with pytest.raises(ValueError, match="give the map"):
        estimator.estimate([genotypes])
    with pytest.raises(ValueError, match="one chromosome and position per locus"):
        estimator.estimate([genotypes], (), (chromosome[1:], position[1:]))
    with pytest.raises(ValueError, match="1 kept locus/loci are not on the map"):
        estimator.estimate([genotypes], (), (np.where(np.arange(7) == 3, -1, chromosome), position))


def test_encode_carries_a_known_map():
    """Datasets simulated on a known map encode each locus's chromosome and position."""
    pytest.importorskip("msprime")
    from neuralne.simulate import SimulatorConfig, simulate_dataset
    from neuralne.simulate.linkage import genome_fields
    from neuralne.train.data import encode

    design = SamplingDesign.one_sample(10, 12)
    fields = genome_fields(np.repeat(["a", "b"], 6), np.arange(12.0) * 5)
    config = SimulatorConfig(founders="coalescent", **fields)
    dataset = simulate_dataset(design, 50, np.random.default_rng(0), config)
    encoded = encode(dataset, design)
    np.testing.assert_array_equal(encoded["locus_chromosome"], dataset.locus_chromosome)
    assert encoded["locus_position"].dtype == np.float32
    assert "locus_chromosome" not in encode(
        simulate_dataset(design, 50, np.random.default_rng(0)), design
    )


def _pre_burn_in(simulator: SimulatorConfig) -> dict:
    """Simulator settings as hashed before `burn_in` existed, built literally.

    Args:
        simulator: Simulator settings (burn_in 0).

    Returns:
        `asdict(simulator)` without `burn_in`.
    """
    from dataclasses import asdict

    return {
        k: v
        for k, v in asdict(simulator).items()
        if k
        not in (
            "burn_in",
            "founder_power",
            "min_sample_size",
            "het_artifact_loci",
            "het_artifact_rate",
            "sampling_plan",
        )
    }


def test_pools_cached_before_burn_in_existed_are_reused(tmp_path, monkeypatch):
    """Regression: pools cached before `burn_in` existed keep their keys.

    Adding the field changed every pool key, so cached pools (hours each) would have
    been simulated again. Other settings get a pool of their own.
    """
    import hashlib
    from dataclasses import asdict

    import neuralne.train.fit as fit

    design = SamplingDesign.one_sample(10, 4)
    prior = LogUniformPrior()
    simulator = SimulatorConfig(maf=0.05)  # discrete generations (age pools carry their truth)
    settings = {"design": asdict(design), "seed": 3, "batch_size": 4, "n_batches": 2,
                "prior": asdict(prior), "simulator": _pre_burn_in(simulator)}  # fmt: skip
    key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]
    torch.save([{"stale": True}] * 2, tmp_path / f"{design.key()}_{key}.pt")
    calls = []
    monkeypatch.setattr(
        fit, "materialize", lambda stream, budget, data=None: calls.append(1) or [{}] * 2
    )
    batches = fit.simulated_pool(design, 3, 4, 8, prior, simulator, IN_PROCESS, tmp_path)
    assert batches[0] == {"stale": True} and not calls  # the old pool, reused
    other = SimulatorConfig(maf=0.1)
    batches = fit.simulated_pool(design, 3, 4, 8, prior, other, IN_PROCESS, tmp_path)
    assert batches[0] == {} and calls  # simulated afresh


def test_pools_cached_before_the_map_fields_existed_are_reused(tmp_path, monkeypatch):
    """Regression: the empty map fields changed the keys of pools cached before them.

    Linked pools (hours each) would all have been simulated again
    on restart. Pools cached since, with the empty fields hashed, are still found (finished or
    in parts); a fresh pool gets the key without them.
    """
    import hashlib
    from dataclasses import asdict

    import neuralne.train.fit as fit

    design = SamplingDesign.one_sample(10, 4)
    prior = LogUniformPrior()
    simulator = SimulatorConfig(maf=0.05, chromosomes=26, founders="coalescent")
    maps = ("map_chromosome", "map_position", "map_lengths")
    before = {
        k: v
        for k, v in asdict(simulator).items()
        if k
        not in (
            "burn_in",
            "founder_power",
            "min_sample_size",
            "het_artifact_loci",
            "het_artifact_rate",
            "sampling_plan",
            *maps,
        )
    }
    between = {
        k: v
        for k, v in asdict(simulator).items()
        if k
        not in (
            "burn_in",
            "founder_power",
            "min_sample_size",
            "het_artifact_loci",
            "het_artifact_rate",
            "sampling_plan",
        )
    }

    def cached(simulator_settings: dict) -> Path:
        settings = {"design": asdict(design), "seed": 3, "batch_size": 4, "n_batches": 2,
                    "prior": asdict(prior), "simulator": simulator_settings}  # fmt: skip
        key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]
        return tmp_path / f"{design.key()}_{key}.pt"

    calls = []

    def simulate(stream, budget, data=None):
        calls.append(1)
        return [{}] * (stream.n_batches - stream.start)

    monkeypatch.setattr(fit, "materialize", simulate)
    for era in (before, between):
        for path in tmp_path.glob("*.pt"):
            path.unlink()
        torch.save([{"stale": True}] * 2, cached(era))
        batches = fit.simulated_pool(design, 3, 4, 8, prior, simulator, IN_PROCESS, tmp_path)
        assert batches[0] == {"stale": True} and not calls  # reused
    # A pool simulated in parts under the in-between key resumes from them.
    for path in tmp_path.glob("*.pt"):
        path.unlink()
    parts = cached(between).with_suffix(".parts")
    parts.mkdir()
    torch.save([{"part": True}], parts / "000000.pt")
    batches = fit.simulated_pool(design, 3, 4, 8, prior, simulator, IN_PROCESS, tmp_path)
    assert batches[0] == {"part": True} and cached(between).exists()
    assert not cached(before).exists()
    # A finished pool under the earlier key beats stale parts under the new one.
    for path in tmp_path.glob("*.pt"):
        path.unlink()
    shutil.rmtree(parts, ignore_errors=True)
    cached(before).with_suffix(".parts").mkdir()
    torch.save([{"stale": True}] * 2, cached(between))
    calls.clear()
    batches = fit.simulated_pool(design, 3, 4, 8, prior, simulator, IN_PROCESS, tmp_path)
    assert batches[0] == {"stale": True} and not calls


def test_map_pool_keys_keep_every_map_field():
    """Regression (review): a chromosomes-only map has no positions; its key keeps the field."""
    from dataclasses import asdict

    import neuralne.train.fit as fit

    simulator = SimulatorConfig(map_chromosome=(0, 0, 1), map_lengths=(1.0, 1.0),
                                founders="coalescent")  # fmt: skip
    expected = {
        k: v
        for k, v in asdict(simulator).items()
        if k
        not in (
            "burn_in",
            "founder_power",
            "min_sample_size",
            "het_artifact_loci",
            "het_artifact_rate",
            "sampling_plan",
        )
    }
    assert fit.simulator_settings(simulator) == expected


def test_map_pools_written_before_map_encoding_are_not_reused(tmp_path, monkeypatch):
    """Regression: a stale map pool was replayed to a map network.

    A map pool cached before `encode` carried each locus's map lacked it, and the map network
    failed for want of each locus's chromosome and position.
    """
    import hashlib
    from dataclasses import asdict

    import neuralne.train.fit as fit
    from neuralne.simulate.linkage import genome_fields

    design = SamplingDesign.one_sample(10, 4)
    fields = genome_fields(np.array(["a", "a", "b", "b"]), None)
    prior = LogUniformPrior()

    def old_path(simulator):
        """Where the pool was cached before map pools were keyed by their encoding."""
        settings = {"design": asdict(design), "seed": 3, "batch_size": 4, "n_batches": 2,
                    "prior": asdict(prior),
                    "simulator": _pre_burn_in(simulator)}  # fmt: skip
        key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]
        return tmp_path / f"{design.key()}_{key}.pt"

    calls = []
    monkeypatch.setattr(
        fit, "materialize", lambda stream, budget, data=None: calls.append(1) or [{}] * 2
    )
    on_map = SimulatorConfig(founders="coalescent", **fields)
    for simulator, reused in [(SimulatorConfig(), True), (on_map, False)]:
        torch.save([{"stale": True}] * 2, old_path(simulator))
        calls.clear()
        batches = fit.simulated_pool(design, 3, 4, 8, prior, simulator, IN_PROCESS, tmp_path)
        assert (batches[0] == {"stale": True}) is reused and bool(calls) is not reused


def test_configs_saved_before_map_input_load_unchanged():
    """A network config without `map_input` (older models) loads as a non-map network."""
    from neuralne.nets import NetConfig

    saved = preset("small").to_dict()
    del saved["map_input"]
    config = NetConfig.from_dict(saved)
    assert not config.map_input
    assert NeNetwork(config, SamplingDesign.one_sample(10, 20)).branches["scalars"].out_dim == 6


def test_checkpoint_key_includes_the_new_network_options_when_on(tmp_path, monkeypatch):
    """Each option, when on, gives its own checkpoint (off, it is left out of the key)."""
    import neuralne.train.fit as fit

    seen = []
    real = fit.train
    monkeypatch.setattr(fit, "train", lambda *args: seen.append(args[5].name) or real(*args))
    kwargs = {"seed": 1, "batch_size": 8, "n_validation": 8, "n_calibration": 8,
              "budget": IN_PROCESS, "checkpoint_dir": tmp_path / "ck"}  # fmt: skip
    config = TrainConfig(max_steps=1, max_seconds=None, eval_every=1)
    small = preset("small")
    nets = [small, replace(small, branch_norm=True), replace(small, centre_on_prior=True)]
    for i, net in enumerate(nets):
        fit_design(DESIGN, net, config, tmp_path / f"m{i}", **kwargs)
    assert len(set(seen)) == 3


def test_net_key_leaves_out_later_options_while_off():
    """Off, the later options are absent (earlier checkpoints keep their keys); on, present."""
    from neuralne.train.fit import LATER_NET_OPTIONS, net_key

    plain = net_key(preset("default"))
    assert not set(LATER_NET_OPTIONS) & set(plain)
    full = asdict(preset("default"))
    assert plain == {k: v for k, v in full.items() if k not in LATER_NET_OPTIONS}
    assert net_key(preset("default-centred"))["centre_on_prior"] is True


def test_fit_design_gives_the_network_its_training_prior(tmp_path, monkeypatch):
    """A prior-centred network starts over the prior it trains on, not the default one."""
    import neuralne.train.fit as fit

    built = []
    real = fit.NeNetwork
    monkeypatch.setattr(fit, "NeNetwork", lambda *args: built.append(args) or real(*args))
    config = TrainConfig(max_steps=1, max_seconds=None, eval_every=1)
    fit_design(DESIGN, preset("small"), config, tmp_path, seed=1, batch_size=8, n_validation=8,
               n_calibration=8, prior=LogUniformPrior(100, 5000), budget=IN_PROCESS,
               checkpoint_dir=None)  # fmt: skip
    assert built[0][2] == (100, 5000)


def test_simulator_settings_leave_out_an_unset_min_sample_size():
    """Pools cached before sample-size ranges existed keep their keys; a range joins the key."""
    from neuralne.train.fit import simulator_settings

    assert "min_sample_size" not in simulator_settings(SimulatorConfig())
    assert simulator_settings(SimulatorConfig(min_sample_size=10))["min_sample_size"] == 10


def _range_estimator(design: SamplingDesign, low: int) -> NPEEstimator:
    """An NPE estimator with an untrained sample-size-range network.

    Args:
        design: The model's design (the top of its range).
        low: The model's `min_sample_size`.

    Returns:
        The estimator; its estimates are meaningless, only the size checks are tested.
    """
    net = NeNetwork(replace(preset("small"), sample_size_input=True), design)
    meta = {"simulator": {"missing_rate": 0.0, "min_sample_size": low}}
    return NPEEstimator(SimpleNamespace(design=design, network=net, meta=meta))


def test_temporal_range_model_takes_each_samples_size_in_its_range():
    """Each sample is checked against its own range and padded to the model's sizes."""
    design = SamplingDesign.temporal((12, 10), 20, (2,))
    estimator = _range_estimator(design, 6)
    data = simulate_dataset(SamplingDesign.temporal((11, 6), 20, (2,)), 100.0,
                            np.random.default_rng(1))  # fmt: skip
    assert estimator.estimate(data.samples, (2,)).estimate > 0
    small = simulate_dataset(SamplingDesign.temporal((11, 5), 20, (2,)), 100.0,
                             np.random.default_rng(1))  # fmt: skip
    with pytest.raises(ValueError, match="samples of 6-12, 6-10 individuals"):
        estimator.estimate(small.samples, (2,))


def test_microsat_range_model_takes_smaller_samples():
    """A microsatellite range model takes fewer individuals and refuses too few."""
    estimator = _range_estimator(SamplingDesign((10,), 2, (), alleles=(3, 3)), 6)
    assert estimator.estimate([_microsat_sample(2, (10, 11, 12))[:7]]).estimate > 0
    with pytest.raises(ValueError, match="samples of 6-10 individuals"):
        estimator.estimate([_microsat_sample(2, (10, 11, 12))[:5]])


def test_simulator_settings_leave_out_an_unset_het_artifact():
    """The artifact fields are hashed only when the artifact is on (old caches keep their keys)."""
    from neuralne.train.fit import simulator_settings

    settings = simulator_settings(SimulatorConfig())
    assert "het_artifact_loci" not in settings and "het_artifact_rate" not in settings
    assert simulator_settings(SimulatorConfig(het_artifact_loci=0.1))["het_artifact_rate"] == 0.35


@pytest.mark.parametrize(("extra", "capped"), [({}, False), ({"pool": 16}, True),
                                               ({"simulation_cap": 16}, True)])  # fmt: skip
def test_fit_design_tells_suggest_cap_whether_the_run_replayed(
    tmp_path, monkeypatch, extra, capped
):
    """The call site passes `capped` for a pool or a cap, not for fresh training."""
    seen = []
    monkeypatch.setattr("neuralne.train.fit.suggest_cap",
                        lambda s, capped, budget: seen.append(capped))  # fmt: skip
    settings = {"root": tmp_path / "models", "seed": 1, "batch_size": 8, "n_validation": 8,
                "n_calibration": 8, "budget": IN_PROCESS, "pool_dir": tmp_path / "pools",
                "checkpoint_dir": None}  # fmt: skip
    fit_design(DESIGN, preset("small"), TrainConfig(max_steps=2, max_seconds=None, eval_every=1),
               **settings, **extra)  # fmt: skip
    assert seen == [capped]


def test_suggest_cap_only_for_simulation_bound_uncapped_runs(caplog):
    """A run waiting on simulations most of the time gets the suggestion; others do not."""
    from neuralne.train.fit import SUGGESTED_CAP, suggest_cap

    with caplog.at_level("WARNING"):
        assert suggest_cap(0.9, capped=False)
        assert f"--max-simulations {SUGGESTED_CAP}" in caplog.text
        caplog.clear()
        assert not suggest_cap(0.9, capped=True)
        assert not suggest_cap(0.01, capped=False)
    assert not caplog.text


def test_suggest_cap_points_to_idle_cores_before_the_cap(caplog):
    """With cores left idle, more simulator workers are suggested; with none, only the cap."""
    from neuralne.train.fit import suggest_cap
    from neuralne.train.loop import CoreBudget

    with caplog.at_level("WARNING"):
        suggest_cap(0.9, capped=False, budget=CoreBudget(2, 4), cores=8)
        assert (
            "first try --sim-workers 4 to use the 2 idle cores; if it still waits, "
            "--max-simulations" in caplog.text
        )
        assert "cores: 8" in caplog.text
        caplog.clear()
        suggest_cap(0.9, capped=False, budget=CoreBudget(4, 4), cores=8)
        assert "--sim-workers" not in caplog.text and "Next time, --max-simulations" in caplog.text


def test_suggest_cap_warns_on_one_core_at_a_lower_share(caplog):
    """One core runs simulations and training one after another, so a lower share still counts."""
    from neuralne.train.fit import SIMULATION_BOUND, suggest_cap
    from neuralne.train.loop import CoreBudget

    with caplog.at_level("WARNING"):
        assert suggest_cap(0.3, capped=False, budget=CoreBudget(0, 1), cores=1)
        assert "more cores" in caplog.text and "cores: 1" in caplog.text
        assert "--sim-workers" not in caplog.text and "--max-simulations" not in caplog.text
        caplog.clear()
        assert not suggest_cap(0.1, capped=False, budget=CoreBudget(0, 1), cores=1)
        assert not suggest_cap(0.3, capped=True, budget=CoreBudget(0, 1), cores=1)
    assert SIMULATION_BOUND > 0.3
