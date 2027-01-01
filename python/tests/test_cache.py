import json
import os
import subprocess
import sys
import time
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
import torch

import neuralne
from neuralne import cache
from neuralne.cache import current_cache, remove_outdated
from neuralne.design import SamplingDesign
from neuralne.io import GenepopData, from_alleles, read_genepop, write_genepop
from neuralne.nets import NeNetwork, NetConfig, preset
from neuralne.reuse import describe_request, differences, find_model, load_network
from neuralne.settings import ModelPlan, TrainingOptions
from neuralne.simulate import LogUniformPrior, SimulatorConfig
from neuralne.train.loop import _read_checkpoint


def written(path, *args, **options):
    """Simulate samples, write them to a genepop file, and return them with its path."""
    simulated = neuralne.simulate_pop(*args, **options)
    return replace(simulated, path=simulated.write_genepop(path))


def request(sizes=(20,), low=0, missing=0.0, missing_range=None, steps=None, max_time=60, **plan):
    simulator = SimulatorConfig(
        min_sample_size=low, missing_rate=missing, missing_range=missing_range
    )
    full = {
        "design": SamplingDesign(sizes, 50, (2,) * (len(sizes) - 1)),
        "network": preset("small"),
        "simulator": simulator,
        "prior": LogUniformPrior(10, 2000),
        **plan,
    }
    return describe_request(ModelPlan(**full), TrainingOptions(max_steps=steps), max_time, 0)


def record(stop_reason="plateau", max_seconds=60, max_steps=None):
    return {
        "result": {"stop_reason": stop_reason},
        "training": {"max_seconds": max_seconds, "max_steps": max_steps},
    }


@pytest.mark.parametrize(
    ("kept", "wanted", "expected"),
    [
        ({}, {}, True),
        # Sample sizes
        ({}, {"sizes": (19,)}, False),
        ({"low": 10}, {"low": 10, "sizes": (19,)}, True),
        ({"low": 10}, {"low": 10, "sizes": (21,)}, False),
        ({"low": 10}, {"low": 12, "sizes": (19,)}, True),
        ({"low": 10}, {"low": 8, "sizes": (19,)}, False),
        ({"low": 10}, {"sizes": (20,)}, False),  # an exact model was asked for
        ({"low": 10, "sizes": (20, 30)}, {"low": 10, "sizes": (15, 30)}, True),
        ({"low": 10, "sizes": (20, 30)}, {"low": 10, "sizes": (30, 20)}, False),
        # Missing genotypes
        ({"missing": 0.10}, {"missing": 0.11}, True),
        ({"missing": 0.10}, {"missing": 0.20}, False),
        ({"missing": 0.0}, {"missing": 0.01}, False),
        ({"missing": 0.01}, {"missing": 0.0}, False),
        ({"missing_range": (0, 0.3)}, {"missing_range": (0.1, 0.2)}, True),
        ({"missing_range": (0, 0.3)}, {"missing_range": (0.1, 0.4)}, False),
        ({"missing_range": (0, 0.3)}, {"missing": 0.1}, False),
        # Everything else must match
        ({}, {"prior": LogUniformPrior(10, 1000)}, False),
        ({}, {"network": preset("default")}, False),
        ({}, {"design": SamplingDesign((20,), 51)}, False),
        ({}, {"pool": 100}, False),
    ],
)
def test_which_models_cover_a_request(kept, wanted, expected):
    assert (not differences(request(**kept), record(), request(**wanted))) is expected


@pytest.mark.parametrize(
    ("stop_reason", "kept", "wanted", "expected"),
    [
        ("plateau", {"max_time": 60}, {"max_time": 3600}, True),
        ("max_seconds", {"max_time": 60}, {"max_time": 3600}, False),
        ("max_seconds", {"max_time": 60}, {"max_time": None}, False),
        ("max_seconds", {"max_time": 60}, {"max_time": 60}, True),
        ("max_seconds", {"max_time": 60}, {"max_time": 30}, True),
        ("max_steps", {"steps": 10}, {"steps": 10, "max_time": 3600}, True),
        ("max_steps", {"steps": 10}, {"steps": 100}, False),
        ("max_steps", {"steps": 10}, {}, False),
    ],
)
def test_a_model_cut_short_is_not_reused_with_a_larger_budget(stop_reason, kept, wanted, expected):
    meta = record(stop_reason, kept.get("max_time", 60), kept.get("steps"))
    assert (not differences(request(**kept), meta, request(**wanted))) is expected


def fake_model(root, key, wanted, registry_format=1):
    """A cache entry with an untrained network."""
    directory = current_cache(root) / "models" / key / "S20_L50" / "small"
    directory.mkdir(parents=True)
    plan = wanted["plan"]
    meta = {
        "registry_format": registry_format,
        "compatibility": cache.COMPATIBILITY,
        "neuralne_version": neuralne.__version__,
        "created": f"2026-01-0{key[0]}T00:00:00+00:00",
        **{part: plan[part] for part in ("design", "network", "prior", "simulator")},
        "training_seed": wanted["seed"],
        **record(),
    }
    network = NeNetwork(NetConfig.from_dict(plan["network"]), SamplingDesign(**plan["design"]))
    torch.save(network.state_dict(), directory / "model.pt")
    (directory / "meta.json").write_text(json.dumps(meta))
    (current_cache(root) / "models" / key / "request.json").write_text(json.dumps(wanted))
    return directory


def test_the_closest_model_is_chosen(tmp_path):
    fake_model(tmp_path, "1" * 16, request(low=10, sizes=(40,)))
    best = fake_model(tmp_path, "2" * 16, request(low=10, sizes=(22,)))
    fake_model(tmp_path, "3" * 16, request(low=10, sizes=(19,)))
    assert find_model(tmp_path, request(low=10)).directory == best
    assert find_model(tmp_path, request(low=5)) is None
    assert find_model(tmp_path / "nowhere", request()) is None


def test_damaged_records_are_passed_over(tmp_path, caplog):
    fake_model(tmp_path, "1" * 16, request())
    (current_cache(tmp_path) / "models" / ("1" * 16) / "request.json").write_text("{")
    assert find_model(tmp_path, request()) is None
    assert "Ignoring the cached model" in caplog.text


def age(folder, days):
    then = time.time() - days * 86400
    for path in folder.rglob("*"):
        os.utime(path, (then, then))


def test_another_versions_cache_is_not_used_and_goes_when_old(tmp_path, monkeypatch):
    """Regression: every new version of the package trained everything again (or, before that,
    simulations and unfinished training of an incompatible one were used)."""
    name = f"S20_L50_{'a' * 16}.pt"
    model = fake_model(tmp_path, "1" * 16, request())
    others = [
        old(current_cache(tmp_path) / kind / name, 0) for kind in ("simulations", "checkpoints")
    ]
    monkeypatch.setattr("neuralne.__version__", "99.0")
    assert find_model(tmp_path, request()).directory == model
    for module in ("cache", "reuse"):
        monkeypatch.setattr(f"neuralne.{module}.COMPATIBILITY", neuralne.COMPATIBILITY + 1)
    assert find_model(tmp_path, request()) is None
    assert neuralne.cached_models(tmp_path).empty
    assert neuralne.cache_size(tmp_path)["simulations"] == 5
    current = fake_model(tmp_path, "2" * 16, request())
    assert remove_outdated(tmp_path) == 0  # another installation may still be using it
    age(tmp_path, 31)
    assert remove_outdated(tmp_path) > 0
    assert not any(path.exists() for path in (model, *others))
    assert find_model(tmp_path, request()).directory == current


def test_clearing_takes_every_version(tmp_path, monkeypatch):
    fake_model(tmp_path, "1" * 16, request())
    monkeypatch.setattr("neuralne.cache.COMPATIBILITY", neuralne.COMPATIBILITY + 1)
    fake_model(tmp_path, "1" * 16, request())
    before = neuralne.cache_size(tmp_path)["models"]
    assert before > neuralne.cached_models(tmp_path)["bytes"].sum() > 0
    assert neuralne.clear_cache(tmp_path) == before


def damaged(directory, how):
    weights = directory / "model.pt"
    if how == "cut short":
        weights.write_bytes(weights.read_bytes()[:5000])
    elif how == "empty":
        weights.write_bytes(b"")
    elif how == "another network":
        torch.save({"weight": torch.zeros(2)}, weights)
    else:
        weights.write_bytes(b"not a model at all")


@pytest.mark.parametrize("how", ["cut short", "empty", "another network", "nonsense"])
def test_a_model_with_damaged_weights_is_passed_over(tmp_path, how, caplog):
    """Regression: every run stopped with an error from PyTorch until the cache was cleared."""
    damaged(fake_model(tmp_path, "1" * 16, request(low=10)), how)
    assert find_model(tmp_path, request(low=10)) is None
    assert "Ignoring the cached model" in caplog.text
    second = fake_model(tmp_path, "2" * 16, request(low=10, sizes=(22,)))
    assert find_model(tmp_path, request(low=10)).directory == second


def test_a_damaged_model_that_was_given_is_named(tmp_path):
    directory = fake_model(tmp_path, "1" * 16, request())
    assert load_network(directory).design.n_loci == 50
    record = (directory / "meta.json").read_text()
    (directory / "meta.json").write_text(record[:200])
    with pytest.raises(ValueError, match=r"small is damaged: train it again \("):
        neuralne.NeModel.load(directory)
    (directory / "meta.json").write_text(record)
    damaged(directory, "another network")
    with pytest.raises(ValueError, match=r"small is damaged: train it again \([^\n]+\)$"):
        load_network(directory)


def test_a_damaged_model_is_trained_again(tmp_path):
    simulated = written(tmp_path / "a.gen", 80, 8, 20)
    options = neuralne.TrainingOptions(network="small", max_steps=2, eval_every=2, batch_size=8,
                                       n_validation=8, n_calibration=8)  # fmt: skip
    keep = {"training": options, "cache_dir": tmp_path}
    (first,) = neuralne.train_ne_model(simulated.path, **keep, cores=1)
    damaged(first.directory, "cut short")
    with pytest.warns(neuralne.NeWarning, match="could not read the saved model") as found:
        (second,) = neuralne.estimate_ne(simulated.path, **keep, cores=1)
    assert "cache_damaged" in [getattr(w.message, "code", None) for w in found]
    assert not second.model.reused
    assert neuralne.train_ne_model(simulated.path, **keep, cores=1)[0].reused


@pytest.mark.parametrize("call", ["cached_models()", "cache_size()", "clear_cache()"])
def test_looking_after_the_cache_does_not_load_pytorch(tmp_path, call):
    fake_model(tmp_path, "1" * 16, request())
    call = call.replace("()", f"({str(tmp_path)!r})")
    script = f"import sys, neuralne; neuralne.{call}; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", script], timeout=60).returncode == 0


def test_the_closest_missing_rate_is_chosen(tmp_path):
    fake_model(tmp_path, "1" * 16, request(missing=0.12))
    best = fake_model(tmp_path, "2" * 16, request(missing=0.10))
    assert find_model(tmp_path, request(missing=0.105)).directory == best


def test_a_model_without_its_weights_or_record_is_not_used_but_is_cleared(tmp_path):
    (fake_model(tmp_path, "1" * 16, request()) / "model.pt").unlink()
    fake_model(tmp_path, "2" * 16, request())
    (current_cache(tmp_path) / "models" / ("2" * 16) / "request.json").unlink()
    assert find_model(tmp_path, request()) is None
    assert neuralne.cache_size(tmp_path)["models"] > 0
    neuralne.clear_cache(tmp_path)
    assert not (current_cache(tmp_path) / "models" / ("2" * 16)).exists()


def test_files_that_vanish_are_passed_over(tmp_path, monkeypatch):
    """Regression: another session renaming a file it was writing stopped an estimate."""
    gone = current_cache(tmp_path) / "simulations" / f"S20_L50_{'a' * 16}.pt.0123456789ab.partial"
    monkeypatch.setattr("neuralne.cache._entries", lambda root, kind: [gone])
    assert neuralne.cache_size(tmp_path) == {"models": 0, "simulations": 0, "checkpoints": 0}
    assert remove_outdated(tmp_path) == 0


def test_an_entry_in_use_is_left_with_a_warning(tmp_path, monkeypatch, caplog):
    fake_model(tmp_path, "1" * 16, request())

    def in_use(path):
        raise PermissionError("in use")

    monkeypatch.setattr("neuralne.cache.shutil.rmtree", in_use)
    with pytest.warns(neuralne.NeWarning, match="could not remove"):
        assert neuralne.clear_cache(tmp_path) == 0
    assert "Could not remove" in caplog.text
    assert find_model(tmp_path, request()) is None


def old(path, days):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"12345")
    then = time.time() - days * 86400
    for each in (path, path.parent):
        os.utime(each, (then, then))
    return path


def test_old_simulations_and_checkpoints_are_removed(tmp_path):
    name = f"S20_L50_{'a' * 16}"
    gone = [
        old(current_cache(tmp_path) / "checkpoints" / f"{name}.pt", 31),
        old(current_cache(tmp_path) / "simulations" / f"{name}.parts" / "000000.pt", 31),
        old(current_cache(tmp_path) / "checkpoints" / f"{name}.pt.0123456789ab.partial", 31),
    ]
    kept = [
        old(current_cache(tmp_path) / "simulations" / f"{name}.pt", 29),
        old(current_cache(tmp_path) / "simulations" / "mine.pt", 90),
    ]
    assert remove_outdated(tmp_path) == 15
    assert not any(path.exists() for path in gone)
    assert all(path.exists() for path in kept)


def test_clearing_leaves_other_files_alone(tmp_path):
    fake_model(tmp_path, "1" * 16, request())
    simulated = old(current_cache(tmp_path) / "simulations" / f"S20_L50_{'b' * 16}.pt", 0)
    others = [
        old(current_cache(tmp_path) / "models" / "my-regression" / "fit.rds", 0),
        old(current_cache(tmp_path) / "models" / ("c" * 16) / "not-ours.txt", 0),
        old(current_cache(tmp_path) / "simulations" / "notes.txt", 0),
        old(tmp_path / "data.gen", 0),
    ]
    assert neuralne.cache_size(tmp_path)["simulations"] == 5
    assert neuralne.clear_cache(tmp_path, "simulations") == 5
    assert not simulated.exists()
    assert neuralne.cache_size(tmp_path)["models"] > 0
    assert neuralne.clear_cache(tmp_path) > 0
    assert neuralne.cache_size(tmp_path) == {"models": 0, "simulations": 0, "checkpoints": 0}
    assert all(path.exists() for path in others)
    with pytest.raises(ValueError, match=r"among models, simulations, checkpoints, got plots"):
        neuralne.clear_cache(tmp_path, ["models", "plots"])


def test_listing(tmp_path):
    assert neuralne.cached_models(tmp_path).empty
    second = fake_model(tmp_path, "2" * 16, request(sizes=(20, 30)))
    first = fake_model(tmp_path, "1" * 16, request())
    table = neuralne.cached_models(tmp_path)
    assert table["directory"].tolist() == [str(first), str(second)]
    assert table["sample_sizes"].tolist() == [(20,), (20, 30)]
    assert table["generations"].tolist() == [(), (0, 2)]
    first = table.iloc[0]
    assert (first["markers"], first["linkage"], first["seed"]) == ("snps", "unlinked", 0)
    assert (first["min_sample_size"], first["missing_rate"]) == ("exact", 0)
    assert table["sampling"].tolist() == [None, "I"]
    assert table["prior"].tolist() == [(10, 2000)] * 2
    assert table["bytes"].sum() == neuralne.cache_size(tmp_path)["models"]


def test_leaving_out_one_individual_uses_the_same_model(tmp_path, caplog):
    """The case the cache is for: retraining is not needed after dropping an individual."""
    options = neuralne.TrainingOptions(
        network="small", max_steps=4, eval_every=2, batch_size=8, n_validation=8, n_calibration=8
    )
    settings = {"min_sample_size": 6, "maf": 0.0, "training": options, "cache_dir": tmp_path}
    simulated = written(tmp_path / "all.gen", 80, 12, 30, maf=0.2)
    (first,) = neuralne.estimate_ne(simulated.path, **settings, cores=1)
    data = read_genepop(simulated.path)
    fewer = GenepopData(data.title, data.loci, [data.populations[0][1:]], [data.names[0][1:]])
    path = write_genepop(tmp_path / "fewer.gen", fewer)
    (second,) = neuralne.estimate_ne(path, **settings, cores=1)
    assert (first.model.reused, second.model.reused) == (False, True)
    assert second.model.directory == first.model.directory
    assert (second.sample_sizes, second.n_loci) == ((11,), 30)
    assert second.estimate != first.estimate
    with caplog.at_level("INFO", "neuralne.reuse"):
        (exact,) = neuralne.estimate_ne(path, **{**settings, "min_sample_size": "exact"},
                                         cores=1)  # fmt: skip
    assert not exact.model.reused
    (reason,) = [
        r.getMessage() for r in caplog.records if "No available trained models" in r.message
    ]
    # The network for a range takes the sample size as an input, and one for exact sizes doesn't.
    assert reason.endswith("differs in: min_sample_size, sample sizes")
    assert len(neuralne.cached_models(tmp_path)) == 2


def test_the_default_filter_can_leave_fewer_loci_which_need_a_new_model(tmp_path, caplog):
    options = neuralne.TrainingOptions(
        network="small", max_steps=2, eval_every=2, batch_size=8, n_validation=8, n_calibration=8
    )
    settings = {"min_sample_size": 6, "training": options, "cache_dir": tmp_path, "cores": 1}
    simulated = neuralne.simulate_pop(80, 12, 30, maf=0.2)
    codes = simulated.genotypes[0].copy()
    codes[:, 0] = 1
    codes[:2, 0, 1] = 2  # 2 rare alleles in 24, and 1 in 22 without the first individual: under 5%
    for name, kept in (("all", codes), ("fewer", codes[1:])):
        write_genepop(tmp_path / f"{name}.gen", from_alleles([kept]))
    (first,) = neuralne.train_ne_model(tmp_path / "all.gen", **settings)
    with caplog.at_level("INFO", "neuralne.reuse"):
        (second,) = neuralne.train_ne_model(tmp_path / "fewer.gen", **settings)
    assert (first.settings["n_loci"], second.settings["n_loci"]) == (30, 29)
    assert not second.reused
    (reason,) = [text for text in caplog.messages if "No available trained models" in text]
    assert reason.endswith("differs in: number of loci used")


def test_the_closest_model_that_does_not_fit_is_named(tmp_path, caplog):
    for key, other in (("1", {"sizes": (30,), "missing": 0.5}), ("2", {"sizes": (30,)}),
                       ("3", {"prior": LogUniformPrior(5, 9), "sizes": (30,)})):  # fmt: skip
        fake_model(tmp_path, key * 16, request(**other))
    with caplog.at_level("INFO", "neuralne.reuse"):
        assert find_model(tmp_path, request()) is None
    (reason,) = caplog.messages
    assert "2" * 16 in reason
    assert reason.endswith("differs in: sample sizes")


def test_settings_are_named_as_the_arguments_are():
    network = replace(preset("small"), name="other")
    kept = request(network=network, prior=LogUniformPrior(5, 9), pool=9, simulation_cap=9)
    found = differences(kept, record(), request())
    assert found == ["network or sampling", "max_sims", "prior"]


def test_more_steps_train_again_and_replace_the_model(tmp_path):
    simulated = written(tmp_path / "a.gen", 80, 8, 20)
    quick = {"network": "small", "eval_every": 2, "batch_size": 8, "n_validation": 8,
             "n_calibration": 8}  # fmt: skip
    for steps, reused, history in [(2, False, [2]), (4, False, [2, 4]), (2, True, [2, 4])]:
        options = neuralne.TrainingOptions(max_steps=steps, **quick)
        (model,) = neuralne.train_ne_model(
            simulated.path, training=options, cache_dir=tmp_path, cores=1
        )
        assert model.reused is reused
        assert model.history["step"] == history
    assert len(neuralne.cached_models(tmp_path)) == 1


def test_an_interrupted_retraining_does_not_pass_for_a_longer_one(tmp_path, monkeypatch):
    """Regression: the shorter model was saved, but the longer one's record was still there."""
    simulated = written(tmp_path / "a.gen", 80, 8, 20)
    quick = {"network": "small", "eval_every": 2, "batch_size": 8, "n_validation": 8,
             "n_calibration": 8}  # fmt: skip
    long, short = (neuralne.TrainingOptions(max_steps=steps, **quick) for steps in (4, 2))
    unused = old(current_cache(tmp_path) / "simulations" / f"S9_L9_{'d' * 16}.pt", 31)
    neuralne.train_ne_model(simulated.path, training=long, cache_dir=tmp_path, cores=1)
    assert not unused.exists()  # tidied on the way

    def interrupted(home, request):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        patch.setattr("neuralne.api.save_request", interrupted)
        neuralne.train_ne_model(
            simulated.path, training=short, cache=False, cache_dir=tmp_path, cores=1
        )
    (model,) = neuralne.train_ne_model(simulated.path, training=long, cache_dir=tmp_path,
                                       max_time=np.int64(3600), cores=1)  # fmt: skip
    assert not model.reused
    assert model.history["step"] == [2, 4]


def test_a_request_survives_json():
    wanted = request(sizes=(20, 30), missing_range=(0.1, 0.2))
    assert json.loads(json.dumps(wanted)) == wanted
    changed = deepcopy(wanted)
    changed["seed"] = 1
    assert differences(wanted, record(), changed) == ["seed"]
    assert np.isclose(wanted["plan"]["simulator"]["missing_range"][1], 0.2)


def test_a_damaged_model_is_left_out_of_the_list_with_a_warning(tmp_path):
    directory = fake_model(tmp_path, "1" * 16, request())
    (directory / "meta.json").write_text("{")
    with pytest.warns(neuralne.NeWarning) as found:
        assert neuralne.cached_models(tmp_path).empty
    assert [w.message.code for w in found] == ["cache_damaged"]


def test_the_stop_reason_is_named_as_the_argument_is(tmp_path):
    folder = fake_model(tmp_path, "1" * 16, request())
    meta = json.loads((folder / "meta.json").read_text())
    meta["result"]["stop_reason"] = "max_seconds"
    (folder / "meta.json").write_text(json.dumps(meta))
    assert neuralne.cached_models(tmp_path)["stop_reason"].tolist() == ["max_time"]


QUICK = {"network": "small", "eval_every": 2, "batch_size": 8, "n_validation": 8,
         "n_calibration": 8}  # fmt: skip


def test_a_given_model_of_an_incompatible_version_is_refused(tmp_path, monkeypatch):
    simulated = written(tmp_path / "a.gen", 80, 8, 20)
    options = neuralne.TrainingOptions(max_steps=2, **QUICK)
    (model,) = neuralne.train_ne_model(
        simulated.path, training=options, cache_dir=tmp_path, cores=1
    )
    neuralne.estimate_ne(simulated.path, model=model, cores=1)
    monkeypatch.setattr("neuralne.reuse.COMPATIBILITY", neuralne.COMPATIBILITY + 1)
    with pytest.raises(ValueError, match="made by a version of this package whose"):
        neuralne.estimate_ne(simulated.path, model=model, cores=1)
    seen = []
    with pytest.raises(ValueError, match="made by a version of this package whose"):
        neuralne.estimate_ne(simulated.path, model=model, check=True, progress=seen.append)
    assert seen == []  # refused before the check, which can take minutes


def test_simulations_are_kept_by_when_they_were_last_used(tmp_path, monkeypatch):
    """Regression: those used every day were removed 30 days after they were made."""
    simulated = written(tmp_path / "a.gen", 80, 8, 20)
    options = neuralne.TrainingOptions(max_steps=2, **QUICK)
    monkeypatch.setattr("neuralne.settings.AUTO_POOL", 16)
    settings = {"linkage": 2, "training": options, "cache_dir": tmp_path}
    neuralne.train_ne_model(simulated.path, **settings, cores=1)
    saved = list((current_cache(tmp_path) / "simulations").glob("*.pt"))
    assert saved
    age(tmp_path, 29)
    neuralne.train_ne_model(simulated.path, cache=False, **settings, cores=1)
    assert all(time.time() - file.stat().st_mtime < 3600 for file in saved)


def test_a_damaged_checkpoint_is_passed_over(tmp_path, monkeypatch):
    """Regression: every later run stopped with an error from PyTorch."""
    simulated = written(tmp_path / "a.gen", 80, 8, 20)
    options = neuralne.TrainingOptions(max_steps=2, **QUICK)
    settings = {"training": options, "cache_dir": tmp_path}

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        patch.setattr("neuralne.train.fit.save_model", interrupted)
        neuralne.train_ne_model(simulated.path, **settings, cores=1)
    (checkpoint,) = (current_cache(tmp_path) / "checkpoints").glob("*.pt")
    checkpoint.write_bytes(checkpoint.read_bytes()[:3000])
    with pytest.warns(neuralne.NeWarning, match="could not read the unfinished training"):
        (model,) = neuralne.train_ne_model(simulated.path, **settings, cores=1)
    assert model.history["step"] == [2]
    assert not checkpoint.exists()


def test_a_model_that_cannot_be_read_now_is_not_replaced(tmp_path, monkeypatch):
    """Regression: a passing error of the disk, or of memory, was taken for damage."""
    fake_model(tmp_path, "1" * 16, request())
    for error in (OSError(5, "Input/output error"), RuntimeError("can't allocate memory")):

        def failing(*args, error=error, **kwargs):
            raise error

        with monkeypatch.context() as patch, pytest.raises(type(error), match=str(error.args[-1])):
            patch.setattr("neuralne.reuse.load_model", failing)
            find_model(tmp_path, request())
    assert find_model(tmp_path, request()) is not None


def test_a_model_in_use_is_kept_by_other_versions(tmp_path, monkeypatch):
    model = fake_model(tmp_path, "1" * 16, request())
    unused = fake_model(tmp_path, "2" * 16, request(sizes=(30,)))
    age(tmp_path, 31)
    find_model(tmp_path, request())
    monkeypatch.setattr("neuralne.cache.COMPATIBILITY", neuralne.COMPATIBILITY + 1)
    remove_outdated(tmp_path)
    assert (model.exists(), unused.exists()) == (True, False)


def test_a_checkpoint_that_cannot_be_read_now_is_not_replaced(tmp_path, monkeypatch):
    """Regression: training began again and overwrote a good checkpoint, losing hours of work."""
    path = tmp_path / "run.pt"
    path.write_bytes(b"good")

    def failing(*args, **kwargs):
        raise OSError(5, "Input/output error")

    monkeypatch.setattr("neuralne.train.loop.read_torch", failing)
    with pytest.raises(OSError, match="Input/output error"):
        _read_checkpoint(path)
