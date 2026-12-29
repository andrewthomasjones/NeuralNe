import json
import os
import time
from copy import deepcopy

import numpy as np
import pytest

import neuralne
from neuralne.cache import covers, describe_request, find_model, remove_outdated
from neuralne.design import SamplingDesign
from neuralne.io import GenepopData, read_genepop, write_genepop
from neuralne.nets import preset
from neuralne.settings import ModelPlan, TrainingOptions
from neuralne.simulate import LogUniformPrior, SimulatorConfig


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
    assert covers(request(**kept), record(), request(**wanted)) is expected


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
    assert covers(request(**kept), meta, request(**wanted)) is expected


def fake_model(root, key, wanted, version=neuralne.__version__, registry_format=1):
    """A cache entry with a model's records but no network."""
    directory = root / "models" / key / "S20_L50" / "small"
    directory.mkdir(parents=True)
    meta = {
        "registry_format": registry_format,
        "neuralne_version": version,
        "created": f"2026-01-0{key[0]}T00:00:00+00:00",
        **{part: wanted["plan"][part] for part in ("design", "network", "prior", "simulator")},
        "training_seed": wanted["seed"],
        **record(),
    }
    (directory / "model.pt").write_bytes(b"weights")
    (directory / "meta.json").write_text(json.dumps(meta))
    (root / "models" / key / "request.json").write_text(json.dumps(wanted))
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
    (tmp_path / "models" / ("1" * 16) / "request.json").write_text("{")
    assert find_model(tmp_path, request()) is None
    assert "Ignoring the cached model" in caplog.text


def age(folder, days):
    then = time.time() - days * 86400
    for path in folder.rglob("*"):
        os.utime(path, (then, then))


@pytest.mark.parametrize("stale", [{"version": "0.0.0"}, {"registry_format": 0}])
def test_models_from_other_versions_are_not_used_and_removed_when_old(tmp_path, stale):
    fake_model(tmp_path, "1" * 16, request(), **stale)
    assert find_model(tmp_path, request()) is None
    current = fake_model(tmp_path, "2" * 16, request())
    assert remove_outdated(tmp_path) == 0  # another installation may still be using it
    age(tmp_path / "models", 31)
    assert remove_outdated(tmp_path) > 0
    assert [p.name for p in (tmp_path / "models").iterdir()] == ["2" * 16]
    assert find_model(tmp_path, request()).directory == current


def test_the_closest_missing_rate_is_chosen(tmp_path):
    fake_model(tmp_path, "1" * 16, request(missing=0.12))
    best = fake_model(tmp_path, "2" * 16, request(missing=0.10))
    assert find_model(tmp_path, request(missing=0.105)).directory == best


def test_a_model_without_its_weights_or_record_is_not_used_but_is_cleared(tmp_path):
    (fake_model(tmp_path, "1" * 16, request()) / "model.pt").unlink()
    fake_model(tmp_path, "2" * 16, request())
    (tmp_path / "models" / ("2" * 16) / "request.json").unlink()
    assert find_model(tmp_path, request()) is None
    assert neuralne.cache_size(tmp_path)["models"] > 0
    neuralne.clear_cache(tmp_path)
    assert not (tmp_path / "models" / ("2" * 16)).exists()


def test_files_that_vanish_are_passed_over(tmp_path, monkeypatch):
    """Regression: another session renaming a file it was writing stopped an estimate."""
    gone = tmp_path / "simulations" / f"S20_L50_{'a' * 16}.pt.0123456789ab.partial"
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
        old(tmp_path / "checkpoints" / f"{name}.pt", 31),
        old(tmp_path / "simulations" / f"{name}.parts" / "000000.pt", 31),
        old(tmp_path / "checkpoints" / f"{name}.pt.0123456789ab.partial", 31),
    ]
    kept = [
        old(tmp_path / "simulations" / f"{name}.pt", 29),
        old(tmp_path / "simulations" / "mine.pt", 90),
    ]
    assert remove_outdated(tmp_path) == 15
    assert not any(path.exists() for path in gone)
    assert all(path.exists() for path in kept)


def test_clearing_leaves_other_files_alone(tmp_path):
    fake_model(tmp_path, "1" * 16, request())
    simulated = old(tmp_path / "simulations" / f"S20_L50_{'b' * 16}.pt", 0)
    others = [
        old(tmp_path / "models" / "my-regression" / "fit.rds", 0),
        old(tmp_path / "models" / ("c" * 16) / "not-ours.txt", 0),
        old(tmp_path / "simulations" / "notes.txt", 0),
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


def test_leaving_out_one_individual_uses_the_same_model(tmp_path):
    """The case the cache is for: retraining is not needed after dropping an individual."""
    options = neuralne.TrainingOptions(
        network="small", max_steps=4, eval_every=2, batch_size=8, n_validation=8, n_calibration=8
    )
    settings = {"min_sample_size": 6, "maf": 0.0, "training": options, "cache_dir": tmp_path}
    simulated = neuralne.simulate_pop(80, 12, 30, maf=0.2, path=tmp_path / "all.gen")
    (first,) = neuralne.estimate_ne(simulated.path, **settings)
    data = read_genepop(simulated.path)
    fewer = GenepopData(data.title, data.loci, [data.populations[0][1:]], [data.names[0][1:]])
    path = write_genepop(tmp_path / "fewer.gen", fewer)
    (second,) = neuralne.estimate_ne(path, **settings)
    assert (first.model.reused, second.model.reused) == (False, True)
    assert second.model.directory == first.model.directory
    assert (second.sample_sizes, second.n_loci) == ((11,), 30)
    assert second.estimate != first.estimate
    (exact,) = neuralne.estimate_ne(path, **{**settings, "min_sample_size": "exact"})
    assert not exact.model.reused
    assert len(neuralne.cached_models(tmp_path)) == 2


def test_more_steps_train_again_and_replace_the_model(tmp_path):
    simulated = neuralne.simulate_pop(80, 8, 20, path=tmp_path / "a.gen")
    quick = {"network": "small", "eval_every": 2, "batch_size": 8, "n_validation": 8,
             "n_calibration": 8}  # fmt: skip
    for steps, reused, history in [(2, False, [2]), (4, False, [2, 4]), (2, True, [2, 4])]:
        options = neuralne.TrainingOptions(max_steps=steps, **quick)
        (model,) = neuralne.train_ne_model(simulated.path, training=options, cache_dir=tmp_path)
        assert model.reused is reused
        assert model.history["step"] == history
    assert len(neuralne.cached_models(tmp_path)) == 1


def test_an_interrupted_retraining_does_not_pass_for_a_longer_one(tmp_path, monkeypatch):
    """Regression: the shorter model was saved, but the longer one's record was still there."""
    simulated = neuralne.simulate_pop(80, 8, 20, path=tmp_path / "a.gen")
    quick = {"network": "small", "eval_every": 2, "batch_size": 8, "n_validation": 8,
             "n_calibration": 8}  # fmt: skip
    long, short = (neuralne.TrainingOptions(max_steps=steps, **quick) for steps in (4, 2))
    old(tmp_path / "simulations" / f"S9_L9_{'d' * 16}.pt", 31)
    neuralne.train_ne_model(simulated.path, training=long, cache_dir=tmp_path)
    assert not (tmp_path / "simulations" / f"S9_L9_{'d' * 16}.pt").exists()  # tidied on the way

    def interrupted(home, request):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        patch.setattr("neuralne.api.save_request", interrupted)
        neuralne.train_ne_model(simulated.path, training=short, cache=False, cache_dir=tmp_path)
    (model,) = neuralne.train_ne_model(simulated.path, training=long, cache_dir=tmp_path,
                                       max_time=np.int64(3600))  # fmt: skip
    assert not model.reused
    assert model.history["step"] == [2, 4]


def test_a_request_survives_json():
    wanted = request(sizes=(20, 30), missing_range=(0.1, 0.2))
    assert json.loads(json.dumps(wanted)) == wanted
    changed = deepcopy(wanted)
    changed["seed"] = 1
    assert not covers(wanted, record(), changed)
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
