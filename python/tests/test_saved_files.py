"""Reading back what was saved: damage is told apart from a file that can't be read now."""

import errno
import json
import os
import re

import numpy as np
import pandas as pd
import pytest
import torch

from neuralne.design import SamplingDesign
from neuralne.io.files import DamagedFileError, read_torch, save_torch
from neuralne.nets import NeNetwork, preset
from neuralne.reuse import save_request
from neuralne.simulate import LogUniformPrior, SimulatorConfig
from neuralne.train.loop import TrainConfig
from neuralne.train.registry import load_model, save_model


@pytest.fixture
def saved(tmp_path):
    path = tmp_path / "a.pt"
    save_torch({"step": 5, "names": ["one", "two"], "weights": torch.arange(50.0)}, path)
    return path


def test_what_was_saved_is_read(saved):
    assert read_torch(saved)["weights"].tolist() == list(range(50))


def test_any_damage_gives_the_same_error(saved, tmp_path):
    """Regression: PyTorch raises many kinds of error, and some got through."""
    whole = saved.read_bytes()
    rng = np.random.default_rng(1)
    path = tmp_path / "damaged.pt"
    found = 0
    for _ in range(300):
        contents = bytearray(whole)
        for place in rng.integers(0, len(whole), 20):
            contents[place] ^= int(rng.integers(1, 256))
        path.write_bytes(contents[: rng.integers(0, 2 * len(whole))])
        try:
            read_torch(path)
        except DamagedFileError as error:
            found += 1
            assert "\n" not in str(error)
    assert found > 200  # flipped digits of a weight are not noticed


@pytest.mark.parametrize("error", [OSError(errno.EIO, "broken"), RuntimeError("reading failed")])
def test_a_passing_error_is_not_damage(saved, monkeypatch, error):
    load, calls = torch.load, []

    def failing(*args, **kwargs):
        calls.append(args)
        if len(calls) == 1:
            raise error
        return load(*args, **kwargs)

    monkeypatch.setattr("torch.load", failing)
    assert read_torch(saved)["step"] == 5


def test_a_missing_file_is_not_damage(saved):
    with pytest.raises(FileNotFoundError):
        read_torch(saved.with_name("nowhere.pt"))


@pytest.mark.parametrize(
    "message",
    [
        "DefaultCPUAllocator: can't allocate memory: you tried to allocate 9 bytes",
        "DefaultCPUAllocator: not enough memory: you tried to allocate 9 bytes",  # Windows
        "PytorchStreamReader failed reading zip archive: allocation failed",
    ],
)
def test_running_out_of_memory_is_not_damage(saved, monkeypatch, message):
    def failing(*args, **kwargs):
        raise RuntimeError(message)

    monkeypatch.setattr("torch.load", failing)
    with pytest.raises(RuntimeError, match=re.escape(message)):
        read_torch(saved)


def test_only_the_first_line_of_a_long_message_is_given(saved, monkeypatch):
    def failing(*args, **kwargs):
        raise RuntimeError("bad header\nand a page of advice")

    monkeypatch.setattr("torch.load", failing)
    with pytest.raises(DamagedFileError, match=r"^bad header$"):
        read_torch(saved)


def test_saving_a_model_again_replaces_its_files_whole(tmp_path):
    """Regression: `meta.json` was written in place, so two sessions could mix their texts in it."""

    class Result:
        history = pd.DataFrame({"step": [1, 2], "loss": [0.5, 0.25]})

        def summary(self):
            return {"stop_reason": "converged"}

    network = NeNetwork(preset("small"), SamplingDesign((10,), 20))
    settings = (network, LogUniformPrior(), SimulatorConfig(), TrainConfig(), Result())
    home = save_model(tmp_path / "models", *settings, seed=1)
    # Other names for the same files: writing into a file would show in both, replacing it does not.
    for name in ("meta.json", "model.pt"):
        os.link(home / name, tmp_path / name)
    before = (tmp_path / "meta.json").read_bytes()
    assert save_model(tmp_path / "models", *settings, seed=2) == home
    assert load_model(home).meta["training_seed"] == 2
    assert (tmp_path / "meta.json").read_bytes() == before
    assert not any(os.path.samefile(home / n, tmp_path / n) for n in ("meta.json", "model.pt"))


def test_the_record_of_a_request_is_replaced_whole_or_left_as_it_was(tmp_path, monkeypatch, caplog):
    record = tmp_path / "request.json"
    save_request(tmp_path, {"seed": 1})
    os.link(record, tmp_path / "before")
    save_request(tmp_path, {"seed": 2})
    assert json.loads(record.read_text()) == {"seed": 2}
    assert json.loads((tmp_path / "before").read_text()) == {"seed": 1}

    def refused(source, target):
        raise PermissionError("in use")

    monkeypatch.setattr("neuralne.io.files.os.replace", refused)
    monkeypatch.setattr("neuralne.io.files.RENAME_WAITS", ())
    save_request(tmp_path, {"seed": 3})  # the model can still be used, so this is not an error
    assert "Could not record the model" in caplog.text
    assert json.loads(record.read_text()) == {"seed": 2}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["before", "request.json"]
