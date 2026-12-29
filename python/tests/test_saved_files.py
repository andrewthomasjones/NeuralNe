"""Reading back what was saved: damage is told apart from a file that can't be read now."""

import errno

import numpy as np
import pytest
import torch

from neuralne.io.files import DamagedFileError, read_torch, save_torch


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


def test_errors_that_last_keep_their_kind(saved, monkeypatch):
    def failing(*args, **kwargs):
        raise RuntimeError("DefaultCPUAllocator: can't allocate memory: you tried to allocate 9")

    with pytest.raises(FileNotFoundError):
        read_torch(saved.with_name("nowhere.pt"))
    monkeypatch.setattr("torch.load", failing)
    with pytest.raises(RuntimeError, match="allocate memory"):
        read_torch(saved)
