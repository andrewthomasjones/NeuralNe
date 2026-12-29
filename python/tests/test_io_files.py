"""Tests for neuralne.io.files."""

from pathlib import Path

import pytest
import torch

from neuralne.io import files
from neuralne.io.files import save_torch


def test_save_torch_round_trips_and_leaves_no_partial(tmp_path: Path) -> None:
    """The saved object loads back, the folder is created and no temporary file stays."""
    path = tmp_path / "pools" / "part.pt"
    save_torch({"x": torch.arange(5)}, path)
    assert torch.equal(torch.load(path)["x"], torch.arange(5))
    assert [p.name for p in path.parent.iterdir()] == ["part.pt"]


def test_temporary_names_differ_between_saves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each save writes its own temporary file, even from the same pid (tasks sharing a pool)."""
    targets = []
    real_save = torch.save

    def spy(obj: object, target) -> None:
        """Record where torch.save writes, then save.

        Args:
            obj: Object to save.
            target: Open file torch.save writes.
        """
        targets.append(Path(target.name).name)
        real_save(obj, target)

    monkeypatch.setattr(files.torch, "save", spy)
    save_torch(1, tmp_path / "pool.pt")
    save_torch(2, tmp_path / "pool.pt")
    assert len(set(targets)) == 2
    assert all(name.startswith("pool.pt.") and name.endswith(".partial") for name in targets)


def test_interrupted_save_keeps_the_old_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A save that fails midway leaves the previous file intact and no temporary file."""
    path = tmp_path / "ckpt.pt"
    save_torch("old", path)

    def broken(*_args: object) -> None:
        """Fail as a full disk would.

        Args:
            *_args: Ignored.

        Raises:
            OSError: Always.
        """
        raise OSError("disk full")

    monkeypatch.setattr(files.os, "replace", broken)
    with pytest.raises(OSError, match="disk full"):
        save_torch("new", path)
    assert torch.load(path) == "old"
    assert [p.name for p in tmp_path.iterdir()] == ["ckpt.pt"]


def test_identical_objects_give_identical_files(tmp_path: Path) -> None:
    """The random temporary name does not leak into the archive (reproducible model files)."""
    weights = {"w": torch.arange(6.0)}
    save_torch(weights, tmp_path / "a" / "model.pt")
    save_torch(weights, tmp_path / "b" / "model.pt")
    assert (tmp_path / "a" / "model.pt").read_bytes() == (tmp_path / "b" / "model.pt").read_bytes()
