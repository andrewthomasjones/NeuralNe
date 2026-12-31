"""Tests for neuralne.io.files."""

from pathlib import Path

import pytest
import torch

from neuralne.io import files
from neuralne.io.files import save_text, save_torch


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


def test_text_saved_while_another_session_writes_the_same_file(tmp_path: Path) -> None:
    """Neither text is mixed into the other, and there is always a whole one to read."""
    path = tmp_path / "meta.json"
    save_text("the first", path)
    with files.whole_file(path) as theirs:
        theirs.write_text("theirs, which is the longer")
        save_text("ours", path)
        assert path.read_text() == "ours"
    assert path.read_text() == "theirs, which is the longer"
    assert [p.name for p in tmp_path.iterdir()] == ["meta.json"]


@pytest.mark.parametrize("refusals", [2, 99])
def test_a_file_that_is_being_read_on_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, refusals: int
) -> None:
    """Renaming over it is tried again for a while, then fails."""
    tries = []
    real_replace = files.os.replace

    def busy(source: Path, target: Path) -> None:
        """Refuse at first, as Windows does.

        Args:
            source: The finished file.
            target: Its name.

        Raises:
            PermissionError: The first times.
        """
        tries.append(source)
        if len(tries) <= refusals:
            raise PermissionError("in use by another process")
        real_replace(source, target)

    monkeypatch.setattr(files.os, "replace", busy)
    monkeypatch.setattr(files, "RENAME_WAITS", (0.0, 0.0, 0.0))
    path = tmp_path / "meta.json"
    if refusals == 2:
        save_text("new", path)
        assert path.read_text() == "new"
    else:
        with pytest.raises(PermissionError):
            save_text("new", path)
        assert len(tries) == 4
        assert list(tmp_path.iterdir()) == []


def test_identical_objects_give_identical_files(tmp_path: Path) -> None:
    """The random temporary name does not leak into the archive (reproducible model files)."""
    weights = {"w": torch.arange(6.0)}
    save_torch(weights, tmp_path / "a" / "model.pt")
    save_torch(weights, tmp_path / "b" / "model.pt")
    assert (tmp_path / "a" / "model.pt").read_bytes() == (tmp_path / "b" / "model.pt").read_bytes()
