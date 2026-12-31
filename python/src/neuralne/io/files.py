"""Writing result files so that readers never see a partial one."""

import contextlib
import io
import logging
import os
import shutil
import sys
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch

logger = logging.getLogger(__name__)

RENAME_WAITS = (0.05, 0.1, 0.2, 0.5, 1.0)  # seconds
TURN = "saving"  # the folder that says that someone is saving (`one_at_a_time`)
TURN_LIMIT_S = 10.0  # far longer than saving a model takes


class DamagedFileError(ValueError):
    """A file was read, but what is in it can't be understood."""


def read_torch(path: str | Path, **options: Any) -> Any:
    """Load what `save_torch` saved, telling a damaged file from one that could not be read now.

    Args:
        path: The file.
        **options: Arguments of `torch.load`.

    Returns:
        The object.

    Raises:
        DamagedFileError: If the contents are damaged. Loading it again will not help.
        OSError: If the file can't be read.
    """
    try:
        return torch.load(path, **options)
    except Exception:
        # PyTorch gives the same kinds of error for a failing disk and for bad contents. Read whole
        # first, the file can only fail on its contents.
        contents = io.BytesIO(Path(path).read_bytes())
    try:
        return torch.load(contents, **options)
    except Exception as error:  # damaged contents can raise almost anything
        if ran_out_of_memory(error):
            raise
        why = str(error).strip().split("\n")[0]  # PyTorch's message can go on for a page
        raise DamagedFileError(why or type(error).__name__) from error


def ran_out_of_memory(error: Exception) -> bool:
    """Whether an error is for lack of memory, for which PyTorch has no class of its own.

    Args:
        error: The error.

    Returns:
        True if it is.
    """
    # As PyTorch says it on Linux and macOS, on Windows, and when it reads a file.
    said = ("allocate memory", "not enough memory", "allocation failed")
    return isinstance(error, MemoryError) or any(words in str(error) for words in said)


@contextlib.contextmanager
def whole_file(path: str | Path) -> Iterator[Path]:
    """Write a file atomically: under a temporary name, then renamed into place.

    An interrupted save never leaves a truncated file for a resumed run to read. The temporary
    name is unique per call: pids repeat across containers, so a pid alone would let two runs
    sharing a pool overwrite or remove each other's temporary file.

    Args:
        path: Destination file; its folder is created if needed.

    Yields:
        The temporary name to write to.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.{uuid.uuid4().hex[:12]}.partial")
    try:
        yield partial
        _rename(partial, path)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


def _rename(partial: Path, path: Path) -> None:
    """Put a finished file in place.

    Windows refuses while another process has the old file open, which it does only for a moment.

    Args:
        partial: The finished file.
        path: Its name.
    """
    for wait in RENAME_WAITS:
        try:
            os.replace(partial, path)
        except PermissionError:
            time.sleep(wait)
        else:
            return
    os.replace(partial, path)


@contextlib.contextmanager
def one_at_a_time(folder: str | Path) -> Iterator[None]:
    """Wait for others that are saving files that belong together in a folder, then hold them off.

    The turn is a folder of its own, since making one succeeds for only one process on every system.
    One older than `TURN_LIMIT_S` was left by a process that ended while saving, and is removed.

    Args:
        folder: The folder; it must exist.

    Yields:
        None, when it is this process's turn.
    """
    turn = Path(folder) / TURN
    _take(turn)
    try:
        yield
    finally:
        shutil.rmtree(turn, ignore_errors=True)


def _take(turn: Path) -> None:
    """Make the folder that says whose turn it is, once no other process has it.

    Args:
        turn: The folder.

    Raises:
        OSError: If it can't be made for another reason.
    """
    removed = False
    deadline = time.monotonic() + TURN_LIMIT_S
    while True:
        try:
            turn.mkdir()
        except FileExistsError:
            if _age(turn) > TURN_LIMIT_S:
                if removed:  # in vain: a finished training matters more than the turn
                    return
                logger.warning("Removing %s, left by a run that ended while saving", turn)
                shutil.rmtree(turn, ignore_errors=True)
                removed = True
                continue
        except PermissionError:
            # Windows gives it while the last turn is being removed; elsewhere it is final.
            if sys.platform != "win32" or time.monotonic() > deadline:
                raise
        else:
            return
        time.sleep(0.05)


def _age(folder: Path) -> float:
    """Seconds since a folder was made or changed, by this computer's clock.

    Args:
        folder: The folder.

    Returns:
        The age; 0 if it has gone. A time ahead of the clock counts as just as far behind it, so
        that a wrong clock can't make anyone wait for long.
    """
    try:
        return abs(time.time() - folder.stat().st_mtime)
    except OSError:
        return 0.0


def save_torch(obj: Any, path: str | Path) -> None:
    """Save a torch object atomically.

    Args:
        obj: Anything `torch.save` accepts.
        path: Destination file; its folder is created if needed.
    """
    # Through a file object, so the archive's internal folder name is fixed rather than taken from
    # the random temporary name: identical objects give identical files.
    with whole_file(path) as partial, open(partial, "wb") as handle:
        torch.save(obj, handle)


def save_text(text: str, path: str | Path) -> None:
    """Save text atomically, in UTF-8.

    Args:
        text: The text.
        path: Destination file; its folder is created if needed.
    """
    with whole_file(path) as partial:
        partial.write_text(text, encoding="utf-8")
