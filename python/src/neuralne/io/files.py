"""Writing result files so that readers never see a partial one."""

import contextlib
import errno
import io
import logging
import os
import sys
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch

logger = logging.getLogger(__name__)

RENAME_WAITS = (0.05, 0.1, 0.2, 0.5, 1.0)  # seconds
LOCK = "saving.lock"  # the file whose lock says that someone is saving (`one_at_a_time`)
LOCK_LIMIT_S = 30.0  # far longer than saving a model takes
LOCK_POLL_S = 0.05
# What the system says when another has the lock: Windows the first, the others the second (and
# the first over some network file systems).
HELD = (errno.EACCES, errno.EAGAIN)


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

    The turn is the operating system's lock on a file in the folder, which the system frees when
    its process ends, however it ends. The file stays: removing it would let a process that has it
    open and one that makes it anew both hold "the" lock.

    A save is never given up for the lock: where the file system has no locks, or another process
    holds this one for longer than `LOCK_LIMIT_S`, a warning is logged and the save goes ahead.

    Args:
        folder: The folder; it must exist.

    Yields:
        None, when it is this process's turn.

    Raises:
        OSError: If the file can't be made, as in a folder that can't be written to.
    """
    path = Path(folder) / LOCK
    handle = _open_lock(path)
    try:
        locked = handle is not None and _wait_for_lock(handle, path)
        try:
            yield
        finally:
            if locked:
                # Closing frees the lock too, but not while a process forked meanwhile has a copy
                # of the handle (POSIX), and Windows promises no moment for it.
                with contextlib.suppress(OSError):
                    _unlock(handle)
    finally:
        if handle is not None:
            with contextlib.suppress(OSError):
                os.close(handle)


def _open_lock(path: Path) -> int | None:
    """Open the file that is locked, making it if needed.

    Args:
        path: The file.

    Returns:
        The open file. None, after a warning, if another person who uses this cache made it: the
        model itself can still be replaced.

    Raises:
        OSError: If the file can't be made, as in a folder that can't be written to.
    """
    try:
        return os.open(path, os.O_RDWR | os.O_CREAT, 0o666)  # not a program, as 0o777 would be
    except PermissionError as error:
        if not path.exists():
            raise
        logger.warning("Saving without the lock on %s, which failed: %s", path, error)
        return None


def _wait_for_lock(handle: int, path: Path) -> bool:
    """Take the lock on an open file, once no other process has it.

    It asks again and again and never blocks, since a blocking request has no limit, and the holder
    may be a suspended process or a file server that no longer answers.

    Args:
        handle: The open file.
        path: Its name, for the log.

    Returns:
        Whether the lock was taken. False after a warning: the caller goes ahead without it.
    """
    deadline = time.monotonic() + LOCK_LIMIT_S
    while True:
        try:
            _lock(handle)
        except OSError as error:
            if error.errno not in HELD:
                logger.warning("Saving without the lock on %s, which failed: %s", path, error)
                return False
        else:
            return True
        if time.monotonic() >= deadline:
            logger.warning(
                "Saving without the lock on %s, which another run has held for %.0f s",
                path,
                LOCK_LIMIT_S,
            )
            return False
        time.sleep(LOCK_POLL_S)


if sys.platform == "win32":
    import msvcrt

    def _lock(handle: int) -> None:
        """Lock an open file for this process alone, without waiting.

        Args:
            handle: The open file.

        Raises:
            OSError: With an `errno` in `HELD` if another has the lock, and another if the file
                can't be locked.
        """
        # Windows locks bytes from where the file is being read, not the file: all lock byte 0,
        # which need not exist.
        os.lseek(handle, 0, os.SEEK_SET)
        msvcrt.locking(handle, msvcrt.LK_NBLCK, 1)

    def _unlock(handle: int) -> None:
        """Free the lock taken by `_lock`.

        Args:
            handle: The open file.

        Raises:
            OSError: If the system refuses.
        """
        os.lseek(handle, 0, os.SEEK_SET)
        msvcrt.locking(handle, msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def _lock(handle: int) -> None:
        """Lock an open file for this process alone, without waiting.

        The lock belongs to this opening of the file, so that it also holds off another thread of
        the same process, which opens the file itself.

        Args:
            handle: The open file.

        Raises:
            OSError: With an `errno` in `HELD` if another has the lock, and another if the file
                can't be locked.
        """
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock(handle: int) -> None:
        """Free the lock taken by `_lock`.

        Args:
            handle: The open file.

        Raises:
            OSError: If the system refuses.
        """
        fcntl.flock(handle, fcntl.LOCK_UN)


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
