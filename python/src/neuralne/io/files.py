"""Writing result files so that readers never see a partial one."""

import io
import os
import uuid
from pathlib import Path
from typing import Any

import torch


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


def save_torch(obj: Any, path: str | Path) -> None:
    """Save a torch object atomically: under a temporary name, then renamed into place.

    An interrupted save never leaves a truncated file for a resumed run to read. The temporary
    name is unique per call: pids repeat across containers, so a pid alone would let two runs
    sharing a pool overwrite or remove each other's temporary file.

    Args:
        obj: Anything `torch.save` accepts.
        path: Destination file; its folder is created if needed.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.{uuid.uuid4().hex[:12]}.partial")
    try:
        # Through a file object, so the archive's internal folder name is fixed rather than
        # taken from the random temporary name: identical objects give identical files.
        with open(partial, "wb") as handle:
            torch.save(obj, handle)
        os.replace(partial, path)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
