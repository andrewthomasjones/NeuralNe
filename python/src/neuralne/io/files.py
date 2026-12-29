"""Writing result files so that readers never see a partial one."""

import os
import uuid
from pathlib import Path
from typing import Any

import torch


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
