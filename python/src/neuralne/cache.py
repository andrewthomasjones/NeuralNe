"""The cache of trained models: where it is, what is kept, and tidying it up.

Layout under the cache folder: `v<COMPATIBILITY>/`, and in it `models/<key>/` (a model, with the
settings it was asked for in `request.json`), `simulations/` and `checkpoints/`. The folder can be
one the user chose, holding other files too, so only what matches these names is ever counted or
removed. This module does not load PyTorch, so that listing and clearing are quick.
"""

import contextlib
import logging
import os
import re
import shutil
import time
from collections.abc import Iterator, Sequence
from pathlib import Path

import pandas as pd
import platformdirs

from neuralne.events import listening
from neuralne.results import NeModel

logger = logging.getLogger(__name__)

# Raise this by hand whenever the simulations, the networks or the files saved from them change, so
# that nothing made before is used again: neither models, nor simulations, nor unfinished training.
# A new version of the package alone does not need it.
COMPATIBILITY = 1
KINDS = ("models", "simulations", "checkpoints")
REQUEST = "request.json"  # written last, so a folder that has one holds a finished model
MAX_AGE_DAYS = 30  # for what this version can't use, or what only saves time if a run is repeated
_VERSION = re.compile(r"v\d+")
_NAMES = {
    "models": re.compile(r"[0-9a-f]{16}"),
    # `.partial` files are what an interrupted save leaves behind.
    "simulations": re.compile(r"S\d.*_[0-9a-f]{16}\.(pt|parts)(\.\w+\.partial)?"),
    "checkpoints": re.compile(r"S\d.*_[0-9a-f]{16}\.pt(\.\w+\.partial)?"),
}


def cache_root(cache_dir: str | Path | None = None) -> Path:
    """Where models, simulations and checkpoints are kept.

    Args:
        cache_dir: The folder to use ("~" is the home folder), or None for the user's cache folder.

    Returns:
        The folder, which may not exist yet.

    Raises:
        ValueError: If it is not a folder's path.
    """
    if cache_dir is not None:
        if not isinstance(cache_dir, str | Path) or not str(cache_dir).strip():
            raise ValueError(f"cache_dir must be a folder's path, or None, got {cache_dir!r}")
        # In full, as the folder of a model is returned and may be used from somewhere else.
        return Path(cache_dir).expanduser().resolve()
    return Path(platformdirs.user_cache_dir("neuralne", appauthor=False))


def current_cache(root: Path) -> Path:
    """The part of the cache that this version of the package uses.

    Args:
        root: The cache folder.

    Returns:
        The folder, which may not exist yet.
    """
    return root / f"v{COMPATIBILITY}"


def finished_models(root: Path) -> Iterator[tuple[Path, NeModel]]:
    """The finished models that this version of the package can use.

    Args:
        root: The cache folder.

    Yields:
        Each model's folder in the cache, and the model.
    """
    for home in _entries(current_cache(root), "models"):
        if not (home / REQUEST).is_file():
            continue
        for record in home.glob("*/*/meta.json"):
            if not (record.parent / "model.pt").is_file():
                continue
            try:
                yield home, NeModel.load(record.parent)
            except (OSError, ValueError) as error:  # removed or cut short by another process
                logger.warning("Ignoring the cached model in %s: %s", home, error)


def remove_outdated(root: Path) -> int:
    """Delete what was not used lately: simulations and checkpoints, and all of other versions.

    Recent entries of another version are kept: two installations may share the cache.

    Args:
        root: The cache folder.

    Returns:
        Bytes freed.
    """
    oldest = time.time() - MAX_AGE_DAYS * 86400
    old = []
    for folder in _versions(root):
        ours = folder == current_cache(root)
        for kind in KINDS[1:] if ours else KINDS:
            old += [entry for entry in _entries(folder, kind) if _modified(entry) < oldest]
    return _remove(old)


# FIXME_AI
def cached_models(cache_dir: str | Path | None = None) -> pd.DataFrame:
    """List the trained models that are kept for reuse.

    **AI-written draft, awaiting review.**

    Models from versions of the package whose simulations or networks differ are left out, as they
    are not used again.

    Args:
        cache_dir: Folder for models and simulations. By default the user's cache folder.

    Returns:
        A row for each model, oldest first: its folder, when it was trained, what it was trained
        for (generations count from the first sample), why training stopped, and its size in bytes.
    """
    asked = ["created", "sample_sizes", "min_sample_size", "n_loci", "markers", "generations",
             "sampling", "linkage", "prior", "missing_rate", "missing_range", "seed"]  # fmt: skip
    rows = []
    with listening():
        models = list(finished_models(cache_root(cache_dir)))
    for home, model in models:
        settings = [model.settings[name] for name in asked]
        rows.append((str(model.directory), *settings, model.stop_reason, _size(home)))
    # As objects, or pandas turns the None of a setting that doesn't apply into a number, NaN.
    names = ["directory", *asked, "stop_reason", "bytes"]
    table = pd.DataFrame(rows, columns=names, dtype=object)
    table = table.astype({"n_loci": int, "seed": int, "bytes": int})
    return table.sort_values(["created", "directory"], ignore_index=True)


# FIXME_AI
def cache_size(cache_dir: str | Path | None = None) -> dict[str, int]:
    """Disk space the cache uses.

    **AI-written draft, awaiting review.**

    Args:
        cache_dir: Folder for models and simulations. By default the user's cache folder.

    Returns:
        Bytes used by "models", "simulations" and "checkpoints" (of unfinished training), those of
        other versions of the package included.
    """
    folders = _versions(cache_root(cache_dir))
    return {
        kind: sum(_size(entry) for folder in folders for entry in _entries(folder, kind))
        for kind in KINDS
    }


# FIXME_AI
def clear_cache(cache_dir: str | Path | None = None, what: Sequence[str] = KINDS) -> int:
    """Delete trained models, simulations and unfinished training from the cache.

    **AI-written draft, awaiting review.**

    Other files in the folder are left alone. Don't use it while a model is being trained.

    Args:
        cache_dir: Folder for models and simulations. By default the user's cache folder.
        what: What to delete: any of "models", "simulations" and "checkpoints".

    Returns:
        Bytes freed.

    Raises:
        ValueError: If `what` names anything else.
    """
    kinds = (what,) if isinstance(what, str) else tuple(what)
    if unknown := set(kinds) - set(KINDS):
        raise ValueError(f"what must be among {', '.join(KINDS)}, got {', '.join(sorted(unknown))}")
    root = cache_root(cache_dir)
    with listening():
        entries = [_entries(folder, kind) for folder in _versions(root) for kind in kinds]
        return _remove([entry for each in entries for entry in each])


def _versions(root: Path) -> list[Path]:
    """The parts of the cache, each used by versions of the package that are compatible.

    Args:
        root: The cache folder.

    Returns:
        Their folders.
    """
    if not root.is_dir():
        return []
    return sorted(entry for entry in root.iterdir() if _VERSION.fullmatch(entry.name))


def _entries(folder: Path, kind: str) -> list[Path]:
    """The files and folders of one kind that this package made.

    Args:
        folder: A part of the cache, from `_versions` or `current_cache`.
        kind: "models", "simulations" or "checkpoints".

    Returns:
        Their paths. A folder in `models` must hold a model, even one never recorded for reuse.
    """
    kept = folder / kind
    if not kept.is_dir():
        return []
    found = [entry for entry in kept.iterdir() if _NAMES[kind].fullmatch(entry.name)]
    if kind == "models":
        found = [entry for entry in found if any(entry.glob("S*_L*/*/model.pt"))]
    return sorted(found)


def _stats(entry: Path) -> list[os.stat_result]:
    """The details of the files in a cache entry.

    Args:
        entry: A file or a folder.

    Returns:
        One for the file, or for every file under the folder. Files that another process renames
        or removes meanwhile are passed over.
    """
    paths = [entry]
    if entry.is_dir():
        paths = [Path(folder) / name for folder, _, names in os.walk(entry) for name in names]
    found = []
    for path in paths:
        with contextlib.suppress(OSError):
            found.append(path.stat())
    return found


def _size(entry: Path) -> int:
    """Bytes a cache entry takes.

    Args:
        entry: A file or a folder.

    Returns:
        The total size of its files.
    """
    return sum(stat.st_size for stat in _stats(entry))


def _modified(entry: Path) -> float:
    """When a cache entry last changed.

    Args:
        entry: A file or a folder.

    Returns:
        The latest time any of its files was written; now, if it has none.
    """
    return max((stat.st_mtime for stat in _stats(entry)), default=time.time())


def _remove(entries: list[Path]) -> int:
    """Delete cache entries.

    Args:
        entries: Files and folders.

    Returns:
        Bytes freed. An entry in use by another process (Windows) is left, with a warning.
    """
    freed = 0
    for entry in entries:
        try:
            size = _size(entry)
            if entry.is_dir():
                # First, so that a model only partly deleted is never picked for reuse.
                (entry / REQUEST).unlink(missing_ok=True)
                shutil.rmtree(entry)
            else:
                entry.unlink()
        except OSError as error:
            logger.warning("Could not remove %s from the cache: %s", entry, error)
        else:
            freed += size
    if freed:
        logger.info("Removed %.1f MB from the cache", freed / 1e6)
    return freed
