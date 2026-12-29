"""The cache: find a trained model that suits the data, list what is kept, and tidy it up.

Layout under the cache folder: `models/<key>/` (a model, with the settings it was asked for in
`request.json`), `simulations/` and `checkpoints/`. The folder can be one the user chose, holding
other files too, so only what matches these names is ever counted or removed.
"""

import json
import logging
import os
import re
import shutil
import time
from collections.abc import Iterator, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from neuralne import __version__
from neuralne.estimators.npe import sizes_in_range
from neuralne.results import NeModel
from neuralne.settings import BUDGETS, ModelPlan, TrainingOptions, cache_root
from neuralne.simulate import SimulatorConfig
from neuralne.train.registry import REGISTRY_FORMAT

logger = logging.getLogger(__name__)

KINDS = ("models", "simulations", "checkpoints")
REQUEST = "request.json"  # written last, so a folder that has one holds a finished model
MAX_AGE_DAYS = 30  # simulations and checkpoints only save time if a run is repeated
_NAMES = {
    "models": re.compile(r"[0-9a-f]{16}"),
    # `.partial` files are what an interrupted save leaves behind.
    "simulations": re.compile(r"S\d.*_[0-9a-f]{16}\.(pt|parts)(\.\w+\.partial)?"),
    "checkpoints": re.compile(r"S\d.*_[0-9a-f]{16}\.pt(\.\w+\.partial)?"),
}


def describe_request(
    plan: ModelPlan, options: TrainingOptions, max_time: float | None, seed: int
) -> dict[str, Any]:
    """The settings a model is asked for, as they are read back from the cache.

    Args:
        plan: The model.
        options: Training options.
        max_time: Longest training time in seconds, or None.
        seed: The run's seed.

    Returns:
        Plain values, as JSON holds them.
    """
    request = {
        "plan": asdict(plan),
        "training": asdict(options),
        "max_time": max_time,
        "seed": seed,
    }
    return json.loads(json.dumps(request))


def save_request(home: Path, request: dict[str, Any]) -> None:
    """Record what a finished model was asked for, which makes it available for reuse.

    Args:
        home: The model's folder in the cache.
        request: From `describe_request`.
    """
    draft = home / f"{REQUEST}.{os.getpid()}"
    draft.write_text(json.dumps(request, indent=2), encoding="utf-8")
    draft.replace(home / REQUEST)


def find_model(root: Path, request: dict[str, Any]) -> NeModel | None:
    """The trained model that suits a request best, if one does.

    Args:
        root: The cache folder.
        request: From `describe_request`.

    Returns:
        The model whose sample sizes, then missing rate, are closest; None if none will do.
    """
    wanted = request["plan"]
    suitable = []
    for home, model in _models(root):
        try:
            kept = json.loads((home / REQUEST).read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            logger.warning("Ignoring the cached model in %s: %s", home, error)
            continue
        if not is_outdated(model) and covers(kept, model.stop_reason, request):
            plan = kept["plan"]
            extra = sum(plan["design"]["sample_sizes"]) - sum(wanted["design"]["sample_sizes"])
            rate = plan["simulator"]["missing_rate"] - wanted["simulator"]["missing_rate"]
            suitable.append(((extra, abs(rate), str(home)), model))
    return min(suitable, key=lambda found: found[0])[1] if suitable else None


def covers(kept: dict[str, Any], stop_reason: str, wanted: dict[str, Any]) -> bool:
    """Whether a trained model does for a request.

    All that shapes the model must be the same, except where a model is known to work over a
    range: sample sizes (if it was trained over a range of them) and the rate of missing genotypes.

    Args:
        kept: What the trained model was asked for.
        stop_reason: Why its training stopped.
        wanted: What is asked for now.

    Returns:
        True if the model can be used.
    """
    return (
        _fixed(kept) == _fixed(wanted)
        and _covers_sizes(kept["plan"], wanted["plan"])
        and _covers_missing(kept["plan"]["simulator"], wanted["plan"]["simulator"])
        and _trained_enough(kept, stop_reason, wanted)
    )


def is_outdated(model: NeModel) -> bool:
    """Whether a model was made by another version of the package.

    Args:
        model: The model.

    Returns:
        True if it should not be used again.
    """
    return (model.meta.get("registry_format"), model.meta.get("neuralne_version")) != (
        REGISTRY_FORMAT,
        __version__,
    )


def remove_outdated(root: Path) -> int:
    """Delete models from other versions of the package, and old simulations and checkpoints.

    Args:
        root: The cache folder.

    Returns:
        Bytes freed.
    """
    oldest = time.time() - MAX_AGE_DAYS * 86400
    old = [home for home, model in _models(root) if is_outdated(model)]
    for kind in ("simulations", "checkpoints"):
        old += [entry for entry in _entries(root, kind) if _modified(entry) < oldest]
    return _remove(old)


# FIXME_AI
def cached_models(cache_dir: str | Path | None = None) -> pd.DataFrame:
    """List the trained models that are kept for reuse.

    **AI-written draft, awaiting review.**

    Args:
        cache_dir: Folder for models and simulations. By default the user's cache folder.

    Returns:
        A row for each model, oldest first: its folder, when it was trained, what it was trained
        for, why training stopped, and its size in bytes.
    """
    columns = ["directory", "created", "sample_sizes", "n_loci", "generation_gaps", "prior",
               "stop_reason", "bytes"]  # fmt: skip
    rows = []
    for home, model in _models(cache_root(cache_dir)):
        design = model.meta["design"]
        rows.append((str(model.directory), model.meta["created"], tuple(design["sample_sizes"]),
                     design["n_loci"], tuple(design["gaps"]), model.prior,
                     model.stop_reason, _size(home)))  # fmt: skip
    table = pd.DataFrame(rows, columns=columns)
    return table.sort_values(["created", "directory"], ignore_index=True)


# FIXME_AI
def cache_size(cache_dir: str | Path | None = None) -> dict[str, int]:
    """Disk space the cache uses.

    **AI-written draft, awaiting review.**

    Args:
        cache_dir: Folder for models and simulations. By default the user's cache folder.

    Returns:
        Bytes used by "models", "simulations" and "checkpoints" (of unfinished training).
    """
    root = cache_root(cache_dir)
    return {kind: sum(_size(entry) for entry in _entries(root, kind)) for kind in KINDS}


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
    return _remove([entry for kind in kinds for entry in _entries(root, kind)])


def _fixed(request: dict[str, Any]) -> dict[str, Any]:
    """The part of a request that a model must match exactly.

    Args:
        request: From `describe_request`.

    Returns:
        The request without budgets, sample sizes and missing rates.
    """
    plan = request["plan"]
    varying = {"missing_rate", "missing_range", "min_sample_size"}
    return {
        "plan": {
            **plan,
            "design": {k: v for k, v in plan["design"].items() if k != "sample_sizes"},
            "simulator": {k: v for k, v in plan["simulator"].items() if k not in varying},
        },
        "training": {k: v for k, v in request["training"].items() if k not in BUDGETS},
        "seed": request["seed"],
    }


def _covers_sizes(kept: dict[str, Any], wanted: dict[str, Any]) -> bool:
    """Whether a model takes these sample sizes, over at least the range asked for.

    Args:
        kept: The trained model's plan.
        wanted: The plan asked for.

    Returns:
        True if it does. A request for exact sizes is met only by a model for those sizes.
    """
    low, asked = kept["simulator"]["min_sample_size"], wanted["simulator"]["min_sample_size"]
    if bool(low) != bool(asked) or low > asked:
        return False
    return sizes_in_range(wanted["design"]["sample_sizes"], kept["design"]["sample_sizes"], low)


def _covers_missing(kept: dict[str, Any], wanted: dict[str, Any]) -> bool:
    """Whether a model was trained for this rate, or range of rates, of missing genotypes.

    Args:
        kept: The trained model's simulator settings.
        wanted: The simulator settings asked for.

    Returns:
        True if it was.
    """
    have, ask = kept["missing_range"], wanted["missing_range"]
    if ask:
        return bool(have) and have[0] <= ask[0] and ask[1] <= have[1]
    if have:
        return False
    if not kept["missing_rate"] or not wanted["missing_rate"]:
        return kept["missing_rate"] == wanted["missing_rate"]
    trained = SimulatorConfig(missing_rate=kept["missing_rate"])
    return trained.covers_missing_rate(wanted["missing_rate"])


def _trained_enough(kept: dict[str, Any], stop_reason: str, wanted: dict[str, Any]) -> bool:
    """Whether a model's training finished, or had at least the budget now allowed.

    Args:
        kept: What the trained model was asked for.
        stop_reason: Why its training stopped.
        wanted: What is asked for now.

    Returns:
        False if the budget that stopped it has since been raised.
    """
    if stop_reason == "max_seconds":
        had, allowed = kept["max_time"], wanted["max_time"]
    elif stop_reason == "max_steps":
        had, allowed = kept["training"]["max_steps"], wanted["training"]["max_steps"]
    else:
        return True
    return allowed is not None and allowed <= had


def _models(root: Path) -> Iterator[tuple[Path, NeModel]]:
    """The finished models in the cache.

    Args:
        root: The cache folder.

    Yields:
        Each model's folder in the cache, and the model.
    """
    for home in _entries(root, "models"):
        for record in home.glob("*/*/meta.json"):
            try:
                yield home, NeModel.load(record.parent)
            except (OSError, ValueError) as error:  # removed or cut short by another process
                logger.warning("Ignoring the cached model in %s: %s", home, error)


def _entries(root: Path, kind: str) -> list[Path]:
    """The files and folders of one kind that this package made.

    Args:
        root: The cache folder.
        kind: "models", "simulations" or "checkpoints".

    Returns:
        Their paths. A models folder counts only once it holds a finished model.
    """
    folder = root / kind
    if not folder.is_dir():
        return []
    found = [entry for entry in folder.iterdir() if _NAMES[kind].fullmatch(entry.name)]
    if kind == "models":
        found = [entry for entry in found if (entry / REQUEST).is_file()]
    return sorted(found)


def _files(entry: Path) -> list[Path]:
    """The files in a cache entry.

    Args:
        entry: A file or a folder.

    Returns:
        The file itself, or every file under the folder.
    """
    return [path for path in entry.rglob("*") if path.is_file()] if entry.is_dir() else [entry]


def _size(entry: Path) -> int:
    """Bytes a cache entry takes.

    Args:
        entry: A file or a folder.

    Returns:
        The total size of its files.
    """
    return sum(path.stat().st_size for path in _files(entry))


def _modified(entry: Path) -> float:
    """When a cache entry last changed.

    Args:
        entry: A file or a folder.

    Returns:
        The latest time any of its files, or the entry itself, was written.
    """
    return max(path.stat().st_mtime for path in [entry, *_files(entry)])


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
