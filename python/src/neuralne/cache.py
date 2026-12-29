"""The cache: find a trained model that suits the data, list what is kept, and tidy it up.

Layout under the cache folder: `models/<key>/` (a model, with the settings it was asked for in
`request.json`), `simulations/` and `checkpoints/`. The folder can be one the user chose, holding
other files too, so only what matches these names is ever counted or removed.
"""

import contextlib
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
from neuralne.events import listening
from neuralne.results import NeModel
from neuralne.settings import BUDGETS, ModelPlan, TrainingOptions, cache_root
from neuralne.simulate import SimulatorConfig
from neuralne.train.registry import REGISTRY_FORMAT

logger = logging.getLogger(__name__)

KINDS = ("models", "simulations", "checkpoints")
REQUEST = "request.json"  # written last, so a folder that has one holds a finished model
MAX_AGE_DAYS = 30  # for what is not reused, or only saves time if a run is repeated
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

    A failure is only logged: the model itself is saved, and can be used by this call.

    Args:
        home: The model's folder in the cache.
        request: From `describe_request`.
    """
    draft = home / f"{REQUEST}.{os.getpid()}"
    try:
        draft.write_text(json.dumps(request, indent=2), encoding="utf-8")
        draft.replace(home / REQUEST)
    except OSError as error:  # on Windows, another process may be reading the old record
        logger.warning("Could not record the model in %s for reuse: %s", home, error)
        draft.unlink(missing_ok=True)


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
        if not is_outdated(model) and covers(kept, model.meta, request):
            plan = kept["plan"]
            extra = sum(plan["design"]["sample_sizes"]) - sum(wanted["design"]["sample_sizes"])
            rate = plan["simulator"]["missing_rate"] - wanted["simulator"]["missing_rate"]
            suitable.append(((extra, abs(rate), str(home)), model))
    return min(suitable, key=lambda found: found[0])[1] if suitable else None


def covers(kept: dict[str, Any], meta: dict[str, Any], wanted: dict[str, Any]) -> bool:
    """Whether a trained model does for a request.

    All that shapes the model must be the same, except where a model is known to work over a
    range: sample sizes (if it was trained over a range of them) and the rate of missing genotypes.

    Args:
        kept: What the trained model was asked for.
        meta: The trained model's own record.
        wanted: What is asked for now.

    Returns:
        True if the model can be used.
    """
    return (
        _fixed(kept) == _fixed(wanted)
        and _covers_sizes(kept["plan"], wanted["plan"])
        and _covers_missing(kept["plan"]["simulator"], wanted["plan"]["simulator"])
        and _trained_enough(meta, wanted)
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
    """Delete old simulations and checkpoints, and old models from other versions of the package.

    A recent model from another version is kept: two installations may share the cache.

    Args:
        root: The cache folder.

    Returns:
        Bytes freed.
    """
    oldest = time.time() - MAX_AGE_DAYS * 86400
    old = [home for home, model in _models(root) if is_outdated(model) and _modified(home) < oldest]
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
        for (generations count from the first sample), why training stopped, and its size in bytes.
    """
    asked = ["created", "sample_sizes", "min_sample_size", "n_loci", "markers", "generations",
             "sampling", "linkage", "prior", "missing_rate", "missing_range", "seed"]  # fmt: skip
    rows = []
    with listening():
        models = list(_models(cache_root(cache_dir)))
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
    with listening():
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


def _trained_enough(meta: dict[str, Any], wanted: dict[str, Any]) -> bool:
    """Whether a model's training finished, or had at least the budget now allowed.

    The budget is read from the model's own record, not from `request.json`, which can be older
    than the model if training it again was interrupted.

    Args:
        meta: The trained model's own record.
        wanted: What is asked for now.

    Returns:
        False if the budget that stopped it has since been raised.
    """
    allowed = {"max_seconds": wanted["max_time"], "max_steps": wanted["training"]["max_steps"]}
    stopped_by = meta["result"]["stop_reason"]
    if stopped_by not in allowed:
        return True
    budget = allowed[stopped_by]
    return budget is not None and budget <= meta["training"][stopped_by]


def _models(root: Path) -> Iterator[tuple[Path, NeModel]]:
    """The finished models in the cache.

    Args:
        root: The cache folder.

    Yields:
        Each model's folder in the cache, and the model.
    """
    for home in _entries(root, "models"):
        if not (home / REQUEST).is_file():
            continue
        for record in home.glob("*/*/meta.json"):
            if not (record.parent / "model.pt").is_file():
                continue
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
        Their paths. A folder in `models` must hold a model, even one never recorded for reuse.
    """
    folder = root / kind
    if not folder.is_dir():
        return []
    found = [entry for entry in folder.iterdir() if _NAMES[kind].fullmatch(entry.name)]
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
