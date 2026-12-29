"""Reusing trained models: what each was asked for, and which suits the data at hand."""

import contextlib
import json
import logging
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

from neuralne import COMPATIBILITY
from neuralne.cache import REQUEST, finished_models
from neuralne.estimators.npe import sizes_in_range
from neuralne.io.files import ran_out_of_memory
from neuralne.results import NeModel
from neuralne.settings import BUDGETS, ModelPlan, TrainingOptions
from neuralne.simulate import SimulatorConfig
from neuralne.train.registry import TrainedModel, load_model

logger = logging.getLogger(__name__)

# Settings in a request whose names differ from the arguments that decide them, by how they start.
ARGUMENTS = {
    "plan.design.n_loci": "number of loci left by `maf`",
    "plan.design.gaps": "generations",
    "plan.design.alleles": "numbers of alleles",
    "plan.network.sample_size_input": "min_sample_size",
    "plan.network": "network or sampling",
    "plan.simulator.sampling_plan": "sampling",
    "plan.simulator.chromosome": "linkage",
    "plan.prior": "prior",
    "plan.pool": "max_sims",
    "plan.simulation_cap": "max_sims",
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
        The model whose sample sizes, then missing rate, are closest, passing over any with damaged
        files; None if none will do.
    """
    wanted = request["plan"]
    suitable, others = [], []
    for home, model in finished_models(root):
        try:
            kept = json.loads((home / REQUEST).read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            logger.warning("Ignoring the cached model in %s: %s", home, error)
            continue
        differs = differences(kept, model.meta, request)
        if differs:
            others.append((len(differs), str(home), differs))
        else:
            plan = kept["plan"]
            extra = sum(plan["design"]["sample_sizes"]) - sum(wanted["design"]["sample_sizes"])
            rate = plan["simulator"]["missing_rate"] - wanted["simulator"]["missing_rate"]
            suitable.append(((extra, abs(rate), str(home)), model))
    for (*_, home), model in sorted(suitable, key=lambda found: found[0]):
        try:
            load_network(model.directory)
        except (ValueError, FileNotFoundError) as error:  # not any other: it may be a good model
            logger.warning("Ignoring the cached model in %s: %s", home, error.__cause__ or error)
        else:
            with contextlib.suppress(OSError):  # a folder that can only be read
                (Path(home) / REQUEST).touch()  # so that a model in use is not taken for an old one
            return model
    if others and not suitable:
        _, home, differs = min(others)
        logger.info("No trained model fits. The closest, in %s, differs in: %s", home,
                    ", ".join(differs))  # fmt: skip
    return None


def differences(kept: dict[str, Any], meta: dict[str, Any], wanted: dict[str, Any]) -> list[str]:
    """What stops a trained model from doing for a request.

    All that shapes the model must be the same, except where a model is known to work over a
    range: sample sizes (if it was trained over a range of them) and the rate of missing genotypes.

    Args:
        kept: What the trained model was asked for.
        meta: The trained model's own record.
        wanted: What is asked for now.

    Returns:
        The settings that don't fit; none if the model can be used.
    """
    have, ask = _flat(_fixed(kept)), _flat(_fixed(wanted))
    names = sorted({*have, *ask})
    out = [_argument(name) for name in names if have.get(name, ...) != ask.get(name, ...)]
    if not _covers_sizes(kept["plan"], wanted["plan"]):
        out.append("sample sizes")
    if not _covers_missing(kept["plan"]["simulator"], wanted["plan"]["simulator"]):
        out.append("missing rate")
    if not _trained_enough(meta, wanted):
        out.append("training budget")
    return list(dict.fromkeys(out))  # each once, in order


def _argument(name: str) -> str:
    """What a user calls a setting.

    Args:
        name: Its full name in a request.

    Returns:
        The argument that decides it, or its own name.
    """
    return next((said for start, said in ARGUMENTS.items() if name.startswith(start)),
                name.rpartition(".")[2])  # fmt: skip


def _flat(nested: dict[str, Any]) -> dict[str, Any]:
    """A nested dictionary's values under their full names.

    Args:
        nested: Dictionaries within dictionaries.

    Returns:
        One dictionary, with names such as "plan.simulator.maf".
    """
    out = {}
    for name, value in nested.items():
        if isinstance(value, dict):
            out |= {f"{name}.{inner}": each for inner, each in _flat(value).items()}
        else:
            out[name] = value
    return out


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


def load_network(directory: str | Path) -> TrainedModel:
    """Load a trained network, saying plainly if its files are damaged.

    Args:
        directory: The model's folder.

    Returns:
        The network, with its record.

    Raises:
        ValueError: If the files are damaged or don't belong together, or this version of the
            package can't use them.
        OSError: If they can't be read.
    """
    try:
        model = load_model(directory)
    except OSError:
        raise
    except Exception as error:  # damaged contents can raise almost anything
        if ran_out_of_memory(error):
            raise
        why = str(error).split("\n")[0] or type(error).__name__
        message = f"the model in {directory} is damaged: train it again ({why})"
        raise ValueError(message) from error
    if model.meta.get("compatibility") != COMPATIBILITY:
        raise ValueError(f"the model in {directory} was made by a version of this package whose "
                         "simulations or networks differ: train it again")  # fmt: skip
    return model
