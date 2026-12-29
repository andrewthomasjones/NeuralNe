# FIXME_AI
"""Neural posterior estimation of contemporary effective population size (Ne).

**AI-written draft, awaiting review.**

A network trained on data simulated from the prior gives an approximation of the posterior of Ne
(Papamakarios & Murray 2016; Min et al. 2026 for population genetics).

`estimate_ne` goes from genepop files to estimates. `train_ne_model`, `check_data` and
`simulate_genepop` do its parts separately.
"""

import logging
from importlib import import_module
from importlib.metadata import version
from typing import Any

__version__ = version("neuralne")

# A library must not configure logging itself: that is for the application.
logging.getLogger(__name__).addHandler(logging.NullHandler())

_HOMES = {
    "ERROR_CODES": "codes",
    "WARNING_CODES": "codes",
    "cache_size": "cache",
    "cached_models": "cache",
    "clear_cache": "cache",
    "check_data": "api",
    "estimate_ne": "api",
    "simulate_genepop": "api",
    "train_ne_model": "api",
    "TrainingOptions": "settings",
    "NeEstimate": "results",
    "NeInterval": "results",
    "NeModel": "results",
    "NeWarning": "events",
    "Progress": "events",
    "SimulatedGenepop": "results",
}

__all__ = ["__version__", *_HOMES]


def __getattr__(name: str) -> Any:
    """Load a public name when it is first used, since importing PyTorch takes seconds.

    Args:
        name: The attribute asked for.

    Returns:
        The function or class.

    Raises:
        AttributeError: If the package has no such name.
    """
    if name not in _HOMES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(f"{__name__}.{_HOMES[name]}"), name)
