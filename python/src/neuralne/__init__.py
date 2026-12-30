# FIXME_AI
"""Neural posterior estimation of contemporary effective population size (Ne).

**AI-written draft, awaiting review.**

A network trained on data simulated from the prior gives an approximation of the posterior of Ne
(Papamakarios & Murray 2016; Min et al. 2026 for population genetics).

`estimate_ne` goes from genepop files to estimates. `read_genepop`, `train_ne_model`, `check_data`
and `simulate_pop` do its parts separately.
"""

import logging
from importlib import import_module
from importlib.metadata import version
from typing import Any

__version__ = version("neuralne")

# Raise this by hand whenever the simulations, the networks or the files saved from them change, so
# that nothing made before is used again: neither models, nor simulations, nor unfinished training.
# A new version of the package alone does not need it. `tests/test_compatibility.py` notices most
# such changes.
COMPATIBILITY = 1

# A library must not configure logging itself: that is for the application.
logging.getLogger(__name__).addHandler(logging.NullHandler())

_HOMES = {
    "ERROR_CODES": "codes",
    "WARNING_CODES": "codes",
    "cache_dir": "cache",
    "cache_size": "cache",
    "cached_models": "cache",
    "clear_cache": "cache",
    "check_data": "api",
    "estimate_ne": "api",
    "read_genepop": "api",
    "simulate_pop": "api",
    "train_ne_model": "api",
    "TrainingOptions": "settings",
    "NeEstimate": "results",
    "NeInterval": "results",
    "NeModel": "results",
    "NeWarning": "events",
    "PopSamples": "results",
    "Progress": "events",
    "SimulatedPop": "results",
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
