"""Neural posterior estimation of contemporary effective population size (Ne)."""

import logging
from importlib.metadata import version

__version__ = version("neuralne")

# A library must not configure logging itself: that is for the application.
logging.getLogger(__name__).addHandler(logging.NullHandler())
