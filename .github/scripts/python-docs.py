#!/usr/bin/env python3
"""Write the Python package's pages, from its docstrings, with pdoc.

Usage: cd python && uv run --frozen --group docs python ../.github/scripts/python-docs.py <folder>
"""

import sys
from pathlib import Path

import neuralne
import pdoc


def main():
    """Write the pages, and check that every function and class has its documentation on them."""
    folder = Path(sys.argv[1])
    # The package loads a public name when it is first used, and pdoc looks only at what is loaded:
    # without this each name is listed with nothing under it.
    for name in neuralne.__all__:
        setattr(neuralne, name, getattr(neuralne, name))
    pdoc.render.configure(docformat="google")
    pdoc.pdoc("neuralne", output_directory=folder)
    members = pdoc.doc.Module(neuralne).members
    # The lists of codes have no docstring: pdoc shows what is in them.
    empty = [name for name in neuralne.__all__ if callable(getattr(neuralne, name)) and not members[name].docstring]
    if empty:
        sys.exit(f"python-docs: nothing is said about {', '.join(empty)}")


if __name__ == "__main__":
    main()
