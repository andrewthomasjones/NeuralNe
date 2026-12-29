"""`python -m neuralne`: the command line."""

import sys

from neuralne.cli import main

if __name__ == "__main__":  # simulation workers import this file again
    sys.exit(main())
