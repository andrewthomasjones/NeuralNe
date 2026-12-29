#!/usr/bin/env python3
"""Test check-ai-flags.py on small R and Python sources: which pass, and which line it reports."""

import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT = Path(__file__).with_name("check-ai-flags.py")
SAYS = "AI-written draft, awaiting review."
TAG = "#FIXME_AI\n"

# (what, file, source, the line reported or None when it passes, how many await review)
CASES = [
    ("R: tag and text", "R/a.R", f"{TAG}#' Title\n#'\n#' {SAYS}\nf <- 1\n", None, 1),
    ("R: text split over lines", "R/a.R", f"{TAG}#' AI-written draft,\n#' awaiting review.\nf <- 1\n", None, 1),
    ("R: neither", "R/a.R", "#' Title\nf <- 1\n", None, 0),
    ("R: tag only", "R/a.R", f"{TAG}#' Title\nf <- 1\n", 2, 0),
    ("R: text only", "R/a.R", f"#' {SAYS}\nf <- 1\n", 1, 0),
    ("R: stray tag", "R/a.R", f"{TAG}f <- 1\n", 1, 0),
    ("function: tag and text", "python/src/a.py", f'{TAG}def f():\n    """{SAYS}"""\n', None, 1),
    ("function: neither", "python/src/a.py", 'def f():\n    """Do it."""\n', None, 0),
    ("function: tag only", "python/src/a.py", f'{TAG}def f():\n    """Do it."""\n', 2, 0),
    ("function: text only", "python/src/a.py", f'def f():\n    """{SAYS}"""\n', 1, 0),
    ("decorated function", "python/src/a.py", f'{TAG}@d\ndef f():\n    """{SAYS}"""\n', None, 1),
    ("method", "python/src/a.py", f'class A:\n    {TAG}    def f(self):\n        """{SAYS}"""\n', None, 1),
    ("module: tag and text", "python/src/a.py", f'{TAG}"""{SAYS}"""\n', None, 1),
    ("module: tag only", "python/src/a.py", f'{TAG}"""A module."""\n', 2, 0),
    ("module: text only", "python/src/a.py", f'"""{SAYS}"""\n', 1, 0),
    ("Python: stray tag", "python/src/a.py", f"x = 1\n{TAG}y = 2\n", 2, 0),
    ("Python: empty file", "python/src/a.py", "", None, 0),
]


def run(file, source):
    """Run the check on a throwaway project holding one file; return its exit status and output."""
    with tempfile.TemporaryDirectory() as root:
        path = Path(root, file)
        path.parent.mkdir(parents=True)
        path.write_text(source, encoding="utf-8")
        done = subprocess.run([sys.executable, SCRIPT, root], capture_output=True, text=True, check=False)
        return done.returncode, done.stdout + done.stderr


def main():
    """Run every case; return the exit status."""
    failed = 0
    for what, file, source, line, waiting in CASES:
        status, output = run(file, source)
        good = status == (0 if line is None else 1)
        good = good and f"check-ai-flags: {waiting} AI-written" in output
        good = good and (line is None or f"{file}:{line}: " in output)
        if not good:
            print(f"FAIL: {what}: exit {status}\n{output}")
            failed += 1
    print(f"test-check-ai-flags: {len(CASES) - failed} of {len(CASES)} cases passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
