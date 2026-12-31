#!/usr/bin/env python3
"""Test docs-parity.py on small R and Python sources."""

import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT = Path(__file__).with_name("docs-parity.py")
R = "#' Title\n#'\n#' @param x {}\n#' @param own Only here.\n#' @export\nread_it <- function(x, own) {{}}\n"
PYTHON = 'def read_it(x):\n    """Title.\n\n    Args:\n        x: {}\n\n    Returns:\n        It.\n    """\n'


def run(root, *options):
    """Run the check on a folder; return its exit status and output."""
    done = subprocess.run([sys.executable, SCRIPT, *options, root], capture_output=True, text=True, check=False)
    return done.returncode, done.stdout + done.stderr


def write(root, ours, theirs):
    """Write one function with one shared argument in each language."""
    for path, text in ((Path(root, "R/a.R"), R.format(ours)), (Path(root, "python/src/neuralne/a.py"), PYTHON.format(theirs))):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def main():
    """Take one folder through every case in turn; return the exit status."""
    steps = [
        # what, R's text, Python's, options, the exit status, what is said
        ("the same", "A file.", "A file.", [], 0, "1 shared arguments, 0 that differ"),
        ("the same in each language", '`"a"`, or `NULL`: see [f()].', '"a", or None: see `f`.', [], 0, "0 that differ"),
        ("split over lines", "A long\n#'   file.", "A long\n            file.", [], 0, "0 that differ"),
        ("different", "A file.", "A path.", [], 1, "not the same"),
        ("accepted", "A file.", "A path.", ["--accept"], 0, "recorded 1"),
        ("different, as recorded", "A file.", "A path.", [], 0, "1 that differ, 0 not recorded"),
        ("changed in R", "A folder.", "A path.", [], 1, "changed in R\n"),
        ("changed in Python", "A file.", "A folder.", [], 1, "changed in Python\n"),
        ("changed in both", "A disk.", "A folder.", [], 1, "changed in both\n"),
        ("made the same", "A disk.", "A disk.", [], 0, "0 that differ"),
    ]
    failed = 0
    with tempfile.TemporaryDirectory() as root:
        Path(root, ".github").mkdir()
        for what, ours, theirs, options, expected, said in steps:
            write(root, ours, theirs)
            status, output = run(root, *options)
            if status != expected or said not in output:
                print(f"FAIL: {what}: exit {status}\n{output}")
                failed += 1
        Path(root, "R/a.R").write_text("f <- 1\n", encoding="utf-8")
        if run(root)[0] != 1:
            print("FAIL: nothing to compare passes")
            failed += 1
    print(f"test-docs-parity: {len(steps) + 1 - failed} of {len(steps) + 1} cases passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
