#!/usr/bin/env python3
"""Test docs-parity.py on small R and Python sources."""

import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT = Path(__file__).with_name("docs-parity.py")
R = "#' Title\n#'\n#' @param x {}\n#' @param own Only here.\n#' @export\nread_it <- function(x, own) {{}}\n"
PYTHON = 'def read_it(x):\n    """Title.\n\n    Args:\n        x: {}\n\n    Returns:\n        It.\n    """\n'

OTHER = "#' @inheritParams read_it\n#' @export\nother <- function(y = c(1, own), x) {}\n"
PAGE = "#' @rdname read_it\n#' @export\nother <- function(x) {}\n"
BOTH = PYTHON.format("A disk.") + "\n\n" + PYTHON.format("A path.").replace("read_it", "other")
# (what, R's source, Python's, the exit status, what is said)
WHOLE = [
    ("taken over from another function", R.format("A disk.") + OTHER, BOTH, 1, "other(), `x`: not the same"),
    ("on the page of another function", R.format("A disk.") + PAGE, BOTH, 1, "other(), `x`: not the same"),
    ("on a page of its own", R.format("A disk.").replace("read_it <- function(x, own) {}", "NULL").replace("@export", "@name read_it")
     + PAGE, BOTH, 1, "other(), `x`: not the same"),
    ("the same as another, in both", R.format("A disk.") + OTHER,
     PYTHON.format("A disk.") + "\n\n" + PYTHON.format("As for `read_it`.").replace("def read_it", "def other"),
     0, "2 shared arguments, 0 that differ"),
    ("no longer read", R.format("A path.").replace("read_it", "other"), BOTH, 1, "read_it(), `x`: no longer found"),
    ("not described in Python", R.format("A disk."), "def read_it(x):\n    \"\"\"Title.\"\"\"\n", 1, "not in Python: read_it(), `x`"),
]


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
        ("the same, recorded", "A disk.", "A disk.", ["--accept"], 0, "recorded 0"),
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
        for what, ours, theirs, expected, said in WHOLE:
            Path(root, "R/a.R").write_text(ours, encoding="utf-8")
            Path(root, "python/src/neuralne/a.py").write_text(theirs, encoding="utf-8")
            status, output = run(root)
            if status != expected or said not in output:
                print(f"FAIL: {what}: exit {status}\n{output}")
                failed += 1
        Path(root, "R/a.R").write_text("f <- 1\n", encoding="utf-8")
        if run(root)[0] != 1:
            print("FAIL: nothing to compare passes")
            failed += 1
    cases = len(steps) + len(WHOLE) + 1
    print(f"test-docs-parity: {cases - failed} of {cases} cases passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
