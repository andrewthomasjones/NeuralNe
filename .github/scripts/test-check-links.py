#!/usr/bin/env python3
"""Test check-links.py on a small website."""

import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT = Path(__file__).with_name("check-links.py")
# (what, the link, the exit status)
CASES = [
    ("a page", "b/c.html", 0),
    ("a place on a page", "b/c.html#there", 0),
    ("a place on this page", "#there", 0),
    ("from the top", "/b/c.html", 0),
    ("another website", "https://example.org/none.html", 0),
    ("a name with a space", "b/d%20e.html", 0),
    ("no such page", "b/none.html", 1),
    ("no such page from the top", "/none.html", 1),
]


def run(root):
    """Return the exit status for a folder."""
    return subprocess.run([sys.executable, SCRIPT, root], capture_output=True, check=False).returncode


def main():
    """Put each link on a page in turn; return the exit status."""
    failed = 0
    with tempfile.TemporaryDirectory() as root:
        if run(root) != 1:
            print("FAIL: an empty website passes")
            failed += 1
        Path(root, "b").mkdir()
        for name in ("b/c.html", "b/d e.html"):
            Path(root, name).write_text('<a class="x" href="../a.html">a</a>', encoding="utf-8")
        for what, link, expected in CASES:
            Path(root, "a.html").write_text(f'<a class="x" href="{link}">it</a>', encoding="utf-8")
            if run(root) != expected:
                print(f"FAIL: {what}")
                failed += 1
    print(f"test-check-links: {len(CASES) + 1 - failed} of {len(CASES) + 1} cases passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
