#!/usr/bin/env python3
"""Check that the R and the Python help describe the arguments they share alike (AGENTS.md section 3).

Descriptions that differ only in how each language writes things (`NULL` or None, quotes, links) count
as the same. Others may differ on purpose: each such pair is recorded in .github/docs-parity.json, by
a digest of both texts. This fails when a text of a recorded pair changes or a new pair differs: change
the other package's text too, or, if they should differ, record it with --accept.

A test in R compares the names and the defaults (tests/testthat/test-estimate.R).

Usage: .github/scripts/docs-parity.py [--accept] [ROOT]
"""

import ast
import hashlib
import json
import re
import sys
from pathlib import Path

RECORD = Path(".github", "docs-parity.json")
OTHER_NAMES = {"TrainingOptions": "train_control", "NeModel.load": "load_ne_model"}
SAME = [(r"\[(\w+)\(\)\]", r"\1"), (r"`(\w+)\(\)`", r"\1"), ("[`\"']", ""), (r"\bNULL\b", "None"),
        (r"\bTRUE\b", "True"), (r"\bFALSE\b", "False")]  # fmt: skip


def r_arguments(root):
    """Return {(function, argument): description} from the roxygen blocks."""
    found = {}
    for path in sorted(root.glob("R/*.R")):
        code = path.read_text(encoding="utf-8")
        for block, name in re.findall(r"((?:^#'.*\n)+)([\w.]+) <- function\(", code, re.MULTILINE):
            text = " ".join(line[2:].strip() for line in block.splitlines())
            for tag in re.split(r" @(?=[a-zA-Z]+ )", text)[1:]:
                if match := re.match(r"param (\S+) (.*)", tag):
                    found |= {(name, each): match[2].strip() for each in match[1].split(",")}
    return found


def python_arguments(root):
    """Return {(function, argument): description} from the docstrings, under the R functions' names."""
    found = {}
    for path in sorted(root.glob("python/src/neuralne/*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        named = [(node.name, node) for node in tree.body if isinstance(node, ast.FunctionDef | ast.ClassDef)]
        named += [(f"{name}.{each.name}", each) for name, node in named if isinstance(node, ast.ClassDef)
                  for each in node.body if isinstance(each, ast.FunctionDef)]  # fmt: skip
        for name, node in named:
            text = ast.get_docstring(node) or ""
            section = re.search(r"^(?:Args|Attributes):\n(.*?)(?:\n\n|\Z)", text, re.DOTALL | re.MULTILINE)
            for each in re.split(r"^    (?=\w+: )", section[1], flags=re.MULTILINE)[1:] if section else []:
                argument, said = each.split(": ", 1)
                found[OTHER_NAMES.get(name, name), argument] = " ".join(said.split())
    return found


def plain(text):
    """Return a description without what only the language decides."""
    for pattern, instead in SAME:
        text = re.sub(pattern, instead, text)
    return text


def digest(text):
    """Return a short digest of a description."""
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def main(arguments):
    """Compare the descriptions, or record those that differ; return the exit status."""
    accept = "--accept" in arguments
    root = Path(next((each for each in arguments if each != "--accept"), ".")).resolve()
    ours, theirs = r_arguments(root), python_arguments(root)
    shared = sorted(ours.keys() & theirs.keys())
    if not shared:
        print("docs-parity: found no argument that both packages describe")
        return 1
    differ = {" ".join(key): [digest(ours[key]), digest(theirs[key])]
              for key in shared if plain(ours[key]) != plain(theirs[key])}  # fmt: skip
    record = root / RECORD
    if accept:
        record.write_text(json.dumps(differ, indent=2) + "\n", encoding="utf-8")
        print(f"docs-parity: recorded {len(differ)} pair(s) that differ")
        return 0
    known = json.loads(record.read_text(encoding="utf-8")) if record.exists() else {}
    problems = 0
    for key in shared:
        name = " ".join(key)
        if name not in differ or known.get(name) == differ[name]:
            continue
        before, now = known.get(name), differ[name]
        changed = "both" if not before or (before[0] != now[0] and before[1] != now[1]) else (
            "R" if before[0] != now[0] else "Python")  # fmt: skip
        what = f"changed in {changed}" if before else "not the same in R and Python"
        print(f"docs-parity: {key[0]}(), `{key[1]}`: {what}\n  R:      {ours[key]}\n  Python: {theirs[key]}")
        problems += 1
    if problems:
        print("docs-parity: make them agree, or run .github/scripts/docs-parity.py --accept")
    print(f"docs-parity: {len(shared)} shared arguments, {len(differ)} that differ, {problems} not recorded")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
