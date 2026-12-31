#!/usr/bin/env python3
"""Check that the R and the Python help describe the arguments they share alike (AGENTS.md section 3).

Descriptions that differ only in how each language writes things (`NULL` or None, quotes, links) count
as the same. Others may differ on purpose: each such pair is recorded in .github/docs-parity.json, by
a digest of both texts. This fails when a text of a recorded pair changes or a new pair differs: change
the other package's text too, or, if they should differ, record it with --accept. It also fails when Python
has an argument that R describes, and says nothing about it (for R, `R CMD check` sees to that), and when
a recorded argument is no longer found.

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
OTHER_NAMES = {"TrainingOptions": "train_control", "NeModel.load": "load_ne_model",
               "PopSamples.write_genepop": "write_genepop", "cache_size": "ne_cache_size",
               "cached_models": "ne_cache_models", "clear_cache": "ne_cache_clear"}  # fmt: skip
SAME = [(r"\[(\w+)\(\)\]", r"\1"), (r"`(\w+)\(\)`", r"\1"), ("[`\"']", ""), (r"\bNULL\b", "None"),
        (r"\bTRUE\b", "True"), (r"\bFALSE\b", "False")]  # fmt: skip


def argument_names(code):
    """Return the names in an R function's argument list, given the code that follows its "("."""
    names, depth, start = [], 0, True
    for token in re.findall(r"\"[^\"]*\"|[\w.]+|[^\w\s]", code):
        if depth == 0 and token == ")":
            break
        if start:
            names.append(token)
        start = depth == 0 and token == ","
        depth += (token in "([{") - (token in ")]}")
    return names


def r_arguments(root):
    """Return {(function, argument): description} from the roxygen blocks.

    A description counts for each function on its help page (@rdname) that has the argument, and for those
    that take it over (@inheritParams).
    """
    pages, functions = {}, []
    for path in sorted(root.glob("R/*.R")):
        code = path.read_text(encoding="utf-8")
        for match in re.finditer(r"((?:^#'.*\n)+)(?:([\w.]+) <- function\(|NULL$)", code, re.MULTILINE):
            text = "".join(" " + line[2:].strip() for line in match[1].splitlines())
            tags = [tag.partition(" ")[::2] for tag in re.split(r" @(?=[a-zA-Z]+(?: |$))", text)[1:]]
            page = next((said.strip() for tag, said in tags if tag in {"rdname", "name"}), match[2])
            params = [said.split(" ", 1) for tag, said in tags if tag == "param"]
            pages.setdefault(page, {}).update(
                {each: said.strip() for names, said in params for each in names.split(",")})  # fmt: skip
            sources = [said.strip() for tag, said in tags if tag == "inheritParams"]
            if match[2]:  # else a page of its own (@name), which stands above NULL
                functions.append((match[2], page, sources, argument_names(code[match.end() :])))
    page_of = {name: page for name, page, *_ in functions}
    found = {}
    for name, page, sources, arguments in functions:
        for each in reversed([page, *(page_of.get(source, source) for source in sources)]):
            found |= {(name, key): said for key, said in pages.get(each, {}).items() if key in arguments}
    return found


def python_arguments(root):
    """Return {(function, argument): description} from the docstrings, under the R functions' names.

    "As for `other`." stands for the other function's description. It is "" if the function has the
    argument and its docstring doesn't say so.
    """
    found = {}
    for path in sorted(root.glob("python/src/neuralne/*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        named = [(node.name, node) for node in tree.body if isinstance(node, ast.FunctionDef | ast.ClassDef)]
        named += [(f"{name}.{each.name}", each) for name, node in named if isinstance(node, ast.ClassDef)
                  for each in node.body if isinstance(each, ast.FunctionDef)]  # fmt: skip
        for name, node in named:
            if isinstance(node, ast.ClassDef):
                arguments = [each.target.id for each in node.body if isinstance(each, ast.AnnAssign)]
            else:
                arguments = [each.arg for each in node.args.args + node.args.kwonlyargs]
            ours = OTHER_NAMES.get(name, name)
            found |= {(ours, each): "" for each in arguments}
            text = ast.get_docstring(node) or ""
            section = re.search(r"^(?:Args|Attributes):\n(.*?)(?:\n\n|\Z)", text, re.DOTALL | re.MULTILINE)
            for each in re.split(r"^    (?=\w+: )", section[1], flags=re.MULTILINE)[1:] if section else []:
                argument, said = each.split(": ", 1)
                found[ours, argument] = " ".join(said.split())
    for (name, argument), said in found.items():
        if same_as := re.fullmatch(r"As for `(\w+)`\.", said):
            found[name, argument] = found.get((same_as[1], argument), "")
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
    missing = [f"{name}(), `{argument}`" for name, argument in shared if not theirs[name, argument]]
    if missing:
        print("docs-parity: described in R and not in Python: " + "; ".join(missing))
        return 1
    if accept:
        # Those that agree are listed too (null), so that one that is no longer found is noticed.
        pairs = {" ".join(key): differ.get(" ".join(key)) for key in shared}
        record.write_text(json.dumps(pairs, indent=2) + "\n", encoding="utf-8")
        print(f"docs-parity: recorded {len(differ)} pair(s) that differ")
        return 0
    known = json.loads(record.read_text(encoding="utf-8")) if record.exists() else {}
    lost = sorted(known.keys() - {" ".join(key) for key in shared})
    for name in lost:
        print(f"docs-parity: {name.replace(' ', '(), `')}`: no longer found in both; if it was removed, use --accept")
    problems = len(lost)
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
