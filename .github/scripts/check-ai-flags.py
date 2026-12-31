#!/usr/bin/env python3
"""Check that AI-written documentation says so (AGENTS.md section 3).

Documentation written by an AI carries a FIXME_AI comment directly above the roxygen block (R), or
above the definition or module docstring (Python), and its description says "AI-written draft,
awaiting review." for users to see. A person removes both after checking the text; this fails when
only one is there.

Pages (README files and vignettes) have the sentence alone, and vignettes "To be written." where the
text is still missing. These are counted too: all counts must be 0 before a release.

Usage: .github/scripts/check-ai-flags.py [ROOT]
Prints how many descriptions and pages still await review, and exits 1 on a mismatch.
"""

import ast
import re
import sys
from pathlib import Path

TEXT = "AI-written draft, awaiting review."
UNWRITTEN = "To be written."
TAG = re.compile(r"^\s*#\s?FIXME_AI\s*$")
DOCUMENTED = (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def r_blocks(lines):
    """Yield (line number, tagged, says so) for each roxygen block, and for each stray tag."""
    i = 0
    while i < len(lines):
        if lines[i].startswith("#'"):
            start = i
            while i < len(lines) and lines[i].startswith("#'"):
                i += 1
            tagged = start > 0 and bool(TAG.match(lines[start - 1]))
            yield start + 1, tagged, TEXT in " ".join(x[2:].strip() for x in lines[start:i])
        else:
            if TAG.match(lines[i]) and not (i + 1 < len(lines) and lines[i + 1].startswith("#'")):
                yield i + 1, True, False
            i += 1


def python_blocks(lines):
    """Yield (line number, tagged, says so) for each documentable thing, and for each stray tag."""
    used = set()
    for node in ast.walk(ast.parse("\n".join(lines))):
        doc = ast.get_docstring(node) if isinstance(node, DOCUMENTED) else None
        if isinstance(node, ast.Module):
            if doc is None:
                continue
            first = node.body[0].lineno
        elif isinstance(node, DOCUMENTED):
            first = min([node.lineno, *(d.lineno for d in node.decorator_list)])
        else:
            continue
        tagged = first > 1 and bool(TAG.match(lines[first - 2]))
        if tagged:
            used.add(first - 1)
        yield first, tagged, TEXT in " ".join((doc or "").split())
    for number, line in enumerate(lines, 1):
        if TAG.match(line) and number not in used:
            yield number, True, False


def main(root):
    """Check every R and Python source file under root; return the exit status."""
    waiting, problems = 0, 0
    files = [(p, r_blocks) for p in sorted(root.glob("R/*.R"))]
    files += [(p, python_blocks) for p in sorted(root.glob("python/src/**/*.py"))]
    for path, blocks in files:
        for number, tagged, says_so in blocks(path.read_text(encoding="utf-8").splitlines()):
            waiting += tagged and says_so
            if tagged != says_so:
                missing = f'the description lacks "{TEXT}"' if tagged else "there is no FIXME_AI tag"
                print(f"check-ai-flags: {path.relative_to(root)}:{number}: {missing}")
                problems += 1
    print(f"check-ai-flags: {waiting} AI-written description(s) awaiting review")
    pages = [p for p in (root / "README.md", root / "python/README.md", *root.glob("vignettes/*.Rmd")) if p.exists()]
    texts = [page.read_text(encoding="utf-8") for page in pages]
    print(f"check-ai-flags: {sum(TEXT in text for text in texts)} AI-written page(s) awaiting review")
    print(f"check-ai-flags: {sum(text.count(UNWRITTEN) for text in texts)} section(s) to be written")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()))
