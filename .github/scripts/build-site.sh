#!/usr/bin/env bash
# Build the website in docs/: the R package's pages with pkgdown, and the Python package's, from its
# docstrings, with pdoc in docs/python/. Fails if a page can't be built, a help page is missing from
# _pkgdown.yml, or a link between the two halves leads nowhere.
# Usage: .github/scripts/build-site.sh   (from anywhere in the repository; needs pandoc and uv)
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
rm -rf docs docs-python
(cd python && uv run --frozen --group docs python ../.github/scripts/python-docs.py ../docs-python) &
python=$!
# pkgdown makes a page of every Markdown file in the top folder, and has no list of files to leave out:
# so it gets a copy without AGENTS.md, which is for people working on the code.
copy=.cache/site-source
trap 'rm -rf docs-python "$copy"' EXIT
rm -rf "$copy" && mkdir -p "$copy"
git ls-files -z --cached --others --exclude-standard -- . ':!AGENTS.md' ':!paper' ':!python' \
  | tar --null -cf - -T - | tar -xf - -C "$copy"
Rscript -e 'pkgdown::build_site(commandArgs(TRUE), preview = FALSE)' "$copy"
mv "$copy/docs" docs
wait "$python"
mv docs-python docs/python
for page in index.html articles/NeuralNe.html reference/estimate_ne.html python/index.html python/neuralne.html; do
  [[ -s "docs/$page" ]] || { echo "build-site: docs/$page is missing"; exit 1; }
done
if [[ -e docs/AGENTS.html ]]; then echo "build-site: AGENTS.md is on the website"; exit 1; fi
echo "build-site: open docs/index.html"
