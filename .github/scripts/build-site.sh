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
trap 'rm -rf docs-python' EXIT
Rscript -e 'pkgdown::build_site(preview = FALSE)'
wait "$python"
mv docs-python docs/python
for page in index.html articles/NeuralNe.html reference/estimate_ne.html python/index.html python/neuralne.html; do
  [[ -s "docs/$page" ]] || { echo "build-site: docs/$page is missing"; exit 1; }
done
echo "build-site: open docs/index.html"
