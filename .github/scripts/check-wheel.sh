#!/usr/bin/env bash
# Build the Python package as it would be published, check it, and use it from a fresh environment.
# The tests run from the source folder with locked dependencies, so they can't show a file missing
# from the wheel, a description PyPI would refuse, or a dependency's newer release that breaks us.
# Usage: check-wheel.sh <folder to work in> [<folder with a package already built>]
# The first folder must not exist yet.
set -euo pipefail

work="${1:?usage: check-wheel.sh <folder to work in> [<folder with a package already built>]}"
[[ ! -e "$work" ]] || { echo "check-wheel: $work already exists" >&2; exit 2; }
mkdir -p "$work"
work="$(cd "$work" && pwd)"
[[ -z "${2:-}" ]] || cp -R "$2" "$work/dist"
cd "$(dirname "$0")/../../python"

[[ -n "${2:-}" ]] || uv build --out-dir "$work/dist"
uv run --frozen --only-group release twine check --strict "$work"/dist/*

# From another folder, as uv would otherwise use this project's settings, and Python its files.
cd "$work"
uv venv --python "${UV_PYTHON:->=3.11}" fresh  # the CI job sets UV_PYTHON
bin="fresh/bin"
[[ -d "$bin" ]] || bin="fresh/Scripts"
# The newest dependencies that a user would get: releases less than a week old are left out.
uv pip install --python "$bin/python" --exclude-newer "7 days" --torch-backend cpu dist/*.whl

"$bin/neuralne" --version
"$bin/neuralne" simulate small.gen --ne 100 --sample-size 10 --n-loci 40
"$bin/neuralne" estimate small.gen --network small --max-steps 200 --cache-dir cache | tee estimate.tsv
[[ "$(wc -l < estimate.tsv)" -eq 2 ]] || { echo "check-wheel: expected one estimate" >&2; exit 1; }
echo "check-wheel: the package builds, installs and estimates"
