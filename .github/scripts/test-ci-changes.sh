#!/usr/bin/env bash
# Tests which half's steps ci-changes.sh asks for (its r= and python= outputs), in a throwaway repo.
set -uo pipefail
script="$(cd "$(dirname "$0")" && pwd)/ci-changes.sh"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
cd "$tmp" || exit 1
unset GITHUB_OUTPUT CI_LAST_PUSH
git init -q -b main .
git config user.name t
git config user.email t@example.invalid
git commit -q --allow-empty -m base || exit 1
failed=0
halves() { "$script" "$1" | grep -E '^(r|python)=' | tr '\n' ' '; }
check() {
  local want="$1" got f
  shift
  for f in "$@"; do
    mkdir -p "$(dirname "$f")"
    echo x >>"$f"
  done
  git add -A && git commit -q -m change
  got="$(halves HEAD~1)"
  [[ "$got" == "$want " ]] || { echo "FAIL: $*: expected $want, got $got"; failed=1; }
}
check "r=true python=false" R/a.R
check "r=false python=true" python/src/a.py
check "r=true python=true" R/a.R python/src/a.py
check "r=false python=true" python/src/é.py
check "r=false python=false" é.md
check "r=false python=true" python/src/a.py README.md
check "r=true python=false" DESCRIPTION README.md
check "r=true python=true" .github/workflows/ci.yml
check "r=true python=true" .github/scripts/x.sh README.md
check "r=false python=false" README.md
[[ "$(halves "")" == "r=true python=true " ]] || { echo "FAIL: no base should run both halves"; failed=1; }
[[ "$failed" == 0 ]] && echo "ci-changes: all checks passed"
exit "$failed"
