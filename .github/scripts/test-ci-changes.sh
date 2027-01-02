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
check "r=true python=true" python/src/neuralne/codes.py
check "r=false python=true" python/src/neuralne/codes.py.txt python/tests/api.py
check "r=false python=true" python/src/é.py
check "r=false python=false" é.md
check "r=false python=true" python/src/a.py README.md
check "r=true python=true" DESCRIPTION README.md
check "r=true python=false" man/DESCRIPTION.Rd
check "r=true python=true" inst/extdata/model/meta.json
check "r=true python=false" inst/CITATION
check "r=true python=true" .github/workflows/ci.yml
check "r=true python=true" .github/scripts/x.sh README.md
check "r=false python=false" README.md
check "r=false python=false" README.md README.Rmd
[[ "$(halves "")" == "r=true python=true " ]] || { echo "FAIL: no base should run both halves"; failed=1; }

# A docs-only push after a run on the push before it: the code steps are skipped only if GitHub
# (here a stand-in for curl) says that run passed.
mkdir "$tmp/bin"
cat >"$tmp/bin/curl" <<'EOF'
#!/bin/sh
printf "%s" "$FAKE_RUNS"
EOF
chmod +x "$tmp/bin/curl"
printf 'bin/\n' >>.git/info/exclude
echo x >>R/a.R && git add -A && git commit -q -m code
echo x >>README.md && git add -A && git commit -q -m docs
after_run() {
  local want="$1" runs="$2" got
  got="$(PATH="$tmp/bin:$PATH" FAKE_RUNS="$runs" GH_TOKEN=x GITHUB_REPOSITORY=o/r GITHUB_RUN_ID=9 \
    GITHUB_WORKFLOW_REF=o/r/.github/workflows/ci.yml@main CI_LAST_PUSH="$(git rev-parse HEAD~1)" \
    CI_PR_HEAD=HEAD "$script" HEAD~2 | grep '^tests=')"
  [[ "$got" == "tests=$want" ]] || { echo "FAIL: after $runs: expected tests=$want, got $got"; failed=1; }
}
run_that() { printf '{"workflow_runs":[{"id":%s,"path":"%s","conclusion":"%s","created_at":"2099-01-01T00:00:00Z"}]}' "$1" "$2" "$3"; }
ci=.github/workflows/ci.yml
after_run false "$(run_that 1 "$ci" success)"
after_run true "$(run_that 1 "$ci" failure)"
after_run true "$(run_that 1 "$ci" cancelled)"
after_run true "$(run_that 9 "$ci" success)"  # this run itself
after_run true "$(run_that 1 .github/workflows/other.yml success)"
after_run true '{"workflow_runs":[]}'
after_run true ''
[[ "$failed" == 0 ]] && echo "ci-changes: all checks passed"
exit "$failed"
