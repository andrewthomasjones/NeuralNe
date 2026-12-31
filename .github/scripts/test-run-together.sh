#!/usr/bin/env bash
# Tests of run-together.sh.
set -euo pipefail
run="$(dirname "$0")/run-together.sh"
fail() { echo "test-run-together: $1"; exit 1; }
folder="$(mktemp -d)"
trap 'rm -rf "$folder"' EXIT
# Each waits for the other, so one after the other would never end.
meet() { echo "touch '$folder/$1'; for i in {1..100}; do [[ -e '$folder/$2' ]] && exit 0; sleep 0.1; done; exit 1"; }
"$run" one "$(meet a b)" two "$(meet b a)" >/dev/null || fail "the commands do not run at the same time"
said="$("$run" good "echo fine" bad "echo wrong >&2; exit 3" last "echo end")" && fail "a failure was not passed on"
[[ "$said" == *"Failed: bad"* && "$said" != *"Failed: good"* ]] || fail "it does not say which failed: $said"
[[ "$said" == *fine*wrong*end* ]] || fail "what the commands print is lost or out of order: $said"
echo "test-run-together: passed"
