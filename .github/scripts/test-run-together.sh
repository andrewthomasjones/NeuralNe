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
said="$(TOGETHER_LIMIT=2 "$run" quick "echo fine" stuck "echo begun; sleep 5; touch '$folder/late'" 2>&1)" && fail "a stuck command was not a failure"
[[ "$said" == *fine*begun*"stopped after 2 s"*"Failed: stuck"* && "$said" != *"Failed: quick"* ]] ||
  fail "what a stuck command printed is lost: $said"
sleep 5
[[ ! -e "$folder/late" ]] || fail "a stuck command goes on after it is stopped"
TOGETHER_LIMIT=soon "$run" one "exit 3" >/dev/null 2>&1 && fail "it accepts a limit that is not a number"
for wrong in 0 1 3; do
  arguments=(one "echo fine" two)
  "$run" ${arguments[@]+"${arguments[@]:0:wrong}"} >/dev/null 2>&1 && fail "it accepts $wrong arguments"
done
echo "test-run-together: passed"
