#!/usr/bin/env bash
# Run commands at the same time, then show what each printed, one after the other.
# Usage: .github/scripts/run-together.sh NAME COMMAND [NAME COMMAND ...]
# Fails if any of them did, after all have ended, and says which.
# A command still running after TOGETHER_LIMIT seconds (20 minutes) is stopped and fails: were the
# job to run out of time instead, nothing of what the commands printed would be shown.
set -uo pipefail
(($# >= 2 && $# % 2 == 0)) || { echo "usage: run-together.sh NAME COMMAND [NAME COMMAND ...]" >&2; exit 2; }
limit="${TOGETHER_LIMIT:-1200}"
logs="$(mktemp -d)"
trap 'rm -rf "$logs"' EXIT
names=() pids=()
while (($# > 0)); do
  (SECONDS=0; bash -c "$2"; status=$?; echo "($SECONDS s)"; exit "$status") >"$logs/${#names[@]}" 2>&1 &
  pids+=($!) names+=("$1")
  shift 2
done
SECONDS=0
while [[ -n "$(jobs -pr)" ]] && ((SECONDS < limit)); do sleep 1; done
for i in "${!pids[@]}"; do
  kill "${pids[i]}" 2>/dev/null && echo "(stopped after $limit s)" >>"$logs/$i"
done
failed=()
for i in "${!names[@]}"; do
  wait "${pids[i]}" 2>/dev/null || failed+=("${names[i]}")
  echo "::group::${names[i]}"
  cat "$logs/$i"
  echo "::endgroup::"
done
((${#failed[@]} == 0)) || { printf '::error::Failed: %s\n' "${failed[@]}"; exit 1; }
