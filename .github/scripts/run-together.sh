#!/usr/bin/env bash
# Run commands at the same time, then show what each printed, one after the other.
# Usage: .github/scripts/run-together.sh NAME COMMAND [NAME COMMAND ...]
# Fails if any of them did, after all have ended, and says which.
set -uo pipefail
logs="$(mktemp -d)"
trap 'rm -rf "$logs"' EXIT
names=() pids=()
while (($# >= 2)); do
  (SECONDS=0; bash -c "$2"; status=$?; echo "($SECONDS s)"; exit "$status") >"$logs/${#names[@]}" 2>&1 &
  pids+=($!) names+=("$1")
  shift 2
done
failed=()
for i in "${!names[@]}"; do
  wait "${pids[i]}" || failed+=("${names[i]}")
  echo "::group::${names[i]}"
  cat "$logs/$i"
  echo "::endgroup::"
done
((${#failed[@]} == 0)) || { printf '::error::Failed: %s\n' "${failed[@]}"; exit 1; }
