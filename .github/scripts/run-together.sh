#!/usr/bin/env bash
# Run commands at the same time, then show what each printed, one after the other.
# Usage: .github/scripts/run-together.sh NAME COMMAND [NAME COMMAND ...]
# Fails if any of them did, after all have ended, and says which.
# A command still running after TOGETHER_LIMIT seconds (20 minutes) is stopped and fails: were the
# job to run out of time instead, nothing of what the commands printed would be shown.
set -uo pipefail
(($# >= 2 && $# % 2 == 0)) || { echo "usage: run-together.sh NAME COMMAND [NAME COMMAND ...]" >&2; exit 2; }
limit="${TOGETHER_LIMIT:-1200}"
[[ "$limit" =~ ^[0-9]+$ ]] || { echo "TOGETHER_LIMIT is not a number of seconds: $limit" >&2; exit 2; }
set -m  # each command in a process group of its own, so that all it started is stopped with it
logs="$(mktemp -d)"
unfinished() { jobs -pr; jobs -ps; }  # a command that asks for the terminal is suspended, not ended
finish() {
  for group in $(unfinished); do kill -KILL -- "-$group" 2>/dev/null; done
  rm -rf "$logs"
}
trap finish EXIT
# The commands are not in this script's group, so interrupting it does not reach them by itself.
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
names=() pids=()
while (($# > 0)); do
  (SECONDS=0; bash -c "$2" </dev/null; status=$?; echo "($SECONDS s)"; exit "$status") >>"$logs/${#names[@]}" 2>&1 &
  pids+=($!) names+=("$1")
  shift 2
done
set +m  # what follows stays in this script's group, or Ctrl-C would stop only the sleep
SECONDS=0
while [[ -n "$(unfinished)" ]] && ((SECONDS < limit)); do sleep 1; done
for i in "${!pids[@]}"; do
  kill -KILL -- "-${pids[i]}" 2>/dev/null && echo "(stopped after $limit s)" >>"$logs/$i"
done
failed=()
for i in "${!names[@]}"; do
  wait "${pids[i]}" 2>/dev/null || failed+=("${names[i]}")
  echo "::group::${names[i]}"
  cat "$logs/$i"
  echo "::endgroup::"
done
((${#failed[@]} == 0)) || { printf '::error::Failed: %s\n' "${failed[@]}"; exit 1; }
