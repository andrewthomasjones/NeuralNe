#!/usr/bin/env bash
# Which CI steps a change needs (used by .github/workflows/ci.yml).
# Usage: .github/scripts/ci-changes.sh BASE [HEAD]
# Prints code=true|false (appended to $GITHUB_OUTPUT when set): false when only documentation
# changed (the repo checks, secrets and docs, still run).
# Also todo=true|false: whether TODO.md changed (the queue gate: a code change updates the queue).
# An empty or all-zero BASE (scheduled or manual runs, a new branch) or a diff that can't be
# computed runs everything; so does any change to CI itself.
# Also tests=true|false: whether the code steps run. They follow `code`, except that nothing is
# repeated when the code is what a passed run already tested: a push to an open PR that changes
# only documentation since the last push, or a label change (which re-runs the queue gate) on a
# head that passed. ci.yml sets CI_LAST_PUSH (the commit that run was on: the synchronize event's
# `before`, or the head for a label change) and CI_PR_HEAD, and GH_TOKEN to ask GitHub how and
# when that run ended (or CI_LAST_RUN and CI_LAST_RUN_AT give the answer; a run in which only the
# "Queue updated" step failed counts as passed). BASE must not have gained code since that run
# started either: it tested the merge with BASE as it was then (judged by commit dates, so a merge
# into BASE in the seconds around that start can be missed; the weekly run is the net). On any
# doubt (a force push, a failed or missing run, no answer) the code steps run. `code` and `todo` always describe the whole diff
# from BASE: the queue gate reads them.
# Also r=true|false and python=true|false: which half's steps run, when `tests` is true. Files
# under python/ are the Python package; CI itself counts as both; all other code is the R package.
set -euo pipefail
base="${1:-}"
head="${2:-HEAD}"
# Documentation: Markdown. (The process files, agent settings and review reports are not in this
# repository.) If the project runs README snippets in its tests, add (^|/)README\.md$ to CODE_RE
# so README changes run them.
DOCS_RE='(\.md$)'
CODE_RE='^(\.github/)'
code=true
todo=false
# Whether the paths on stdin are all documentation (and there is at least one).
docs_only() {
  local files; files="$(cat)"
  [[ -n "$files" ]] && ! grep -Eq "$CODE_RE" <<<"$files" && ! grep -Evq "$DOCS_RE" <<<"$files"
}
api() {
  curl -fsS --max-time 20 -H "Authorization: Bearer $GH_TOKEN" -H "Accept: application/vnd.github+json" \
    "${GITHUB_API_URL:-https://api.github.com}/repos/$GITHUB_REPOSITORY/actions/$1" 2>/dev/null
}
# How this workflow's newest finished pull_request run on commit $1 ended, and when it started:
# "conclusion time" ("" when there is none or it can't be asked). Runs that tested nothing
# (skipped for a draft, cancelled, still going, this run) are passed over. A run in which only the queue gate failed counts as passed: its code steps
# did, and the gate is judged again by this run.
last_run() {
  [[ -n "${GH_TOKEN:-}" && -n "${GITHUB_REPOSITORY:-}" ]] || return 0
  local run id ended at wf
  wf="${GITHUB_WORKFLOW_REF:-}"; wf="${wf#*/*/}"; wf="${wf%%@*}"  # .github/workflows/<file>
  run="$(api "runs?head_sha=$1&event=pull_request&per_page=100" |
    jq -r --arg wf "$wf" --arg id "${GITHUB_RUN_ID:-}" \
      '[.workflow_runs[] | select(.path == $wf and (.id | tostring) != $id and (.conclusion == "success" or .conclusion == "failure"))][0]
       | select(. != null) | "\(.id) \(.conclusion) \(.created_at)"' 2>/dev/null)" || return 0
  read -r id ended at <<<"$run" || return 0
  if [[ "$ended" == failure && "$id" =~ ^[0-9]+$ ]] && api "runs/$id/jobs?per_page=100" |
    jq -e '([.jobs[] | select(.conclusion != "success" and .conclusion != "skipped")] | length == 1) and
      ([.jobs[].steps[]? | select(.conclusion != "success" and .conclusion != "skipped") | .name] == ["Queue updated"])' >/dev/null 2>&1; then
    ended=success
  fi
  [[ -n "$ended" ]] && echo "$ended $at"
  return 0
}
# Whether BASE has gained no code since time $1 (first-parent commits are the merges into it).
base_unmoved() {
  local was moved
  [[ "$1" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}T ]] || return 1
  was="$(git rev-list -1 --first-parent --before="$1" "$base" 2>/dev/null)" && [[ -n "$was" ]] || return 1
  moved="$(git diff --no-renames --name-only "$was" "$base" 2>/dev/null)" || return 1
  [[ -z "$moved" ]] || docs_only <<<"$moved"
}
# --no-renames lists both sides of a rename, so moving code to a doc name still counts as code.
if [[ -n "$base" && ! "$base" =~ ^0+$ ]] && files="$(git diff --no-renames --name-only "$base" "$head" 2>/dev/null)"; then
  docs_only <<<"$files" && code=false
  grep -qxF TODO.md <<<"$files" && todo=true
else
  todo=unknown
fi
tests="$code"
r=true
python=true
if [[ "$code" == true && "$todo" != unknown ]]; then
  changed="$(grep -E "$CODE_RE" <<<"$files" || grep -Ev "$DOCS_RE" <<<"$files")"
  if ! grep -Eq "$CODE_RE" <<<"$changed"; then
    grep -Evq '^python/' <<<"$changed" || r=false
    grep -Eq '^python/' <<<"$changed" || python=false
  fi
fi
last="${CI_LAST_PUSH:-}"
if [[ "$code" == true && "$todo" != unknown && "$last" =~ ^[0-9a-f]{40}$ && ! "$last" =~ ^0+$ && -n "${CI_PR_HEAD:-}" ]] &&
  since="$(git diff --no-renames --name-only "$last" "$CI_PR_HEAD" 2>/dev/null)" &&
  { [[ -z "$since" ]] || docs_only <<<"$since"; }; then
  read -r ended at <<<"${CI_LAST_RUN-$(last_run "$last")} ${CI_LAST_RUN_AT:-}" || true
  if [[ "$ended" != success ]]; then
    echo "No code changed since ${last:0:12}, but its run did not pass (${ended:-none found}): code steps run."
  elif ! base_unmoved "$at"; then
    echo "No code changed since ${last:0:12}, whose run passed, but $base has gained code since: code steps run."
  else
    tests=false
    echo "No code changed since ${last:0:12}, whose run passed: code steps not repeated."
  fi
fi
echo "code=$code"
echo "todo=$todo"
[[ "$tests" == true ]] || { r=false; python=false; }
echo "tests=$tests"
echo "r=$r"
echo "python=$python"
[[ -n "${GITHUB_OUTPUT:-}" ]] &&
  printf 'code=%s\ntodo=%s\ntests=%s\nr=%s\npython=%s\n' "$code" "$todo" "$tests" "$r" "$python" >>"$GITHUB_OUTPUT"
exit 0
