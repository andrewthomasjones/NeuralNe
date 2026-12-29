#!/usr/bin/env bash
# Block secrets and large files from being committed (pre-commit hook and CI).
#
# Usage: .github/scripts/check-secrets.sh [--staged | FILE...]
#   --staged  the files staged for commit (the pre-commit hook)
#   FILE...   the given files
#   (none)    every tracked file (CI)
# Checks: credential-looking file names; secret-looking text (tokens, private keys; the line is
# never echoed); files over SECRETS_MAX_BYTES (default 5 MB). A deliberate false positive is
# allowed by putting `secrets: allow` on that line.
set -uo pipefail
cd "$(git rev-parse --show-toplevel)" || exit 1
max_bytes="${SECRETS_MAX_BYTES:-5000000}"
self=".github/scripts/check-secrets.sh"

staged=""
# core.quotepath=off: non-ASCII paths come through as they are, not quoted and escaped.
if [[ "${1:-}" == "--staged" ]]; then
  staged=1
  files="$(git -c core.quotepath=off diff --cached --name-only --diff-filter=ACMR)"
elif (( $# > 0 )); then
  files="$(printf '%s\n' "$@")"
else
  files="$(git -c core.quotepath=off ls-files)"
fi

# File names that must never be committed (.env.example and similar templates are fine).
path_re='(^|/)(\.env(\.[^/]+)?|\.netrc|\.pypirc|\.npmrc|credentials(\.json)?|client_secret[^/]*\.json|application_default_credentials\.json|kaggle\.json|id_(rsa|dsa|ecdsa|ed25519))$|(^|/)\.secrets/|\.(pem|p12|pfx|keystore|jks)$'
path_ok='(^|/)\.env\.(example|sample|template)$'
# Common token formats: GitHub, Anthropic, OpenAI-style, AWS, Google, Slack, Hugging Face,
# private key blocks, Google service-account keys.
content_re='gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}|sk-ant-[A-Za-z0-9_-]{20,}|sk-(proj-)?[A-Za-z0-9]{32,}|(AKIA|ASIA)[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{35}|xox[baprs]-[A-Za-z0-9-]{10,}|hf_[A-Za-z0-9]{30,}|-----BEGIN [A-Z ]*PRIVATE KEY-----|"type"[[:space:]]*:[[:space:]]*"service_account"'

found=0
while IFS= read -r f; do
  [[ -z "$f" || "$f" == "$self" ]] && continue
  if grep -qE "$path_re" <<<"$f" && ! grep -qE "$path_ok" <<<"$f"; then
    echo "check-secrets: $f: credential-looking file name" >&2
    found=1
  fi
  # With --staged, check what will be committed (the index), not the working copy.
  if [[ -n "$staged" ]]; then
    size="$(git cat-file -s ":$f" 2>/dev/null)" || continue
    read_file() { git show ":$f"; }
  else
    [[ -f "$f" ]] || continue
    size="$(wc -c <"$f" | tr -d ' ')"
    read_file() { cat -- "$f"; }
  fi
  if (( size > max_bytes )); then
    echo "check-secrets: $f: $size bytes (over $max_bytes); keep large files out of git (or raise SECRETS_MAX_BYTES deliberately)" >&2
    found=1
    continue
  fi
  # -I skips binary content. Only line numbers are printed, never the matching text.
  lines="$(read_file 2>/dev/null | grep -nIE "$content_re" | grep -v 'secrets: allow' | cut -d: -f1 | tr '\n' ' ')"
  if [[ -n "$lines" ]]; then
    echo "check-secrets: $f: secret-looking text on line(s) ${lines% }" >&2
    found=1
  fi
done <<<"$files"

if (( found )); then
  echo "check-secrets: refused. Remove the secret or file (or mark a deliberate false positive with 'secrets: allow')." >&2
fi
exit "$found"
