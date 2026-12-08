#!/bin/sh
# Gateway wrapper (GATEWAY-PLAN D5): LiteLLM has no *_FILE secret convention, so this script
# applies Docker's for the names listed in GATEWAY_FILE_ENV: when NAME_FILE is set it exports
# NAME with that file's content (trailing CR and LF removed), then it execs the image's own
# entrypoint (the first argument) with the rest. Compose therefore carries only *_FILE pointers
# and `docker inspect` shows no secret value; the values exist in the Gateway process only.
# Only the listed names are resolved: the image sets unrelated *_FILE variables (SSL_CERT_FILE)
# that must stay as they are.
#
# Fails closed with a message that names variables, never values:
# - NAME and NAME_FILE both set (ambiguous source);
# - NAME_FILE points at a missing or unreadable file, or at an empty file when NAME is required;
# - a name listed in GATEWAY_REQUIRED_ENV is unset or empty after resolution;
# - GATEWAY_REQUIRED_ENV or GATEWAY_FILE_ENV is unset (they are the contract with config.yaml).
set -efu # -f: the unquoted name lists below must never glob

cr="$(printf '\r')"
nl='
'

fail() {
  printf 'gateway-entrypoint: %s\n' "$1" >&2
  exit 64
}

[ "$#" -ge 1 ] || fail "usage: entrypoint.sh <image entrypoint> [args...]"
[ -n "${GATEWAY_REQUIRED_ENV:-}" ] || fail "GATEWAY_REQUIRED_ENV is not set"
[ -n "${GATEWAY_FILE_ENV:-}" ] || fail "GATEWAY_FILE_ENV is not set"

is_required() {
  for wanted in $GATEWAY_REQUIRED_ENV; do
    [ "$wanted" = "$1" ] && return 0
  done
  return 1
}

for name in $GATEWAY_FILE_ENV; do
  case "$name" in
    *[!A-Za-z0-9_]* | [0-9]* | "") fail "GATEWAY_FILE_ENV holds an invalid name" ;;
  esac
  pointer="${name}_FILE"
  eval "path=\${$pointer:-}"
  [ -n "$path" ] || continue
  eval "current=\${$name:-}"
  [ -z "$current" ] || fail "$name and $pointer are both set; set one"
  [ -f "$path" ] && [ -r "$path" ] || fail "$pointer does not point at a readable file"
  value="$(cat "$path")"
  # Trailing CR/LF only, exactly like the bootstrap's secret reader (`rstrip("\r\n")`).
  while :; do
    case "$value" in
      *"$cr") value="${value%"$cr"}" ;;
      *"$nl") value="${value%"$nl"}" ;;
      *) break ;;
    esac
  done
  if [ -z "$value" ]; then
    if is_required "$name"; then
      fail "$pointer points at an empty file"
    fi
    continue
  fi
  export "$name=$value"
done

for wanted in $GATEWAY_REQUIRED_ENV; do
  case "$wanted" in
    *[!A-Za-z0-9_]* | [0-9]* | "") fail "GATEWAY_REQUIRED_ENV holds an invalid name" ;;
  esac
  eval "present=\${$wanted:-}"
  [ -n "$present" ] || fail "required variable $wanted is not set"
done

exec "$@"
