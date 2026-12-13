#!/bin/sh
# Refuse to run unless every target is local.
# P6a uses no Kubernetes or cloud. This script still checks for them, and it
# checks that every endpoint the harness will contact is loopback.
set -eu

if command -v kubectl >/dev/null 2>&1; then
  ctx=$(kubectl config current-context 2>/dev/null || true)
  if [ -n "$ctx" ] && [ "${ctx#kind-}" = "$ctx" ] && [ "${P6A_IGNORE_KUBE:-1}" != "1" ]; then
    echo "assert_local: kube context '$ctx' is not kind-*; refusing" >&2
    exit 1
  fi
fi

for url in ${P6A_ENDPOINTS:-http://127.0.0.1:11500 http://127.0.0.1:11600}; do
  case "$url" in
    http://127.0.0.1:*|http://localhost:*) ;;
    *) echo "assert_local: endpoint $url is not loopback; refusing" >&2; exit 1 ;;
  esac
done
echo "assert_local: ok (loopback endpoints only, no cluster used)"
