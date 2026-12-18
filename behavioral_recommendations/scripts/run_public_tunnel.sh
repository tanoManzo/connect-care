#!/usr/bin/env bash
set -euo pipefail

if ! command -v npx >/dev/null; then
  echo "npx is required to run the public tunnel" >&2
  exit 1
fi

args=(--port "${GRADIO_SERVER_PORT:-7863}" --local-host 127.0.0.1)
if [[ -n "${TUNNEL_SUBDOMAIN:-}" ]]; then
  args+=(--subdomain "$TUNNEL_SUBDOMAIN")
fi

while true; do
  if npx --yes localtunnel@2.0.2 "${args[@]}"; then
    status=0
  else
    status=$?
  fi
  echo "localtunnel exited with status $status; retrying in 45 seconds" >&2
  sleep 45
done
