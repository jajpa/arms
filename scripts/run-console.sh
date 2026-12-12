#!/usr/bin/env bash
# Start the six-joint web console with the repository venv and serial access.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Re-exec inside the dialout group when the login session does not have it but
# the account is a member (e.g. after usermod without logging out).
if ! id -nG | grep -qw dialout; then
  if getent group dialout | cut -d: -f4 | tr ',' '\n' | grep -qx "${USER:-$(id -un)}"; then
    exec sg dialout -c "exec $(printf '%q' "$ROOT/scripts/run-console.sh")"
  fi
  echo "error: ${USER:-$(id -un)} is not in the dialout group." >&2
  echo "Run scripts/fix-permissions.sh, then log out and back in." >&2
  exit 1
fi

# shellcheck disable=SC1091
source scripts/_env.sh

if command -v curl >/dev/null 2>&1 &&
   curl -fsS --max-time 1 http://127.0.0.1:8765/api/state >/dev/null 2>&1; then
  echo "Web console is already running: http://127.0.0.1:8765"
  exit 0
fi

echo "Starting web console: http://127.0.0.1:8765"
exec python scripts/arm_webapp.py
