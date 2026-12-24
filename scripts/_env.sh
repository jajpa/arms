#!/usr/bin/env bash
# Shared setup for all scripts: locate the repo and activate its venv.
set -euo pipefail

ARMS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="$ARMS_ROOT/.venv"

if [[ ! -x "$VENV/bin/python" ]]; then
  echo "error: no venv at $VENV — run: uv venv --python 3.12 && uv pip install 'lerobot[feetech]'" >&2
  exit 1
fi

# shellcheck disable=SC1091
source "$VENV/bin/activate"

# Every Python in this venv, lerobot-* commands included, reaches the motors
# through the motor guard.
if ! compgen -G "$VENV/lib/python*/site-packages/motor_guard.pth" >/dev/null; then
  (cd "$ARMS_ROOT" && python -m motor_guard install) >&2
fi

export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-$HOME/.cache/huggingface/lerobot}"
