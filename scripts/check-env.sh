#!/usr/bin/env bash
# Sanity check the environment before touching hardware.
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"

echo "venv:    $VIRTUAL_ENV"
echo "python:  $(python -V 2>&1)"
python - <<'PY'
import importlib.metadata as m
for pkg in ("lerobot", "rustypot", "pyserial", "torch"):
    try:
        print(f"{pkg:18} {m.version(pkg)}")
    except m.PackageNotFoundError:
        print(f"{pkg:18} MISSING")
PY

echo
echo "serial ports:"
ls -l /dev/ttyACM* /dev/ttyUSB* 2>/dev/null || echo "  none (board not connected?)"
ls -l /dev/serial/by-id/ 2>/dev/null || true

echo
if id -nG | grep -qw dialout; then
  echo "dialout: member"
else
  echo "dialout: NOT a member — run: scripts/fix-permissions.sh then re-login"
fi

echo
echo "repo config:      $ARMS_ROOT/config/arm.json"
echo "repo calibration: $ARMS_ROOT/config/calibration"
find "$ARMS_ROOT/config/calibration" -name '*.json' -printf '  %p\n' 2>/dev/null || true
echo "HF cache calibration: $HF_LEROBOT_HOME/calibration"
find "$HF_LEROBOT_HOME/calibration" -name '*.json' -printf '  %p\n' 2>/dev/null || true
