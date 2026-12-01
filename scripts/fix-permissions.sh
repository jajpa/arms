#!/usr/bin/env bash
# Grant this user access to the servo board's serial port. Needs sudo; takes
# effect after a full re-login (new session, not just a new shell).
set -euo pipefail

if id -nG | grep -qw dialout; then
  echo "already in dialout"
else
  sudo usermod -aG dialout "$USER"
  echo "added $USER to dialout — log out and back in for it to apply"
fi

echo
echo "per-session alternative instead of re-login:"
echo "  sudo chmod 666 /dev/ttyACM0 /dev/ttyACM1"
echo
echo "verify after re-login: id -nG | grep -o dialout"
