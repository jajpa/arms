#!/usr/bin/env bash
# Calibrate the leader arm (motors must already have IDs).
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"
PORT="${1:-/dev/ttyACM1}"
ARM_ID="${ARM_ID:-leader}"
exec lerobot-calibrate \
  --teleop.type=so101_leader \
  --teleop.port="$PORT" \
  --teleop.id="$ARM_ID" \
  --teleop.calibration_dir="$ARMS_ROOT/config/calibration"
