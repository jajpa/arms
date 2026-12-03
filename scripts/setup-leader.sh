#!/usr/bin/env bash
# Flash leader IDs 1..6. Motor gear ratios differ per joint — fit first.
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"
PORT="${1:-/dev/ttyACM1}"
ARM_ID="${ARM_ID:-leader}"
exec lerobot-setup-motors \
  --teleop.type=so101_leader \
  --teleop.port="$PORT" \
  --teleop.id="$ARM_ID" \
  --teleop.calibration_dir="$ARMS_ROOT/config/calibration"
