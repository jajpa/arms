#!/usr/bin/env bash
# Flash follower IDs 1..6. One motor on the bus per prompt.
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"
PORT="${1:-/dev/ttyACM0}"
ARM_ID="${ARM_ID:-follower}"
exec lerobot-setup-motors \
  --robot.type=so101_follower \
  --robot.port="$PORT" \
  --robot.id="$ARM_ID" \
  --robot.calibration_dir="$ARMS_ROOT/config/calibration"
