#!/usr/bin/env bash
# Calibrate the follower arm (motors must already have IDs).
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"
PORT="${1:-/dev/ttyACM0}"
ARM_ID="${ARM_ID:-follower}"
exec lerobot-calibrate \
  --robot.type=so101_follower \
  --robot.port="$PORT" \
  --robot.id="$ARM_ID" \
  --robot.calibration_dir="$ARMS_ROOT/config/calibration"
