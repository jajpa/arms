#!/usr/bin/env bash
# Leader drives follower. Both arms must be calibrated.
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"
ROBOT_PORT="${1:-/dev/ttyACM0}"
TELEOP_PORT="${2:-/dev/ttyACM1}"
exec lerobot-teleoperate \
  --robot.type=so101_follower \
  --robot.port="$ROBOT_PORT" \
  --robot.id="${FOLLOWER_ID:-follower}" \
  --robot.calibration_dir="$ARMS_ROOT/config/calibration" \
  --teleop.type=so101_leader \
  --teleop.port="$TELEOP_PORT" \
  --teleop.id="${LEADER_ID:-leader}" \
  --teleop.calibration_dir="$ARMS_ROOT/config/calibration"
