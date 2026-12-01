#!/usr/bin/env bash
# Identify which /dev/ttyACM* belongs to which arm: unplug when prompted.
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"
exec lerobot-find-port "$@"
