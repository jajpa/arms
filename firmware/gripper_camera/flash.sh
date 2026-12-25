#!/usr/bin/env bash
# Build the gripper camera firmware and flash it when the board is replugged.
# Only Espressif's own USB id is flashed, never the servo adapter.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

rm -f sdkconfig   # an existing one hides changes to sdkconfig.defaults
docker run --rm -v "$PWD":/project -w /project -u "$(id -u):$(id -g)" \
  -e HOME=/tmp -e IDF_COMPONENT_CACHE_PATH=/tmp/cc espressif/idf:v5.3.2 idf.py build
uvx esptool version >/dev/null   # download it now: the port is only there for 2 s

find_port() { compgen -G '/dev/serial/by-id/usb-Espressif_USB_JTAG_serial_debug_unit_*' | head -1; }

echo "Unplug the camera board and plug it in again (waiting 10 minutes)..."
deadline=$((SECONDS + 600))
until port=$(find_port) && [ -w "$port" ]; do
  if [ "$SECONDS" -ge "$deadline" ]; then
    echo "error: the board did not appear. Hold BOOT while plugging it in." >&2
    exit 1
  fi
  sleep 0.05
done
cd build
exec uvx esptool --chip esp32s3 --port "$port" write-flash @flash_args
