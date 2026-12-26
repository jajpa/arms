# arms — SO-101 follower arm

Feetech STS3215 bus servos on an SO-101 follower arm, driven by
[LeRobot](https://huggingface.co/docs/lerobot/so101). This repository keeps the
machine-specific values in git so a clone carries the same port, arm id,
calibration, named poses, and safety thresholds.

Current build: one follower arm, 12 V STS3215 servos, USB servo-bus adapter.
Leader-arm scripts are included but optional.

## Repository layout

```text
motor_guard/                   # protection layer; the only code that opens the servo port
config/
  arm.json                     # port, arm id, contact guard, named poses
  motor_guard.json             # load, stall and temperature limits
  calibration/
    follower.json              # per-joint homing offsets and ranges
firmware/gripper_camera/       # USB webcam firmware for the camera on the gripper
scripts/
  _env.sh                      # venv + HF_LEROBOT_HOME
  arm_config.py                # shared loader for config/arm.json
  arm_webapp.py                # six-joint web console
  run-console.sh               # start the web console (venv + dialout)
  servo_webapp.py              # single-motor bench dashboard
  follower_cli.py              # terminal joint control
  recalibrate_joint.py         # re-record one joint's range
  setup-follower.sh            # flash motor IDs 1..6
  calibrate-follower.sh        # record calibration into config/
  teleoperate.sh               # leader → follower
  setup-leader.sh              # leader motor IDs (optional)
  calibrate-leader.sh          # leader calibration (optional)
  find-port.sh                 # identify /dev/ttyACM* by unplug
  check-env.sh                 # environment + config check
  fix-permissions.sh           # dialout group helper
requirements.txt               # lerobot[feetech]==0.7.0
requirements.lock
```

## Clone and install

```bash
git clone <repo> arms
cd arms
uv venv --python 3.12
uv pip install -r requirements.txt
source .venv/bin/activate
python -m motor_guard install    # route every motor access in this venv through the guard
scripts/check-env.sh
```

`scripts/check-env.sh` reports the installed packages, serial ports, `dialout`
membership, and the tracked calibration files.

## Configuration

### `config/arm.json`

| Key | Meaning |
|---|---|
| `port` | Stable `/dev/serial/by-id/...` path to the servo adapter |
| `arm_id` | Calibration file name, also the LeRobot robot id (`follower`) |
| `calibration_dir` | Repository calibration directory (`config/calibration`) |
| `signs` | Direction of each joint in the arm model used for reach and height checks |
| `safety.collision` | Contact guard thresholds (see below); currently disabled in the repo config |
| `presets` | Named poses: body degrees, gripper 0–100 |

### `config/calibration/follower.json`

Tracked in git. Each joint stores:

```json
"shoulder_pan": { "id": 1, "drive_mode": 0, "homing_offset": 402,
                  "range_min": 765, "range_max": 3497 }
```

`range_min`/`range_max` are raw encoder positions; the tools clamp commands to
them. The same values are written into each servo's EEPROM, but the JSON is the
portable copy used by this repository and by LeRobot when the calibration
directory is passed.

A clone restores these values for the same physical arm. A different arm, or
replaced motors, must be re-identified and re-calibrated; calibration is
physical to the motors and horn positions.

## Wiring and permissions

| Piece | Requirement |
|---|---|
| Controller board | Waveshare bus servo adapter, **both jumpers on B (USB)** |
| Power | DC jack for the servos; only the correct voltage for the motors |
| USB | USB-C to the host; USB alone cannot power the servos |
| 3-pin cable | Board → one motor at a time while flashing IDs |

Serial permissions (once):

```bash
scripts/fix-permissions.sh      # sudo usermod -aG dialout "$USER"
# log out and back in, then: id -nG | grep -o dialout
```

Per-session stopgap:

```bash
sudo chmod 666 /dev/ttyACM*
```

## 1. Find the port

```bash
scripts/find-port.sh
```

Unplug/replug when prompted. Linux ports are `/dev/ttyACM*` and can swap, so use
the `/dev/serial/by-id/...` path and put it in `config/arm.json`:

```json
"port": "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B91029764-if00"
```

## 2. Assign motor IDs (one motor at a time)

Motors ship at ID 1. Only one motor may be on the bus per prompt.

```bash
scripts/setup-follower.sh /dev/ttyACM0
```

Prompts run in reverse order:

```text
gripper(6) → wrist_roll(5) → wrist_flex(4) → elbow_flex(3) → shoulder_lift(2) → shoulder_pan(1)
```

Connect only the prompted motor, press Enter, and confirm
`'<joint>' motor id set to <n>`. Afterwards daisy-chain the arm and connect the
`shoulder_pan` / ID 1 motor to the board.

Leader arm (optional):

```bash
scripts/setup-leader.sh /dev/ttyACM1
```

## 3. Calibrate

```bash
scripts/calibrate-follower.sh /dev/serial/by-id/usb-1a86_USB_Single_Serial_5B91029764-if00
```

The script passes `--robot.calibration_dir="$ARMS_ROOT/config/calibration"`, so
the result is saved to **`config/calibration/follower.json`** (commit it).

Prompts:

1. Move every joint to the middle of its range; press Enter.
2. Move each recorded joint through its full mechanical range; press Enter.

`wrist_roll` is treated as a full-turn joint by LeRobot's standard calibration.
This repository currently records a real mechanical range for it instead
(`7..3769`, ±165.4°). To restore that ranged calibration, use
`scripts/recalibrate_joint.py --joint wrist_roll`; do not let the all-joint
calibration overwrite it unless you intend to.

If a calibration file already exists, `lerobot-calibrate` offers to write it to
the motors (Enter) or run a new calibration (`c`). Writing the file is how a
fresh set of motors receives the stored offsets and limits.

### Recalibrate one joint

```bash
scripts/recalibrate_joint.py --joint wrist_roll
```

It re-records that joint only, writes its offset/limits to the servo, and
updates `config/calibration/follower.json`. Back up the file first if needed.

### Find mechanical limits (stall test)

`scripts/limit_test.py` drives selected joints slowly toward both ends and stops
when the encoder no longer moves and the load rises. It backs off, never keeps
pushing, and writes a report to `config/calibration/limits_tested.json`.

```bash
newgrp dialout
scripts/limit_test.py --ids 5                 # one motor, report only
scripts/limit_test.py                         # all six
scripts/limit_test.py --selftest              # detection logic, no hardware
```

Pass `--apply` to update `range_min`/`range_max` in the calibration JSON (backup
kept). Run it only with the arm free to travel; an external contact looks like an
end.

### Sample a manual range (torque off)

`scripts/sample_limits.py` reads a joint while you move it by hand. It only
disables torque for that joint and never commands a position:

```bash
scripts/sample_limits.py --joint shoulder_lift --seconds 120
```

The report goes to `config/calibration/manual_limits.json`. Use it when a joint
cannot be driven into its stop safely.

### Calibrate a replaced joint

```bash
# drive it into both stops (slow, load-limited), home at the midpoint, write
scripts/calibrate_joint_motorized.py --joint wrist_roll --apply

# or move it by hand through the range for 45 s
scripts/calibrate_joint_manual.py --joint wrist_roll --seconds 45 --apply
```

Both write the servo limits and update `config/calibration/follower.json` with a
timestamped backup.

**Design rule:** keep `elbow_flex` near 0° (mid-range) before lowering
`shoulder_lift`. With the elbow at a limit the forearm jams against the arm or
table. The teleop no longer blocks shoulder-down commands; use the controller
page or **LB + Y** to center the elbow first. The limit test drives the elbow to
mid before probing the lift. The motorized method needs the joint free of
table/arm contact; the resulting range is only as large as the space available
in the current pose.

## 4. Web console

```bash
scripts/run-console.sh
```

The launcher activates `.venv`, joins `dialout` for the session when needed, and
refuses to start a second copy.

Open **http://127.0.0.1:8765**.

- **Live sliders**: dragging a slider moves that joint immediately (toggle off
  for target-only + `Go`).
- **Presets**: `Home`, `Extended`, `Reach Left/Right`, `Wave`,
  `Inspect`, `Gripper Open/Closed` from `config/arm.json`.
- **Servo health**: per-joint temperature, voltage, load, current, speed,
  torque, moving, decoded status bits.
- **Motor guard**: shows when the [motor guard](#motor-guard) cut a joint's
  torque, and why. **Clear safety** allows it again.
- **Partial mode**: if a joint is missing, the five responders still work and the
  missing joint is shown offline. **Reconnect** rescans the bus.
- **Vision tab**: describe a pick, press **Plan**, then **Set drop spot** and click the
  picture to choose where the object goes. The outline shows the space it will take;
  spots outside the yellow area (`drop_area_mm`) or over a marker are refused, also
  when the model chose them. Ask for the **left side**, **right side** or **middle** of the mat, as
  seen in the overhead picture, and the plan takes an allowed spot there, clear of other objects. "Left of
  the box" is not a side of the mat: then the model chooses the spot.
- **Far objects**: up to about 26 cm out the gripper points down. Farther out it
  leans 30° or 40° outwards, which the plan shows as "leaning". It picks up and sets down
  with the same lean, so the object stays level. A long object out there has
  to point away from the arm: one lying across it is refused, because one leaning fin would
  close far above the other. Moves that far out never run faster than normal speed. The whole
  object has to stay on the mat, 5 mm short of its far edge, or the camera cannot measure it.
- **Tall objects** (Vision tab): a round object taller than about 6 cm, such as a bottle, is
  gripped from the front instead of from above, as deep between the fins as it goes. The plan
  shows "front grip" and needs a drop spot
  near enough for the overhead camera to see its top (for a 16 cm bottle up to x = 245 mm).
  Jaws and camera allow objects up to about 40 mm wide and 18 cm tall. If the object leans in the
  grip, the arm holds it still and says so: press **Stop**, take hold of it, then open the gripper.
  While something tall stands on the mat, other picks are refused.
- **Memory**: live Vision runs do not start with less than 3 GB of memory free.
- **Gripper camera** (Vision tab): tick **Live** for the view from the
  [gripper camera](#gripper-camera). Plans use the overhead camera.
- **Side view** (Vision tab): tick **Live** for the Lenovo webcam beside the mat. It
  shows heights, and is never used for plans.
- **Hold / Release**: Hold energizes the arm where it is. Release goes Home, lowers
  the gripper to the table (`rest_pose` in `config/arm.json`) and then turns the
  torque off. If the arm cannot reach Home it keeps holding and says why.

Only one app can drive the arm at a time. Stop the console before moving it with
the CLI, calibration, or teleoperation in another terminal; reading
(`scripts/follower_cli.py state`, `python -m motor_guard status`) works any time.

`scripts/servo_webapp.py` is a separate single-motor bench dashboard (raw
position, telemetry, step/repeat/sine/ramp tests). It also uses port 8765, so run
it instead of the arm console.

## 5. Command-line control

```bash
scripts/follower_cli.py state
scripts/follower_cli.py move shoulder_pan=-20 elbow_flex=35 --duration 2
scripts/follower_cli.py home
scripts/follower_cli.py relax
scripts/follower_cli.py limits
scripts/follower_cli.py              # interactive console
```

The arm keeps holding after `move` and `home`. `relax` goes Home, lowers the
gripper to the table and turns the torque off; quitting the interactive console
does the same.

Body joints are degrees around each joint's calibrated mid-range; the gripper
is 0–100. Targets are clamped to `config/calibration/follower.json`.

## 6. Teleoperation (optional leader)

```bash
scripts/calibrate-leader.sh /dev/serial/by-id/<leader-adapter>
scripts/teleoperate.sh <follower-port> <leader-port>
```

Both scripts pass the repository calibration directory, so follower and leader
calibrations are stored together under `config/calibration/`.

## 7. Xbox controller

`scripts/xbox_teleop.py` reads an Xbox pad through Linux evdev and sends joint
targets to the running web console, so the console's clamping and safety
monitor still apply. Full guide: [`docs/controller.md`](docs/controller.md).
Live mapping screen: **http://127.0.0.1:8765/controller** (the **Controller**
button in the console opens it in a new tab).

**Connect the pad**

- Wired (USB-C or Xbox 360 wireless receiver): the in-kernel `xpad` driver picks
  it up; no extra install.
- Wireless Xbox One/Series over Bluetooth: pair with `bluetoothctl`. The
  in-kernel driver is unreliable for these; install `xpadneo` if the pad does
  not appear.

**Permissions** — input devices belong to the `input` group:

```bash
sudo usermod -aG input "$USER"   # then log out and back in
# or run the script under: newgrp input
```

**Check and run**

```bash
scripts/xbox_teleop.py --list       # name, vendor:product, gamepad/other
scripts/xbox_teleop.py --dry-run    # print targets, arm untouched
scripts/xbox_teleop.py              # drive the arm (web console must be running)
```

Options: `--device /dev/input/eventN`, `--speed 35` (deg/s), `--deadzone 0.12`,
`--url http://127.0.0.1:8765`.

**Mapping**

| Input | Action |
|-------|--------|
| Left stick X | shoulder_pan |
| Left stick Y | shoulder_lift (inverted: up = lower) |
| Right stick Y | elbow_flex (inverted) |
| Right stick X | wrist_flex |
| D-pad left/right | wrist_roll |
| Right trigger | tap to toggle gripper open/closed (hold LB) |
| LB (hold) | deadman — no motion is sent unless held |
| A | home pose (LB + RB + A) |
| B | Home, lower the gripper, then release (hold LB) |
| X | hold pose (hold LB) |
| Back / Start | quit |

Releasing the deadman stops commands and the arm holds its pose. Joints whose
torque the motor guard has cut are frozen at their live position and ignored by
the controller until **Clear safety** in the web console.

## Gripper camera

A Seeed XIAO ESP32S3 Sense, flashed as a USB webcam named `Gripper Camera`
(640×480 at 15 fps by default; also 1280×720, 800×600 and 320×240). It switches its
sensor off 3 s after the last viewer closes it, because it gets hot while streaming.

```bash
firmware/gripper_camera/flash.sh    # build (needs Docker), then unplug and replug the board
```

If the camera board or its ribbon cable is loose, the XIAO stays a serial port
(`/dev/serial/by-id/usb-Espressif_*`) and prints what is wrong instead of becoming a
webcam. If `flash.sh` does not find the board, hold **BOOT** while plugging it in.

After a pick it also tells whether a small or light object is held, by how far apart it
keeps the closed fingertips. Without the camera only the gripper load decides, and such
an object counts as missed. `HELD_GAP_PX` (`scripts/primitives.py`) depends on where the
camera sits: check it after moving the mount. It cannot tell for an object as green as the
fins, which counts as missed even while it is held.

The smooth fins do not hold small, rounded objects well: a 15 mm wide toy duck kept popping
out when picked up 29 cm away.

## Motor guard

`motor_guard/` sits between the motors and every app: console, CLI, calibration,
and the `lerobot-*` commands. A background process owns the serial port and
reads every motor about ten times a second. Apps send commands to it and get
readings back; it starts by itself with the first app and keeps watching after
the app closes or crashes.

| Situation | What the guard does |
|---|---|
| Load ≥ 50 % for 1 s (stall) | Torque off on that motor; the rest of the arm stops and holds |
| Temperature above 50 °C | Torque off on that motor, until it has cooled |
| Servo's own overheat / overcurrent alarm for 10 s | Torque off on that motor |
| Load of a motor cannot be read | Refuses to drive it |
| Guard is shut down | Torque off on every motor |

A joint without torque is limp, so what it was carrying drops. The limits are in
`config/motor_guard.json` and apply to every motor, gripper included. A motor
stays off until it is cleared: find the cause first, then press **Clear safety**
or run the command below.

```bash
python -m motor_guard status     # load, temperature and state of every motor
python -m motor_guard clear      # allow motors whose torque was cut again
python -m motor_guard off        # emergency: all torque off now; the arm drops
python -m motor_guard stop       # end the guard, e.g. after changing its limits
python -m motor_guard selftest   # check every rule on simulated motors
```

Every intervention is recorded in `.motor_guard/server.log` with the readings of
all motors at that moment.

### Contact guard

The web console also watches load while it is commanding motion, so hitting the
floor, a table, or any other object stops the arm instead of stalling into it:

```json
"safety": {
  "collision": {
    "enabled": false, "load_pct": 35.0, "load_delta_pct": 20.0,
    "samples": 3, "interval": 0.05, "active_seconds": 0.3,
    "backoff_deg": 2.0, "gripper": false
  }
}
```

While a joint has been commanded in the last `active_seconds`, its
`present_load` is sampled every `interval` seconds. The first sample seeds a
free-motion baseline; contact is a load at or above the absolute `load_pct`
floor **and** at least `load_delta_pct` above that baseline for `samples`
consecutive reads. That makes the trigger load-based while ignoring normal
gravity and friction changes as the pose changes. Gripper load is excluded by
default because holding an object is expected.

On contact the joint's goal is moved `backoff_deg` away from the contact and
the move stops; torque stays on so the arm does not drop. Travel further into
the contacted direction is refused (live sliders and presets clamp there) while
motion away is allowed. **Clear contact** re-arms that direction after you have
removed the obstruction. The last event, current blocked joints, and the
learned load baselines are shown in the console.

This detects contact, not the object: there is no force/torque sensor or world
model, so it cannot tell the floor from a table, and a contact that does not
change load cannot be seen. Tune `load_pct` / `load_delta_pct` from the
**Servo health** load column if a light touch is missed or a free move trips it.

## Updating

```bash
git pull
```

- **Same arm and adapter**: the tracked `config/arm.json` and
  `config/calibration/follower.json` restore the working setup. Nothing else is
  needed.
- **Adapter replaced**: run `scripts/find-port.sh` and update `port` in
  `config/arm.json`.
- **Motor replaced / re-identified**: flash the ID, then recalibrate that joint
  with `scripts/recalibrate_joint.py --joint <name>` and commit the JSON change.
- **Whole arm recalibrated**: run `scripts/calibrate-follower.sh`; it writes to
  `config/calibration/follower.json`. Commit the result.
- **Poses or safety thresholds changed**: edit `config/arm.json`; restart the web
  console to pick it up.
- **Dependencies changed**: re-run `uv pip install -r requirements.txt`.

Commit calibration and config changes so the next clone carries them:

```bash
git add config/ && git commit -m "chore: update arm calibration"
```

Local timestamped backups under `.calibration/` are ignored by git.

## Troubleshooting

- **`dialout: NOT a member`**: run `scripts/fix-permissions.sh`, then log out and
  back in.
- **Port changed after replug**: use the by-id path; update `config/arm.json` if
  the adapter itself changed.
- **One joint missing**: the console enters partial mode and keeps the other
  joints. Reconnect the joint, then press **Reconnect**.
- **Bus silent (no servos answer at any baud)**: check 12 V power and board/servo
  LEDs, both jumpers on B, reseat the 3-pin cables, power-cycle the 12 V supply,
  replug USB. Test a known-good motor alone to separate a dead servo from a dead
  adapter/cable.
- **Joint suddenly limp**: the motor guard stepped in;
  `python -m motor_guard status` says why. Let it cool, find the mechanical
  cause, then **Clear safety** and re-energize.
- **Wrist range looks short**: this arm records a real mechanical range for
  `wrist_roll`; use `scripts/recalibrate_joint.py --joint wrist_roll` rather than
  the full calibration if you want to keep that behavior.
- **Torque left on**: press **Release** in the console, or
  `scripts/follower_cli.py relax`.

## Scripts

| Script | Purpose |
|---|---|
| `scripts/find-port.sh` | Identify the adapter port |
| `scripts/setup-follower.sh [port]` | Flash follower IDs 1..6 |
| `scripts/setup-leader.sh [port]` | Flash leader IDs 1..6 |
| `scripts/calibrate-follower.sh [port]` | Calibrate follower into `config/calibration/` |
| `scripts/calibrate-leader.sh [port]` | Calibrate leader into `config/calibration/` |
| `scripts/teleoperate.sh [robot-port] [teleop-port]` | Leader drives follower |
| `scripts/recalibrate_joint.py --joint <name>` | Re-record one joint's range |
| `scripts/arm_webapp.py` | Six-joint web console |
| `scripts/swap_objects.py` | Exchange the places of the two objects on the mat (`--execute` to move; needs the console) |
| `scripts/run-console.sh` | Start the console (venv + dialout) |
| `scripts/servo_webapp.py` | Single-motor bench dashboard |
| `scripts/follower_cli.py` | Terminal control |
| `scripts/check-env.sh` | Environment, ports, config, calibration |
| `scripts/fix-permissions.sh` | Add user to `dialout` |
