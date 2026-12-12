# arms — SO-101 follower arm

Feetech STS3215 bus servos on an SO-101 follower arm, driven by
[LeRobot](https://huggingface.co/docs/lerobot/so101). This repository keeps the
machine-specific values in git so a clone carries the same port, arm id,
calibration, named poses, and safety thresholds.

Current build: one follower arm, 12 V STS3215 servos, USB servo-bus adapter.
Leader-arm scripts are included but optional.

## Repository layout

```text
config/
  arm.json                     # port, arm id, safety limits, named poses
  calibration/
    follower.json              # per-joint homing offsets and ranges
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
| `signs` | Joint direction signs for the 3D view; flip a joint's sign if the model moves opposite to the real arm |
| `safety.overload_pct` | Load threshold for the safety monitor (default 80 %) |
| `safety.overload_seconds` | Continuous overload before release (default 10 s) |
| `safety.interval` | Monitor sample interval (default 0.5 s) |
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
- **Safety monitor**: if a joint stays at ≥ 80 % load (or a servo alarm) for
  10 s, its torque is released and it is excluded from moves until
  **Clear safety**.
- **Partial mode**: if a joint is missing, the five responders still work and the
  missing joint is shown offline. **Reconnect** rescans the bus.
- **3D tab**: a three.js model of the arm. Drag the cyan target and a CCD
  inverse-kinematics solver poses the five body joints; **Live follow** jogs the
  real arm as you drag (slew-limited to ~45°/s), or press **Apply to arm** for a
  smooth move. **Sync to arm** resets the model to the live pose. The cyan ball
  sits at the gripper tip and is constrained to the arm's reachable shell; if
  you drag it somewhere the arm cannot reach, it snaps back onto the gripper.
  three.js is vendored locally under `scripts/vendor/three/`, so the 3D tab
  needs no internet at runtime.
- **Hold / Release**: energize or make all available joints limp.

Only one process can hold the serial port. Stop the console before running the
CLI, calibration, or teleoperation in another terminal.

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
| B | move to Home, then release (hold LB) |
| X | hold pose (hold LB) |
| Back / Start | quit |

Releasing the deadman stops commands and the arm holds its pose. Joints that the
safety monitor has released are frozen at their live position and ignored by
the controller until **Clear safety** in the web console.

## Safety monitor

Configured in `config/arm.json`:

```json
"safety": { "overload_pct": 80.0, "overload_seconds": 10.0, "interval": 0.5 }
```

Each sample reads `present_load`, `servo_status`, and `torque_enable` for every
available joint. A joint is released when `|load| ≥ 80 %` or a temperature /
current / overload alarm bit is set continuously for 10 s. The **gripper is
permanently exempt** from overload release: holding an object is normal load,
and making it limp would drop the object.

Release means **torque off on that joint only**; other joints stay energized. The
released joint is excluded from `Hold`, `Move all`, presets, and live sliders
until **Clear safety** is pressed. The action is deliberately limp rather than a
commanded home move: commanding a stalled joint can increase the load.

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
- **Hot or overloaded joint**: the safety monitor releases it after 10 s. Let it
  cool, find the mechanical cause, then **Clear safety** and re-energize.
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
| `scripts/run-console.sh` | Start the console (venv + dialout) |
| `scripts/servo_webapp.py` | Single-motor bench dashboard |
| `scripts/follower_cli.py` | Terminal control |
| `scripts/check-env.sh` | Environment, ports, config, calibration |
| `scripts/fix-permissions.sh` | Add user to `dialout` |
