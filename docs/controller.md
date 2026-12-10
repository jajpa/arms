# Xbox controller

Drive the follower arm with an Xbox pad instead of the sliders or the 3D view.
The controller process (`scripts/xbox_teleop.py`) reads the pad through Linux
evdev and sends absolute joint targets to the web console; all console-side
clamping and safety logic still applies.

```
Xbox pad ──evdev──> xbox_teleop.py ──HTTP /api/jog──> arm_webapp.py ──serial──> servos
```

The console also reads the pad itself and exposes a live mapping screen at
**http://127.0.0.1:8765/controller** (opens in a new tab from the **Controller**
button). That screen works even when the teleop script is stopped.

## Requirements

- Xbox controller. Wired pads and the Xbox 360 wireless receiver use the
  in-kernel `xpad` driver. Wireless Xbox One/Series pads over Bluetooth need
  `xpadneo`; mainline `xpad` is unreliable for them.
- `evdev` Python package (already in `requirements.txt`):

  ```bash
  uv pip install --python .venv/bin/python -r requirements.txt
  ```

## Connect

**USB** — plug into a rear motherboard port with a data cable (not a
charge-only cable). `xpad` loads automatically:

```bash
lsusb | grep 045e
ls -l /dev/input/js*
```

**Bluetooth (Xbox One / Series)** — install `xpadneo`, then:

```bash
bluetoothctl --timeout 20 scan on
# hold the pair button on the top edge until the logo blinks fast
bluetoothctl pair <MAC>
bluetoothctl trust <MAC>
bluetoothctl connect <MAC>
```

## Permissions

Input devices belong to the `input` group. Many desktops grant an ACL to the
logged-in user automatically (check with `getfacl /dev/input/eventN`); if not:

```bash
sudo usermod -aG input "$USER"   # log out and back in
# or run the tools under: newgrp input
```

## Verify

```bash
scripts/xbox_teleop.py --list       # name + vendor:product, "gamepad"
scripts/xbox_teleop.py --dry-run    # prints targets, does not move the arm
```

`--dry-run` only prints while the deadman (LB) is held, because that is when it
would send commands. The `/controller` screen shows live input without the
deadman.

## Run

```bash
newgrp dialout            # serial access for the console
scripts/arm_webapp.py     # terminal 1

scripts/xbox_teleop.py    # terminal 2
```

Options:

| Flag | Default | Meaning |
|---|---|---|
| `--device` | first gamepad | event device path, e.g. `/dev/input/event14` |
| `--speed` | `35` | joint speed in deg/s |
| `--deadzone` | `0.12` | stick deadzone (0–1) |
| `--url` | `http://127.0.0.1:8765` | console base URL |

## Mapping

| Input | Action |
|---|---|
| Left stick X | `shoulder_pan` |
| Left stick Y | `shoulder_lift` (inverted: up = lower) |
| Right stick Y | `elbow_flex` (inverted) |
| Right stick X | `wrist_flex` |
| D-pad ← / → | `wrist_roll` |
| Right trigger | tap to toggle gripper open/closed (hold LB) |
| LB (hold) | deadman — no motion is sent while released |
| A | Home preset (LB + RB + A) |
| B | Move to Compact, then release (hold LB) |
| X | Hold pose (hold LB) |
| Back / Start | quit |

Sign conventions live in `STICK_MAP` in `scripts/xbox_teleop.py`. If a stick
moves a joint the wrong way, flip its sign there. The `signs` block in
`config/arm.json` is for the 3D view only.

## Safety model

- **Deadman** — targets are only integrated and posted while LB is held.
  Releasing LB stops commands; the arm holds its last pose.
- **Rate limit** — targets move at `--speed` (default 35 °/s), so there is no
  jump command. The web console also clamps every target to the calibrated
  limits, and its safety monitor can release a joint; released joints are frozen
  at their live position and ignored by the controller.
- **Elbow-mid guard** — lowering `shoulder_lift` is refused while
  `|elbow_flex| > 30°`, because the arm can jam its own links in that pose.
  Raise the shoulder freely, or bring the elbow toward 0 with the right stick
  first. The `/controller` screen shows this lock when it applies.
- **Gripper latches** — a tap of RT (with LB held) toggles the gripper fully
  open or fully closed. It stays there until the next tap, so moving the arm
  does not change it.
- **Contact guard** — if a joint loads up while position error grows, the console
  stops that joint and backs it off. Clear it in the console before pushing the
  same direction again.
- **Home** goes through the console's `Home` preset (`/api/go`). There is no
  `/api/home` endpoint.

## The `/controller` screen

- Status pill: controller connected / stale / no controller, plus the device name.
- Live left/right stick dots, LT/RT bars, D-pad, and button chips.
- Deadman indicator.
- Full mapping table.

It polls `GET /api/pad` at 20 Hz. That endpoint is read-only; it does not move
the arm.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| No `/dev/input/js*`, no `045e` in `lsusb` | cable is charge-only, pad is off, or the port is not wired. Watch `journalctl -kf` while plugging. |
| `--list` shows nothing readable | add the user to `input` (or fix the ACL). |
| Device appears but sticks do nothing | open the `/controller` screen: if it is live, the pad works and the teleop script is the problem (deadman not held?). |
| Trigger moves the wrong bar | on some pads xpad swaps `ABS_Z`/`ABS_RZ`; swap the two in `Pad._apply` in `scripts/xbox_teleop.py`. |
| Arm moves the wrong direction | flip the joint's sign in `STICK_MAP`. |
| Stick drift at rest | raise `--deadzone` (e.g. `0.15`). |
| Teleop exits with HTTP 404 | old script version calling `/api/home`; update to the version that uses the Home preset. |

## Prior art

The mapping and deadman model follow
[ricklon/xbox_soarm_teleop](https://github.com/ricklon/xbox_soarm_teleop), an
Xbox teleoperation project for the same SO-ARM100/101 family.
