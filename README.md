# arms — SO-101 motor setup & control

Feetech STS3215 bus servos on SO-101 follower/leader arms, driven by
[LeRobot](https://huggingface.co/docs/lerobot/so101). Hardware lives in
`~/projects/SO-ARM100`.

Environment: Python 3.12 (uv-managed), package `lerobot[feetech]==0.7.0`
(`requirements.txt`, exact transitive pins in `requirements.lock`).

```bash
source .venv/bin/activate     # or use the scripts/ wrappers
```

## Wiring before anything else

| Piece | Requirement |
|---|---|
| Controller board | Waveshare bus servo adapter, **both jumpers on channel B (USB)** |
| Power | 5 V DC jack for 7.4 V servos (12 V supply only for 12 V motors) |
| USB | USB-C to the host; never power the servos from USB alone |
| 3-pin cable | Board → one motor only while flashing IDs |

Linux port permissions (once) — **not yet done on this machine**:

```bash
scripts/fix-permissions.sh      # sudo usermod -aG dialout $USER
# log out and back in, then: id -nG | grep -o dialout
```

Per-session stopgap: `sudo chmod 666 /dev/ttyACM*`.

## 1. Find the port

```bash
scripts/find-port.sh
```

Unplug/replug the board when prompted. Linux ports are `/dev/ttyACM*`; they can
swap between arms, so identify both and stick to the mapping.

## 2. Assign motor IDs (one motor on the bus at a time)

Motors ship at **ID 1, 1 Mbaud**. Two motors answering ID 1 brick the bus until
one is disconnected. The wizard rewrites ID + baudrate into motor EEPROM — a
one-time step per motor.

```bash
scripts/setup-follower.sh /dev/ttyACM0     # writes IDs 1..6
scripts/setup-leader.sh   /dev/ttyACM1     # different gear ratios per joint
```

The wizard prompts in reverse order — disconnect everything, then for each
prompt connect only that motor to the board and press Enter:

```
gripper(6) → wrist_roll(5) → wrist_flex(4) → elbow_flex(3) → shoulder_lift(2) → shoulder_pan(1)
```

It prints `'<joint>' motor id set to <n>` per motor. Afterwards daisy-chain
motor→motor and plug the `shoulder_pan` motor (ID 1) into the board.

| Joint | ID | Follower gear | Leader gear |
|---|:--:|:--:|:--:|
| shoulder_pan | 1 | 1/345 C001 | 1/191 C044 |
| shoulder_lift | 2 | 1/345 C001 | 1/345 C001 |
| elbow_flex | 3 | 1/345 C001 | 1/191 C044 |
| wrist_flex | 4 | 1/345 C001 | 1/147 C046 |
| wrist_roll | 5 | 1/345 C001 | 1/147 C046 |
| gripper | 6 | 1/345 C001 | 1/147 C046 |

Follower: six identical C001 motors — any motor fits any joint.
Leader: fit the right gear to the right joint **before** flashing IDs.

```mermaid
flowchart LR
  PC[host] --USB--> B[controller board]
  B --3-pin--> M1["shoulder_pan #1"] --> M2["shoulder_lift #2"] --> M3["elbow_flex #3"] --> M4["wrist_flex #4"] --> M5["wrist_roll #5"] --> M6["gripper #6"]
```

## 3. Calibrate (after assembly)

```bash
scripts/calibrate-follower.sh /dev/ttyACM0
scripts/calibrate-leader.sh   /dev/ttyACM1
```

Calibration JSON: `~/.cache/huggingface/lerobot/calibration/{robots,teleoperators}/`.
Override the root with `HF_LEROBOT_HOME` if you want it inside the repo.

## 4. Teleoperate

```bash
scripts/teleoperate.sh /dev/ttyACM0 /dev/ttyACM1
```

## Scripts

| Script | Purpose |
|---|---|
| `scripts/find-port.sh` | `lerobot-find-port`, per arm |
| `scripts/setup-follower.sh [port]` | flash follower IDs 1..6 |
| `scripts/setup-leader.sh [port]` | flash leader IDs 1..6 |
| `scripts/calibrate-follower.sh [port]` | follower calibration |
| `scripts/calibrate-leader.sh [port]` | leader calibration |
| `scripts/teleoperate.sh [robot-port] [teleop-port]` | leader drives follower |
| `scripts/check-env.sh` | python, package, ports, dialout group |
| `scripts/fix-permissions.sh` | add user to `dialout` (sudo) |

## Troubleshooting

- **Motor not found in wizard**: 3-pin not fully seated, or DC power unplugged.
  LeRobot 0.7 scans every ID and several baudrates, so a pre-flashed or pre-owned
  motor is re-IDed fine — it just has to be alone on the bus.
- **Two motors on the bus during setup**: the scan sees both and picks one; only
  one may be connected. It also aborts if the model number it finds differs from
  the joint's expected model.
- **Port vanished**: reseat USB-C, check `dmesg | tail`; on Linux grant
  `/dev/ttyACM*` access via the `dialout` group.
- **Joints move the wrong way / hit limits after calibration**: motor horns were
  installed at the wrong angle, not an ID problem.
- **Debugging outside LeRobot**: Feetech Windows tool, or FT_SCServo_Debug_Qt on
  Ubuntu.
