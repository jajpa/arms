# Agent rules

## Motors are only driven through the motor guard

`motor_guard/` is the protection layer between the motors and everything else:
web apps, scripts, LLMs, agents. Its background process is the only thing that
may open the servo serial port. It cuts the torque of any motor at 50% load for
1 second or above 40 C (`config/motor_guard.json`). The user chose those limits.

- NEVER open the servo port any other way: no `serial.Serial`, no other servo
  library, no other venv or container, no unpatched `rustypot`/LeRobot bus.
- NEVER bypass, disable, patch out or kill the guard, and NEVER raise its limits
  to get a command through, unless the user asks for exactly that.
- Drive the arm with the web console API, `scripts/follower_cli.py` or LeRobot's
  `SerialMotorsBus`. In a new script, `import arm_config` (or
  `import motor_guard.hook`) before opening the bus: it routes the bus through
  the guard.
- New motor code goes on top of the guard. Protection rules belong in
  `motor_guard/`, never in an app.
- A `MotorGuardError` is an answer, not a glitch. Do not retry it in a loop. Read
  `python -m motor_guard status`, find and report the cause, and only then run
  `python -m motor_guard clear`.
- After changing `motor_guard/`, run `python -m motor_guard selftest` (simulated
  motors, no hardware), then `python -m motor_guard stop` so the next app starts
  the new version.

## Release the arm gently: Home, wait, lower, then torque off

When testing or changing anything, never drop the arm from an arbitrary pose.
Before disabling torque — web console **Release**, `/api/relax`,
`scripts/follower_cli.py relax`, a disconnect, or powering the servos down —
move the arm to the `Home` preset, wait for that move to finish, lower the
gripper to `rest_pose` (`config/arm.json`), and only then cut the torque. `Home`
leaves the gripper about 5 cm up, so releasing there drops it on the table.

- Web console **Release**, `/api/relax` and `scripts/follower_cli.py relax` do
  the whole sequence. Use them; they keep holding when the arm cannot reach Home.
- A script that drives the bus itself must do the same steps.
- Closing a connection must not cut the torque: pass `disable_torque=False`.

Exceptions: a motor guard torque-off, contact guard stop, or an emergency
stop (`python -m motor_guard off`) must remain immediate — never delay those to move to Home. After any such
release, resolve the cause before re-energizing.

This rule applies to every test session and every code change that ends with
the arm limp.
