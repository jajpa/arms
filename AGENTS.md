# Agent rules

## Move to Compact before releasing the arm

When testing or changing anything, never drop the arm from an arbitrary pose.
Before disabling torque — web console **Release**, `/api/relax`,
`scripts/follower_cli.py relax`, a disconnect, or powering the servos down —
move the arm to the `Compact` preset and wait for that move to finish:

- Web console: click **Compact**, wait until `move-status` shows `idle`, then
  **Release**.
- CLI/API: send the `Compact` preset from `config/arm.json` through
  `/api/go`, wait for `moving: false` in `/api/state`, then relax.

Exceptions: an automatic safety release, contact guard stop, or an emergency
stop must remain immediate — never delay those to move to Compact. After any
such release, resolve the cause before re-energizing.

This rule applies to every test session and every code change that ends with
the arm limp.
