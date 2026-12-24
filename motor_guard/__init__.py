"""Protection layer between the motors and everything that drives them.

One background process (`server.py`) is the only one that opens the serial port.
Apps talk to it over a local socket (`client.py`); it checks every command and
watches load and temperature on its own, whether or not the app is healthy.

This package imports nothing from the rest of the repository. The rules are in
`rules.py`, their thresholds in `config/motor_guard.json`.
"""


class MotorGuardError(Exception):
    """The guard refused a command. The motors did not receive it.

    Not a RuntimeError/OSError on purpose: LeRobot turns those into a generic
    "motor does not answer" error.
    """
