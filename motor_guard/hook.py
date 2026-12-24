"""Replace the servo driver's bus class, so nothing in this Python can bypass the guard.

`rustypot.Bus` is how LeRobot, and so every tool here, opens the serial port. Once
this module is imported that name gives a `GuardedBus` (see client.py), and the
driver's other direct controllers refuse to open.

`python -m motor_guard install` makes every Python started from this venv import
it, which covers the `lerobot-*` commands and one-off scripts too.
"""

import sys

from . import MotorGuardError

_real_bus = None


def _patch(rustypot) -> None:
    global _real_bus
    if _real_bus is not None:
        return
    from .client import GuardedBus

    class DirectAccessBlocked:
        def __init__(self, *_args, **_kwargs):
            raise MotorGuardError("direct motor access is blocked; go through motor_guard (see AGENTS.md)")

    _real_bus = rustypot.Bus
    # The compiled module inside the package offers the same classes.
    for module in (rustypot, sys.modules["rustypot.rustypot"]):
        module.Bus = GuardedBus
        for name in dir(module):
            if name.endswith("PyController"):
                setattr(module, name, DirectAccessBlocked)


class _PatchOnImport:
    """Patches rustypot when it is first imported, so other programs pay nothing.

    It stays in place: LeRobot looks rustypot up without importing it first.
    """

    def find_spec(self, name, path=None, target=None):
        if name != "rustypot":
            return None
        others = (f.find_spec(name, path, target) for f in sys.meta_path if f is not self)
        spec = next((s for s in others if s is not None), None)
        if spec is not None and spec.loader is not None:
            run = spec.loader.exec_module

            def exec_module(module):
                run(module)
                _patch(module)

            spec.loader.exec_module = exec_module
        return spec


def open_real_bus(*args):
    """The driver's own bus. Only the guard process may call this."""
    import rustypot

    _patch(rustypot)
    return _real_bus(*args)


if "rustypot" in sys.modules:
    _patch(sys.modules["rustypot"])
elif not any(isinstance(f, _PatchOnImport) for f in sys.meta_path):
    sys.meta_path.insert(0, _PatchOnImport())
