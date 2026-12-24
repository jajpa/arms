"""Command line of the motor guard.

    python -m motor_guard status     # load, temperature and guard state of every motor
    python -m motor_guard clear      # after finding out why a motor's torque was cut
    python -m motor_guard off        # EMERGENCY: all torque off now; the arm drops
    python -m motor_guard stop       # end the guard (refused while a motor is energized)
    python -m motor_guard install    # guard every Python started from this venv
    python -m motor_guard serve      # run it in the foreground (apps start it by themselves)
    python -m motor_guard selftest   # check every rule on simulated motors
"""

import argparse
import sys
import sysconfig
from pathlib import Path

from . import MotorGuardError, client
from .rules import ROOT


def install() -> None:
    pth = Path(sysconfig.get_paths()["purelib"]) / "motor_guard.pth"
    pth.write_text(
        f"{ROOT}\n"
        "import importlib.util; importlib.util.find_spec('motor_guard') and __import__('motor_guard.hook')\n"
    )
    print(f"installed {pth}")


def print_status() -> None:
    st = client.status(start=False)
    print(f"port {st['port']} {'open' if st['open'] else 'NOT AVAILABLE'}; in use by {st['controller'] or 'nobody'}")
    print(f"{'MOTOR':<14} {'STATE':<9} {'TORQUE':<6} {'LOAD':>6} {'TEMP':>5} {'POSITION':>8}")
    for name, m in st["motors"].items():
        if m["state"] == "missing":
            print(f"{name:<14} missing")
            continue
        print(f"{name:<14} {m['state']:<9} {'on' if m['torque'] else 'off':<6} {m['load_pct']:>5.1f}% "
              f"{m['temperature_c']:>4}C {m['position']:>8}")
    for event in st["events"][-5:]:
        print(f"{event['at']}  {event['message']}")


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m motor_guard", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["status", "clear", "off", "stop", "install", "serve", "selftest"])
    command = parser.parse_args().command
    try:
        if command == "status":
            print_status()
        elif command == "clear":
            result = client.clear()
            print("cleared:", ", ".join(result["cleared"]) or "nothing")
            for name, why in result["refused"].items():
                print(f"still disabled: {name}: {why}")
        elif command == "off":
            client.request("off")
            print("all torque off")
        elif command == "stop":
            client.request("stop", start=False)
            print("stopped")
        elif command == "install":
            install()
        elif command == "serve":
            from .server import serve
            serve()
        else:
            from .selftest import run
            run()
    except (MotorGuardError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
