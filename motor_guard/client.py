"""What apps use: a stand-in for the driver's bus, plus guard status and clear.

`GuardedBus` has the methods LeRobot calls on `rustypot.Bus`; each one is sent to
the guard process, which is started on first use.
"""

import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import MotorGuardError
from .rules import ROOT

DEFAULT_BAUDRATE = 1_000_000
LOG_DIR = ROOT / ".motor_guard"
# Longer than any normal command, short enough that an app's Stop is never stuck behind one.
CALL_TIMEOUT = 5.0
# Looking for a new motor tries every id.
SETUP_TIMEOUT = 60.0
SETUP_CALLS = {"scan", "broadcast_scan", "change_id", "change_baudrate"}
START_TIMEOUT = 15.0
_ERRORS = {"guard": MotorGuardError, "os": OSError, "value": ValueError}


def socket_path() -> Path:
    base = os.environ.get("XDG_RUNTIME_DIR") or f"/tmp/motor_guard-{os.getuid()}"
    return Path(base) / "motor_guard.sock"


class Connection:
    """One JSON object per line, each way."""

    def __init__(self, path: Path | None = None, start: bool = True):
        self._lock = threading.Lock()
        self._sock = self._dial(path or socket_path(), start and path is None)
        self._file = self._sock.makefile("rwb")

    @staticmethod
    def _dial(path: Path, start: bool) -> socket.socket:
        deadline = None
        while True:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(CALL_TIMEOUT)
            try:
                sock.connect(str(path))
                return sock
            except OSError as exc:
                sock.close()
                if not start:
                    raise ConnectionError(f"motor guard is not running ({path})") from exc
            if deadline is None:
                start_server()
                deadline = time.monotonic() + START_TIMEOUT
            elif time.monotonic() > deadline:
                raise ConnectionError(f"motor guard did not start; see {LOG_DIR / 'server.log'}")
            time.sleep(0.05)

    def call(self, op: str, *args):
        with self._lock:
            try:
                self._sock.settimeout(SETUP_TIMEOUT if op == "bus" and args[0] in SETUP_CALLS else CALL_TIMEOUT)
                self._file.write(json.dumps({"op": op, "args": args}).encode() + b"\n")
                self._file.flush()
                line = self._file.readline()
            except (OSError, ValueError) as exc:
                # The late reply would be taken for the next one's: this connection is finished.
                self.close()
                raise ConnectionError(f"lost the motor guard: {exc}") from exc
        if not line:
            raise ConnectionError("lost the motor guard: it closed the connection")
        reply = json.loads(line)
        if "error" in reply:
            raise _ERRORS.get(reply["error"], RuntimeError)(reply["message"])
        return reply["result"]

    def close(self) -> None:
        # shutdown, not just close: the makefile keeps the socket open otherwise.
        try:
            self._sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            self._file.close()
        except OSError:
            pass
        self._sock.close()


def start_server() -> None:
    """Start the guard in its own session, so it outlives the app that needed it."""
    LOG_DIR.mkdir(exist_ok=True)
    with (LOG_DIR / "server.log").open("ab") as log:
        subprocess.Popen(
            [sys.executable, "-m", "motor_guard", "serve"],
            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True,
        )


class GuardedBus:
    """Drop-in for `rustypot.Bus`."""

    # The guard process to use; None is the shared one. Tests point it at their own.
    server: Path | None = None

    def __init__(self, port, baudrate=DEFAULT_BAUDRATE, _timeout=None, _definitions=None):
        self._conn = Connection(self.server)
        self._open = True
        try:
            label = f"{Path(sys.argv[0]).name or 'python'} (pid {os.getpid()})"
            self._conn.call("open", port, label)
            if baudrate != DEFAULT_BAUDRATE:
                self.set_baudrate(baudrate)
        except BaseException:
            self.close()
            raise

    def _call(self, method, *args):
        if not self._open:
            raise RuntimeError("the bus is closed")
        return self._conn.call("bus", method, *args)

    def is_open(self):
        return self._open

    def close(self):
        """End this session. The guard keeps the port, and keeps watching the motors."""
        if self._open:
            self._open = False
            self._conn.close()

    def read_register(self, id, name, retries=0):
        return self._call("read_register", id, name, retries)

    def read_register_with_error(self, id, name, retries=0):
        return self._call("read_register_with_error", id, name, retries)

    def sync_read_register(self, ids, name, retries=0):
        return self._call("sync_read_register", list(ids), name, retries)

    def sync_read_register_with_error(self, ids, name, retries=0):
        return self._call("sync_read_register_with_error", list(ids), name, retries)

    def write_register(self, id, name, value, retries=0):
        self._call("write_register_with_error", id, name, int(value), retries)

    def write_register_with_error(self, id, name, value, retries=0):
        return self._call("write_register_with_error", id, name, int(value), retries)

    def sync_write_register(self, ids, name, values, retries=0):
        return self._call("sync_write_register", list(ids), name, [int(v) for v in values], retries)

    def set_torque(self, ids, enabled, retries=0):
        failed = self._call("set_torque", list(ids), bool(enabled), retries)
        return {int(i): error for i, error in failed.items()}

    def set_baudrate(self, baudrate):
        self._call("set_baudrate", int(baudrate))

    def scan(self, _definition, ids=None):
        return {int(i): model for i, model in self._call("scan", ids).items()}

    def broadcast_scan(self, _definition, ids=None):
        return {int(i): model for i, model in self._call("broadcast_scan", ids).items()}

    def change_id(self, _definition, id, new_id):
        return self._call("change_id", id, new_id)

    def change_baudrate(self, _definition, id, baudrate):
        return self._call("change_baudrate", id, baudrate)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        raise MotorGuardError(f"'{name}' is not available through the motor guard")


def request(op: str, *args, server: Path | None = None, start: bool = True):
    conn = Connection(server, start)
    try:
        return conn.call(op, *args)
    finally:
        conn.close()


def status(port: str | None = None, server: Path | None = None, start: bool = True) -> dict:
    """Live feedback: every motor's load, temperature, position and guard state, and past events."""
    return request("status", port, server=server, start=start)


def clear(port: str | None = None, server: Path | None = None) -> dict:
    """Allow motors whose torque was cut to be energized again. They stay limp until then.

    Returns {"cleared": [...], "refused": {motor: why}}: a motor still too hot stays off.
    """
    return request("clear", port, server=server)
