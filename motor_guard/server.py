"""The guard process: sole owner of the serial port, judge of every command.

Every motor on the port is sampled about ten times a second, whatever the apps are
doing. Commands are checked under the same lock as the samples, so none can slip in
between a bad reading and the torque-off.
"""

import fcntl
import json
import os
import signal
import socketserver
import sys
import threading
import time
from pathlib import Path

from . import MotorGuardError, hook
from .client import DEFAULT_BAUDRATE, LOG_DIR, socket_path
from .rules import ROOT, Limits, MotorWatch, load_limits

MODEL = "sts3215"
STEPS_PER_TURN = 4096
BUS_TIMEOUT = 0.05
COMMAND_BLOCK = ["torque_enable", "acceleration", "goal_position"]
SENSOR_BLOCK = ["present_position", "present_speed", "present_load", "present_voltage",
                "present_temperature", "async_write_flag", "status"]
READS = {"read_register", "read_register_with_error", "sync_read_register", "sync_read_register_with_error"}
# Failed samples in a row before a motor counts as unplugged, and how often to look for it again.
ABSENT_AFTER = 3
PROBE_SECONDS = 2.0
# When a motor is cut, any other this far from its goal is still travelling and is frozen.
TRAVELLING_STEPS = 5 * STEPS_PER_TURN // 360


def log(event: dict) -> None:
    print(json.dumps({**event, "at": time.strftime("%Y-%m-%d %H:%M:%S")}), flush=True)


class Motor:
    def __init__(self, name: str, id: int, limits: Limits):
        self.name, self.id = name, id
        self.watch = MotorWatch(limits)
        self.sample = None  # last good reading
        self.sampled_at = 0.0
        self.failures = ABSENT_AFTER  # unknown until it answers
        self.next_probe = 0.0
        self.latch = None  # why its torque was cut, until cleared

    @property
    def present(self) -> bool:
        return self.failures < ABSENT_AFTER

    @property
    def energized(self) -> bool:
        return self.present and self.last_seen_on

    @property
    def last_seen_on(self) -> bool:
        """Also true for a motor that stopped answering while it was on: it may still be."""
        return self.sample is not None and bool(self.sample["torque"])


class GuardedPort:
    """One serial port and the motors on it."""

    def __init__(self, path: str, limits: Limits):
        import rustypot

        self.path, self.limits = path, limits
        _, self.definition = rustypot.find_model(MODEL)
        self.lock = threading.RLock()
        self.motors = {id: Motor(name, id, limits) for name, id in limits.motors.items()}
        self.bus = None
        self.baudrate = DEFAULT_BAUDRATE
        self.device = None  # which device node `bus` was opened on
        self.next_open = 0.0
        self.last_answer = 0.0
        self.controller = None  # the session allowed to drive
        self.hold_until = 0.0
        self.events = []
        self.event_count = 0

    # --- the port ---------------------------------------------------------

    def _device_node(self):
        try:
            return os.stat(self.path).st_ino
        except OSError:
            return None

    def ensure_open(self) -> None:
        with self.lock:
            if self.bus is None:
                definitions = dict.fromkeys(self.motors, self.definition)
                self.bus = hook.open_real_bus(self.path, DEFAULT_BAUDRATE, BUS_TIMEOUT, definitions)
                self.device = self._device_node()
                self.baudrate = DEFAULT_BAUDRATE
                self.last_answer = time.monotonic()
                log({"event": "opened", "port": self.path})
                self._sample(self.motors.values())

    def _drop_bus(self) -> None:
        if self.bus is not None:
            try:
                self.bus.close()
            except Exception:  # noqa: BLE001
                pass
            self.bus = None
            for motor in self.motors.values():
                motor.failures = ABSENT_AFTER
                motor.next_probe = 0.0

    # --- watching ---------------------------------------------------------

    def _sample(self, motors) -> None:
        """Read the given motors. One that does not answer never hides the others."""
        motors = list(motors)
        ids = [m.id for m in motors]
        try:
            commands = self.bus.sync_read_block_with_error(ids, COMMAND_BLOCK)
            sensors = self.bus.sync_read_block_with_error(ids, SENSOR_BLOCK)
        except (RuntimeError, OSError):
            if len(motors) > 1:
                for motor in motors:
                    self._sample([motor])
            elif motors:
                motors[0].failures += 1
                motors[0].next_probe = time.monotonic() + PROBE_SECONDS
            return
        now = self.last_answer = time.monotonic()
        for motor, (command, _), (sensor, _) in zip(motors, commands, sensors, strict=True):
            torque, _, goal = command
            position, speed, load, voltage, temperature, _, status = sensor
            motor.sample = {
                "torque": torque, "goal": goal, "position": position, "speed": speed,
                "load_pct": load / 10.0, "voltage": voltage / 10.0, "temperature_c": temperature,
                "status": status,
            }
            motor.sampled_at, motor.failures = now, 0

    def poll(self) -> None:
        """One round: sample every motor and apply the rules."""
        with self.lock:
            now = time.monotonic()
            if self.bus is None:
                if now < self.next_open:
                    return
                self.next_open = now + PROBE_SECONDS
                if self._device_node() is None:
                    return
                self.ensure_open()
            if self.baudrate != DEFAULT_BAUDRATE:
                return  # a setup tool is looking for a new motor; nothing is energized
            due = [m for m in self.motors.values() if m.present or now >= m.next_probe]
            present = [m for m in due if m.present]
            if present:
                self._sample(present)
            for motor in due:
                if motor not in present:
                    self._sample([motor])
            if time.monotonic() - self.last_answer > PROBE_SECONDS and self._device_node() != self.device:
                # Unplugged, or already replugged: the open handle is dead either way.
                log({"event": "port lost", "port": self.path})
                self._drop_bus()
                return
            for motor in self.motors.values():
                if motor.failures:
                    continue  # no fresh reading to judge
                if not motor.sample["torque"]:
                    motor.watch.reset()
                    continue
                if motor.latch is not None:
                    self._torque_off(motor)  # an earlier attempt did not get through
                    continue
                s = motor.sample
                verdict = motor.watch.judge(motor.sampled_at, s["load_pct"], s["temperature_c"], s["status"])
                if verdict is not None:
                    self._disable(motor, verdict)

    # --- acting -----------------------------------------------------------

    def _torque_off(self, motor: Motor) -> None:
        failed = self.bus.set_torque([motor.id], False, retries=5)
        if failed:
            log({"event": "torque off failed, retrying", "motor": motor.name, "error": str(failed)})
        else:
            motor.sample["torque"] = 0

    def _write_goal(self, motor: Motor, goal: int) -> None:
        goal = max(0, min(STEPS_PER_TURN - 1, goal))
        self.bus.write_register(motor.id, "goal_position", goal, retries=3)
        motor.sample["goal"] = goal

    def _disable(self, motor: Motor, verdict) -> None:
        self._torque_off(motor)
        s = motor.sample
        self.hold_until = time.monotonic() + self.limits.hold_seconds
        snapshot = {
            m.name: {k: m.sample[k] for k in ("position", "goal", "load_pct", "temperature_c")}
            for m in self.motors.values() if m.present
        }
        load, temp = abs(s["load_pct"]), s["temperature_c"]
        why = {
            "load": f"load {load:.0f}% for {verdict.seconds:.1f} s; torque off",
            "temperature": f"{temp} C is above {self.limits.temperature_limit_c:g} C; torque off",
            "alarm": f"servo alarm 0x{s['status']:02x} for {verdict.seconds:.0f} s; torque off",
        }[verdict.reason]
        # Latched before the rest: a motor that fails to answer below must not undo it.
        self.event_count += 1
        motor.latch = {
            "seq": self.event_count, "at": time.strftime("%H:%M:%S"), "motor": motor.name,
            "reason": verdict.reason, "message": f"{motor.name}: {why}",
            "load_pct": load, "temperature_c": temp, "seconds": round(verdict.seconds, 1),
        }
        self.events = [*self.events[-49:], motor.latch]
        log({"event": "torque cut", "port": self.path, **motor.latch, "motors": snapshot})

        # The rest of the path no longer makes sense: freeze whatever is still travelling.
        for other in self.motors.values():
            if other.energized and abs(other.sample["goal"] - other.sample["position"]) > TRAVELLING_STEPS:
                try:
                    self._write_goal(other, other.sample["position"])
                except (RuntimeError, OSError) as exc:
                    log({"event": "freeze not confirmed", "motor": other.name, "error": str(exc)})

    # --- commands from apps -----------------------------------------------

    def _need_control(self, session) -> None:
        if self.controller is not session:
            if self.controller is not None:
                raise MotorGuardError(f"the motors are in use by {self.controller.label}; close it first")
            self.controller = session

    def _need_eyes(self, motor: Motor) -> None:
        if motor.failures or time.monotonic() - motor.sampled_at > self.limits.blind_seconds:
            self._sample([motor])
            if motor.failures:
                raise MotorGuardError(f"{motor.name} does not report its load, so it may not be driven")

    def _too_hot(self, motor: Motor) -> bool:
        """Like the watch, never judge by a single read: one corrupted byte is not heat."""
        if motor.sample["temperature_c"] <= self.limits.temperature_limit_c:
            return False
        self._sample([motor])
        return motor.sample["temperature_c"] > self.limits.temperature_limit_c

    def _motor(self, id: int) -> Motor:
        if id not in self.motors:
            raise MotorGuardError(f"motor {id} is not in config/motor_guard.json")
        return self.motors[id]

    def _check_goals(self, ids) -> None:
        if time.monotonic() < self.hold_until:
            raise MotorGuardError(f"motion stopped: {self.events[-1]['message']}")
        for id in ids:
            motor = self._motor(id)
            self._need_eyes(motor)
            if motor.latch is not None:
                raise MotorGuardError(f"{motor.latch['message']}. Find the cause, then clear the guard")

    def _enable(self, ids: list[int], retries: int) -> dict:
        motors = [self._motor(id) for id in ids]
        for motor in motors:
            if motor.latch is not None:
                raise MotorGuardError(f"{motor.latch['message']}. Find the cause, then clear the guard")
            self._need_eyes(motor)
            if self._too_hot(motor):
                raise MotorGuardError(f"{motor.name} is at {motor.sample['temperature_c']} C; let it cool first")
        for motor in motors:
            if not motor.sample["torque"]:
                # A servo keeps its old goal while limp (0 after a power cycle) and would lunge there.
                self._sample([motor])
                self._write_goal(motor, motor.sample["position"])
        failed = self.bus.set_torque(ids, True, retries)
        self._sample(motors)
        return failed

    def _write(self, name: str, values: dict[int, int], retries: int) -> list[int]:
        """Check a register write. Returns the ids still to be written by the caller."""
        if name == "torque_enable":
            for value in set(values.values()):
                ids = [id for id, v in values.items() if v == value]
                if value not in (0, 1):
                    raise MotorGuardError("torque_enable takes 0 or 1")
                failed = self._enable(ids, retries) if value else self.bus.set_torque(ids, False, retries)
                if failed:
                    raise RuntimeError(f"torque change failed: {failed}")
            return []
        if name == "goal_position":
            self._check_goals(values)
        elif name in ("operating_mode", "mode") and any(values.values()):
            raise MotorGuardError("only position mode is allowed: the guard cannot stop a motor in the others")
        elif name in ("id", "baudrate", "baud_rate"):
            raise MotorGuardError(f"use the setup scripts to change '{name}'")
        return list(values)

    def command(self, session, method: str, args: list):
        with self.lock:
            if self.bus is None:
                self.ensure_open()
            if method in READS:
                return getattr(self.bus, method)(*args)
            # Torque-off too: LeRobot does it while connecting, which would drop an arm
            # another app is holding. For emergencies there is `python -m motor_guard off`.
            self._need_control(session)
            if method == "set_torque":
                ids, enabled, retries = args
                return self._enable(ids, retries) if enabled else self.bus.set_torque(ids, False, retries)
            if method == "write_register_with_error":
                id, name, value, retries = args
                if self._write(name, {id: value}, retries):
                    return self.bus.write_register_with_error(id, name, value, retries)
                return 0
            if method == "sync_write_register":
                ids, name, values, retries = args
                if self._write(name, dict(zip(ids, values, strict=True)), retries):
                    self.bus.sync_write_register(ids, name, values, retries)
                return None
            return self._setup(method, args)

    def _setup(self, method: str, args: list):
        """Finding and naming a new motor. The guard is blind meanwhile, so nothing may be energized."""
        if method == "set_baudrate" and args[0] == self.baudrate:
            return None
        if method in ("set_baudrate", "scan", "broadcast_scan", "change_id", "change_baudrate"):
            if any(m.energized for m in self.motors.values()):
                raise MotorGuardError("turn every motor's torque off before motor setup")
            if method == "set_baudrate":
                self.bus.set_baudrate(args[0])
                self.baudrate = args[0]
                return None
            result = getattr(self.bus, method)(self.definition, *args)
            for motor in self.motors.values():
                motor.next_probe = 0.0
            return result
        raise MotorGuardError(f"'{method}' is not available through the motor guard")

    def all_off(self) -> None:
        with self.lock:
            if self.bus is None:
                self.ensure_open()
            failed = self._everything_off("torque off on request")
            if failed:
                raise RuntimeError(f"no answer from {', '.join(failed)}: cut the arm's power if it is still on")

    def _everything_off(self, why: str) -> list[str]:
        """Send torque-off to every motor, silent ones included. Returns those that did not confirm."""
        failed = self.bus.set_torque(list(self.motors), False, retries=5)
        for motor in self.motors.values():
            if motor.id not in failed and motor.sample is not None:
                motor.sample["torque"] = 0
        names = [self.motors[id].name for id in failed]
        log({"event": why, "not confirmed": names})
        return names

    def may_be_energized(self) -> list[str]:
        """Motors that are on, or went silent while on. With nothing answering the arm has no power."""
        with self.lock:
            if self.bus is None or not any(m.present for m in self.motors.values()):
                return []
            return [m.name for m in self.motors.values() if m.last_seen_on]

    def end_session(self, session) -> None:
        with self.lock:
            if self.controller is session:
                self.controller = None
                if self.bus is not None and self.baudrate != DEFAULT_BAUDRATE:
                    self.bus.set_baudrate(DEFAULT_BAUDRATE)
                    self.baudrate = DEFAULT_BAUDRATE

    def status(self) -> dict:
        with self.lock:
            now = time.monotonic()
            motors = {}
            for m in self.motors.values():
                state = "missing" if not m.present else "disabled" if m.latch else "ok"
                motors[m.name] = {"id": m.id, "state": state, "latch": m.latch,
                                  "age_s": round(now - m.sampled_at, 2) if m.present else None,
                                  **(m.sample if m.present else {})}
            return {"port": self.path, "open": self.bus is not None, "motors": motors, "events": self.events,
                    "controller": self.controller.label if self.controller else None}

    def clear(self) -> dict:
        with self.lock:
            cleared, refused = [], {}
            for m in self.motors.values():
                if m.latch is None:
                    continue
                if m.present and self._too_hot(m):
                    refused[m.name] = f"still {m.sample['temperature_c']} C; wait until it cools"
                    continue
                m.latch = None
                m.watch.reset()
                cleared.append(m.name)
            if cleared or refused:
                log({"event": "clear", "cleared": cleared, "refused": refused})
            return {"cleared": cleared, "refused": refused}

    def shutdown(self) -> None:
        """An energized motor must never outlive its guard."""
        with self.lock:
            if self.bus is None:
                return
            self._everything_off("guard exiting, torque off")
            self._drop_bus()


class Session(socketserver.StreamRequestHandler):
    """One connected app."""

    label = "?"
    port = None

    def handle(self):
        try:
            for line in self.rfile:
                try:
                    request = json.loads(line)
                    reply = {"result": self._run(request["op"], request["args"])}
                except MotorGuardError as exc:
                    reply = {"error": "guard", "message": str(exc)}
                except OSError as exc:
                    reply = {"error": "os", "message": str(exc)}
                except (ValueError, TypeError) as exc:
                    reply = {"error": "value", "message": str(exc)}
                except Exception as exc:  # noqa: BLE001
                    reply = {"error": "runtime", "message": str(exc)}
                self.wfile.write(json.dumps(reply).encode() + b"\n")
        except ConnectionError:
            pass  # the app died; its motors stay watched
        finally:
            if self.port is not None:
                self.port.end_session(self)

    def _run(self, op: str, args: list):
        guard: GuardServer = self.server
        if op == "open":
            path, self.label = args
            self.port = guard.port(path)
            self.port.ensure_open()
            return None
        if op == "bus":
            if self.port is None:
                raise MotorGuardError("open a port first")
            return self.port.command(self, args[0], args[1:])
        if op == "status":
            return guard.port(args[0]).status()
        if op == "clear":
            return guard.port(args[0]).clear()
        if op == "off":
            guard.port(None).all_off()
            return None
        if op == "stop":
            guard.stop_if_idle()
            return None
        raise MotorGuardError(f"unknown request '{op}'")


class GuardServer(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True

    def __init__(self, path: Path, limits: Limits, default_port: str):
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._only = open(f"{path}.lock", "w")  # noqa: SIM115 - held for the process's life
        try:
            fcntl.flock(self._only, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._only.close()
            raise SystemExit("motor guard is already running") from None
        path.unlink(missing_ok=True)
        super().__init__(str(path), Session)
        path.chmod(0o600)
        self.limits, self.default_port = limits, default_port
        self.ports = {}
        self._ports_lock = threading.Lock()
        self._done = threading.Event()
        self.port(None)
        self._watcher = threading.Thread(target=self._watch, name="watch")
        self._watcher.start()

    def port(self, path: str | None) -> GuardedPort:
        # Two names of one device must share one guard. The names are resolved on every
        # call: the by-id link does not exist while the arm is unplugged.
        path = path or self.default_port
        device = os.path.realpath(path)
        with self._ports_lock:
            for port in self.ports.values():
                if port.path == path or os.path.realpath(port.path) == device:
                    return port
            self.ports[path] = GuardedPort(path, self.limits)
            return self.ports[path]

    def _watch(self) -> None:
        last_error = {}
        while not self._done.is_set():
            started = time.monotonic()
            for key, port in list(self.ports.items()):
                try:
                    port.poll()
                    last_error.pop(key, None)
                except Exception as exc:  # noqa: BLE001 - the watch must never stop
                    text = f"{type(exc).__name__}: {exc}"
                    if last_error.get(key) != text:
                        last_error[key] = text
                        log({"event": "watch error", "port": port.path, "error": text})
            self._done.wait(max(0.0, self.limits.interval - (time.monotonic() - started)))

    def stop_if_idle(self) -> None:
        on = [name for port in self.ports.values() for name in port.may_be_energized()]
        if on:
            raise MotorGuardError(f"{', '.join(on)} may still be energized: move Home and release first")
        threading.Thread(target=self.shutdown, daemon=True).start()

    def server_close(self) -> None:
        self._done.set()
        self._watcher.join()
        for port in self.ports.values():
            port.shutdown()
        Path(self.server_address).unlink(missing_ok=True)
        super().server_close()
        self._only.close()


def serve() -> None:
    LOG_DIR.mkdir(exist_ok=True)
    port = os.path.expanduser(json.loads((ROOT / "config" / "arm.json").read_text())["port"])
    server = GuardServer(socket_path(), load_limits(), port)

    def on_signal(*_):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    log({"event": "guard started", "pid": os.getpid(), "python": sys.executable})
    try:
        server.serve_forever(poll_interval=0.2)
    finally:
        server.server_close()
        log({"event": "guard stopped"})
