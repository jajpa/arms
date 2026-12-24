"""Every rule checked end to end on simulated STS3215 servos. No hardware is touched.

The servos live on a virtual serial port and speak the real wire protocol, so the
driver, LeRobot, the socket and the guard process code are the ones used for real.
"""

import os
import subprocess
import sys
import tempfile
import threading
import time
import tty
from pathlib import Path

from . import MotorGuardError, client, hook
from .rules import ROOT, Limits, MotorWatch, load_limits

TORQUE, GOAL, MODE = 40, 42, 33
POSITION, LOAD, VOLTAGE, TEMPERATURE, STATUS = 56, 60, 62, 63, 65


class Servo:
    def __init__(self):
        self.mem = bytearray(128)
        self.put(3, 777)
        self.put(11, 4095)
        self.put(POSITION, 2000)
        self.put(GOAL, 0)  # as after a power cycle
        self.mem[VOLTAGE], self.mem[TEMPERATURE] = 120, 30
        self.wall = None  # position it cannot pass, going up
        self.floor = None  # the same, going down
        self.stuck_load = None  # load that never goes away, in 0.1 %
        self.silent = False

    def put(self, addr, value):
        self.mem[addr:addr + 2] = int(value).to_bytes(2, "little")

    def get(self, addr):
        return int.from_bytes(self.mem[addr:addr + 2], "little")

    def step(self):
        """Move towards the goal; push when something is in the way."""
        load = 0
        if self.mem[TORQUE]:
            pos, goal = self.get(POSITION), self.get(GOAL)
            down = 0x400 if goal < pos else 0  # the servo's sign bit for load
            pos += max(-30, min(30, goal - pos))
            load = down | 50
            if self.wall is not None and pos > self.wall:
                pos, load = self.wall, 620
            if self.floor is not None and pos < self.floor:
                pos, load = self.floor, down | 620
            self.put(POSITION, pos)
            load = self.stuck_load or load
        self.put(LOAD, load)


class ServoBus:
    """The servos behind a pseudo-terminal."""

    def __init__(self, ids):
        self.servos = {id: Servo() for id in ids}
        self.master, slave = os.openpty()
        tty.setraw(self.master)
        tty.setraw(slave)
        self.path = os.ttyname(slave)
        self._slave = slave
        threading.Thread(target=self._serve, daemon=True).start()

    def _answer(self, id, data=b""):
        servo = self.servos.get(id)
        if servo is None or servo.silent:
            return
        body = bytes([id, len(data) + 2, 0]) + bytes(data)
        os.write(self.master, b"\xff\xff" + body + bytes([~sum(body) & 0xFF]))

    def _read(self, id, addr, length):
        if id in self.servos:
            self.servos[id].step()
            self._answer(id, self.servos[id].mem[addr:addr + length])

    def _write(self, id, addr, data):
        self.servos[id].mem[addr:addr + len(data)] = data
        self._answer(id)
        if addr == 5:
            self.servos[data[0]] = self.servos.pop(id)

    def _serve(self):
        buf = b""
        while True:
            try:
                buf += os.read(self.master, 1024)
            except OSError:
                return
            while len(buf) >= 4 and len(buf) >= buf[3] + 4:
                id, length, op, args = buf[2], buf[3], buf[4], buf[5:buf[3] + 3]
                buf = buf[length + 4:]
                if op == 0x01:
                    for one in self.servos if id == 0xFE else [id]:
                        self._answer(one)
                elif op == 0x02:
                    self._read(id, args[0], args[1])
                elif op == 0x03:
                    if id in self.servos:
                        self._write(id, args[0], args[1:])
                elif op == 0x82:
                    for one in args[2:]:
                        self._read(one, args[0], args[1])
                elif op == 0x83:
                    addr, size = args[0], args[1]
                    for i in range(2, len(args), size + 1):
                        if args[i] in self.servos:
                            self.servos[args[i]].mem[addr:addr + size] = args[i + 1:i + 1 + size]


def refused(call, *args, text="", **kwargs):
    try:
        call(*args, **kwargs)
    except MotorGuardError as exc:
        assert text in str(exc), f"refused for the wrong reason: {exc}"
        return True
    raise AssertionError(f"{call} was not refused")


def wait_for(condition, seconds, what):
    started = time.monotonic()
    while not condition():
        assert time.monotonic() - started < seconds, f"timed out waiting for {what}"
        time.sleep(0.01)
    return time.monotonic() - started


def check_rules():
    """Exact timing on a made-up clock, at the documented thresholds."""
    lim = Limits()

    def first(load=0.0, temp=30.0, until=100.0, status=0, dip_at=None):
        watch = MotorWatch(lim)
        for tick in range(round(until * 10)):
            t = tick / 10
            now = 0.0 if dip_at is not None and dip_at[0] <= t < dip_at[1] else load
            verdict = watch.judge(t, now, temp, status)
            if verdict:
                return verdict.reason, t
        return None

    assert first(load=49.9) is None
    assert first(load=50.0) == ("load", 1.0)
    assert first(load=-70.0) == ("load", 1.0), "either direction"
    assert first(load=70.0, until=1.0) is None
    # A flicker does not hide a stall; a real pause restarts the clock.
    assert first(load=70.0, dip_at=(0.5, 0.7)) == ("load", 1.0)
    assert first(load=70.0, dip_at=(0.5, 1.0)) == ("load", 2.0)
    assert first(temp=40.0) is None
    assert first(temp=41.0) == ("temperature", 0.4)
    watch = MotorWatch(lim)
    for i in range(100):  # wrong reads come alone or in short runs
        assert watch.judge(i / 10, 0.0, 55.0 if i % 10 < 4 else 34.0) is None
    assert first(status=0x04) == ("alarm", 10.0)


def check_hook():
    """The bus is replaced whichever way, and in whichever order, it gets imported."""
    for code in (
        "import motor_guard.hook, lerobot.motors, rustypot",
        "import motor_guard.hook, rustypot",
        "import motor_guard.hook, rustypot.rustypot as rustypot",
        "import rustypot.rustypot as rustypot, motor_guard.hook",
        "import lerobot.motors, rustypot, motor_guard.hook",
        "import motor_guard.hook, lerobot.scripts.lerobot_calibrate, rustypot",
    ):
        code += "; assert rustypot.Bus.__name__ == 'GuardedBus', 'the real bus is reachable'"
        subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)


def run():
    check_hook()
    print("ok  LeRobot and scripts get the guarded bus, in any import order")

    from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus

    from .server import GuardServer

    check_rules()
    print("ok  rules: 50% for 1.0 s, above 40 C, flicker, bad readings")

    limits = load_limits()
    assert limits == Limits(motors=limits.motors), "config/motor_guard.json differs from the agreed limits"
    names = {id: name for name, id in limits.motors.items()}
    sim = ServoBus(names)
    server_path = Path(tempfile.mkdtemp()) / "guard.sock"
    server = GuardServer(server_path, limits, sim.path)
    threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
    client.GuardedBus.server = server_path

    def connect():
        bus = SerialMotorsBus(sim.path, {n: Motor(i, "sts3215", MotorNormMode.DEGREES)
                                         for n, i in limits.motors.items()})
        bus.connect()
        return bus

    def state(name):
        return client.status(server=server_path)["motors"][name]

    def goal(name, value):
        bus.sync_write("Goal_Position", {name: value}, normalize=False)

    def drive_until_refused(goals, seconds=5.0):
        """What a motion loop does: 50 goals a second."""
        started = time.monotonic()
        while time.monotonic() - started < seconds:
            try:
                bus.sync_write("Goal_Position", goals, normalize=False)
            except MotorGuardError:
                return time.monotonic() - started
            time.sleep(0.02)
        raise AssertionError("the guard never stopped the motion")

    try:
        bus = connect()
        pan, lift, elbow, wrist, roll, grip = (sim.servos[i] for i in range(1, 7))

        try:
            hook.open_real_bus(sim.path, 1_000_000, 0.05, {})
            raise AssertionError("the port could be opened a second time")
        except OSError:
            pass
        try:
            os.close(os.open(sim.path, os.O_RDWR | os.O_NOCTTY))
            raise AssertionError("the port could be opened directly")
        except OSError:
            pass
        import rustypot
        assert refused(rustypot.Sts3215PyController, sim.path, 1_000_000, 0.05, text="blocked")
        print("ok  nothing else can open the port")

        bus.enable_torque()
        time.sleep(0.3)
        assert pan.get(POSITION) == 2000, f"lunged to {pan.get(POSITION)}"
        print("ok  energizing holds still instead of lunging to a stale goal")

        goal("shoulder_pan", 2300)
        wait_for(lambda: pan.get(POSITION) == 2300, 3, "a free move")
        reading = bus.sync_read("Present_Position", normalize=False)
        assert reading["shoulder_pan"] == 2300 and len(reading) == 6
        assert client.status(server=server_path)["events"] == []
        print("ok  a free move runs untouched, with feedback")

        def back_on(name):
            """Clear the guard and energize again, as a person would."""
            time.sleep(limits.hold_seconds)
            assert client.clear(server=server_path)["cleared"] == [name]
            bus.enable_torque(name)

        elbow.wall = 2100
        took = drive_until_refused({"elbow_flex": 2600, "wrist_flex": 2050})
        assert 0.9 < took < 1.8, took
        assert elbow.mem[TORQUE] == 0, "the stalled motor still has torque"
        assert all(s.mem[TORQUE] for s in (pan, lift, wrist, roll, grip)), "the other joints must hold"
        assert state("elbow_flex")["latch"]["reason"] == "load"
        assert refused(goal, "wrist_flex", 2060, text="motion stopped")
        time.sleep(limits.hold_seconds)
        assert refused(goal, "elbow_flex", 1900, text="clear the guard")
        assert refused(bus.enable_torque, "elbow_flex", text="clear the guard")
        goal("wrist_flex", 2060)
        elbow.wall = None
        back_on("elbow_flex")
        print(f"ok  a stalled motor loses its torque {took:.1f} s into the move, and stays off until cleared")

        elbow.floor = elbow.get(POSITION) - 50
        took = drive_until_refused({"elbow_flex": 1500})
        assert took > 0.9 and elbow.mem[TORQUE] == 0, took
        elbow.floor = None
        back_on("elbow_flex")
        goal("shoulder_pan", 1000)  # a long way down, at a negative load
        wait_for(lambda: pan.get(POSITION) == 1000, 5, "a free move down")
        assert state("shoulder_pan")["state"] == "ok"
        goal("shoulder_pan", 2300)
        wait_for(lambda: pan.get(POSITION) == 2300, 5, "the move back")
        print("ok  the same downwards, where the servo reports negative load")

        # A single long-range goal has no loop to interrupt: the others must be frozen.
        elbow.stuck_load = 620
        roll.put(POSITION, 0)
        far = threading.Event()

        def crawl():  # hold roll far from its goal
            while not far.is_set():
                roll.put(POSITION, 500)
                time.sleep(0.001)

        threading.Thread(target=crawl, daemon=True).start()
        goal("wrist_roll", 3500)
        wait_for(lambda: state("elbow_flex")["state"] == "disabled", 3, "the torque cut")
        assert roll.get(GOAL) < 1000, f"wrist_roll still heading for {roll.get(GOAL)}"
        far.set()
        elbow.stuck_load = None
        back_on("elbow_flex")
        print("ok  a torque cut also freezes the joints that are still travelling")

        lift.mem[TEMPERATURE] = 41
        took = wait_for(lambda: lift.mem[TORQUE] == 0, 2, "the overheat torque-off")
        assert "shoulder_lift" in client.clear(server=server_path)["refused"]
        assert refused(bus.enable_torque, "shoulder_lift", text="torque off")
        lift.mem[TEMPERATURE] = 38
        time.sleep(0.3)
        assert client.clear(server=server_path)["cleared"] == ["shoulder_lift"]
        print(f"ok  41 C cuts the torque in {took:.2f} s; clearing is refused until it cools")

        assert refused(bus.write, "Operating_Mode", "wrist_flex", 1, text="position mode")
        assert refused(bus.set_baudrate, 115200, text="torque off before")
        pan.stuck_load = 620
        grip.silent = True
        time.sleep(limits.blind_seconds + 0.2)
        assert refused(goal, "gripper", 2100)
        wait_for(lambda: pan.mem[TORQUE] == 0, 3, "the torque cut with a motor missing")
        pan.stuck_load, grip.silent = None, False
        wait_for(lambda: state("gripper")["state"] == "ok", 4, "the gripper to come back")
        back_on("shoulder_pan")
        print("ok  a motor that stops reporting may not be driven, and does not blind the rest")

        other = connect()
        assert other.read("Present_Position", "wrist_flex", normalize=False)
        assert refused(other.write, "Goal_Position", "wrist_flex", 2100, normalize=False, text="in use by")
        assert refused(other.disable_torque, "wrist_flex", text="in use by")
        assert wrist.mem[TORQUE] == 1
        client.request("off", server=server_path)
        assert not any(s.mem[TORQUE] for s in sim.servos.values())
        bus.enable_torque()
        # A motor that goes silent while on is the one most in need of the torque-off.
        roll.silent = True
        wait_for(lambda: state("wrist_roll")["state"] == "missing", 3, "the motor to go missing")
        assert refused(client.request, "stop", server=server_path, text="wrist_roll")
        try:
            client.request("off", server=server_path)
            raise AssertionError("an unconfirmed torque-off was reported as done")
        except RuntimeError as exc:
            assert "wrist_roll" in str(exc), exc
        assert not any(s.mem[TORQUE] for s in sim.servos.values()), "a silent motor was skipped"
        roll.silent = False
        wait_for(lambda: state("wrist_roll")["state"] == "ok", 4, "the motor to come back")
        bus.enable_torque()
        print("ok  'off' also reaches a motor that stopped answering, and says it is unconfirmed")

        print("ok  a second app may read, not drive or drop the arm; 'off' cuts all torque")

        bus.disconnect(disable_torque=False)
        wrist.mem[TEMPERATURE] = 30
        roll.mem[TEMPERATURE] = 45
        wait_for(lambda: roll.mem[TORQUE] == 0, 2, "torque-off with no app connected")
        client.clear(server=server_path)
        other.enable_torque("wrist_flex")
        print("ok  the watch goes on after the app is gone, and control passes on")
        other.disconnect(disable_torque=False)
        assert refused(client.request, "stop", server=server_path, text="energized")

        # As when the guard starts before the arm is plugged in: the link appears later.
        with tempfile.TemporaryDirectory() as folder:
            late, link = ServoBus([1]), Path(folder) / "by-id"
            unplugged = server.port(str(link))
            link.symlink_to(late.path)
            assert server.port(str(link)) is unplugged and server.port(late.path) is unplugged
            wait_for(lambda: unplugged.bus is not None, 4, "the late port to open")
            assert client.status(str(link), server=server_path)["open"]
        print("ok  an arm plugged in after the guard started is still one port")

        fresh = ServoBus([1])
        arm = SerialMotorsBus(fresh.path, {"elbow_flex": Motor(3, "sts3215", MotorNormMode.DEGREES)})
        arm.setup_motor("elbow_flex")
        assert list(fresh.servos) == [3]
        arm.disconnect(disable_torque=False)
        print("ok  a new motor can be given its ID through the guard")
    finally:
        server.shutdown()
        server.server_close()
        client.GuardedBus.server = None
    assert not any(s.mem[TORQUE] for s in sim.servos.values())
    print("ok  the guard cuts all torque when it exits")
    print("selftest OK")
