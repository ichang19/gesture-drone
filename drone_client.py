"""Fly the drone from a script, through drone_server.py.

    from drone_client import Drone

    drone = Drone("my script")       # connects to the running drone_server.py
    drone.takeoff(0.3)               # waits until airborne
    drone.move(vx=0.2)               # m/s; keep calling (at least every 0.5 s) or it holds still
    drone.land()                     # waits until landed
    drone.kill()                     # emergency stop, motors off at once

Velocities are in the drone's own frame (vx forward, vy left), which matches the room
while the drone is not yawed. The server clamps speed, height and the fence.
If this script exits or crashes while flying, the server lands the drone.
"""
import threading
import time
from multiprocessing.connection import Client

ADDR = ("127.0.0.1", 8051)
AUTHKEY = b"gesture-drone-local"


class DroneError(RuntimeError):
    pass


class Drone:
    def __init__(self, name="script", log_dir=None):
        self._log_dir = str(log_dir) if log_dir else None   # None = the ground station's own flight_logs/
        try:
            self._conn = Client(ADDR, authkey=AUTHKEY)
        except ConnectionRefusedError:
            raise SystemExit("drone_server.py is not running. Start it in another terminal:  "
                             "python drone_server.py   (or  --sim  to practise)")
        self._lock = threading.Lock()
        self._call("hello", name)

    def _call(self, cmd, *args):
        with self._lock:
            self._conn.send((cmd, args))
            ok, value = self._conn.recv()
        if not ok:
            raise DroneError(value)
        return value

    # ---- reading
    def status(self):
        """Everything the dashboard shows, as a dict (x, y, z, roll, pitch, vbat, mode, ...)."""
        return self._call("status")

    def wait_connected(self, timeout=30):
        end = time.time() + timeout
        while time.time() < end:
            if self.status()["link_state"] == "connected":
                return
            time.sleep(0.3)
        raise DroneError("The drone did not connect. Is it switched on?")

    # ---- flying
    def takeoff(self, height=0.3, wait=True, timeout=20):
        self._call("takeoff", height, *([self._log_dir] if self._log_dir else []))
        if wait:
            self._wait_mode({"FLYING"}, timeout, "take off")

    def move(self, vx=0.0, vy=0.0, vz=0.0, yaw_rate=0.0):
        """Velocity command in m/s (and deg/s for yaw). Resend at least every 0.5 s."""
        return self._call("move", vx, vy, vz, yaw_rate)

    def set_height(self, z):
        return self._call("set_height", z)

    def rl(self, name, value):
        """Settings of the tilt-recovery firmware, e.g. rl("policy", 1). 0 = stock PID."""
        return self._call("rl", name, value)

    def gains(self, values=None):
        """PID gains for this script's next flight, e.g. gains({"rate_kp": 200}). Empty = stock. On the ground only."""
        self._call("gains", values)

    def land(self, wait=True, timeout=20, spot=None):
        """spot=(x, y): steer onto that point on the way down. (0, 0) is where it took off."""
        self._call("land", *([tuple(spot)] if spot else []))
        if wait:
            self._wait_mode({"IDLE", "KILLED"}, timeout, "land")

    def kill(self):
        self._call("kill")

    def phase(self, text):
        """A short label shown on the dashboard, e.g. 'HOVER TEST'."""
        self._call("phase", text)

    def close(self):
        self._conn.close()

    def _wait_mode(self, modes, timeout, what):
        end = time.time() + timeout
        while time.time() < end:
            mode = self.status()["mode"]
            if mode in modes:
                return mode
            if mode in ("IDLE", "KILLED") and "FLYING" in modes:
                raise DroneError(self.status().get("stop_reason") or f"Could not {what}: the flight was stopped (mode {mode}).")
            time.sleep(0.1)
        raise DroneError(f"Timed out waiting to {what}.")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
