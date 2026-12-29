"""Always-on ground station for the Crazyflie.

Start it once in its own terminal and leave it running:

    python drone_server.py          # real drone over the Crazyradio
    python drone_server.py --sim    # simulated drone, for trying things without flying

It does three things:
  1. Owns the radio. It finds the drone, connects, and reconnects by itself when the
     drone is switched off and on again.
  2. Serves the dashboard at http://localhost:8050, live all the time.
  3. Flies the drone for your scripts. Scripts use drone_client.Drone, which sends commands
     here (only one program can use the radio, so scripts go through the server).

Safety built in:
  - KILL on the dashboard (or the K key) cuts the motors at once.
  - Take-off is refused if the battery is low, the Flow deck is missing, or the drone is
    tumbled or locked.
  - If the flying script stops sending commands for 0.5 s, the drone holds still; if the
    script exits or crashes, the drone lands.
  - A soft fence keeps the drone inside FENCE_XY metres of its take-off point.
  - Every flight is recorded to flight_logs/ automatically (or the folder the flying script asks for).
"""
import argparse
import csv
import json
import math
import queue
import random
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from multiprocessing.connection import Listener
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAGE = HERE / "dashboard.html"
LOG_DIR = HERE / "flight_logs"
WEB_PORT = 8050
CONTROL_ADDR = ("127.0.0.1", 8051)
AUTHKEY = b"gesture-drone-local"

# ---------------------------------------------------------------- safety limits
MIN_TAKEOFF_V = 3.8      # V
MAX_HEIGHT = 1.2         # m
MIN_HEIGHT = 0.15        # m, lowest a script may command while flying
MAX_SPEED = 0.5          # m/s, horizontal and vertical command limit
MAX_YAW_RATE = 90        # deg/s
FENCE_XY = 0.8           # m from the take-off point
CLIMB_RATE = 0.3         # m/s during take-off
LAND_RATE = 0.25         # m/s during landing
STALE_S = 0.5            # no command for this long while flying -> hold still
CONTROL_HZ = 50
# Flow deck floor score ("squal"). In 41 good flights it averaged 22 to 129 on the ground and 95 to 126 while climbing past 0.15-0.3 m.
# In poor light it was 49 to 55 (the position jumped) and 0 (it lost control), so take-off is stopped below these.
FLOOR_GROUND, FLOOR_CLIMB = 10, 70

# ---------------------------------------------------------------- telemetry
# Each log block is one radio packet: at most 26 bytes of data.
LOG_BLOCKS = [
    ("pose", 20, [("stateEstimate.x", "float"), ("stateEstimate.y", "float"), ("stateEstimate.z", "float"),
                  ("stabilizer.roll", "float"), ("stabilizer.pitch", "float"), ("stabilizer.yaw", "float")]),
    ("rates", 20, [("stateEstimate.vx", "float"), ("stateEstimate.vy", "float"), ("stateEstimate.vz", "float"),
                   ("gyro.x", "float"), ("gyro.y", "float"), ("gyro.z", "float")]),
    ("health", 100, [("pm.vbat", "float"), ("ctrltarget.z", "float"),
                     ("motor.m1", "uint16_t"), ("motor.m2", "uint16_t"), ("motor.m3", "uint16_t"),
                     ("motor.m4", "uint16_t"), ("range.zrange", "uint16_t"), ("supervisor.info", "uint16_t"),
                     ("motion.squal", "uint8_t"), ("radio.rssi", "uint8_t"), ("pm.state", "int8_t")]),
]
SHORT = {
    "stateEstimate.x": "x", "stateEstimate.y": "y", "stateEstimate.z": "z",
    "stabilizer.roll": "roll", "stabilizer.pitch": "pitch", "stabilizer.yaw": "yaw",
    "stateEstimate.vx": "vx", "stateEstimate.vy": "vy", "stateEstimate.vz": "vz",
    "gyro.x": "gx", "gyro.y": "gy", "gyro.z": "gz",
    "pm.vbat": "vbat", "ctrltarget.z": "z_target",
    "motor.m1": "m1", "motor.m2": "m2", "motor.m3": "m3", "motor.m4": "m4",
    "range.zrange": "zrange_mm", "supervisor.info": "sup", "motion.squal": "squal",
    "radio.rssi": "rssi", "pm.state": "pm_state",
}
# Only sent by the tilt-recovery firmware (a neural network can take over from the stock PID).
RL_BLOCK = ("rl", 50, [("rlt.active", "uint8_t"), ("rlt.guard", "uint8_t"), ("rlt.tilt", "float"), ("rlt.jerk", "float"),
                       ("rlt.shake", "float"), ("rlt.thrust", "float"), ("rlt.wx", "float"), ("rlt.wy", "float")])
SHORT.update({v: "rl_" + v.split(".")[1] for v, _ in RL_BLOCK[2]})
CSV_COLUMNS = ["t", "mode", "phase"] + list(SHORT.values()) + ["link", "cmd_vx", "cmd_vy", "cmd_yaw_rate", "cmd_z"]

# supervisor.info bits (crazyflie-firmware src/modules/src/supervisor.c)
SUP_CAN_ARM, SUP_ARMED, SUP_CAN_FLY, SUP_FLYING, SUP_TUMBLED, SUP_LOCKED, SUP_CRASHED = 1, 2, 8, 16, 32, 64, 128


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


class Hub:
    """Shared state: telemetry, events, and everything the dashboard shows."""

    def __init__(self):
        self.lock = threading.Lock()
        self.t0 = time.time()
        self.state = {"link_state": "searching", "uri": None, "mode": "IDLE", "phase": "",
                      "pilot": None, "flight_s": None, "recording": False, "sim": False,
                      "info": {}, "link": None}
        self.events = []          # (id, t, kind, text)
        self._event_id = 0
        self.listeners = []       # queues of SSE clients
        self.recorder = Recorder(self)
        self.last_rx = {}         # log block name -> time of last packet
        self.connected_at = time.time()

    def clear_telemetry(self):
        """Forget readings from a previous connection, so nothing stale is shown."""
        with self.lock:
            for k in SHORT.values():
                self.state.pop(k, None)
            self.last_rx = {}
            self.connected_at = time.time()
            self.state["stale"] = []

    def stale_blocks(self, max_age=2.0):
        with self.lock:
            now = time.time()   # a block with no packet yet counts from the moment we connected
            return [b for b, _, _ in LOG_BLOCKS if now - self.last_rx.get(b, self.connected_at) > max_age]

    def now(self):
        return round(time.time() - self.t0, 3)

    def update(self, values, record=False, block=None):
        with self.lock:
            self.state.update(values)
            self.state["t"] = self.now()
            if block:
                self.last_rx[block] = time.time()
            if record:
                self.recorder.write(self.state)

    def set(self, **kw):
        with self.lock:
            self.state.update(kw)

    def get(self, key, default=None):
        with self.lock:
            return self.state.get(key, default)

    def snapshot(self):
        with self.lock:
            return dict(self.state)

    def event(self, kind, text):
        """kind: info | warn | error | firmware"""
        with self.lock:
            self._event_id += 1
            ev = {"id": self._event_id, "t": time.strftime("%H:%M:%S"), "kind": kind, "text": text}
            self.events.append(ev)
            self.events = self.events[-300:]
            listeners = list(self.listeners)
        if kind != "firmware":
            print(f"[{ev['t']}] {text}")
        for q in listeners:
            q.put(("log", json.dumps(ev)))


class Recorder:
    def __init__(self, hub):
        self.hub = hub
        self.file = None
        self.writer = None
        self.path = None

    def start(self, folder=None):
        if self.file:
            return
        folder = Path(folder) if folder else LOG_DIR
        folder.mkdir(exist_ok=True)
        self.path = folder / time.strftime("%Y%m%d_%H%M%S.csv")
        self.file = open(self.path, "w", newline="")
        self.writer = csv.DictWriter(self.file, CSV_COLUMNS, extrasaction="ignore")
        self.writer.writeheader()
        self.hub.state["recording"] = True

    def stop(self):
        if not self.file:
            return None
        self.file.close()
        self.file = self.writer = None
        self.hub.state["recording"] = False
        return self.path

    def write(self, row):  # called with hub.lock held
        if self.writer:
            self.writer.writerow(row)


# ================================================================ drone links
class RealLink:
    """Talks to the real Crazyflie through cflib. Reconnects forever."""

    def __init__(self, hub):
        self.hub = hub
        self.cf = None
        self.connected = threading.Event()

    def run(self):
        import cflib.crtp
        cflib.crtp.init_drivers()
        while True:
            try:
                uri = self._find()
                if uri:
                    self._session(uri)
            except Exception as e:  # keep the server alive whatever happens
                self.hub.event("error", f"Radio error: {e}")
            self.connected.clear()
            self.hub.set(link_state="searching", uri=None, link=None)
            time.sleep(1.0)

    def _find(self):
        import cflib.crtp
        found = [u for u, _ in cflib.crtp.scan_interfaces()]
        radios = [u for u in found if u.startswith("radio://")]
        return (radios or [u for u in found if u.startswith("usb://")] or [None])[0]

    def _session(self, uri):
        from cflib.crazyflie import Crazyflie
        from cflib.crazyflie.log import LogConfig

        cf = Crazyflie(rw_cache=str(HERE / "cf_cache"))
        ready, gone = threading.Event(), threading.Event()
        cf.fully_connected.add_callback(lambda u: ready.set())
        cf.connection_failed.add_callback(lambda u, m: (self.hub.event("warn", f"Connection failed: {m}"), gone.set()))
        cf.connection_lost.add_callback(lambda u, m: (self.hub.event("warn", f"Connection lost: {m}"), gone.set()))
        cf.disconnected.add_callback(lambda u: gone.set())

        self.hub.set(link_state="connecting", uri=uri)
        cf.open_link(uri)
        if not ready.wait(15) or gone.is_set():
            cf.close_link()
            return

        self.cf = cf
        self.hub.clear_telemetry()
        # firmware console -> event log
        buf = {"s": ""}

        def on_console(text):
            buf["s"] += text
            while "\n" in buf["s"]:
                line, buf["s"] = buf["s"].split("\n", 1)
                if line.strip():
                    self.hub.event("firmware", line.strip())
        cf.console.receivedChar.add_callback(on_console)
        cf.link_statistics.link_quality_updated.add_callback(lambda q: self.hub.set(link=round(q)))

        has_rl = cf.log.toc.get_element_by_complete_name("rlt.active") is not None
        for name, period, variables in LOG_BLOCKS + ([RL_BLOCK] if has_rl else []):
            lc = LogConfig(name=name, period_in_ms=period)
            for var, kind in variables:
                if cf.log.toc.get_element_by_complete_name(var) is not None:
                    lc.add_variable(var, kind)
            try:
                cf.log.add_config(lc)
                record = name == "pose"
                lc.data_received_cb.add_callback(
                    lambda ts, data, conf, record=record, block=name: self.hub.update(
                        {SHORT[k]: v for k, v in data.items()}, record=record, block=block))
                lc.error_cb.add_callback(
                    lambda conf, msg: self.hub.event("warn", f"Log block {conf.name} error: {msg}"))
                lc.start()
            except Exception as e:
                self.hub.event("warn", f"Could not start log block {name}: {e}")

        info = {"flow_deck": self._param("deck.bcFlow2") == "1",
                "controller": {"0": "auto", "1": "PID", "2": "Mellinger", "3": "INDI", "4": "Brescianini",
                               "5": "Lee", "6": "Out-of-tree"}.get(self._param("stabilizer.controller"), "?")}
        rev = self._param("firmware.revision0")
        if rev:
            info["firmware"] = f"{int(rev):08x}"[:7]
        self.hub.set(link_state="connected", info=info)
        self.connected.set()
        self.hub.event("info", f"Connected to {uri}")
        if not info["flow_deck"]:
            self.hub.event("warn", "Flow deck not detected. Check it is mounted, arrow to the front.")

        gone.wait()
        self.connected.clear()
        self.cf = None
        try:
            cf.close_link()
        except Exception:
            pass

    def _param(self, name):
        try:
            return str(self.cf.param.get_value(name))
        except Exception:
            return None

    # --- commands, used by the flight manager
    def hover(self, vx, vy, yaw_rate, z):
        self.cf.commander.send_hover_setpoint(vx, vy, yaw_rate, z)

    def stop_motors(self):
        self.cf.commander.send_stop_setpoint()
        self.cf.commander.send_notify_setpoint_stop()

    def recover_crash(self):
        if self.cf:
            self.cf.supervisor.send_crash_recovery_request()

    def emergency_stop(self):
        if self.cf:
            self.cf.supervisor.send_emergency_stop()

    def arm(self, on):
        self.cf.supervisor.send_arming_request(on)

    def rl_param(self, name, value):
        if self.hub.get("rl_active") is None:
            raise RuntimeError("The drone does not have the tilt-recovery firmware.")
        self.cf.param.set_value("rlt." + name, str(value))

    def reset_estimator(self):
        self.cf.param.set_value("kalman.resetEstimation", "1")
        time.sleep(0.1)
        self.cf.param.set_value("kalman.resetEstimation", "0")


    def set_gains(self, gains):
        """Writes PID gains and reads them back from the drone. They last until the drone is switched off."""
        for name, value in gains.items():
            self.cf.param.set_value(name, str(int(round(value)) if name.endswith("thrustMin") else value))
        end, wrong = time.time() + 3.0, list(gains)
        while wrong and time.time() < end:
            time.sleep(0.05)
            wrong = [n for n in wrong if not abs(float(self._param(n) or "nan") - gains[n]) <= max(1e-3 * abs(gains[n]), 0.51 if n.endswith("thrustMin") else 0)]
        if wrong:
            raise RuntimeError(f"The drone did not confirm these PID gains: {', '.join(wrong)}. Switch it off and on.")


class SimLink:
    """A pretend drone with the same interface, so the dashboard and scripts can be
    tried without flying. Physics are rough on purpose."""

    def __init__(self, hub):
        self.hub = hub
        self.connected = threading.Event()
        self.s = dict(x=0.0, y=0.0, z=0.0, vx=0.0, vy=0.0, vz=0.0, yaw=0.0, roll=0.0, pitch=0.0,
                      vbat=4.12, armed=False, locked=False, motors_on=False, tumbled=False)
        self.cmd = None          # (vx, vy, yaw_rate, z, time)
        self.lock = threading.Lock()

    def run(self):
        self.hub.set(link_state="connecting", uri="sim://0", sim=True)
        time.sleep(1.0)
        self.hub.set(link_state="connected", info={"flow_deck": True, "controller": "PID", "firmware": "sim"})
        self.connected.set()
        self.hub.event("info", "Connected to the simulated drone")
        self.hub.event("firmware", "SYS: Crazyflie 2.1 Brushless (simulated) is up and running!")
        dt, n = 0.02, 0
        while True:
            self._step(dt)
            n += 1
            s = self.s
            self.hub.update({"x": s["x"], "y": s["y"], "z": s["z"], "roll": s["roll"], "pitch": s["pitch"],
                             "yaw": s["yaw"], "vx": s["vx"], "vy": s["vy"], "vz": s["vz"],
                             "gx": random.gauss(0, 1.5), "gy": random.gauss(0, 1.5), "gz": random.gauss(0, 1)},
                            record=n % 2 == 0, block="pose")
            self.hub.last_rx["rates"] = time.time()
            if n % 5 == 0:
                hover = 0.45 + 0.05 * (4.2 - s["vbat"])
                m = [0] * 4
                if s["motors_on"]:
                    tilt_r, tilt_p = s["roll"] / 60, s["pitch"] / 60
                    m = [hover - tilt_r - tilt_p, hover - tilt_r + tilt_p, hover + tilt_r + tilt_p, hover + tilt_r - tilt_p]
                sup = (0 if s["locked"] else SUP_CAN_ARM) | (SUP_ARMED if s["armed"] else 0) | \
                      (SUP_CAN_FLY if s["armed"] else 0) | (SUP_FLYING if s["z"] > 0.03 else 0) | \
                      (SUP_LOCKED if s["locked"] else 0) | (SUP_TUMBLED | SUP_CRASHED if s["tumbled"] else 0)
                with self.lock:
                    zt = self.cmd[3] if self.cmd else 0.0
                self.hub.update({"vbat": s["vbat"] - (0.25 if s["motors_on"] else 0) + random.gauss(0, 0.004),
                                 "z_target": zt, "m1": int(clamp(m[0], 0, 1) * 65535), "m2": int(clamp(m[1], 0, 1) * 65535),
                                 "m3": int(clamp(m[2], 0, 1) * 65535), "m4": int(clamp(m[3], 0, 1) * 65535),
                                 "zrange_mm": int(s["z"] * 1000 + random.gauss(0, 3)), "sup": sup,
                                 "squal": 0 if s["z"] < 0.08 else random.randint(90, 120),
                                 "rssi": random.randint(38, 46), "pm_state": 0, "link": 100}, block="health")
            time.sleep(dt)

    def _step(self, dt):
        s = self.s
        with self.lock:
            cmd = self.cmd
        if cmd and time.time() - cmd[4] > 0.5:   # firmware stabilize timeout
            cmd = None
        if s["motors_on"] and cmd:
            vx, vy, yr, zt = cmd[:4]
            ax, ay = (vx - s["vx"]) / 0.35, (vy - s["vy"]) / 0.35
            s["vx"] += ax * dt + random.gauss(0, 0.004)
            s["vy"] += ay * dt + random.gauss(0, 0.004)
            s["vz"] = clamp((zt - s["z"]) * 3.0, -0.6, 0.6)
            s["yaw"] = (s["yaw"] + yr * dt + 180) % 360 - 180
            s["pitch"] += (clamp(-ax * 5, -25, 25) - s["pitch"]) * 0.2
            s["roll"] += (clamp(ay * 5, -25, 25) - s["roll"]) * 0.2
            s["vbat"] -= 0.00025 * dt * 50
        else:
            s["vx"] *= 0.9
            s["vy"] *= 0.9
            s["vz"] = -1.5 if s["z"] > 0 else 0.0
            s["roll"] *= 0.9
            s["pitch"] *= 0.9
        s["x"] += s["vx"] * dt
        s["y"] += s["vy"] * dt
        s["z"] = max(0.0, s["z"] + s["vz"] * dt)
        if s["z"] == 0:
            s["vx"] = s["vy"] = 0.0

    def hover(self, vx, vy, yaw_rate, z):
        with self.lock:
            self.cmd = (vx, vy, yaw_rate, z, time.time())
        if self.s["armed"] and not self.s["locked"]:
            self.s["motors_on"] = True

    def stop_motors(self):
        with self.lock:
            self.cmd = None
        self.s["motors_on"] = False

    def recover_crash(self):
        pass

    def emergency_stop(self):
        self.stop_motors()
        self.s["locked"] = True
        self.hub.event("firmware", "SUPERVISOR: Emergency stop, locked. Restart drone_server.py to reset the simulated drone.")

    def arm(self, on):
        self.s["armed"] = on and not self.s["locked"]

    def rl_param(self, name, value):         # pretends to switch; the simulated drone keeps flying the same way
        if name == "policy":
            self.hub.set(rl_active=int(float(value) > 0), rl_guard=0, rl_jerk=0.002, rl_shake=3.0, rl_tilt=1.0)

    def set_gains(self, gains):
        self.gains = dict(gains)

    def reset_estimator(self):
        self.s.update(x=0.0, y=0.0)


# ================================================================ flight manager
# PID gains a script may change (tilt-recovery project): short name -> (firmware settings, stock value of the Crazyflie Brushless)
GAINS = {
    "rate_kp": (("pid_rate.roll_kp", "pid_rate.pitch_kp"), 200.0), "rate_ki": (("pid_rate.roll_ki", "pid_rate.pitch_ki"), 400.0),
    "rate_kd": (("pid_rate.roll_kd", "pid_rate.pitch_kd"), 2.5), "att_kp": (("pid_attitude.roll_kp", "pid_attitude.pitch_kp"), 6.0),
    "att_ki": (("pid_attitude.roll_ki", "pid_attitude.pitch_ki"), 3.0), "yawrate_kp": (("pid_rate.yaw_kp",), 120.0),
    "vel_kp": (("velCtlPid.vxKp", "velCtlPid.vyKp"), 25.0), "vel_ki": (("velCtlPid.vxKi", "velCtlPid.vyKi"), 1.0),
    "tilt_limit": (("posCtlPid.rLimit", "posCtlPid.pLimit"), 20.0), "pos_kp": (("posCtlPid.xKp", "posCtlPid.yKp"), 2.0),
    "vz_kp": (("velCtlPid.vzKp",), 25.0), "vz_ki": (("velCtlPid.vzKi",), 15.0), "z_kp": (("posCtlPid.zKp",), 2.0),
    "thrust_min": (("posCtlPid.thrustMin",), 20000.0)}


class FlightManager:
    """Turns simple commands (take off, move, land, kill) into a steady 50 Hz setpoint stream."""

    def __init__(self, hub, link):
        self.hub, self.link = hub, link
        self.lock = threading.Lock()
        self.mode = "IDLE"            # IDLE, PREFLIGHT, TAKEOFF, FLYING, LANDING, KILLED
        self.pilot = None             # id of the client that is flying
        self.target_h = 0.3
        self.z_cmd = 0.0
        self.v = (0.0, 0.0, 0.0, 0.0)  # vx, vy, vz, yaw_rate
        self.last_cmd = 0.0
        self.takeoff_t = None
        self.land_t = None
        self.land_spot = (0.0, 0.0)
        self.floor_seen = []
        self._stale_warned = False
        self.gains_by = "unknown"     # None = stock PID gains; otherwise the client that changed them
        threading.Thread(target=self._loop, daemon=True).start()

    # --- requests
    def preflight_problems(self):
        st = self.hub.snapshot()
        problems = []
        if st["link_state"] != "connected":
            return ["The drone is not connected."]
        if not st["info"].get("flow_deck"):
            problems.append("The Flow deck is not detected.")
        v = st.get("vbat")
        if v is None or v < MIN_TAKEOFF_V:
            problems.append(f"The battery is {v or 0:.2f} V, below {MIN_TAKEOFF_V} V. Charge it first.")
        sup = st.get("sup", 0)
        if sup & SUP_LOCKED:
            problems.append("The drone is locked after an emergency stop. Switch it off and on again.")
        if sup & SUP_TUMBLED:
            problems.append("The drone is upside down or tilted. Put it flat on the ground.")
        if sup & SUP_CRASHED:
            problems.append("The drone registered a crash. Press Clear crash on the dashboard, "
                            "or switch the drone off and on.")
        stale = self.hub.stale_blocks()
        if stale:
            problems.append(f"Readings have stopped updating ({', '.join(stale)}). "
                            "Switch the drone off and on so the station reconnects.")
        return problems

    def takeoff(self, client, height, log_dir=None):
        if log_dir and not Path(log_dir).parent.is_dir():
            raise RuntimeError(f"The log folder {log_dir} does not exist.")
        with self.lock:
            if self.mode != "IDLE":
                raise RuntimeError(f"Cannot take off while {self.mode.lower()}.")
            problems = self.preflight_problems()
            if problems:
                raise RuntimeError(" ".join(problems))
            self.mode, self.pilot = "PREFLIGHT", client
            self.hub.set(stop_reason="")
            self.target_h = clamp(height, MIN_HEIGHT, MAX_HEIGHT)
        self._publish()
        threading.Thread(target=self._takeoff_sequence, args=(log_dir,), daemon=True).start()

    def _takeoff_sequence(self, log_dir=None):
        self.hub.event("info", f"Take-off to {self.target_h:.2f} m requested by {self.pilot}")
        self._rl_off()
        if self.gains_by not in (None, self.pilot):      # never fly on gains that another script left behind
            try:
                self._write_gains(None)
                self.gains_by = None
            except Exception as e:
                self.hub.event("warn", f"Take-off cancelled: {e}")
                with self.lock:
                    self.mode, self.pilot = "IDLE", None
                return
        self.hub.recorder_start(log_dir)
        self.link.reset_estimator()
        time.sleep(1.5)                       # let the estimator settle
        with self.lock:
            if self.mode != "PREFLIGHT":
                return
            view = self.hub.get("squal") or 0
            if view < FLOOR_GROUND and not self.hub.get("sim"):
                seen = []
                for _ in range(10):              # look for one more second before giving up
                    time.sleep(0.1)
                    seen.append(self.hub.get("squal") or 0)
                view = sum(seen) / len(seen)
                if view < FLOOR_GROUND:
                    self.mode, self.pilot, self.land_t = "IDLE", None, time.time()
                    self._cannot_see(view, "Take-off cancelled")
                    return
            self.floor_seen = []
            self.link.arm(True)
        time.sleep(1.0)
        with self.lock:
            if self.mode != "PREFLIGHT":
                return
            self.z_cmd, self.v, self.last_cmd = 0.0, (0, 0, 0, 0), time.time()
            self.mode, self.takeoff_t = "TAKEOFF", time.time()

    def _cannot_see(self, view, what):
        why = f"{what}: the drone cannot see the floor (score {view:.0f}). Turn on more light, or wipe the Flow deck's lens."
        self.hub.set(stop_reason=why)
        self.hub.event("error", why)

    def move(self, client, vx, vy, vz, yaw_rate):
        with self.lock:
            if client != self.pilot or self.mode not in ("TAKEOFF", "FLYING"):
                return False
            self.v = (clamp(vx, -MAX_SPEED, MAX_SPEED), clamp(vy, -MAX_SPEED, MAX_SPEED),
                      clamp(vz, -MAX_SPEED, MAX_SPEED), clamp(yaw_rate, -MAX_YAW_RATE, MAX_YAW_RATE))
            self.last_cmd = time.time()
            return True

    def set_height(self, client, z):
        with self.lock:
            if client != self.pilot or self.mode != "FLYING":
                return False
            self.target_h = clamp(z, MIN_HEIGHT, MAX_HEIGHT)
            self.last_cmd = time.time()
            return True

    def rl(self, client, name, value):
        """Settings of the tilt-recovery firmware. policy > 0 hands the drone to the neural network."""
        with self.lock:
            if name not in ("policy", "hx", "hy", "hz", "maxtilt", "maxdist", "maxz", "minz", "secs", "flip", "flipv", "fliplift", "fliplean", "hold"):
                raise RuntimeError(f"Unknown RL setting {name}")
            if name == "flip" and (client != self.pilot or self.mode != "FLYING"):
                raise RuntimeError("A flip can only start while this script is flying the drone.")
            if name == "policy" and float(value) > 0 and (client != self.pilot or self.mode != "FLYING"):
                raise RuntimeError("The network can only take over while this script is flying the drone.")
        self.link.rl_param(name, int(value) if name in ("policy", "hold") else float(value))
        if name == "policy":
            self.hub.event("info", f"Neural network {int(value)} asked to take over" if int(value) else "Back to the stock PID")

    def _write_gains(self, gains):
        values = {k: stock for k, (_, stock) in GAINS.items()}
        values.update(gains or {})
        self.link.set_gains({setting: values[k] for k, (settings, _) in GAINS.items() for setting in settings})

    def gains(self, client, gains=None):
        """PID gains for this script's next flight, by the names in GAINS. None = stock. Only on the ground."""
        for k, v in (gains or {}).items():
            if k not in GAINS:
                raise RuntimeError(f"Unknown PID gain {k}")
            low, high = (0, 20000) if k == "thrust_min" else (GAINS[k][1] / 5, GAINS[k][1] * 5)
            if not low <= float(v) <= high:
                raise RuntimeError(f"PID gain {k} = {v} is outside {low:g} to {high:g}")
        with self.lock:
            if self.mode != "IDLE" or self.hub.get("link_state") != "connected":
                raise RuntimeError("PID gains can only be changed while the drone is connected and on the ground.")
            self.gains_by = client          # until confirmed, assume they are not stock
        self._write_gains(gains)
        if not gains:
            self.gains_by = None
        self.hub.event("info", "PID gains changed by " + client if gains else "Stock PID gains")

    def _rl_off(self):
        if self.hub.get("rl_active") is not None:
            try:
                self.link.rl_param("policy", 0)
                self.link.rl_param("hold", 0)
            except Exception as e:
                self.hub.event("warn", f"Could not switch the network off: {e}")

    def land(self, source, spot=None):
        """spot: (x, y) to land on. None = straight down from where it is now."""
        self._rl_off()
        with self.lock:
            self.land_spot = tuple(spot) if spot else (self.hub.get("x", 0.0), self.hub.get("y", 0.0))
            if self.mode == "PREFLIGHT":
                self.link.arm(False)
                self.mode, self.pilot, self.land_t = "IDLE", None, time.time()
                self.hub.event("info", f"Take-off cancelled by {source}")
                return
            if self.mode not in ("TAKEOFF", "FLYING"):
                return
            self.mode, self.v = "LANDING", (0, 0, 0, 0)
        self.hub.event("info", f"Landing requested by {source}")

    def recover_crash(self, source):
        with self.lock:
            if self.mode not in ("IDLE", "KILLED"):
                return
        if not (self.hub.get("sup", 0) & SUP_CRASHED):
            self.hub.event("info", "No crash to clear")
            return
        self.link.recover_crash()
        self.hub.event("info", f"Crash recovery requested by {source}. Check the drone is upright and undamaged.")

    def kill(self, source):
        self.link.emergency_stop()
        with self.lock:
            self.mode, self.pilot, self.land_t = "KILLED", None, time.time()
        self.hub.event("error", f"KILL by {source}: emergency stop sent, motors off")

    def client_gone(self, client):
        with self.lock:
            flying = client == self.pilot and self.mode in ("PREFLIGHT", "TAKEOFF", "FLYING")
        if flying:
            self.hub.event("warn", f"{client} disconnected while flying, landing")
            self.land(f"safety ({client} disconnected)")

    # --- 50 Hz loop
    def _loop(self):
        dt = 1.0 / CONTROL_HZ
        while True:
            t_next = time.time() + dt
            try:
                self._tick(dt)
            except Exception as e:
                self.hub.event("error", f"Control loop error: {e}")
            time.sleep(max(0.0, t_next - time.time()))

    def _tick(self, dt):
        if not self.link.connected.is_set():
            with self.lock:
                if self.mode not in ("IDLE", "KILLED"):
                    self.hub.event("error", "Lost the drone while flying. Its own safety timeout will stop it.")
                    self.mode, self.pilot = "IDLE", None
            self._publish()
            return
        st = self.hub.snapshot()
        cmd = (0.0, 0.0, 0.0, 0.0)               # what we send this tick, recorded in the flight log
        with self.lock:
            if self.mode in ("TAKEOFF", "FLYING", "LANDING") and st.get("sup", 0) & (SUP_TUMBLED | SUP_CRASHED):
                self.link.stop_motors()
                self.link.arm(False)
                self.mode, self.pilot, self.land_t = "IDLE", None, time.time()
                self.hub.event("error", "The drone tipped over: motors stopped. Check it before flying again.")
            mode = self.mode
            if mode == "TAKEOFF":
                self.z_cmd = min(self.target_h, self.z_cmd + CLIMB_RATE * dt)
                cmd = (0.0, 0.0, 0.0, self.z_cmd)
                self.link.hover(0, 0, 0, self.z_cmd)
                if 0.15 < st.get("z", 0) < 0.35:
                    self.floor_seen.append(st.get("squal") or 0)
                if len(self.floor_seen) >= 15 and sum(self.floor_seen) / len(self.floor_seen) < FLOOR_CLIMB:
                    self.land_spot, self.mode = (st.get("x", 0.0), st.get("y", 0.0)), "LANDING"
                    self._cannot_see(sum(self.floor_seen) / len(self.floor_seen), "Landing at once")
                elif self.z_cmd >= self.target_h and st.get("z", 0) > self.target_h * 0.8:
                    self.mode = "FLYING"
                    self.hub.event("info", "Airborne")
            elif mode == "FLYING":
                vx, vy, vz, yr = self.v
                if time.time() - self.last_cmd > STALE_S:
                    vx = vy = vz = yr = 0.0          # the script went quiet: hold still
                x, y = st.get("x", 0.0), st.get("y", 0.0)
                # soft fence (body frame = world frame while yaw is near zero)
                if (x > FENCE_XY and vx > 0) or (x < -FENCE_XY and vx < 0):
                    vx = -0.15 * math.copysign(1, x)
                if (y > FENCE_XY and vy > 0) or (y < -FENCE_XY and vy < 0):
                    vy = -0.15 * math.copysign(1, y)
                self.target_h = clamp(self.target_h + vz * dt, MIN_HEIGHT, MAX_HEIGHT)
                self.z_cmd += clamp(self.target_h - self.z_cmd, -MAX_SPEED * dt, MAX_SPEED * dt)
                cmd = (vx, vy, yr, self.z_cmd)
                self.link.hover(vx, vy, yr, self.z_cmd)
            elif mode == "LANDING":
                self.z_cmd = max(0.0, self.z_cmd - LAND_RATE * dt)
                vx = vy = 0.0
                if st.get("z", 0) > 0.12 and abs(st.get("roll", 0)) < 20 and abs(st.get("pitch", 0)) < 20:
                    ex, ey = self.land_spot[0] - st.get("x", 0.0), self.land_spot[1] - st.get("y", 0.0)
                    yaw, d = math.radians(st.get("yaw", 0.0)), math.hypot(ex, ey)
                    if d < 1.0 and (st.get("squal") or 0) >= 40:      # blind or further than that, the position is not to be trusted
                        k = min(1.2, 0.3 / d) if d > 0 else 0
                        vx, vy = k * (ex * math.cos(yaw) + ey * math.sin(yaw)), k * (-ex * math.sin(yaw) + ey * math.cos(yaw))
                cmd = (vx, vy, 0.0, self.z_cmd)
                self.link.hover(vx, vy, 0, self.z_cmd)
                if self.z_cmd <= 0.03 and st.get("z", 1) < 0.08:
                    self.link.stop_motors()
                    self.link.arm(False)
                    self.mode, self.pilot, self.land_t = "IDLE", None, time.time()
                    self.hub.event("info", "Landed")
            if self.land_t and time.time() - self.land_t > 1.5:
                self.land_t = None
                path = self.hub.recorder_stop()
                if path:
                    self.hub.event("info", f"Flight saved to {path}")
                if self.mode == "KILLED" and not (st.get("sup", 0) & SUP_LOCKED) and st.get("z", 1) < 0.05:
                    self.mode = "IDLE"
            if self.mode == "KILLED" and self.hub.get("link_state") == "connected" and \
                    not (st.get("sup", 0) & SUP_LOCKED) and self.land_t is None and st.get("z", 1) < 0.05:
                self.mode = "IDLE"
                self.link.arm(False)
        self.hub.set(cmd_vx=cmd[0], cmd_vy=cmd[1], cmd_yaw_rate=cmd[2], cmd_z=round(cmd[3], 4))
        self._publish()

    def _publish(self):
        with self.lock:
            flight_s = round(time.time() - self.takeoff_t, 1) if self.takeoff_t and self.mode in (
                "TAKEOFF", "FLYING", "LANDING") else None
            stale = self.hub.stale_blocks() if self.link.connected.is_set() else []
            if stale and not self._stale_warned:
                self.hub.event("warn", f"Readings stopped updating: {', '.join(stale)}")
            self._stale_warned = bool(stale)
            self.hub.set(stale=stale, mode=self.mode, pilot=self.pilot, flight_s=flight_s, target_h=round(self.target_h, 2),
                         limits={"fence": FENCE_XY, "max_speed": MAX_SPEED, "min_v": MIN_TAKEOFF_V})


# ================================================================ servers
def serve_web(hub, fm):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                body = PAGE.read_bytes()   # re-read each time, so edits show on refresh
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/events":
                self._stream()
            else:
                self.send_error(404)

        def do_POST(self):
            actions = {"/kill": lambda: fm.kill("dashboard"),
                       "/land": lambda: fm.land("dashboard"),
                       "/record": lambda: hub.recorder_toggle(),
                       "/recover": lambda: fm.recover_crash("dashboard")}
            if self.path not in actions:
                self.send_error(404)
                return
            actions[self.path]()
            self.send_response(204)
            self.end_headers()

        def _stream(self):
            q = queue.Queue()
            with hub.lock:
                hub.listeners.append(q)
                backlog = list(hub.events[-80:])
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            try:
                for ev in backlog:
                    self.wfile.write(f"event: log\ndata: {json.dumps(ev)}\n\n".encode())
                while True:
                    kind, data = q.get()
                    self.wfile.write((f"event: {kind}\n" if kind != "state" else "") .encode() +
                                     f"data: {data}\n\n".encode())
                    self.wfile.flush()
            except OSError:
                pass
            finally:
                with hub.lock:
                    hub.listeners.remove(q)

    def broadcast():
        while True:
            time.sleep(0.05)
            msg = json.dumps(hub.snapshot())
            with hub.lock:
                listeners = list(hub.listeners)
            for q in listeners:
                if q.qsize() < 10:
                    q.put(("state", msg))

    try:
        srv = ThreadingHTTPServer(("127.0.0.1", WEB_PORT), Handler)
    except OSError:
        raise SystemExit(f"Port {WEB_PORT} is already in use. Another drone_server.py (or the old monitor.py) "
                         f"is probably still running in another tab: use that one, or stop it with\n"
                         f"    lsof -i :{WEB_PORT}      then      kill <PID>")
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    threading.Thread(target=broadcast, daemon=True).start()


def serve_control(hub, fm):
    """Commands from drone_client.Drone over a local socket."""
    try:
        listener = Listener(CONTROL_ADDR, authkey=AUTHKEY)
    except OSError:
        raise SystemExit(f"Port {CONTROL_ADDR[1]} is already in use. Another drone_server.py is probably running.")

    def handle(conn, n):
        client = f"script {n}"
        try:
            while True:
                cmd, args = conn.recv()
                try:
                    if cmd == "hello":
                        client = f"{args[0]} ({n})"
                        hub.event("info", f"{client} connected")
                        out = None
                    elif cmd == "status":
                        fm._publish()
                        out = hub.snapshot()
                    elif cmd == "takeoff":
                        out = fm.takeoff(client, *args)
                    elif cmd == "move":
                        out = fm.move(client, *args)
                    elif cmd == "set_height":
                        out = fm.set_height(client, *args)
                    elif cmd == "rl":
                        out = fm.rl(client, *args)
                    elif cmd == "gains":
                        out = fm.gains(client, *args)
                    elif cmd == "land":
                        out = fm.land(client, *args)
                    elif cmd == "kill":
                        out = fm.kill(client)
                    elif cmd == "phase":
                        hub.set(phase=str(args[0])[:40])
                        out = None
                    else:
                        raise RuntimeError(f"Unknown command {cmd}")
                    conn.send((True, out))
                except RuntimeError as e:
                    conn.send((False, str(e)))
        except (EOFError, OSError):
            pass
        finally:
            fm.client_gone(client)
            hub.set(phase="")
            hub.event("info", f"{client} disconnected")

    def accept():
        n = 0
        while True:
            conn = listener.accept()
            n += 1
            threading.Thread(target=handle, args=(conn, n), daemon=True).start()

    threading.Thread(target=accept, daemon=True).start()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", action="store_true", help="use a simulated drone instead of the radio")
    ap.add_argument("--no-browser", action="store_true", help="don't open the dashboard automatically")
    args = ap.parse_args()

    hub = Hub()
    # recorder helpers that take the hub lock themselves
    hub.recorder_start = lambda folder=None: _locked(hub, lambda: hub.recorder.start(folder))
    hub.recorder_stop = lambda: _locked(hub, hub.recorder.stop)
    hub.recorder_toggle = lambda: _locked(hub, hub.recorder.stop if hub.recorder.file else hub.recorder.start)

    link = SimLink(hub) if args.sim else RealLink(hub)
    fm = FlightManager(hub, link)
    serve_web(hub, fm)
    serve_control(hub, fm)
    threading.Thread(target=link.run, daemon=True).start()

    url = f"http://localhost:{WEB_PORT}"
    print(f"Dashboard: {url}   ({'simulated drone' if args.sim else 'real drone'})   Ctrl+C to stop")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        if fm.mode in ("TAKEOFF", "FLYING", "LANDING", "PREFLIGHT"):
            fm.kill("server shutdown")
            time.sleep(0.3)
        hub.recorder_stop()
        print("\nServer stopped.")


def _locked(hub, fn):
    with hub.lock:
        return fn()


if __name__ == "__main__":
    main()
