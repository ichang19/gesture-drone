"""Live monitoring dashboard for the Crazyflie, in your browser.

Two ways to use it:

1. On its own (no flying, e.g. tilt the drone by hand and watch):
       python monitor.py
   Opens http://localhost:8050

2. Inside a flight script, sharing the same radio connection:
       from monitor import Monitor
       with SyncCrazyflie(uri, ...) as scf:
           mon = Monitor(scf, on_kill=killed.set)
           mon.start()
           mon.set_phase("HOVER")
           ...
           mon.stop()

Only one program can use the radio at a time, so close cfclient first. That is why
flight scripts start the monitor themselves instead of running monitor.py next to them.

The page has a KILL button (also the K key), which sends an emergency stop.
Record writes everything to flight_logs/<date>_<time>.csv for the lab reports.
"""
import csv
import json
import os
import queue
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from cflib.crazyflie.log import LogConfig

HERE = Path(__file__).resolve().parent
PAGE = HERE / "monitor.html"
LOG_DIR = HERE / "flight_logs"
PORT = 8050

# Two log blocks: each block's packet holds at most 26 bytes of data.
FAST_VARS = [  # 20 Hz, 24 bytes
    ("stateEstimate.x", "float"), ("stateEstimate.y", "float"), ("stateEstimate.z", "float"),
    ("stabilizer.roll", "float"), ("stabilizer.pitch", "float"), ("stabilizer.yaw", "float"),
]
SLOW_VARS = [  # 10 Hz, 19 bytes
    ("pm.vbat", "float"), ("pm.state", "int8_t"),
    ("motor.m1", "uint16_t"), ("motor.m2", "uint16_t"),
    ("motor.m3", "uint16_t"), ("motor.m4", "uint16_t"),
    ("range.zrange", "uint16_t"), ("motion.squal", "uint8_t"),
    ("supervisor.info", "uint16_t"), ("radio.rssi", "uint8_t"),
]

# short names the web page uses
SHORT = {
    "stateEstimate.x": "x", "stateEstimate.y": "y", "stateEstimate.z": "z",
    "stabilizer.roll": "roll", "stabilizer.pitch": "pitch", "stabilizer.yaw": "yaw",
    "pm.vbat": "vbat", "pm.state": "pm_state",
    "motor.m1": "m1", "motor.m2": "m2", "motor.m3": "m3", "motor.m4": "m4",
    "range.zrange": "zrange_mm", "motion.squal": "squal",
    "supervisor.info": "sup", "radio.rssi": "rssi",
}
CSV_COLUMNS = ["t"] + list(SHORT.values()) + ["link", "phase"]


class Monitor:
    def __init__(self, scf, on_kill=None, port=PORT, open_browser=True):
        self.cf = scf.cf
        self.on_kill = on_kill
        self.port = port
        self.open_browser = open_browser
        self._lock = threading.Lock()
        self._state = {"phase": "IDLE", "link": None, "killed": False, "recording": False}
        self._t0 = time.time()
        self._clients = []
        self._server = None
        self._logs = []
        self._rec_file = None
        self._rec_writer = None
        self._rec_name = None

    # ---------- public ----------
    def start(self):
        for name, period, variables in (("mon_fast", 50, FAST_VARS), ("mon_slow", 100, SLOW_VARS)):
            lc = LogConfig(name=name, period_in_ms=period)
            for var, kind in variables:
                lc.add_variable(var, kind)
            self.cf.log.add_config(lc)
            lc.data_received_cb.add_callback(self._on_log)
            lc.start()
            self._logs.append(lc)
        self.cf.link_statistics.link_quality_updated.add_callback(self._on_link)

        monitor = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # keep the terminal quiet
                pass

            def do_GET(self):
                if self.path in ("/", "/index.html"):
                    body = PAGE.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/events":
                    monitor._stream(self)
                else:
                    self.send_error(404)

            def do_POST(self):
                if self.path == "/kill":
                    monitor.kill(source="web")
                elif self.path == "/record":
                    monitor.toggle_record()
                else:
                    self.send_error(404)
                    return
                self.send_response(204)
                self.end_headers()

        self._server = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        self._server.daemon_threads = True
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        threading.Thread(target=self._broadcast_loop, daemon=True).start()
        url = f"http://localhost:{self.port}"
        print(f"Monitor running at {url}")
        if self.open_browser:
            webbrowser.open(url)

    def set_phase(self, phase):
        with self._lock:
            self._state["phase"] = phase

    def kill(self, source="code"):
        self.cf.supervisor.send_emergency_stop()
        with self._lock:
            self._state["killed"] = True
            self._state["phase"] = "KILLED"
        print(f"\n*** KILL ({source}): emergency stop sent ***")
        if self.on_kill:
            self.on_kill()

    def toggle_record(self):
        with self._lock:
            if self._rec_file:
                self._rec_file.close()
                print(f"Recording saved: {self._rec_name}")
                self._rec_file = self._rec_writer = None
                self._state["recording"] = False
            else:
                LOG_DIR.mkdir(exist_ok=True)
                self._rec_name = LOG_DIR / time.strftime("%Y%m%d_%H%M%S.csv")
                self._rec_file = open(self._rec_name, "w", newline="")
                self._rec_writer = csv.DictWriter(self._rec_file, CSV_COLUMNS, extrasaction="ignore")
                self._rec_writer.writeheader()
                self._state["recording"] = True
                print(f"Recording to {self._rec_name}")

    def stop(self):
        for lc in self._logs:
            try:
                lc.stop()
            except Exception:
                pass
        if self._rec_file:
            self.toggle_record()
        if self._server:
            self._server.shutdown()

    # ---------- internals ----------
    def _on_log(self, timestamp, data, logconf):
        with self._lock:
            for k, v in data.items():
                self._state[SHORT[k]] = v
            self._state["t"] = round(time.time() - self._t0, 3)
            if self._rec_writer and logconf.name == "mon_fast":
                self._rec_writer.writerow(self._state)

    def _on_link(self, percent):
        with self._lock:
            self._state["link"] = percent

    def _broadcast_loop(self):
        while True:
            time.sleep(0.05)
            with self._lock:
                msg = json.dumps(self._state)
                clients = list(self._clients)
            for q in clients:
                if q.qsize() < 5:  # a slow tab just skips frames
                    q.put(msg)

    def _stream(self, handler):
        q = queue.Queue()
        with self._lock:
            self._clients.append(q)
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Cache-Control", "no-cache")
        handler.end_headers()
        try:
            while True:
                handler.wfile.write(f"data: {q.get()}\n\n".encode())
                handler.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            with self._lock:
                self._clients.remove(q)


def main():
    import cflib.crtp
    from cflib.crazyflie import Crazyflie
    from cflib.crazyflie.syncCrazyflie import SyncCrazyflie

    cflib.crtp.init_drivers()
    radios = [uri for uri, _ in cflib.crtp.scan_interfaces() if uri.startswith("radio")]
    if not radios:
        raise SystemExit("No Crazyflie found. Is it switched on, and is cfclient closed?")
    print("Connecting to", radios[0])
    with SyncCrazyflie(radios[0], cf=Crazyflie(rw_cache=str(HERE / "cf_cache"))) as scf:
        mon = Monitor(scf)
        mon.set_phase("MONITOR ONLY")
        mon.start()
        print("Ctrl+C to quit.")
        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            print()
        finally:
            mon.stop()


if __name__ == "__main__":
    os.chdir(HERE)
    main()
