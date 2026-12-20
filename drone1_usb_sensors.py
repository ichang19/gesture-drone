"""Drone 1: Read the drone's sensors and onboard Kalman filter over USB.

No radio needed: plug the drone into your laptop with a USB cable. The motors
are NEVER commanded in this script, so it is safe to hold the drone in your hand.

What to do while it records (20 s):
  1. Hold it still about 30 cm above a textured floor or rug (Flow deck facing down).
  2. Slowly raise it to ~60 cm, then lower it again        -> watch height (z) follow
  3. Slowly slide it ~30 cm forward and back, then sideways -> watch x and y follow
  4. Tilt it a little left/right                           -> watch roll

Saves drone_log.csv and drone_log.png.

Run:  python drone1_usb_sensors.py
"""
import csv
import time

import cflib.crtp
import matplotlib.pyplot as plt
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.log import LogConfig
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie

URI = "usb://0"
SECONDS = 20
PERIOD_MS = 20          # 50 samples per second


def main():
    cflib.crtp.init_drivers()
    found = [uri for uri, _ in cflib.crtp.scan_interfaces() if uri.startswith("usb")]
    if not found:
        raise SystemExit("No Crazyflie found on USB. Check the cable (it must be a data cable, "
                         "not charge-only) and that the drone is switched on.")
    print("Found:", found)

    rows = []
    with SyncCrazyflie(URI, cf=Crazyflie(rw_cache="./cf_cache")) as scf:
        cf = scf.cf
        flow = cf.param.get_value("deck.bcFlow2")
        print(f"Flow deck v2 detected: {'YES' if flow == '1' else 'NO - check it is mounted correctly'}")

        # The radio/USB packet is small, so the variables are split over two log blocks.
        est = LogConfig(name="estimate", period_in_ms=PERIOD_MS)
        for v in ("stateEstimate.x", "stateEstimate.y", "stateEstimate.z",
                  "stabilizer.roll", "stabilizer.pitch", "stabilizer.yaw"):
            est.add_variable(v, "float")
        raw = LogConfig(name="raw", period_in_ms=PERIOD_MS)
        raw.add_variable("range.zrange", "uint16_t")     # Flow deck height sensor, mm
        raw.add_variable("motion.deltaX", "int16_t")     # Flow deck optical flow (pixels moved)
        raw.add_variable("motion.deltaY", "int16_t")
        raw.add_variable("pm.vbat", "float")             # battery voltage

        latest = {}

        def on_data(timestamp, data, logconf):
            latest.update(data)
            if logconf.name == "estimate" and "range.zrange" in latest:
                rows.append({"t": timestamp / 1000.0, **latest})

        for lc in (est, raw):
            cf.log.add_config(lc)
            lc.data_received_cb.add_callback(on_data)
            lc.start()

        # The onboard Kalman filter starts from zero; reset it so this run starts clean.
        cf.param.set_value("kalman.resetEstimation", "1")
        time.sleep(0.1)
        cf.param.set_value("kalman.resetEstimation", "0")

        print(f"Recording {SECONDS} s... move the drone by hand (see the instructions at the top).")
        end = time.time() + SECONDS
        while time.time() < end:
            if rows:
                r = rows[-1]
                print(f"\r z={r['stateEstimate.z']:+.2f} m (sensor {r['range.zrange'] / 1000:.2f} m)  "
                      f"x={r['stateEstimate.x']:+.2f}  y={r['stateEstimate.y']:+.2f}  "
                      f"roll={r['stabilizer.roll']:+5.1f}  battery={r['pm.vbat']:.2f} V   ", end="")
            time.sleep(0.1)
        for lc in (est, raw):
            lc.stop()
    print()

    if len(rows) < 10:
        raise SystemExit("Too little data was received.")
    with open("drone_log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    t0 = rows[0]["t"]
    t = [r["t"] - t0 for r in rows]
    fig, ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    ax[0].plot(t, [r["range.zrange"] / 1000 for r in rows], ".", ms=2, color="tab:red", label="height sensor (raw)")
    ax[0].plot(t, [r["stateEstimate.z"] for r in rows], color="tab:green", label="onboard Kalman estimate")
    ax[0].set_ylabel("height (m)")
    ax[0].legend()
    ax[1].plot(t, [r["stateEstimate.x"] for r in rows], label="x (forward)")
    ax[1].plot(t, [r["stateEstimate.y"] for r in rows], label="y (left)")
    ax[1].set_ylabel("position estimate (m)")
    ax[1].legend()
    ax[2].plot(t, [r["stabilizer.roll"] for r in rows], label="roll")
    ax[2].plot(t, [r["stabilizer.pitch"] for r in rows], label="pitch")
    ax[2].set_ylabel("tilt (deg)")
    ax[2].set_xlabel("time (s)")
    ax[2].legend()
    ax[0].set_title("Crazyflie onboard sensors and Kalman filter, moved by hand")
    fig.tight_layout()
    fig.savefig("drone_log.png", dpi=120)
    print(f"Saved drone_log.csv and drone_log.png ({len(rows)} samples)")
    plt.show()


if __name__ == "__main__":
    main()
