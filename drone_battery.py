"""Live battery readout for the Crazyflie over the radio.

Run:  python drone_battery.py      (Ctrl+C to quit)
Shows voltage, a rough percentage and the charging state, once per second.
"""
import time

import cflib.crtp
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.log import LogConfig
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
from cflib.crazyflie.syncLogger import SyncLogger

# pm.state values from the firmware's power manager
STATES = {0: "on battery", 1: "charging", 2: "charged (full)", 3: "LOW battery", 4: "shutting down"}


def rough_percent(v):
    """Very rough resting-voltage to % for a 1S LiPo (3.3 V empty .. 4.2 V full)."""
    pct = (v - 3.3) / (4.2 - 3.3) * 100
    return max(0, min(100, round(pct)))


def main():
    cflib.crtp.init_drivers()
    found = cflib.crtp.scan_interfaces()
    radios = [f[0] for f in found if f[0].startswith("radio://")]
    if not radios:
        raise SystemExit("No drone found. Is it switched on, and is cfclient closed?")
    uri = radios[0]
    print(f"Connecting to {uri}  (Ctrl+C to quit)")

    lc = LogConfig(name="battery", period_in_ms=1000)
    lc.add_variable("pm.vbat", "float")
    lc.add_variable("pm.state", "int8_t")

    with SyncCrazyflie(uri, cf=Crazyflie(rw_cache="./cf_cache")) as scf:
        with SyncLogger(scf, lc) as logger:
            try:
                for _, data, _ in logger:
                    v = data["pm.vbat"]
                    state = STATES.get(data["pm.state"], str(data["pm.state"]))
                    bar = "#" * (rough_percent(v) // 5)
                    print(f"\r{v:.2f} V  ~{rough_percent(v):3d}%  [{bar:<20}]  {state}      ",
                          end="", flush=True)
            except KeyboardInterrupt:
                print()


if __name__ == "__main__":
    main()
