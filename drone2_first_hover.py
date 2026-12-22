"""First hover, flown through drone_server.py.

1. In one terminal:   python drone_server.py        (leave it running; dashboard opens)
2. In another:        python drone2_first_hover.py

Takes off to 30 cm, hovers 3 s, lands. During the flight:
  ENTER here, KILL on the dashboard, or the K key  = emergency stop
  Ctrl+C here                                      = land
The flight is recorded to flight_logs/ automatically.
"""
import sys
import threading
import time

from drone_client import Drone, DroneError

HOVER_HEIGHT = 0.3    # m
HOVER_SECONDS = 3.0


def main():
    drone = Drone("first hover")
    drone.wait_connected()
    s = drone.status()
    print(f"Battery {s.get('vbat', 0):.2f} V, height estimate {s.get('z', 0):+.2f} m, "
          f"Flow deck {'OK' if s['info'].get('flow_deck') else 'MISSING'}")
    drone.phase("READY")
    input(f"\nReady to take off to {HOVER_HEIGHT * 100:.0f} cm. Stand back, then press ENTER "
          "(after take-off, ENTER = KILL)...")

    def enter_kills():
        sys.stdin.readline()
        if drone.status()["mode"] not in ("IDLE", "KILLED"):
            drone.kill()
            print("*** KILL sent ***")
    threading.Thread(target=enter_kills, daemon=True).start()

    try:
        drone.phase("TAKE-OFF")
        drone.takeoff(HOVER_HEIGHT)
        drone.phase("HOVER TEST")
        end = time.time() + HOVER_SECONDS
        while time.time() < end:
            drone.move(0, 0)          # hold still; also tells the server we're alive
            time.sleep(0.1)
        drone.phase("LANDING")
        drone.land()
        print("Landed. Flight saved in flight_logs/.")
    except KeyboardInterrupt:
        print("\nCtrl+C: landing")
        drone.land()
    except DroneError as e:
        print("Stopped:", e)


if __name__ == "__main__":
    main()
