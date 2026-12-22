"""Fly the REAL drone with your hand, through the ground station.

Setup:
  1. Tab 1:  python drone_server.py          (dashboard opens; leave it running)
  2. Put the drone on the mattress, arrow pointing AWAY from you, about 1.5 m in
     front of your laptop camera. Stand or sit behind the laptop.
  3. Tab 2:  python gesture_fly.py

Gestures (front or back of the hand, unless noted):
  thumbs-up (palm side)  -> take off to 0.4 m
  point     (palm side)  -> FOLLOW: the drone copies your hand left/right and up/down
  open palm (palm side)  -> stop following, hover in place
  fist      (either side)-> land
  no hand                -> hover; lands by itself after NO_HAND_LAND_AFTER seconds

Kill switches: SPACE in the camera window, K or the Kill button on the dashboard.
Q quits (and lands first if flying).

Every flight is recorded to flight_logs/ by the ground station.
"""
import time

import cv2
import numpy as np

# ---- Cautious limits for the first real flights. Loosen once it behaves. ----
TAKEOFF_HEIGHT = 0.4                 # m
BOX_LATERAL = (-0.4, 0.4)            # m, your left .. your right, from the take-off point
BOX_HEIGHT = (0.3, 0.9)              # m above the floor
MAX_SPEED = 0.3                      # m/s
FOLLOW_GAIN = 1.5                    # velocity = gain * (target - position)
NO_HAND_LAND_AFTER = 5.0             # s


def hand_to_target(hx, hy):
    """Hand position in the camera image (0..1, mirrored) -> (lateral, height) in metres.
    Uses the middle 80% of the image so you don't have to reach the edges."""
    u = np.clip((hx - 0.1) / 0.8, 0.0, 1.0)
    v = np.clip((hy - 0.1) / 0.8, 0.0, 1.0)
    lateral = BOX_LATERAL[0] + u * (BOX_LATERAL[1] - BOX_LATERAL[0])
    height = BOX_HEIGHT[1] - v * (BOX_HEIGHT[1] - BOX_HEIGHT[0])   # hand higher = drone higher
    return float(lateral), float(height)


class GestureFlight:
    """The state machine, talking to the ground station. Knows nothing about cameras.

    Coordinates: the drone faces away from you, so YOUR right is the drone's right,
    which is -y in the drone's frame. 'lateral' below is positive to your right.
    """

    def __init__(self, drone):
        self.drone = drone
        self.state = "LANDED"           # LANDED, TAKING_OFF, HOVER, FOLLOW, LANDING, KILLED
        self.last_gesture = None
        self.no_hand_since = None
        self.message = "Show thumbs-up (palm side) to take off"
        self.status = {}

    # ---- helpers
    def position(self):
        s = self.status
        return -(s.get("y") or 0.0), s.get("z") or 0.0      # (lateral, height)

    def _set(self, state, message=None):
        if state != self.state:
            self.state = state
            try:
                self.drone.phase(f"Gesture: {state.lower().replace('_', ' ')}")
            except Exception:
                pass
        if message:
            self.message = message

    def kill(self):
        self.drone.kill()
        self._set("KILLED", "KILLED. Switch the drone off and on before flying again.")

    def land(self, why):
        if self.state in ("TAKING_OFF", "HOVER", "FOLLOW"):
            self.drone.land(wait=False)
            self._set("LANDING", f"Landing ({why})")

    # ---- called once per camera frame
    def update(self, gesture, target, hand_visible, now):
        self.status = self.drone.status()
        mode = self.status.get("mode")
        new = gesture if gesture != self.last_gesture else None     # act on changes only
        self.last_gesture = gesture

        # The ground station is the source of truth for what the drone is doing.
        if mode == "KILLED" and self.state != "KILLED":
            self._set("KILLED", "Emergency stop. Switch the drone off and on before flying again.")
        if self.state == "KILLED":
            if mode == "IDLE":
                self._set("LANDED", "Ready. Show thumbs-up (palm side) to take off")
            return
        if self.state == "TAKING_OFF" and mode == "FLYING":
            self._set("HOVER", "Hovering. Point to make it follow your hand")
        if self.state in ("TAKING_OFF", "HOVER", "FOLLOW", "LANDING") and mode == "IDLE":
            self._set("LANDED", "Landed. Thumbs-up to fly again")

        # Hand missing: stop following, then land after a while.
        if hand_visible:
            self.no_hand_since = None
        elif self.state in ("HOVER", "FOLLOW"):
            self.no_hand_since = self.no_hand_since or now
            if self.state == "FOLLOW":
                self._set("HOVER", "Lost your hand: hovering")
            if now - self.no_hand_since > NO_HAND_LAND_AFTER:
                self.land(f"no hand for {NO_HAND_LAND_AFTER:.0f} s")

        # Gestures
        if new in ("FIST", "FIST_BACK"):
            self.land("fist")
        elif new == "THUMBS_UP" and self.state == "LANDED":
            try:
                self.drone.takeoff(TAKEOFF_HEIGHT, wait=False)
                self._set("TAKING_OFF", "Taking off")
            except Exception as e:              # e.g. battery low: the station says why
                self.message = f"Take-off refused: {e}"
        elif new == "POINT" and self.state == "HOVER":
            self._set("FOLLOW", "Following your hand. Open palm to stop, fist to land")
        elif new == "OPEN_PALM" and self.state == "FOLLOW":
            self._set("HOVER", "Hovering. Point to follow again")

        # Commands, sent every frame so the station knows we're alive
        if self.state == "HOVER":
            self.drone.move(0, 0, 0)
        elif self.state == "FOLLOW":
            if target is None:
                self.drone.move(0, 0, 0)
            else:
                lat, h = self.position()
                v_lat = np.clip(FOLLOW_GAIN * (target[0] - lat), -MAX_SPEED, MAX_SPEED)
                v_up = np.clip(FOLLOW_GAIN * (target[1] - h), -MAX_SPEED, MAX_SPEED)
                self.drone.move(vx=0.0, vy=float(-v_lat), vz=float(v_up))


# =====================================================================
# Drawing: a side view of the flight box, as seen from where you stand
# =====================================================================
COLORS = {"LANDED": (150, 150, 150), "TAKING_OFF": (0, 180, 255), "HOVER": (255, 170, 0),
          "FOLLOW": (0, 200, 0), "LANDING": (0, 140, 255), "KILLED": (0, 0, 230)}


def draw_panel(flight, target, gesture, palm_side, size=(420, 330)):
    W, H = size
    img = np.full((H, W, 3), 250, np.uint8)
    span_l, span_h = (BOX_LATERAL[0] - 0.15, BOX_LATERAL[1] + 0.15), (0.0, BOX_HEIGHT[1] + 0.15)

    def px(lat, h):
        return (int((lat - span_l[0]) / (span_l[1] - span_l[0]) * W),
                int(H - 50 - (h - span_h[0]) / (span_h[1] - span_h[0]) * (H - 110)))
    cv2.line(img, (0, px(0, 0)[1]), (W, px(0, 0)[1]), (140, 140, 140), 2)
    cv2.rectangle(img, px(BOX_LATERAL[0], BOX_HEIGHT[1]), px(BOX_LATERAL[1], BOX_HEIGHT[0]), (200, 200, 200), 1)
    if target is not None and flight.state == "FOLLOW":
        cv2.drawMarker(img, px(*target), (0, 150, 0), cv2.MARKER_CROSS, 18, 2)
    p = px(*flight.position())
    col = COLORS.get(flight.state, (0, 0, 0))
    cv2.line(img, (p[0] - 22, p[1]), (p[0] + 22, p[1]), (50, 50, 50), 4)
    for dx in (-22, 22):
        cv2.ellipse(img, (p[0] + dx, p[1] - 5), (11, 3), 0, 0, 360, col, 2)
    cv2.putText(img, flight.state.replace("_", " "), (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
    cv2.putText(img, f"gesture: {gesture or '-'} ({palm_side})", (12, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (70, 70, 70), 1)
    v = flight.status.get("vbat")
    cv2.putText(img, f"battery {v:.2f} V" if v else "battery -", (W - 130, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (70, 70, 70), 1)
    cv2.putText(img, flight.message[:58], (12, H - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 40), 1)
    cv2.putText(img, "SPACE = KILL    Q = land and quit", (12, H - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 200), 1)
    return img


def main():
    import mediapipe as mp

    from drone_client import Drone
    from step1_see_hand import ensure_model, make_detector, to_pixels
    from step2_gestures import Debouncer
    from step2b_finger_angles import (FingerStates, HandView, draw_hand_states, finger_bends,
                                      name_gesture, palm_facing, thumb_out)
    from step3_measure_noise import palm_center
    from step4_kalman_hand import HandFilter

    drone = Drone("gesture_fly")
    print("Waiting for the drone (check the dashboard)...")
    drone.wait_connected()
    flight = GestureFlight(drone)

    ensure_model()
    detector = make_detector()
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        raise SystemExit("Could not open the webcam.")
    fingers, view, gestures, hand_filter = FingerStates(), HandView(), Debouncer(), HandFilter()
    start = time.time()
    quitting_since = None

    try:
        while True:
            ok, frame = cam.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            now = time.time()
            result = detector.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)),
                int((now - start) * 1000))

            raw, meas, palm_side = None, None, "-"
            if result.hand_landmarks and result.hand_world_landmarks:
                world = result.hand_world_landmarks[0]
                side = result.handedness[0][0].category_name if result.handedness else "Right"
                meas = palm_center(result.hand_landmarks[0])
                palm_side = view.update(palm_facing(world, side)).lower()
                up = fingers.update(finger_bends(world), thumb_out(world))
                draw_hand_states(frame, to_pixels(result.hand_landmarks[0], w, h), up)
                raw = name_gesture(up, palm_side.upper())

            gesture = gestures.update(raw)
            fx, fy, _, _, lost = hand_filter.step(now, meas)
            target = hand_to_target(fx, fy) if not lost else None
            flight.update(gesture, target, hand_visible=not lost, now=now)

            cv2.imshow("Camera (your hand)", frame)
            cv2.imshow("Drone (side view, as you see it)", draw_panel(flight, target, gesture, palm_side))
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                flight.kill()
            elif key == ord("q") and quitting_since is None:
                flight.land("quitting")
                quitting_since = now
            if quitting_since and (flight.state in ("LANDED", "KILLED") or now - quitting_since > 10):
                break
    except KeyboardInterrupt:
        flight.land("Ctrl+C")
        time.sleep(3)
    finally:
        cam.release()
        cv2.destroyAllWindows()
        drone.close()     # if still flying, the station lands the drone when we disconnect


if __name__ == "__main__":
    main()
