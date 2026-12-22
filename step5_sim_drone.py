"""Step 5: Fly a simulated drone with your hand.

Everything from Steps 2b and 4 drives a fake drone in a side-view window:
  thumbs-up  -> take off (from LANDED)
  point      -> follow mode: the drone follows your (Kalman-filtered) hand
  open palm  -> stop and hover
  fist       -> land
  no hand    -> hover; land automatically after 10 s
  SPACE      -> KILL: motors off immediately (test this first!)
  r          -> reset after a kill     q -> quit

The drone is behind a small interface (take_off, land, set_velocity, stop_motors,
position). In Phase 3 a RealDrone with the same methods replaces SimDrone, and
nothing else in this file has to change.

Run:  python step5_sim_drone.py
"""
import time

import cv2
import mediapipe as mp
import numpy as np

from step1_see_hand import ensure_model, make_detector, to_pixels
from step2_gestures import Debouncer, classify
from step2b_finger_angles import (FingerStates, HandView, draw_hand_states, finger_bends, name_gesture,
                                  palm_facing, thumb_out)
from step3_measure_noise import palm_center
from step4_kalman_hand import HandFilter

# ---- Flight box and limits (meters, m/s). Every command is clamped to these. ----
BOX_X = (-0.5, 0.5)        # left/right
BOX_Z = (0.3, 1.2)         # height above the floor
TAKEOFF_HEIGHT = 0.5
MAX_SPEED = 1.0            # m/s (lower this for the first real-drone tests)
FOLLOW_GAIN = 3.0          # P controller: velocity = gain * (target - position)
NO_HAND_LAND_AFTER = 10.0  # seconds


# =====================================================================
# The drone interface. SimDrone now; RealDrone (Crazyflie) in Phase 3.
# =====================================================================
class SimDrone:
    """A point that moves with velocity commands, with limited acceleration
    (so it can't teleport) and a little lag, like a real drone."""

    MAX_ACCEL = 3.0   # m/s^2

    def __init__(self):
        self.x, self.z = 0.0, 0.0
        self.vx, self.vz = 0.0, 0.0
        self.cmd_vx, self.cmd_vz = 0.0, 0.0
        self.motors_on = False

    # --- the interface ---
    def take_off(self):
        self.motors_on = True

    def land(self):
        pass    # landing is done by FlightLogic commanding a slow descent

    def set_velocity(self, vx, vz):
        self.cmd_vx, self.cmd_vz = vx, vz

    def stop_motors(self):
        self.motors_on = False
        self.cmd_vx = self.cmd_vz = 0.0

    @property
    def position(self):
        return self.x, self.z

    # --- simulation only ---
    def step(self, dt):
        if not self.motors_on:
            self.vx = 0.0
            self.vz = max(self.vz - 9.81 * dt, -3.0) if self.z > 0 else 0.0   # falls
        else:
            for attr, cmd in (("vx", self.cmd_vx), ("vz", self.cmd_vz)):
                v = getattr(self, attr)
                dv = np.clip(cmd - v, -self.MAX_ACCEL * dt, self.MAX_ACCEL * dt)
                setattr(self, attr, v + dv)
        self.x += self.vx * dt
        self.z = max(0.0, self.z + self.vz * dt)
        if self.z == 0.0:
            self.vz = 0.0


# =====================================================================
# Flight logic: the state machine. Knows nothing about cameras.
# =====================================================================
class FlightLogic:
    def __init__(self, drone):
        self.drone = drone
        self.state = "LANDED"
        self.last_gesture = None
        self.no_hand_since = None

    def kill(self):
        self.drone.stop_motors()
        self.state = "KILLED"

    def reset(self):
        if self.state == "KILLED" and self.drone.position[1] == 0.0:
            self.state = "LANDED"

    def update(self, gesture, hand_target, hand_visible, now):
        """gesture: stable gesture name or None.
        hand_target: (x, z) in meters inside the box, or None.
        Gestures act only when they CHANGE, so holding thumbs-up doesn't re-trigger."""
        new_gesture = gesture if gesture != self.last_gesture else None
        self.last_gesture = gesture
        x, z = self.drone.position
        s = self.state

        if s == "KILLED":
            return

        # Missing hand: hover, then land after a while.
        if hand_visible:
            self.no_hand_since = None
        elif s in ("HOVER", "FOLLOW", "TAKING_OFF"):
            self.no_hand_since = self.no_hand_since or now
            if s == "FOLLOW":
                self.state = s = "HOVER"
            if now - self.no_hand_since > NO_HAND_LAND_AFTER:
                self.state = s = "LANDING"

        # Gesture-driven transitions.
        # A fist lands from either side of the hand: landing should never depend on hand angle.
        if new_gesture in ("FIST", "FIST_BACK") and s in ("TAKING_OFF", "HOVER", "FOLLOW"):
            self.state = s = "LANDING"
        elif new_gesture == "THUMBS_UP" and s == "LANDED":
            self.drone.take_off()
            self.state = s = "TAKING_OFF"
        elif new_gesture == "POINT" and s == "HOVER":
            self.state = s = "FOLLOW"
        elif new_gesture == "OPEN_PALM" and s == "FOLLOW":
            self.state = s = "HOVER"

        # What to command in each state.
        if s == "TAKING_OFF":
            vz = np.clip(FOLLOW_GAIN * (TAKEOFF_HEIGHT - z), -MAX_SPEED, MAX_SPEED)
            self.drone.set_velocity(0.0, vz)
            if abs(TAKEOFF_HEIGHT - z) < 0.03:
                self.state = "HOVER"
        elif s == "HOVER":
            self.drone.set_velocity(0.0, 0.0)
        elif s == "FOLLOW" and hand_target is not None:
            tx, tz = hand_target
            vx = np.clip(FOLLOW_GAIN * (tx - x), -MAX_SPEED, MAX_SPEED)
            vz = np.clip(FOLLOW_GAIN * (tz - z), -MAX_SPEED, MAX_SPEED)
            self.drone.set_velocity(vx, vz)
        elif s == "LANDING":
            self.drone.set_velocity(0.0, -0.3)
            if z <= 0.02:
                self.drone.stop_motors()
                self.state = "LANDED"


def hand_to_box(hx, hy):
    """Map the hand's position in the camera frame (0..1) to a target in the flight box.
    Uses the middle 80% of the frame, so you don't have to reach the edges."""
    u = np.clip((hx - 0.1) / 0.8, 0.0, 1.0)
    v = np.clip((hy - 0.1) / 0.8, 0.0, 1.0)
    tx = BOX_X[0] + u * (BOX_X[1] - BOX_X[0])
    tz = BOX_Z[1] - v * (BOX_Z[1] - BOX_Z[0])          # hand higher in the image = drone higher
    return float(tx), float(tz)


# =====================================================================
# Drawing the side view
# =====================================================================
W, H = 640, 420
STATE_COLORS = {"LANDED": (180, 180, 180), "TAKING_OFF": (0, 200, 255), "HOVER": (255, 200, 0),
                "FOLLOW": (0, 220, 0), "LANDING": (0, 160, 255), "KILLED": (0, 0, 255)}


def world_to_px(x, z):
    px = int((x - (BOX_X[0] - 0.2)) / ((BOX_X[1] + 0.2) - (BOX_X[0] - 0.2)) * W)
    py = int(H - 40 - z / 1.5 * (H - 80))
    return px, py


def draw_world(logic, target, gesture):
    img = np.full((H, W, 3), 245, np.uint8)
    cv2.line(img, (0, H - 40), (W, H - 40), (120, 120, 120), 2)                      # floor
    b0, b1 = world_to_px(BOX_X[0], BOX_Z[1]), world_to_px(BOX_X[1], BOX_Z[0])
    cv2.rectangle(img, b0, b1, (200, 200, 200), 1)                                     # flight box
    cv2.putText(img, "flight box", (b0[0] + 4, b0[1] + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)
    if target is not None and logic.state == "FOLLOW":
        cv2.drawMarker(img, world_to_px(*target), (0, 160, 0), cv2.MARKER_CROSS, 18, 2)
    x, z = logic.drone.position
    p = world_to_px(x, z)
    color = STATE_COLORS.get(logic.state, (0, 0, 0))
    cv2.line(img, (p[0] - 28, p[1]), (p[0] + 28, p[1]), (60, 60, 60), 4)              # drone body
    for dx in (-28, 28):
        cv2.ellipse(img, (p[0] + dx, p[1] - 6), (14, 4), 0, 0, 360,
                    color if logic.drone.motors_on else (160, 160, 160), 2)              # propellers
    cv2.putText(img, f"STATE: {logic.state}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.putText(img, f"gesture: {gesture}", (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 60, 60), 1)
    cv2.putText(img, f"x={x:+.2f} m  height={z:.2f} m", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 60, 60), 1)
    cv2.putText(img, "SPACE = kill   r = reset   q = quit", (10, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1)
    return img


# =====================================================================
# Main loop
# =====================================================================
def main():
    ensure_model()
    detector = make_detector()
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        raise SystemExit("Could not open the webcam.")

    drone = SimDrone()
    logic = FlightLogic(drone)
    fingers = FingerStates()
    view = HandView()
    gestures = Debouncer()
    hand_filter = HandFilter()
    start = last = time.time()

    while True:
        ok, frame = cam.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        now = time.time()
        dt, last = now - last, now
        result = detector.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)),
            int((now - start) * 1000))

        raw_gesture, meas, trusted = None, None, False
        if result.hand_landmarks and result.hand_world_landmarks:
            world = result.hand_world_landmarks[0]
            side = result.handedness[0][0].category_name if result.handedness else "Right"
            # Position is reliable from any angle, so always use it.
            meas = palm_center(result.hand_landmarks[0])
            # Gestures from the back of the hand get their own names (POINT_BACK, ...).
            view_side = view.update(palm_facing(world, side))
            trusted = view_side == "FRONT"
            up = fingers.update(finger_bends(world), thumb_out(world))
            draw_hand_states(frame, to_pixels(result.hand_landmarks[0], w, h), up)
            raw_gesture = name_gesture(up, view_side)

        gesture = gestures.update(raw_gesture)
        fx, fy, _, _, lost = hand_filter.step(now, meas)
        target = hand_to_box(fx, fy) if not lost else None

        logic.update(gesture, target, hand_visible=not lost, now=now)
        drone.step(dt)

        cv2.putText(frame, f"gesture: {gesture}   ({'palm' if trusted else 'back of hand'})",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0) if trusted else (255, 140, 0), 2)
        cv2.imshow("Camera (your hand)", frame)
        cv2.imshow("Simulated drone (side view)", draw_world(logic, target, gesture))

        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            logic.kill()
        elif key == ord("r"):
            logic.reset()
        elif key == ord("q"):
            break

    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
