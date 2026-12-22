"""Step 2b: Per-finger detection using joint angles in 3D.

Instead of comparing 2D distances on the image, this measures how much each
finger BENDS at its joints, using MediaPipe's 3D "world" landmarks (in meters,
centered on the hand). Bending doesn't change when you tilt or move your hand,
so it is more reliable.

Shows a panel with every finger's bend angle and UP/down state, and colors
each fingertip green (up) or red (down). Press Q to quit.

Run:  python step2b_finger_angles.py
"""
import math
import time

import cv2
import mediapipe as mp

from step1_see_hand import HAND_CONNECTIONS, ensure_model, make_detector, to_pixels
from step2_gestures import Debouncer, classify

# Each finger as a chain of 4 landmarks, from the base of the hand to the tip.
CHAINS = {
    "thumb":  [1, 2, 3, 4],
    "index":  [5, 6, 7, 8],
    "middle": [9, 10, 11, 12],
    "ring":   [13, 14, 15, 16],
    "pinky":  [17, 18, 19, 20],
}
TIPS = {name: chain[-1] for name, chain in CHAINS.items()}

# A finger is UP when its total bend is small (a straight finger bends ~0-30 deg).
# Hysteresis: it switches to UP below UP_BELOW, and back to down only above DOWN_ABOVE.
# The gap between the two stops a finger near the line from flickering.
UP_BELOW = {"thumb": 45, "index": 60, "middle": 60, "ring": 60, "pinky": 60}
DOWN_ABOVE = {"thumb": 65, "index": 90, "middle": 90, "ring": 90, "pinky": 90}

# Palm direction check. Fingers are only trusted when the palm faces the camera.
# facing = +1 palm straight at the camera, 0 = sideways, -1 = back of the hand.
MIN_FACING = 0.5          # about 60 degrees from straight-on; raise to be stricter
# Which side of the hand faces the camera, with hysteresis so sideways hands don't flicker:
BACK_BELOW = -0.3          # switch to BACK when facing drops below this ...
FRONT_ABOVE = -0.1         # ... and back to FRONT once it rises above this


class HandView:
    """Remembers FRONT or BACK; only switches when the hand clearly turns."""

    def __init__(self):
        self.side = "FRONT"

    def update(self, facing):
        if self.side == "FRONT" and facing < BACK_BELOW:
            self.side = "BACK"
        elif self.side == "BACK" and facing > FRONT_ABOVE:
            self.side = "FRONT"
        return self.side


def name_gesture(up, side):
    """POINT, FIST, ... seen from the front; POINT_BACK, FIST_BACK, ... from the back."""
    g = classify(up)
    if g is None:
        return None
    return g if side == "FRONT" else g + "_BACK"
PALM_SIGN = 1             # if it says BACK when your palm faces the camera, set to -1


def palm_facing(world, handedness):
    """How directly the palm faces the camera, from -1 (back) to +1 (front).
    Uses the palm's normal vector: the cross product of two palm edges."""
    w, i, p = world[0], world[5], world[17]
    a = (i.x - w.x, i.y - w.y, i.z - w.z)      # wrist -> index base
    b = (p.x - w.x, p.y - w.y, p.z - w.z)      # wrist -> pinky base
    n = (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
    length = math.sqrt(sum(c * c for c in n)) or 1.0
    side = 1 if handedness == "Right" else -1  # left and right hands mirror each other
    return PALM_SIGN * side * (-n[2] / length)


def angle_at(a, b, c):
    """Bend angle at joint b, in degrees: 0 = perfectly straight, 90 = right angle."""
    v1 = (b.x - a.x, b.y - a.y, b.z - a.z)
    v2 = (c.x - b.x, c.y - b.y, c.z - b.z)
    dot = sum(i * j for i, j in zip(v1, v2))
    n1 = math.sqrt(sum(i * i for i in v1))
    n2 = math.sqrt(sum(i * i for i in v2))
    if n1 == 0 or n2 == 0:
        return 0.0
    cos = max(-1.0, min(1.0, dot / (n1 * n2)))
    return math.degrees(math.acos(cos))


def finger_bends(world):
    """Total bend of each finger = sum of the bends at its two middle joints."""
    bends = {}
    for name, (a, b, c, d) in CHAINS.items():
        bends[name] = angle_at(world[a], world[b], world[c]) + angle_at(world[b], world[c], world[d])
    return bends


# The thumb can be straight but wrapped across the fist, so it also has to be
# OUT: its tip far from the middle joints of the index and middle fingers,
# relative to hand size (3D, in meters). In a fist the thumb lies on those joints.
THUMB_OUT_UP = 0.50       # becomes UP above this ...
THUMB_OUT_DOWN = 0.38     # ... and down again below this (hysteresis)


def _load_calibration(path="finger_config.json"):
    """If calibrate_fingers.py has saved thresholds for your hand, use them."""
    import json
    import os
    global THUMB_OUT_UP, THUMB_OUT_DOWN
    if not os.path.exists(path):
        return
    with open(path) as f:
        cfg = json.load(f)
    UP_BELOW.update(cfg.get("UP_BELOW", {}))
    DOWN_ABOVE.update(cfg.get("DOWN_ABOVE", {}))
    # THUMB_REACH_* replaces the older THUMB_OUT_* measure; old values are ignored.
    THUMB_OUT_UP = cfg.get("THUMB_REACH_UP", THUMB_OUT_UP)
    THUMB_OUT_DOWN = cfg.get("THUMB_REACH_DOWN", THUMB_OUT_DOWN)
    print(f"Loaded your calibrated finger thresholds from {path}")


_load_calibration()


def thumb_out(world):
    def d(a, b):
        return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2)
    # closest distance from the thumb tip (4) to the index/middle middle joints (6, 7, 10, 11)
    nearest = min(d(world[4], world[j]) for j in (6, 7, 10, 11))
    return nearest / max(d(world[0], world[9]), 1e-6)


class FingerStates:
    """Keeps each finger's UP/down state, with hysteresis so it doesn't flicker."""

    def __init__(self):
        self.up = {name: False for name in CHAINS}

    def update(self, bends, thumb_out_ratio):
        for name, bend in bends.items():
            if name == "thumb":
                straight_ok = bend < UP_BELOW["thumb"]
                if not self.up["thumb"] and straight_ok and thumb_out_ratio > THUMB_OUT_UP:
                    self.up["thumb"] = True
                elif self.up["thumb"] and (bend > DOWN_ABOVE["thumb"] or thumb_out_ratio < THUMB_OUT_DOWN):
                    self.up["thumb"] = False
                continue
            if not self.up[name] and bend < UP_BELOW[name]:
                self.up[name] = True
            elif self.up[name] and bend > DOWN_ABOVE[name]:
                self.up[name] = False
        return dict(self.up)


def draw_hand_states(frame, points, up):
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, points[a], points[b], (255, 255, 255), 2)
    for i, (x, y) in enumerate(points):
        cv2.circle(frame, (x, y), 4, (200, 200, 200), -1)
    for name, tip in TIPS.items():
        color = (0, 220, 0) if up[name] else (0, 0, 230)   # BGR: green up, red down
        cv2.circle(frame, points[tip], 10, color, -1)


def draw_panel(frame, bends, up):
    x0, y0 = 10, 200
    cv2.rectangle(frame, (x0 - 5, y0 - 25), (x0 + 270, y0 + 5 * 28), (30, 30, 30), -1)
    cv2.putText(frame, "finger   bend    state", (x0, y0 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
    for i, name in enumerate(CHAINS):
        y = y0 + 22 + i * 26
        color = (0, 220, 0) if up[name] else (0, 0, 230)
        cv2.putText(frame, f"{name:<7} {bends[name]:5.0f} deg  {'UP' if up[name] else 'down'}",
                    (x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


def main():
    ensure_model()
    detector = make_detector()
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        raise SystemExit("Could not open the webcam.")
    states = FingerStates()
    view = HandView()
    gesture_debouncer = Debouncer()
    count_debouncer = Debouncer(hold=6)
    start = time.time()

    while True:
        ok, frame = cam.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                           int((time.time() - start) * 1000))

        raw = None
        if result.hand_landmarks and result.hand_world_landmarks:
            points = to_pixels(result.hand_landmarks[0], w, h)      # 2D, for drawing
            world = result.hand_world_landmarks[0]                  # 3D, for measuring
            hand_side = result.handedness[0][0].category_name if result.handedness else "Right"
            facing = palm_facing(world, hand_side)
            side = view.update(facing)
            label, color = ("FRONT", (0, 220, 0)) if side == "FRONT" else ("BACK", (255, 140, 0))
            cv2.putText(frame, f"palm: {label}  facing={facing:+.2f}", (10, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            bends = finger_bends(world)
            out_ratio = thumb_out(world)
            up = states.update(bends, out_ratio)
            cv2.putText(frame, f"thumb out: {out_ratio:.2f} (up > {THUMB_OUT_UP}, down < {THUMB_OUT_DOWN})",
                        (10, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            draw_hand_states(frame, points, up)
            draw_panel(frame, bends, up)
            raw = name_gesture(up, side)     # e.g. POINT from the front, POINT_BACK from the back
            stable_count = count_debouncer.update(sum(up.values()))
            if stable_count is not None:
                cv2.putText(frame, str(stable_count), (w - 80, 80), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (255, 0, 255), 5)

        stable = gesture_debouncer.update(raw)
        cv2.putText(frame, f"raw: {raw}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
        cv2.putText(frame, f"GESTURE: {stable}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)

        cv2.imshow("Step 2b: finger angles (Q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
