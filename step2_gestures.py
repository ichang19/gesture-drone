"""Step 2: Recognize gestures.

Builds on Step 1. Decides which fingers are up, turns that into one of four
gestures, and only accepts a gesture after it has been held steadily
(debouncing). Press Q to quit.

Run:  python step2_gestures.py
"""
import math
import time

import cv2
import mediapipe as mp

from step1_see_hand import draw_hand, ensure_model, make_detector, to_pixels

WRIST = 0
# For each finger: (tip, middle joint). A finger is "up" when its tip is
# farther from the wrist than its middle joint is.
FINGERS = {
    "index": (8, 6),
    "middle": (12, 10),
    "ring": (16, 14),
    "pinky": (20, 18),
}
# The thumb bends sideways, so it gets its own rule (see thumb_is_up).
THUMB_TIP, THUMB_BASE, PINKY_BASE = 4, 2, 17
THUMB_RATIO = 1.25        # check 1: tip away from the pinky side (tune this)
THUMB_INDEX_RATIO = 0.55  # check 2: tip away from the index base, vs hand size (tune this)
INDEX_BASE, MIDDLE_BASE = 5, 9

HOLD_FRAMES = 10          # a gesture must be seen this many frames in a row (~0.5 s)


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def thumb_ratios(p):
    """Two measurements of how far the thumb sticks out. Both are ratios, so they
    stay the same whether your hand is near or far from the camera."""
    pinky_side = dist(p[THUMB_TIP], p[PINKY_BASE]) / max(dist(p[THUMB_BASE], p[PINKY_BASE]), 1)
    hand_size = max(dist(p[WRIST], p[MIDDLE_BASE]), 1)
    index_side = dist(p[THUMB_TIP], p[INDEX_BASE]) / hand_size
    return pinky_side, index_side


def thumb_is_up(p):
    """Thumb counts as up only if BOTH checks agree. A thumb folded against the
    side of the index finger can pass check 1 but fails check 2."""
    pinky_side, index_side = thumb_ratios(p)
    return pinky_side > THUMB_RATIO and index_side > THUMB_INDEX_RATIO


def fingers_up(p):
    """p = list of 21 (x, y) pixel points. Returns a dict like {'thumb': True, 'index': False, ...}."""
    up = {"thumb": thumb_is_up(p)}
    for name, (tip, joint) in FINGERS.items():
        up[name] = dist(p[tip], p[WRIST]) > dist(p[joint], p[WRIST])
    return up


def classify(up):
    """Turn the finger pattern into a gesture name, or None if it's not one of ours."""
    others = [up["index"], up["middle"], up["ring"], up["pinky"]]
    if up["thumb"] and not any(others):
        return "THUMBS_UP"
    if all(others):                      # thumb can be either way for an open palm
        return "OPEN_PALM"
    if up["index"] and not any(others[1:]):   # thumb can be in or out when pointing
        return "POINT"
    if not up["thumb"] and not any(others):
        return "FIST"
    return None


class Debouncer:
    """Only report a new gesture after seeing it HOLD_FRAMES times in a row.
    One misread frame should never be able to land a drone."""

    def __init__(self, hold=HOLD_FRAMES):
        self.hold = hold
        self.candidate = None
        self.count = 0
        self.stable = None

    def update(self, gesture):
        if gesture == self.candidate:
            self.count += 1
        else:
            self.candidate, self.count = gesture, 1
        if self.count >= self.hold:
            self.stable = self.candidate
        return self.stable


def main():
    ensure_model()
    detector = make_detector()
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        raise SystemExit("Could not open the webcam.")
    debouncer = Debouncer()
    count_debouncer = Debouncer(hold=6)   # same class, reused for the finger count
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
        if result.hand_landmarks:
            p = to_pixels(result.hand_landmarks[0], w, h)
            draw_hand(frame, p)
            up = fingers_up(p)
            count = sum(up.values())      # True counts as 1, False as 0
            stable_count = count_debouncer.update(count)
            if stable_count is not None:
                cv2.putText(frame, str(stable_count), (w - 80, 80), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (255, 0, 255), 5)
            cv2.putText(frame, f"raw count: {count}", (w - 170, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
            raw = classify(up)
            # Show each finger's state, e.g. "T I . . ." for thumbs + index up
            pattern = " ".join(name[0].upper() if up[name] else "." for name in
                               ["thumb", "index", "middle", "ring", "pinky"])
            cv2.putText(frame, f"fingers: {pattern}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            # Exercise 2 helper: the thumb ratio this frame
            r1, r2 = thumb_ratios(p)
            cv2.putText(frame, f"thumb check1: {r1:.2f} (> {THUMB_RATIO})  check2: {r2:.2f} (> {THUMB_INDEX_RATIO})",
                        (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        stable = debouncer.update(raw)
        cv2.putText(frame, f"raw: {raw}", (10, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
        cv2.putText(frame, f"GESTURE: {stable}", (10, 155), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)

        cv2.imshow("Step 2: gestures (Q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
