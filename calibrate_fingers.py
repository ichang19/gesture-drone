"""Calibrate finger thresholds to YOUR hand.

Show each gesture while pressing its key; the tool records 2 seconds of finger
bend angles. Record each gesture 2-3 times at slightly different angles.
Then press S: it computes thresholds that best separate "up" from "down" for
each finger and saves them to finger_config.json. Step 2b and Step 5 load that
file automatically.

Keys:  1 = open palm   2 = fist   3 = point   4 = thumbs-up
       S = compute and save        Q = quit

Run:  python calibrate_fingers.py
"""
import json
import time

import cv2
import mediapipe as mp
import numpy as np

from step1_see_hand import ensure_model, make_detector, to_pixels
from step2b_finger_angles import CHAINS, FingerStates, draw_hand_states, finger_bends, thumb_out

RECORD_SECONDS = 2.0
CONFIG_PATH = "finger_config.json"

# Which fingers are up (True), down (False) or don't-care (None) in each pose.
POSES = {
    "open":   {"thumb": None,  "index": True,  "middle": True,  "ring": True,  "pinky": True},
    "fist":   {"thumb": False, "index": False, "middle": False, "ring": False, "pinky": False},
    "point":  {"thumb": None,  "index": True,  "middle": False, "ring": False, "pinky": False},
    "thumbs": {"thumb": True,  "index": False, "middle": False, "ring": False, "pinky": False},
}
KEYS = {ord("1"): "open", ord("2"): "fist", ord("3"): "point", ord("4"): "thumbs"}


def split_threshold(low_vals, high_vals, margin=0.35):
    """low_vals should sit below high_vals. Returns (switch_to_low_below, switch_to_high_above, gap).
    The two thresholds leave a hysteresis band in the middle of the gap."""
    lo = float(np.percentile(low_vals, 90))     # top of the 'low' group (ignore the worst 10%)
    hi = float(np.percentile(high_vals, 10))    # bottom of the 'high' group
    gap = hi - lo
    if gap <= 0:                                 # groups overlap: no clean split, use the midpoint
        mid = (lo + hi) / 2
        return mid, mid, gap
    return lo + margin * gap, hi - margin * gap, gap


def compute_config(samples):
    """samples: list of (pose, bends dict, thumb_out ratio). Returns (config, report lines)."""
    cfg = {"UP_BELOW": {}, "DOWN_ABOVE": {}}
    report = []
    for finger in CHAINS:
        up_b = [b[finger] for pose, b, _ in samples if POSES[pose][finger] is True]
        dn_b = [b[finger] for pose, b, _ in samples if POSES[pose][finger] is False]
        if len(up_b) < 10 or len(dn_b) < 10:
            report.append(f"{finger:7}: not enough data (record more poses)")
            continue
        up_below, down_above, gap = split_threshold(up_b, dn_b)
        if finger == "thumb" and gap <= 15:
            # The thumb's bend often doesn't separate well; let the 'thumb out' ratio decide.
            up_below, down_above = 170.0, 200.0
            report.append(f"{finger:7}: bend doesn't separate (gap {gap:.0f} deg) -> relying on 'thumb out'")
        else:
            report.append(f"{finger:7}: up ~{np.median(up_b):5.0f} deg, down ~{np.median(dn_b):5.0f} deg, "
                          f"gap {gap:5.0f} -> UP below {up_below:.0f}, DOWN above {down_above:.0f}"
                          + ("   WARNING: overlap" if gap <= 0 else ""))
        cfg["UP_BELOW"][finger] = round(up_below, 1)
        cfg["DOWN_ABOVE"][finger] = round(down_above, 1)

    t_up = [t for pose, _, t in samples if POSES[pose]["thumb"] is True]
    t_dn = [t for pose, _, t in samples if POSES[pose]["thumb"] is False]
    if len(t_up) >= 10 and len(t_dn) >= 10:
        down_below, up_above, gap = split_threshold(t_dn, t_up)
        if gap <= 0:
            # A few frames overlap (e.g. caught mid-movement). Split between the two medians
            # instead, with a hysteresis band of 30% of the distance between them.
            m_dn, m_up = float(np.median(t_dn)), float(np.median(t_up))
            mid, band = (m_dn + m_up) / 2, 0.15 * (m_up - m_dn)
            down_below, up_above = mid - band, mid + band
        cfg["THUMB_REACH_UP"] = round(up_above, 3)
        cfg["THUMB_REACH_DOWN"] = round(down_below, 3)
        report.append(f"thumb reach: up ~{np.median(t_up):.2f}, down ~{np.median(t_dn):.2f}, gap {gap:.2f} -> "
                      f"UP above {up_above:.2f}, DOWN below {down_below:.2f}"
                      + ("   WARNING: overlap" if gap <= 0 else ""))
    return cfg, report


def main():
    ensure_model()
    detector = make_detector()
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        raise SystemExit("Could not open the webcam.")
    states = FingerStates()
    samples = []
    recording, rec_until = None, 0.0
    counts = {p: 0 for p in POSES}
    start = time.time()
    message = "Hold a gesture and press its key: 1 open, 2 fist, 3 point, 4 thumbs-up"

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

        if result.hand_landmarks and result.hand_world_landmarks:
            world = result.hand_world_landmarks[0]
            bends, tout = finger_bends(world), thumb_out(world)
            up = states.update(bends, tout)
            draw_hand_states(frame, to_pixels(result.hand_landmarks[0], w, h), up)
            if recording and now < rec_until:
                samples.append((recording, bends, tout))
                counts[recording] += 1
        if recording and now >= rec_until:
            message = f"Recorded {recording}. Record another, or press S to compute."
            recording = None

        cv2.putText(frame, message, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        cv2.putText(frame, "  ".join(f"{p}:{n}" for p, n in counts.items()), (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        if recording:
            cv2.putText(frame, f"RECORDING {recording.upper()}", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
        cv2.imshow("Calibrate fingers", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in KEYS and not recording:
            recording, rec_until = KEYS[key], now + RECORD_SECONDS
            message = f"Hold {recording} steady... (move the angle a little)"
        elif key == ord("s"):
            cfg, report = compute_config(samples)
            print("\n=== Calibration ===")
            print("\n".join(report))
            if cfg["UP_BELOW"]:
                with open(CONFIG_PATH, "w") as f:
                    json.dump(cfg, f, indent=2)
                print(f"Saved {CONFIG_PATH}. Step 2b and Step 5 will use it next time they start.")
                message = f"Saved {CONFIG_PATH} - see the terminal. Q to quit."
        elif key == ord("q"):
            break

    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
