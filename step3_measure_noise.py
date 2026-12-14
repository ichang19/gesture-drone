"""Step 3: Measure your hand-tracking noise.

Hold your hand STILL in front of the camera (palm facing it). The script waits
for a steady hand, records the palm center for 10 seconds, then shows:
  - a plot of x and y over time (the jitter),
  - the standard deviation of each (sigma) -> this is your sensor noise,
  - R = sigma squared, the number your Kalman filter will use in Step 4.

Results are also saved to noise_samples.csv and noise_plot.png.
Press Q to stop early.

Run:  python step3_measure_noise.py
"""
import csv
import statistics
import time

import cv2
import matplotlib.pyplot as plt
import mediapipe as mp

from step1_see_hand import draw_hand, ensure_model, make_detector, to_pixels

RECORD_SECONDS = 10
COUNTDOWN_SECONDS = 3
PALM_POINTS = [0, 5, 9, 13, 17]   # wrist + the four finger bases = a stable "palm center"


def palm_center(landmarks):
    """Average of the palm points, in normalized image units (0 to 1)."""
    xs = [landmarks[i].x for i in PALM_POINTS]
    ys = [landmarks[i].y for i in PALM_POINTS]
    return sum(xs) / len(xs), sum(ys) / len(ys)


def summarize(samples, width, height):
    """samples: list of (t, x, y) in normalized units. Returns a dict of stats."""
    xs = [s[1] for s in samples]
    ys = [s[2] for s in samples]
    sx, sy = statistics.pstdev(xs), statistics.pstdev(ys)
    duration = samples[-1][0] - samples[0][0] if len(samples) > 1 else 0.0
    return {
        "n": len(samples),
        "fps": (len(samples) - 1) / duration if duration > 0 else 0.0,
        "sigma_x": sx, "sigma_y": sy,
        "sigma_x_px": sx * width, "sigma_y_px": sy * height,
        "R_x": sx ** 2, "R_y": sy ** 2,
        # Frame-to-frame differences cancel slow drift (arm sway) and keep only jitter.
        # For independent noise, the difference of two samples has sqrt(2) times the sigma.
        "jitter_x": statistics.pstdev([b - a for a, b in zip(xs, xs[1:])]) / 2 ** 0.5,
        "jitter_y": statistics.pstdev([b - a for a, b in zip(ys, ys[1:])]) / 2 ** 0.5,
    }


def plot(samples, stats, path="noise_plot.png"):
    t0 = samples[0][0]
    t = [s[0] - t0 for s in samples]
    mx = statistics.mean(s[1] for s in samples)
    my = statistics.mean(s[2] for s in samples)
    # Show deviation from the average, in pixels-ish units of a 640x480 frame for readability
    dx = [(s[1] - mx) for s in samples]
    dy = [(s[2] - my) for s in samples]

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    a1.plot(t, dx, color="tab:blue")
    a1.axhline(stats["sigma_x"], color="gray", ls="--", lw=1)
    a1.axhline(-stats["sigma_x"], color="gray", ls="--", lw=1)
    a1.set_ylabel("x jitter (fraction of width)")
    a1.set_title(f"Hand held still: sigma_x = {stats['sigma_x']:.4f}, sigma_y = {stats['sigma_y']:.4f}  "
                 f"({stats['n']} samples, {stats['fps']:.0f} fps)")
    a2.plot(t, dy, color="tab:orange")
    a2.axhline(stats["sigma_y"], color="gray", ls="--", lw=1)
    a2.axhline(-stats["sigma_y"], color="gray", ls="--", lw=1)
    a2.set_ylabel("y jitter (fraction of height)")
    a2.set_xlabel("time (s)   dashed lines = plus/minus 1 sigma")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    return fig


def main():
    ensure_model()
    detector = make_detector()
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        raise SystemExit("Could not open the webcam.")

    start = time.time()
    phase = "waiting"            # waiting -> countdown -> recording -> done
    phase_start = None
    samples = []
    width = height = None

    while True:
        ok, frame = cam.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        height, width = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        now = time.time()
        result = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                           int((now - start) * 1000))
        hand = result.hand_landmarks[0] if result.hand_landmarks else None
        if hand:
            draw_hand(frame, to_pixels(hand, width, height))

        if phase == "waiting":
            msg = "Hold your hand still, palm to camera" if hand else "Show your hand"
            if hand:
                phase, phase_start = "countdown", now
        elif phase == "countdown":
            left = COUNTDOWN_SECONDS - (now - phase_start)
            msg = f"Keep still... starting in {left:.0f}"
            if not hand:
                phase = "waiting"
            elif left <= 0:
                phase, phase_start, samples = "recording", now, []
        elif phase == "recording":
            left = RECORD_SECONDS - (now - phase_start)
            msg = f"RECORDING - don't move ({left:.0f}s)"
            if hand:
                x, y = palm_center(hand)
                samples.append((now, x, y))
            if left <= 0:
                phase = "done"
        if phase == "done":
            break

        color = (0, 0, 255) if phase == "recording" else (0, 255, 255)
        cv2.putText(frame, msg, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.imshow("Step 3: measure noise (Q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cam.release()
    cv2.destroyAllWindows()

    if len(samples) < 20:
        raise SystemExit("Not enough samples recorded. Run again and keep your hand in view.")

    with open("noise_samples.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "x", "y"])
        w.writerows(samples)

    stats = summarize(samples, width, height)
    print("\n=== Hand-tracking noise ===")
    print(f"samples: {stats['n']}   frame rate: {stats['fps']:.1f} fps")
    print(f"sigma_x = {stats['sigma_x']:.5f}  (~{stats['sigma_x_px']:.2f} pixels)")
    print(f"sigma_y = {stats['sigma_y']:.5f}  (~{stats['sigma_y_px']:.2f} pixels)")
    print(f"R_x = {stats['R_x']:.2e}   R_y = {stats['R_y']:.2e}   (includes slow arm drift)")
    print(f"jitter only: sigma_x = {stats['jitter_x']:.5f}, sigma_y = {stats['jitter_y']:.5f}")
    print(f"R from jitter: R_x = {stats['jitter_x']**2:.2e}   R_y = {stats['jitter_y']**2:.2e}   <- better for Step 4")
    print("Saved: noise_samples.csv, noise_plot.png")

    plot(samples, stats)
    plt.show()


if __name__ == "__main__":
    main()
