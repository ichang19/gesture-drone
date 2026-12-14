"""Step 4: Kalman filter on your hand position.

Tracks the palm center with a constant-velocity Kalman filter, one per axis.
  red dot   = raw MediaPipe measurement (noisy)
  green dot = Kalman estimate (smooth)
  green line = estimated velocity (where the hand is heading)

Keys:
  +  / -   make Q bigger / smaller (follow fast moves vs. smooth more)
  q        quit; a raw-vs-filtered plot is saved to kalman_plot.png

Hide your hand: the filter keeps predicting for a moment, then marks the hand LOST.

Run:  python step4_kalman_hand.py
"""
import time

import cv2
import matplotlib.pyplot as plt
import mediapipe as mp
import numpy as np

from step1_see_hand import ensure_model, make_detector
from step3_measure_noise import palm_center

R = 1e-7          # measurement noise variance, from Step 3 (normalized units squared)
Q_ACCEL = 0.5     # process noise: how hard we think the hand can accelerate (tune with + / -)
LOST_AFTER = 0.5  # seconds without a measurement before the hand counts as lost


class Kalman1D:
    """Constant-velocity Kalman filter for one axis. State = [position, velocity]."""

    def __init__(self, r=R, q_accel=Q_ACCEL):
        self.x = None                      # state, set on the first measurement
        self.P = np.eye(2)                 # uncertainty
        self.r = r
        self.q_accel = q_accel
        self.H = np.array([[1.0, 0.0]])    # we measure position only

    def predict(self, dt):
        if self.x is None:
            return
        F = np.array([[1.0, dt], [0.0, 1.0]])               # position += velocity * dt
        # Process noise for a random acceleration of size q_accel (standard form)
        Q = self.q_accel * np.array([[dt**4 / 4, dt**3 / 2],
                                     [dt**3 / 2, dt**2]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(self, z):
        if self.x is None:                 # first measurement: start there, velocity unknown
            self.x = np.array([z, 0.0])
            self.P = np.diag([self.r, 1.0])
            return
        y = z - (self.H @ self.x)[0]                     # surprise: measurement minus prediction
        S = (self.H @ self.P @ self.H.T)[0, 0] + self.r  # how uncertain that surprise is
        K = (self.P @ self.H.T)[:, 0] / S                # Kalman gain (2 numbers)
        self.x = self.x + K * y
        self.P = (np.eye(2) - np.outer(K, self.H[0])) @ self.P

    @property
    def pos(self):
        return None if self.x is None else self.x[0]

    @property
    def vel(self):
        return None if self.x is None else self.x[1]


class HandFilter:
    """Two 1D filters (x and y) plus 'lost hand' logic."""

    def __init__(self):
        self.kx, self.ky = Kalman1D(), Kalman1D()
        self.last_time = None
        self.last_seen = None

    def set_q(self, q):
        self.kx.q_accel = self.ky.q_accel = q

    def step(self, now, measurement):
        """measurement = (x, y) or None. Returns (x, y, vx, vy, lost)."""
        if self.last_time is not None:
            dt = now - self.last_time
            self.kx.predict(dt)
            self.ky.predict(dt)
        self.last_time = now
        if measurement is not None:
            self.kx.update(measurement[0])
            self.ky.update(measurement[1])
            self.last_seen = now
        lost = self.last_seen is None or (now - self.last_seen) > LOST_AFTER
        if lost:
            # Don't keep extrapolating an old velocity forever: forget everything,
            # and restart cleanly from the next measurement.
            self.kx, self.ky = Kalman1D(q_accel=self.kx.q_accel), Kalman1D(q_accel=self.ky.q_accel)
            return None, None, None, None, True
        return self.kx.pos, self.ky.pos, self.kx.vel, self.ky.vel, False


def save_plot(log, path="kalman_plot.png"):
    if len(log) < 10:
        return
    t0 = log[0][0]
    t = [r[0] - t0 for r in log]
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for ax, i_raw, i_f, name in [(axes[0], 1, 3, "x"), (axes[1], 2, 4, "y")]:
        raw = [r[i_raw] if r[i_raw] is not None else np.nan for r in log]
        filt = [r[i_f] if r[i_f] is not None else np.nan for r in log]
        ax.plot(t, raw, ".", color="tab:red", ms=3, label="raw (MediaPipe)")
        ax.plot(t, filt, "-", color="tab:green", lw=1.5, label="Kalman estimate")
        ax.set_ylabel(f"{name} (fraction of frame)")
        ax.invert_yaxis() if name == "y" else None
    axes[0].legend(loc="upper right")
    axes[0].set_title("Raw vs Kalman-filtered palm position")
    axes[1].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"Saved {path}")

    # Zoomed view: the 4-second window where the raw x moved the most,
    # so you can actually see the smoothing and the lag.
    tt = np.array(t)
    rx = np.array([r[1] if r[1] is not None else np.nan for r in log], dtype=float)
    fx = np.array([r[3] if r[3] is not None else np.nan for r in log], dtype=float)
    best, best_start = -1.0, tt[0]
    for start in np.arange(tt[0], max(tt[-1] - 4, tt[0]) + 0.01, 0.5):
        m = (tt >= start) & (tt < start + 4) & ~np.isnan(rx) & ~np.isnan(fx)
        if m.sum() > 20:
            spread = np.nanstd(rx[m])
            if spread > best:
                best, best_start = spread, start
    m = (tt >= best_start) & (tt < best_start + 4)
    fig2, ax = plt.subplots(figsize=(10, 4))
    ax.plot(tt[m], rx[m], ".-", color="tab:red", ms=4, lw=0.6, label="raw (MediaPipe)")
    ax.plot(tt[m], fx[m], "-", color="tab:green", lw=2, label="Kalman estimate")
    ax.set_title(f"Zoom: {best_start:.1f} to {best_start + 4:.1f} s (most movement)")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("x (fraction of frame)")
    ax.legend()
    fig2.tight_layout()
    zoom_path = path.replace(".png", "_zoom.png")
    fig2.savefig(zoom_path, dpi=120)
    print(f"Saved {zoom_path}")


def main():
    ensure_model()
    detector = make_detector()
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        raise SystemExit("Could not open the webcam.")
    hf = HandFilter()
    q = Q_ACCEL
    start = time.time()
    log = []   # (t, raw_x, raw_y, filt_x, filt_y)

    while True:
        ok, frame = cam.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        now = time.time()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                           int((now - start) * 1000))
        meas = palm_center(result.hand_landmarks[0]) if result.hand_landmarks else None
        fx, fy, vx, vy, lost = hf.step(now, meas)
        log.append((now, meas[0] if meas else None, meas[1] if meas else None, fx, fy))

        if meas:
            cv2.circle(frame, (int(meas[0] * w), int(meas[1] * h)), 6, (0, 0, 255), -1)      # raw, red
        if fx is not None and not lost:
            p = (int(fx * w), int(fy * h))
            cv2.circle(frame, p, 12, (0, 220, 0), 3)                                          # filtered, green
            tip = (int((fx + vx * 0.3) * w), int((fy + vy * 0.3) * h))                         # where it'll be in 0.3 s
            cv2.arrowedLine(frame, p, tip, (0, 220, 0), 2, tipLength=0.3)
        status = "LOST" if lost else ("tracking" if meas else "predicting (no measurement)")
        cv2.putText(frame, f"hand: {status}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 0, 255) if lost else (0, 255, 0), 2)
        cv2.putText(frame, f"Q = {q:.3g}  (+/- to change)   R = {R:.0e}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow("Step 4: Kalman filter on your hand (q to quit)", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key in (ord("+"), ord("=")):
            q *= 2
            hf.set_q(q)
        if key in (ord("-"), ord("_")):
            q /= 2
            hf.set_q(q)

    cam.release()
    cv2.destroyAllWindows()
    save_plot(log)


if __name__ == "__main__":
    main()
