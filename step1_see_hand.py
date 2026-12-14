"""Step 1: See your hand.

Opens the webcam, finds your hand with MediaPipe, and draws its 21 points.
Press Q to quit.

Run:  python step1_see_hand.py
"""
import os
import time
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

MODEL_PATH = "hand_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")

# Which points connect to which, to draw the hand's "skeleton".
# 0 = wrist. Thumb 1-4, index 5-8, middle 9-12, ring 13-16, pinky 17-20.
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (0, 17),                                 # palm edge
]
FINGERTIPS = [4, 8, 12, 16, 20]


def ensure_model():
    """Download the hand model once (about 8 MB) if it's not already here."""
    if not os.path.exists(MODEL_PATH) or os.path.getsize(MODEL_PATH) < 1_000_000:
        print("Downloading hand model...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)


def make_detector():
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,   # video mode tracks between frames
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(options)


def to_pixels(landmarks, width, height):
    """MediaPipe gives x, y as fractions (0 to 1) of the image. Convert to pixels."""
    return [(int(p.x * width), int(p.y * height)) for p in landmarks]


def draw_hand(frame, points):
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, points[a], points[b], (255, 255, 255), 2)
    for i, (x, y) in enumerate(points):
        color = (0, 0, 255) if i in FINGERTIPS else (0, 200, 0)   # BGR: red tips, green joints
        cv2.circle(frame, (x, y), 5, color, -1)
    cv2.putText(frame, "0", (points[0][0] + 8, points[0][1]), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (255, 255, 0), 1)   # label the wrist


def main():
    ensure_model()
    detector = make_detector()
    cam = cv2.VideoCapture(0)   # 0 = default webcam; try 1 if it opens the wrong camera
    if not cam.isOpened():
        raise SystemExit("Could not open the webcam. Check camera permissions for your terminal.")

    start = time.time()
    last = start
    fps = 0.0
    while True:
        ok, frame = cam.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)                 # mirror, so moving right looks right
        h, w = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)   # OpenCV uses BGR, MediaPipe wants RGB
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = int((time.time() - start) * 1000)
        result = detector.detect_for_video(image, timestamp_ms)

        if result.hand_landmarks:
            points = to_pixels(result.hand_landmarks[0], w, h)
            draw_hand(frame, points)
            wrist = result.hand_landmarks[0][0]
            cv2.putText(frame, f"wrist x={wrist.x:.2f} y={wrist.y:.2f}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        else:
            cv2.putText(frame, "no hand", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6))   # smoothed frame rate
        last = now
        cv2.putText(frame, f"{fps:.0f} fps", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("Step 1: see your hand (Q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
