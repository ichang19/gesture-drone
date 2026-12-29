# Gesture-controlled nano-drone

Fly a Crazyflie 2.1 Brushless with hand gestures seen by a laptop webcam: thumbs-up to take off, point to make the drone follow your hand, open palm to hover, fist to land. The hand position goes through a Kalman filter, a state machine turns gestures into safe commands, and a ground station I wrote owns the radio link, checks the drone before every take-off and shows everything on a live dashboard.

![Hand camera with tracked landmarks next to the real drone following it](docs/demo.gif)

Full demo with the monitoring dashboard (69 s): [docs/demo.mp4](docs/demo.mp4)

**Full report:** [Gesture-Controlled Nano-Drone with Kalman-Filtered Hand Tracking](https://docs.google.com/document/d/1ZqtzDEZ3S4FCqLhhy96OGrzdM1uk_YoWxUTQF1uj55k/edit)

## What it does

| Gesture | Effect |
|---|---|
| 👍 Thumbs-up (palm side) | Take off to 0.4 m |
| ☝️ Point (palm side) | Follow: the drone copies your hand left/right and up/down |
| ✋ Open palm | Stop following and hover |
| ✊ Fist (either side of the hand) | Land |
| No hand for 5 s | Land by itself |

Kill switches: SPACE in the camera window, or Kill (K) on the dashboard.

## How it works

```mermaid
flowchart LR
    cam[Webcam] --> mp[MediaPipe<br/>21 hand landmarks]
    mp --> fingers[3D finger bend angles<br/>+ calibration + hysteresis]
    fingers --> gest[Gesture<br/>debounced 10 frames]
    mp --> kf[Palm center<br/>Kalman filter]
    gest --> sm[State machine]
    kf --> sm
    sm -->|move, take off, land| gs[Ground station<br/>checks, watchdogs, fence]
    gs -->|50 Hz setpoints over Crazyradio| cf[Crazyflie<br/>onboard estimator + PID]
    cf -->|telemetry| gs
    gs --> dash[Live dashboard]
```

- **Hand landmarks:** MediaPipe returns 21 points per hand in image coordinates (for position) and in metric 3D (for shape).
- **Finger states:** each finger's bend is the sum of its joint angles in 3D, so it does not depend on where the hand is or how far away. Thresholds come from a per-user calibration, with hysteresis so fingers don't flicker. The thumb uses its reach to the index and middle finger joints, because bend alone can't tell a fist from a thumbs-up.
- **Kalman filter:** a constant-velocity filter on the palm center, with measurement noise taken from a recorded noise test. It resets when the hand is lost, so it can't run away.
- **State machine:** landed, taking off, hover, follow, landing, killed. Gestures act only when they change, and following is a proportional controller toward the filtered hand position, clamped to a flight box and a speed limit.
- **Ground station:** the only program that talks to the radio. It refuses take-off if the battery is low, the Flow deck is missing, or the drone reports a crash; holds the drone still if the flying script goes quiet for 0.5 s and lands it if the script exits; keeps a soft fence around the take-off point; and records every flight to `flight_logs/`.

## Results

**A gesture flight.** Height follows the commanded height closely, side-to-side position copies the hand while following (shaded), and tilt stays within ±6°.

![Height, side-to-side position and tilt during a gesture flight](docs/flight_trajectory.png)

**Scripted hover at 0.30 m.** Horizontal drift stayed within 3 cm and height within about ±1.6 cm, with the four motors within 4 points of each other.

![Height during a scripted hover and drift seen from above](docs/hover_stability.png)

**Measuring hand-tracking noise.** With the palm held still, the position wandered by 0.0028 of the frame width, but most of that was my arm drifting. Frame-to-frame differences isolate the camera's own jitter, which was about 13 times smaller. That number became the Kalman filter's measurement noise.

![Palm position drifts slowly while frame-to-frame jitter stays small](docs/hand_noise.png)

![Raw and Kalman-filtered palm position while waving](docs/kalman_plot.png)

**Latency, gesture to command: about 0.4 s.** Counted frame by frame in the 30 fps screen recording, from the finished gesture appearing in the camera window to the flight state changing: 12 frames for one take-off and 13 for one landing. Most of it is the deliberate 10-frame debounce, so one misread frame can't launch or land the drone. The count excludes the camera and MediaPipe delay before a frame appears on screen, and the drone's own response.

## Problems I ran into

- **Thumbs-up read as a fist.** Calibration showed the thumb's bend and its distance to the index knuckle overlap between the two poses. Measuring the distance to the middle joints of the index and middle fingers separated them by a factor of three.
- **The filter ran off the screen.** After the hand disappeared, the Kalman filter kept extrapolating the last velocity. It now resets after 0.5 s without a hand.
- **The radio wasn't detected.** The Crazyradio 2.0 shipped in its bootloader with a different USB ID; flashing firmware 5.6 fixed it.
- **The drone silently refused to fly.** The first gesture take-off tipped over at about 0.2 m, and the drone set its crash flag and cut the motors. I still don't know why it tipped. My ground station kept sending take-off commands without checking the flag. Take-off now checks every status flag and the age of every reading first, and says why it refuses.

## Repository layout

| File | What it is |
|---|---|
| `step1_see_hand.py` | Webcam and MediaPipe hand landmarks |
| `step2_gestures.py` | Gestures from finger states, debouncing |
| `step2b_finger_angles.py` | 3D finger bend angles, palm direction, front/back of hand |
| `calibrate_fingers.py` | Per-user calibration, writes `finger_config.json` |
| `step3_measure_noise.py` | Hand-tracking noise test |
| `step4_kalman_hand.py` | Kalman filter on the palm position |
| `step5_sim_drone.py` | The full gesture pipeline on a simulated drone |
| `drone_server.py`, `dashboard.html` | Ground station and live dashboard |
| `drone_client.py` | Small API scripts use to fly through the ground station |
| `drone1_usb_sensors.py`, `drone2_first_hover.py` | Sensor logging over USB, first scripted hover |
| `gesture_fly.py` | Gesture control of the real drone |
| `flight_logs/` | Recorded flights (CSV, 20 Hz) |
| `monitor.py`, `drone_battery.py` | Early versions, replaced by the ground station |

## Running it

Hardware: Crazyflie 2.1 Brushless, Flow deck v2, Crazyradio 2.0, a laptop webcam. Fly over something soft, with nothing within a metre.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
brew install libusb                      # macOS: needed to talk to the radio

python step2b_finger_angles.py           # check gestures are read correctly
python calibrate_fingers.py              # optional: calibrate to your hand (1-4 to record, S to save)

python drone_server.py --sim             # tab 1: ground station with a simulated drone
python gesture_fly.py                    # tab 2: practise the gestures

python drone_server.py                   # then the real drone (switch it on first)
python gesture_fly.py
```

## Development note

I built this with substantial help from an AI assistant (Claude) for code and write-ups. I ran every test and flight, collected the measurements, chose the gestures and safety rules, and reported the bugs that drove the fixes.
