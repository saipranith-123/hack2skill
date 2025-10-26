import cv2
import time
import numpy as np
import mediapipe as mp
from playsound import playsound
import threading
import collections
import math
import sys

# Optional HR/stress analysis
try:
    import heartpy as hp
    import pandas as pd
    HEARTPY_AVAILABLE = True
except Exception:
    HEARTPY_AVAILABLE = False

# -----------------------------
# Config
# -----------------------------
EAR_THRESH = 0.23
EYE_CLOSE_SECONDS = 1.2
COOLDOWN_SECONDS = 20
STEER_WINDOW = 30
STEER_JITTER_THRESH = 10.0
BPM_STRESS = 95
RMSSD_LOW = 20
HRV_WINDOW_SEC = 60
AUDIO_ALERT = None

# Set to a real CSV path if you actually stream HR data; else keep None.
HR_CSV_PATH = None  # e.g., r"C:datahr_stream.csv"

# -----------------------------
# Utils
# -----------------------------
def safe_play(sound_path):
    if sound_path is None:
        try:
            import winsound
            winsound.Beep(1500, 300)
        except Exception:
            pass
        return
    def _play():
        try:
            playsound(sound_path)
        except Exception:
            pass
    threading.Thread(target=_play, daemon=True).start()

def now():
    return time.time()

# -----------------------------
# EAR via MediaPipe Face Mesh
# -----------------------------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

LEFT_EYE_TOP = 386
LEFT_EYE_BOTTOM = 374
LEFT_EYE_LEFT = 263
LEFT_EYE_RIGHT = 362
RIGHT_EYE_TOP = 159
RIGHT_EYE_BOTTOM = 145
RIGHT_EYE_LEFT = 133
RIGHT_EYE_RIGHT = 33

def euclid(p1, p2):
    return math.hypot(p1[0]-p2[0], p1[1]-p2[1])

def compute_ear(landmarks, w, h):
    def pt(idx):
        lm = landmarks[idx]
        return (lm.x * w, lm.y * h)
    l_top = pt(LEFT_EYE_TOP); l_bot = pt(LEFT_EYE_BOTTOM)
    l_left = pt(LEFT_EYE_LEFT); l_right = pt(LEFT_EYE_RIGHT)
    r_top = pt(RIGHT_EYE_TOP); r_bot = pt(RIGHT_EYE_BOTTOM)
    r_left = pt(RIGHT_EYE_LEFT); r_right = pt(RIGHT_EYE_RIGHT)

    l_vert = euclid(l_top, l_bot); l_horz = euclid(l_left, l_right) + 1e-6
    r_vert = euclid(r_top, r_bot); r_horz = euclid(r_left, r_right) + 1e-6

    l_ear = l_vert / l_horz
    r_ear = r_vert / r_horz
    return (l_ear + r_ear) / 2.0

# -----------------------------
# Steering proxy: jitter
# -----------------------------
steer_vals = collections.deque(maxlen=STEER_WINDOW)
def update_steering(new_val):
    try:
        steer_vals.append(float(new_val))
    except Exception:
        return 0.0
    if len(steer_vals) < 5:
        return 0.0
    diffs = np.diff(np.array(steer_vals))
    jitter = float(np.std(diffs) * 100.0)
    return jitter

# -----------------------------
# HR / Stress via HeartPy
# -----------------------------
hr_buffer = collections.deque()
time_buffer = collections.deque()

def update_hr_from_csv():
    try:
        df = pd.read_csv(HR_CSV_PATH)
        t = df['time'].values
        hr = df['hr'].values
        if len(t) == 0:
            return
        t_now = t[-1]
        mask = t >= (t_now - HRV_WINDOW_SEC)
        # Clear buffers then append current window to avoid growth
        time_buffer.clear(); hr_buffer.clear()
        for ti, hi in zip(t[mask], hr[mask]):
            time_buffer.append(float(ti))
            hr_buffer.append(float(hi))
    except Exception:
        # If CSV cannot be read, silently ignore to keep app running
        pass

def compute_stress_flags():
    if not HEARTPY_AVAILABLE or len(hr_buffer) < 10:
        return False, None, None
    bpm_arr = np.array(hr_buffer, dtype=float)
    avg_bpm = float(np.nanmean(bpm_arr))
    rr = 60000.0 / np.clip(bpm_arr, 30, 220)
    if len(rr) < 10:
        return False, avg_bpm, None
    diff_rr = np.diff(rr)
    rmssd = float(np.sqrt(np.nanmean(diff_rr**2)))
    stressed = (avg_bpm >= BPM_STRESS) and (rmssd <= RMSSD_LOW)
    return stressed, avg_bpm, rmssd

# -----------------------------
# Main loop
# -----------------------------
def main():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # use DirectShow to avoid black screen on Windows
    if not cap.isOpened():
        print("Camera not found. If another app uses the camera, close it and retry.")
        return
    # Optional: lower resolution to reduce CPU
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)

    last_strong_alert = 0.0
    eye_below_thresh_start = None
    sim_angle = 0.0

    print("Running. Press Q to quit. A/D keys simulate steering, W centers.")
    print("Optional: set HR_CSV_PATH to a valid CSV for stress.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera read failed.")
                break

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = face_mesh.process(rgb)

            ear = None
            drowsy = False
            if result.multi_face_landmarks:
                landmarks = result.multi_face_landmarks[0].landmark
                ear = compute_ear(landmarks, w, h)
                if ear < EAR_THRESH:
                    if eye_below_thresh_start is None:
                        eye_below_thresh_start = now()
                else:
                    eye_below_thresh_start = None
                if eye_below_thresh_start is not None:
                    if (now() - eye_below_thresh_start) >= EYE_CLOSE_SECONDS:
                        drowsy = True

            jitter = update_steering(sim_angle)
            steering_flag = jitter >= STEER_JITTER_THRESH

            stress_flag = False
            avg_bpm = None
            rmssd = None
            if HR_CSV_PATH and HEARTPY_AVAILABLE:
                update_hr_from_csv()
                stress_flag, avg_bpm, rmssd = compute_stress_flags()

            now_t = now()
            msg = []
            if drowsy and (now_t - last_strong_alert > COOLDOWN_SECONDS):
                msg.append("Drowsiness detected: take a short break.")
                safe_play(AUDIO_ALERT)
                last_strong_alert = now_t

            if steering_flag and not drowsy:
                msg.append("Irregular steering detected. Relax and refocus.")
                safe_play(None)

            if stress_flag and not drowsy:
                msg.append("Stress high: try slow deep breathing.")
                safe_play(None)

            y = 24
            if ear is not None:
                cv2.putText(frame, f"EAR: {ear:.3f}", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2); y += 24
            cv2.putText(frame, f"Steer jitter: {jitter:.1f}", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2); y += 24
            if avg_bpm is not None and rmssd is not None:
                cv2.putText(frame, f"BPM:{avg_bpm:.0f} RMSSD:{rmssd:.0f}ms", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,200,0), 2); y += 24
            for m in msg:
                cv2.putText(frame, m, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (50,50,255), 2); y += 24

            if drowsy:
                cv2.rectangle(frame, (0,0), (w, 40), (0,0,255), -1)
                cv2.putText(frame, "ALERT: DROWSINESS", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

            cv2.imshow("Driver Wellness Monitor", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('a'):
                sim_angle -= 0.1
            elif key == ord('d'):
                sim_angle += 0.1
            elif key == ord('w'):
                sim_angle *= 0.8

    finally:
        cap.release()
        cv2.destroyAllWindows()
        # Clean up MediaPipe resources
        try:
            face_mesh.close()
        except Exception:
            pass

if __name__ == "_main_":
    main()