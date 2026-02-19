"""
=============================================================
  core/detector.py
  Uses MediaPipe FaceMesh (no dlib needed!)
=============================================================
"""

import cv2
import numpy as np
import threading
import time
import mediapipe as mp
from utils.alert import AlertManager
from utils.ear import compute_ear

EAR_THRESHOLD = 0.25
CONSEC_FRAMES = 48

LEFT_EYE  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33,  160, 158, 133, 153, 144]
LEFT_EYE_ALL  = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
RIGHT_EYE_ALL = [33,  7,   163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]


class DrowsinessDetector:
    def __init__(self):
        self.running = False
        self.cap = None
        self.lock = threading.Lock()
        self._frame_bytes = None
        self._stats = {
            "ear": 0.0, "eye_status": "N/A", "drowsy": False,
            "alert_count": 0, "frame_count": 0, "fps": 0, "face_detected": False,
        }
        self._counter = 0
        self._total_alerts = 0

        self._face_mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1, refine_landmarks=True,
            min_detection_confidence=0.5, min_tracking_confidence=0.5
        )
        self._alert = AlertManager()
        self._fps_start = time.time()
        self._fps_counter = 0
        self._current_fps = 0.0

    def start(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise RuntimeError("Cannot open webcam.")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.running = True
        self._detection_loop()

    def stop(self):
        self.running = False
        if self.cap:
            self.cap.release()
        self._alert.stop()

    def get_stats(self):
        with self.lock:
            return dict(self._stats)

    def generate_frames(self):
        while True:
            with self.lock:
                fb = self._frame_bytes
            if fb is None:
                time.sleep(0.03)
                continue
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + fb + b"\r\n"

    def _detection_loop(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                break
            self._fps_counter += 1
            elapsed = time.time() - self._fps_start
            if elapsed >= 1.0:
                self._current_fps = self._fps_counter / elapsed
                self._fps_counter = 0
                self._fps_start = time.time()
            frame = self._process_frame(frame)
            _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            with self.lock:
                self._frame_bytes = buffer.tobytes()
                self._stats["fps"] = round(self._current_fps, 1)
                self._stats["frame_count"] += 1

    def _process_frame(self, frame):
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._face_mesh.process(rgb)

        face_detected = False
        ear_value = 0.0
        eye_status = "No Face"
        drowsy = False

        if results.multi_face_landmarks:
            face_detected = True
            lm = results.multi_face_landmarks[0].landmark

            def get_pts(indices):
                return np.array([[lm[i].x * w, lm[i].y * h] for i in indices], dtype=np.float64)

            left_ear  = compute_ear(get_pts(LEFT_EYE))
            right_ear = compute_ear(get_pts(RIGHT_EYE))
            ear_value = (left_ear + right_ear) / 2.0

            if ear_value < EAR_THRESHOLD:
                self._counter += 1
                eye_status = "CLOSED"
                if self._counter >= CONSEC_FRAMES:
                    drowsy = True
                    self._total_alerts += 1
                    self._alert.play()
            else:
                self._counter = 0
                eye_status = "OPEN"

            color = (0, 0, 255) if drowsy else (0, 255, 120)
            for indices in (LEFT_EYE_ALL, RIGHT_EYE_ALL):
                pts = get_pts(indices).astype(np.int32)
                cv2.drawContours(frame, [cv2.convexHull(pts)], -1, color, 1)

        with self.lock:
            self._stats.update({
                "ear": round(ear_value, 3), "eye_status": eye_status,
                "drowsy": drowsy, "alert_count": self._total_alerts,
                "face_detected": face_detected,
            })

        return self._draw_hud(frame, ear_value, eye_status, drowsy)

    def _draw_hud(self, frame, ear, eye_status, drowsy):
        h, w = frame.shape[:2]
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 50), (20, 20, 30), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        cv2.putText(frame, f"EAR: {ear:.3f}", (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
        color = (0, 255, 120) if eye_status == "OPEN" else (0, 100, 255)
        cv2.putText(frame, f"Eyes: {eye_status}", (180, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.putText(frame, f"FPS: {self._current_fps:.0f}", (w-110, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,200,200), 1)
        if drowsy:
            cv2.rectangle(frame, (0, h-70), (w, h), (0, 0, 200), -1)
            cv2.putText(frame, "!! DROWSINESS DETECTED !!", (w//2-195, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2)
        return frame
