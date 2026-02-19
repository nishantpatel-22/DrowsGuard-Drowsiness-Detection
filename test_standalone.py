"""
=============================================================
  test_standalone.py
  Run the detector in a plain OpenCV window (no Flask).
  Useful for quick testing before launching the web UI.

  Usage:
    python test_standalone.py

  Controls:
    Q  — Quit
=============================================================
"""

import cv2
import dlib
import time
import numpy as np
from imutils import face_utils
from utils.ear import compute_ear
from utils.alert import AlertManager

# ── Configuration ─────────────────────────────────────────────
EAR_THRESHOLD = 0.25
CONSEC_FRAMES = 48

MODEL_PATH = "models/shape_predictor_68_face_landmarks.dat"
(L_START, L_END) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(R_START, R_END) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]


def main():
    print("Loading models...")
    detector  = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(MODEL_PATH)
    alert     = AlertManager()

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    counter   = 0
    n_alerts  = 0
    fps_start = time.time()
    fps_count = 0
    fps       = 0.0

    print("✅ Camera open. Press Q to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # FPS
        fps_count += 1
        if time.time() - fps_start >= 1.0:
            fps = fps_count / (time.time() - fps_start)
            fps_count = 0; fps_start = time.time()

        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector(gray, 0)

        drowsy = False
        ear    = 0.0

        for face in faces[:1]:
            shape   = predictor(gray, face)
            pts     = face_utils.shape_to_np(shape)
            l_eye   = pts[L_START:L_END]
            r_eye   = pts[R_START:R_END]
            ear     = (compute_ear(l_eye) + compute_ear(r_eye)) / 2.0

            if ear < EAR_THRESHOLD:
                counter += 1
                if counter >= CONSEC_FRAMES:
                    drowsy = True
                    n_alerts += 1
                    alert.play()
            else:
                counter = 0

            # Draw
            for eye in (l_eye, r_eye):
                hull = cv2.convexHull(eye)
                color = (0, 0, 255) if drowsy else (0, 255, 100)
                cv2.drawContours(frame, [hull], -1, color, 1)

        # HUD
        cv2.putText(frame, f"EAR: {ear:.3f}",  (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        cv2.putText(frame, f"FPS: {fps:.1f}",  (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,200,200), 1)
        cv2.putText(frame, f"Alerts: {n_alerts}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,200,255), 1)

        if drowsy:
            cv2.putText(frame, "!!! DROWSY !!!", (150, 240),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

        cv2.imshow("DrowsGuard — Standalone Test (Q to quit)", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    alert.stop()


if __name__ == "__main__":
    main()
