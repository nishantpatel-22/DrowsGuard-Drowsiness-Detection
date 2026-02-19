"""
=============================================================
  Real-Time Driver Drowsiness Detection System
  Main Application Entry Point (Flask)
  Author: B.Tech CSE (AI & ML) Major Project
=============================================================
"""

from flask import Flask, Response, render_template, jsonify
import threading
import json
from core.detector import DrowsinessDetector

# ── Flask App Setup ──────────────────────────────────────────
app = Flask(__name__)

# Global detector instance (shared across requests)
detector = DrowsinessDetector()
detector_thread = None


# ── Background Detection Thread ──────────────────────────────
def run_detector():
    """Runs the detector in background; frames are stored internally."""
    detector.start()


# ── Routes ───────────────────────────────────────────────────

@app.route("/")
def index():
    """Render the main dashboard UI."""
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    """
    MJPEG streaming endpoint.
    The browser <img> tag reads from this endpoint to show live camera feed.
    """
    return Response(
        detector.generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/stats")
def stats():
    """
    Returns current detection stats as JSON.
    Polled every second by the frontend via fetch().
    """
    return jsonify(detector.get_stats())


@app.route("/start", methods=["POST"])
def start():
    """Start the webcam and detection engine."""
    global detector_thread
    if not detector.running:
        detector_thread = threading.Thread(target=run_detector, daemon=True)
        detector_thread.start()
    return jsonify({"status": "started"})


@app.route("/stop", methods=["POST"])
def stop():
    """Stop the detection engine and release the webcam."""
    detector.stop()
    return jsonify({"status": "stopped"})


# ── Entry Point ───────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  🚗  Driver Drowsiness Detection System  🚗")
    print("  Open: http://127.0.0.1:5000")
    print("=" * 55)
    app.run(debug=False, threaded=True, host="0.0.0.0", port=5000)
