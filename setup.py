"""
=============================================================
  setup.py
  Downloads the dlib 68-point facial landmark model.
  Run ONCE before starting the app.

  Usage:
    python setup.py
=============================================================
"""

import os
import urllib.request
import bz2
import sys

MODEL_URL = "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"
MODEL_DIR  = os.path.join(os.path.dirname(__file__), "models")
MODEL_BZ2  = os.path.join(MODEL_DIR, "shape_predictor_68_face_landmarks.dat.bz2")
MODEL_DAT  = os.path.join(MODEL_DIR, "shape_predictor_68_face_landmarks.dat")


def download_with_progress(url: str, dest: str):
    """Download a file with a simple progress bar."""
    def reporthook(count, block_size, total_size):
        if total_size > 0:
            percent = min(int(count * block_size * 100 / total_size), 100)
            bar = "█" * (percent // 2) + "░" * (50 - percent // 2)
            sys.stdout.write(f"\r  [{bar}] {percent}%")
            sys.stdout.flush()

    print(f"⬇  Downloading: {os.path.basename(url)}")
    urllib.request.urlretrieve(url, dest, reporthook)
    print()


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    if os.path.exists(MODEL_DAT):
        print("✅ Model already exists:", MODEL_DAT)
        return

    # Download compressed model
    download_with_progress(MODEL_URL, MODEL_BZ2)

    # Decompress
    print("📦 Extracting .bz2 ...")
    with bz2.open(MODEL_BZ2, "rb") as src, open(MODEL_DAT, "wb") as dst:
        dst.write(src.read())

    os.remove(MODEL_BZ2)  # Remove compressed file
    print("✅ Model saved to:", MODEL_DAT)
    print("\n🚀 Setup complete! Run:  python app.py")


if __name__ == "__main__":
    main()
