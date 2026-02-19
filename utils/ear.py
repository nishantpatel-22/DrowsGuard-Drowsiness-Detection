"""
=============================================================
  utils/ear.py
  Eye Aspect Ratio (EAR) Calculation

  Formula by Soukupová & Čech (2016):

           ||p2 - p6|| + ||p3 - p5||
  EAR =  ─────────────────────────────
                 2 * ||p1 - p4||

  Where p1..p6 are the 6 eye landmark points (clockwise):
    p1 = outer corner
    p2, p3 = upper lid
    p4 = inner corner
    p5, p6 = lower lid

  Interpretation:
    EAR ≈ 0.30   →  Eye fully open
    EAR ≈ 0.20   →  Eye partially closed / blinking
    EAR < 0.20   →  Eye closed (potential drowsiness)
=============================================================
"""

import numpy as np
from scipy.spatial import distance as dist


def compute_ear(eye: np.ndarray) -> float:
    """
    Compute Eye Aspect Ratio for a single eye.

    Parameters
    ----------
    eye : np.ndarray, shape (6, 2)
        Six (x, y) coordinates for the eye landmarks.

    Returns
    -------
    float
        EAR value. Lower = more closed.
    """
    # Vertical distances (two pairs on the eyelid)
    A = dist.euclidean(eye[1], eye[5])  # ||p2 - p6||
    B = dist.euclidean(eye[2], eye[4])  # ||p3 - p5||

    # Horizontal distance (eye width)
    C = dist.euclidean(eye[0], eye[3])  # ||p1 - p4||

    # Avoid division by zero in edge cases
    if C == 0:
        return 0.0

    ear = (A + B) / (2.0 * C)
    return float(ear)
