"""
=============================================================
  utils/alert.py
  Audio Alert Manager

  Plays an alarm sound when drowsiness is detected.
  Uses pygame for reliable cross-platform audio.
  Falls back to system beep if pygame is unavailable.
  Alert is played in a separate thread so it never blocks
  the main video processing pipeline.
=============================================================
"""

import threading
import time
import os


class AlertManager:
    """
    Manages drowsiness audio alerts.

    - Non-blocking: sound plays in background thread
    - Cooldown: prevents the alarm from spamming every frame
    - Graceful fallback: uses system beep if audio file missing
    """

    COOLDOWN_SECONDS = 3.0   # Minimum gap between alerts
    SOUND_FILE = os.path.join(
        os.path.dirname(__file__), "..", "static", "sounds", "alarm.wav"
    )

    def __init__(self):
        self._last_played = 0.0
        self._playing = False
        self._lock = threading.Lock()

        # Try to initialise pygame mixer
        self._pygame_available = False
        try:
            import pygame
            pygame.mixer.init()
            self._pygame = pygame
            if os.path.exists(self.SOUND_FILE):
                self._sound = pygame.mixer.Sound(self.SOUND_FILE)
                self._pygame_available = True
                print("[AlertManager] pygame audio ready ✔")
            else:
                print(f"[AlertManager] Alarm file not found: {self.SOUND_FILE}")
                print("  → Falling back to console beep")
        except ImportError:
            print("[AlertManager] pygame not installed → using console beep")

    def play(self):
        """
        Trigger an alert (non-blocking).
        Respects cooldown to avoid spam.
        """
        now = time.time()
        with self._lock:
            if now - self._last_played < self.COOLDOWN_SECONDS:
                return
            self._last_played = now

        # Fire and forget in background thread
        t = threading.Thread(target=self._play_sound, daemon=True)
        t.start()

    def _play_sound(self):
        """Internal: play the actual sound."""
        if self._pygame_available:
            try:
                self._sound.play()
                # Wait for sound to finish
                time.sleep(self._sound.get_length())
            except Exception as e:
                print(f"[AlertManager] Playback error: {e}")
                self._beep()
        else:
            self._beep()

    def _beep(self):
        """Fallback: print visual + ASCII bell."""
        print("\a[ALERT] ⚠️  DROWSINESS DETECTED! ⚠️")

    def stop(self):
        """Stop any playing sounds and clean up."""
        if self._pygame_available:
            try:
                self._pygame.mixer.stop()
            except Exception:
                pass
