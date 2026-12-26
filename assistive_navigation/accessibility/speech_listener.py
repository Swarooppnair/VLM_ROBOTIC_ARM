"""
Speech Recognition and Voice Command Listener for Project SIGHT.
Captures user voice instructions via local microphone (using speech_recognition)
with automatic fallback to text input.
"""

from typing import Optional, Callable
import threading

try:
    import speech_recognition as sr
    HAS_SR = True
except ImportError:
    HAS_SR = False


class VoiceListener:
    """Listens for user spoken natural-language commands."""

    def __init__(self, callback: Optional[Callable[[str], None]] = None):
        self.callback = callback
        self.recognizer = sr.Recognizer() if HAS_SR else None
        self.is_listening = False

    def listen_once(self, timeout: float = 5.0) -> Optional[str]:
        """Listens for a single voice utterance and returns transcribed text."""
        if not HAS_SR or not self.recognizer:
            return None

        try:
            with sr.Microphone() as source:
                self.recognizer.adjust_for_ambient_noise(source, duration=0.5)
                audio = self.recognizer.listen(source, timeout=timeout, phrase_time_limit=8.0)
                text = self.recognizer.recognize_google(audio)
                if self.callback and text:
                    self.callback(text)
                return text
        except Exception:
            return None

    def start_background_listening(self) -> None:
        """Starts background listener loop."""
        if not HAS_SR:
            return
        self.is_listening = True
        thread = threading.Thread(target=self._loop, daemon=True)
        thread.start()

    def _loop(self) -> None:
        while self.is_listening:
            txt = self.listen_once()
            if txt and self.callback:
                self.callback(txt)

    def stop(self) -> None:
        self.is_listening = False

