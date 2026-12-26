"""
Voice Guidance and Spoken Audio Announcement System for Project SIGHT.
Features prioritized voice alert queue:
  Priority 1: Critical Safety Warnings (Immediate Preemption)
  Priority 2: Directional Guidance
  Priority 3: Environmental Descriptions
  Priority 4: OCR Readings
Maintains an audible transcript log for telemetry.
"""

from typing import Dict, List, Any, Optional
import time
import threading
import queue

try:
    import pyttsx3
    HAS_TTS = True
except ImportError:
    HAS_TTS = False


class VoiceAlert:
    """Represents a voice message with urgency level."""
    PRIORITY_CRITICAL = 1
    PRIORITY_DIRECTION = 2
    PRIORITY_DESCRIPTION = 3
    PRIORITY_OCR = 4

    def __init__(self, message: str, priority: int = PRIORITY_DIRECTION, interrupt: bool = False):
        self.message = message
        self.priority = priority
        self.interrupt = interrupt
        self.timestamp = time.time()

    def __lt__(self, other):
        # Lower integer = higher priority
        return self.priority < other.priority


class VoiceGuidanceSystem:
    """Manages audio announcements with priority queue and background synthesis."""

    def __init__(self, enabled: bool = True, speech_rate: int = 175):
        self.enabled = enabled
        self.speech_rate = speech_rate
        self.transcript_log: List[Dict[str, Any]] = []
        self._alert_queue: queue.PriorityQueue = queue.PriorityQueue()
        self._is_running = True
        self._tts_engine = None

        if HAS_TTS and self.enabled:
            try:
                self._tts_engine = pyttsx3.init()
                self._tts_engine.setProperty("rate", self.speech_rate)
            except Exception as e:
                print(f"[Voice Guidance] TTS init notice: {e}")
                self._tts_engine = None

        # Start background audio dispatch worker thread
        self._worker_thread = threading.Thread(target=self._speech_worker, daemon=True)
        self._worker_thread.start()

    def speak(self, message: str, priority: int = VoiceAlert.PRIORITY_DIRECTION, interrupt: bool = False) -> None:
        """Enqueues an announcement with priority."""
        clean_msg = message.strip()
        if not clean_msg:
            return

        # Record in transcript log
        log_entry = {
            "timestamp": time.strftime("%H:%M:%S"),
            "priority": priority,
            "priority_label": {1: "CRITICAL", 2: "GUIDANCE", 3: "DESCRIPTION", 4: "OCR"}.get(priority, "INFO"),
            "message": clean_msg
        }
        self.transcript_log.append(log_entry)

        # Print to console for immediate visibility
        p_tag = f"[{log_entry['priority_label']}]"
        print(f"[AUDIO OUT] {p_tag:<14} {clean_msg}")

        # Enqueue for audio synthesis
        alert = VoiceAlert(clean_msg, priority, interrupt)
        self._alert_queue.put(alert)

    def speak_critical(self, message: str) -> None:
        """Immediately announces a critical hazard safety warning."""
        self.speak(message, priority=VoiceAlert.PRIORITY_CRITICAL, interrupt=True)

    def speak_guidance(self, message: str) -> None:
        """Announces navigational turn/walk instructions."""
        self.speak(message, priority=VoiceAlert.PRIORITY_DIRECTION, interrupt=False)

    def speak_description(self, message: str) -> None:
        """Announces scene or object descriptions."""
        self.speak(message, priority=VoiceAlert.PRIORITY_DESCRIPTION, interrupt=False)

    def speak_ocr(self, message: str) -> None:
        """Announces text reading."""
        self.speak(message, priority=VoiceAlert.PRIORITY_OCR, interrupt=False)

    def _speech_worker(self) -> None:
        """Background loop synthesizing speech from priority queue."""
        while self._is_running:
            try:
                alert: VoiceAlert = self._alert_queue.get(timeout=0.2)
                if self.enabled and self._tts_engine:
                    try:
                        self._tts_engine.say(alert.message)
                        self._tts_engine.runAndWait()
                    except Exception:
                        pass
                self._alert_queue.task_done()
            except queue.Empty:
                continue
            except Exception:
                time.sleep(0.1)

    def get_latest_transcripts(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Returns the most recent spoken announcements."""
        return self.transcript_log[-limit:]

    def shutdown(self) -> None:
        self._is_running = False

