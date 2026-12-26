"""
OCR and Reading Assistance for Project SIGHT.
Transcribes and interprets environmental signs, warning placards, room numbers,
and prescription medication instructions using hybrid local OCR and Qwen2.5-VL.
"""

from typing import Dict, List, Any, Optional
import numpy as np

try:
    import pytesseract
    HAS_PYTESSERACT = True
except ImportError:
    HAS_PYTESSERACT = False

from assistive_navigation.intelligence.qwen_assistive_client import QwenAssistiveClient


class OCRReader:
    """Extracts, categorizes, and vocalizes text found on signs and objects."""

    PRIORITY_WARNING = 1
    PRIORITY_MEDICATION = 2
    PRIORITY_ROOM_SIGN = 3
    PRIORITY_EXIT = 4
    PRIORITY_GENERAL = 5

    def __init__(self, qwen_client: Optional[QwenAssistiveClient] = None):
        self.qwen_client = qwen_client

    def read_signs_and_labels(
        self,
        visible_objects: List[Dict[str, Any]],
        rgb_image: Optional[np.ndarray] = None
    ) -> List[Dict[str, Any]]:
        """
        Discovers text in visible objects or calls local VLM OCR.
        Returns prioritized list of read signs.
        """
        read_items: List[Dict[str, Any]] = []

        # Ground truth / metadata signs in camera view
        for obj in visible_objects:
            text = obj.get("text_label")
            if not text:
                continue

            name = obj.get("name", "Object")
            dist = obj.get("distance_m", 99.0)

            # Categorize text and assign priority
            txt_upper = text.upper()
            if any(w in txt_upper for w in ["CAUTION", "WARNING", "WATCH", "DANGER"]):
                category = "warning_sign"
                prio = self.PRIORITY_WARNING
                speech = f"Warning sign reads: '{text}'. Located {dist} meters ahead."
            elif any(w in txt_upper for w in ["RX", "AMOXICILLIN", "MG", "CAPSULE", "ASPIRIN", "TABLET"]):
                category = "prescription_label"
                prio = self.PRIORITY_MEDICATION
                speech = f"Prescription label on {name} reads: '{text}'."
            elif any(w in txt_upper for w in ["ROOM", "OFFICE", "LIVING", "KITCHEN", "BEDROOM"]):
                category = "room_sign"
                prio = self.PRIORITY_ROOM_SIGN
                speech = f"Door sign reads: '{text}'."
            elif "EXIT" in txt_upper:
                category = "exit_sign"
                prio = self.PRIORITY_EXIT
                speech = f"Emergency Exit sign reads: '{text}'."
            else:
                category = "general_label"
                prio = self.PRIORITY_GENERAL
                speech = f"Notice: '{text}'."

            read_items.append({
                "object_name": name,
                "text": text,
                "category": category,
                "priority": prio,
                "distance_m": dist,
                "spoken_text": speech,
                "bbox_2d": obj.get("bbox_2d")
            })

        # If no metadata text and VLM client available, query Qwen2.5-VL for visual text reading
        if not read_items and self.qwen_client and rgb_image is not None:
            vlm_res = self.qwen_client.read_text_and_signs(rgb_image)
            if vlm_res.get("has_text") and vlm_res.get("text_found"):
                raw_txt = vlm_res.get("text_found", "")
                read_items.append({
                    "object_name": "Visual Sign",
                    "text": raw_txt,
                    "category": vlm_res.get("category", "general_label"),
                    "priority": self.PRIORITY_GENERAL,
                    "distance_m": 1.5,
                    "spoken_text": f"Text reading: '{raw_txt}'",
                    "bbox_2d": None
                })

        # Sort by urgency priority (Warning -> Medication -> Room -> Exit -> General)
        read_items.sort(key=lambda r: (r["priority"], r["distance_m"]))
        return read_items

