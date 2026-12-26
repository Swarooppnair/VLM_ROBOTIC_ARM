"""
Qwen2.5-VL Assistive Intelligence Interface for Project SIGHT.
Reuses the existing local Qwen2.5-VL Ollama instance for:
- Scene understanding & environmental descriptions
- Hazard reasoning and forward path verification
- Visual grounding and target item localization
- Sign, label, and medication text reading
"""

from typing import Dict, List, Any, Optional, Tuple
import json
import re
import numpy as np
from PIL import Image

# Reuse existing local Qwen client without downloading another model
from vlm_robotics.vlm.qwen_client import QwenVLClient
from vlm_robotics.config.config import OLLAMA_HOST, VLM_MODEL


class QwenAssistiveClient:
    """Specialized assistive perception interface powered by local Qwen2.5-VL."""

    def __init__(self, host: str = OLLAMA_HOST, model: str = VLM_MODEL):
        self.base_client = QwenVLClient(host=host, model=model)
        self.model = model

    def check_connection(self) -> Tuple[bool, str]:
        """Verify local Ollama service connection."""
        return self.base_client.check_connection()

    def query_vlm_text(self, image_np: np.ndarray, system_prompt: str, user_prompt: str) -> str:
        """Sends an RGB frame and prompts to local Qwen2.5-VL."""
        try:
            b64_img = self.base_client.encode_image(image_np)
            response = self.base_client.client.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": user_prompt,
                        "images": [b64_img]
                    }
                ],
                options={"temperature": 0.1, "num_predict": 256}
            )
            return response.message.content.strip()
        except Exception as e:
            return f"[VLM Error: {e}]"

    def describe_scene(self, rgb_image: np.ndarray) -> str:
        """Generates natural language environmental description for visually impaired wearer."""
        sys_p = (
            "You are Project SIGHT, an AI smart-glasses assistant for visually impaired individuals. "
            "Describe the scene clearly, concisely, and helpfully. Mention room type, major furniture, "
            "clear pathways, and any obstacles or hazards ahead."
        )
        user_p = "Describe what you see in front of me in 2-3 concise sentences suitable for spoken audio guidance."
        return self.query_vlm_text(rgb_image, sys_p, user_p)

    def assess_path_clearance(self, rgb_image: np.ndarray) -> Dict[str, Any]:
        """Asks VLM to analyze whether walking forward is safe or obstructed."""
        sys_p = (
            "You are a mobility assistant for the blind. Analyze the walking path directly in front. "
            "Output JSON ONLY with keys: 'path_clear' (bool), 'obstacle_detected' (bool), "
            "'hazard_description' (str), 'guidance' (str)."
        )
        user_p = "Is the forward walking path clear? Respond in JSON."
        raw = self.query_vlm_text(rgb_image, sys_p, user_p)
        try:
            cleaned = re.sub(r"```json|```", "", raw).strip()
            return json.loads(cleaned)
        except Exception:
            return {
                "path_clear": "clear" in raw.lower() and "block" not in raw.lower(),
                "obstacle_detected": "obstacle" in raw.lower() or "hazard" in raw.lower(),
                "hazard_description": raw,
                "guidance": raw
            }

    def read_text_and_signs(self, rgb_image: np.ndarray) -> Dict[str, Any]:
        """Reads and interprets signs, medication labels, and notices in the wearer's view."""
        sys_p = (
            "You are an OCR and reading assistant for smart glasses worn by a visually impaired person. "
            "Transcribe any printed text, warning signs, door labels, or prescription labels visible. "
            "Return JSON ONLY with keys: 'has_text' (bool), 'text_found' (str), "
            "'category' (e.g. 'warning_sign', 'prescription_label', 'room_sign', 'none'), 'spoken_reading' (str)."
        )
        user_p = "Read all text, signs, and labels in this image. Return JSON."
        raw = self.query_vlm_text(rgb_image, sys_p, user_p)
        try:
            cleaned = re.sub(r"```json|```", "", raw).strip()
            return json.loads(cleaned)
        except Exception:
            return {
                "has_text": len(raw) > 5 and "no text" not in raw.lower(),
                "text_found": raw,
                "category": "sign" if "sign" in raw.lower() else "label",
                "spoken_reading": raw
            }

    def locate_item(self, rgb_image: np.ndarray, item_name: str) -> Dict[str, Any]:
        """Visual grounding for 'Find My Object' requests."""
        sys_p = (
            "You are a visual grounding assistant for a visually impaired user. "
            "Search for the requested item in the image. "
            "Return JSON ONLY with keys: 'found' (bool), 'location_description' (str), "
            "'direction' ('left', 'center', 'right'), 'box_2d' ([ymin, xmin, ymax, xmax] or null)."
        )
        user_p = f"Can you find the {item_name} in this image? Return JSON."
        raw = self.query_vlm_text(rgb_image, sys_p, user_p)
        try:
            cleaned = re.sub(r"```json|```", "", raw).strip()
            return json.loads(cleaned)
        except Exception:
            found = item_name.lower() in raw.lower() and "not found" not in raw.lower()
            return {
                "found": found,
                "location_description": raw,
                "direction": "center",
                "box_2d": None
            }

