"""
Assistive Reasoner for Project SIGHT.
Integrates VLM vision-language reasoning, hazard safety assessment, and instruction parsing.
"""

from typing import Dict, List, Any, Optional
import numpy as np

from assistive_navigation.intelligence.qwen_assistive_client import QwenAssistiveClient
from assistive_navigation.intelligence.instruction_parser import InstructionParser
from assistive_navigation.perception.hazard_detector import HazardDetector
from assistive_navigation.perception.object_detector import ObjectDetector


class AssistiveReasoner:
    """Core intelligence engine coordinating perception, VLM reasoning, and user requests."""

    def __init__(self, qwen_client: Optional[QwenAssistiveClient] = None):
        self.qwen_client = qwen_client or QwenAssistiveClient()
        self.hazard_detector = HazardDetector()
        self.object_detector = ObjectDetector()
        self.parser = InstructionParser()

    def process_command(
        self,
        command_text: str,
        rgb_image: np.ndarray,
        depth_map: np.ndarray,
        visible_objects: List[Dict[str, Any]],
        current_room: str
    ) -> Dict[str, Any]:
        """
        Executes a natural language command against current visual and depth context.
        """
        parsed = self.parser.parse_instruction(command_text)
        intent = parsed.get("intent", "describe_scene")

        # Check immediate hazards first for safety
        hazards = self.hazard_detector.assess_hazards(visible_objects)

        result: Dict[str, Any] = {
            "intent": intent,
            "command": command_text,
            "has_critical_hazard": hazards["has_critical"],
            "primary_hazard": hazards["primary_hazard"],
            "voice_announcement": "",
            "priority": "INFO",
            "metadata": {}
        }

        # Handle Intent Types:
        if intent == "check_path":
            if hazards["has_critical"]:
                crit = hazards["primary_hazard"]
                result["priority"] = "CRITICAL"
                result["voice_announcement"] = f"CRITICAL: {crit['warning_message']} {crit['recommendation']}"
            elif hazards["has_warning"]:
                warn = hazards["primary_hazard"]
                result["priority"] = "WARNING"
                result["voice_announcement"] = f"Caution: {warn['warning_message']} {warn['recommendation']}"
            else:
                result["priority"] = "INFO"
                result["voice_announcement"] = "The path ahead is clear for at least 2.5 meters. You may walk forward safely."

        elif intent == "find_seating":
            chairs = self.object_detector.find_objects_by_query(visible_objects, "chair")
            if chairs:
                closest_chair = chairs[0]
                guidance = self.object_detector.generate_spatial_guidance(closest_chair)
                result["voice_announcement"] = f"I found seating for you: {guidance}"
                result["metadata"]["target_object"] = closest_chair
            else:
                result["voice_announcement"] = "No empty chair is immediately visible in front of you. Try turning around or walking toward the dining area."

        elif intent == "find_object":
            tgt = parsed.get("object_target", "object")
            matches = self.object_detector.find_objects_by_query(visible_objects, tgt)
            if matches:
                closest = matches[0]
                guidance = self.object_detector.generate_spatial_guidance(closest)
                result["voice_announcement"] = f"Found your {closest['name']}. {guidance}"
                result["metadata"]["target_object"] = closest
                result["metadata"]["found"] = True
            else:
                # Query local Qwen2.5-VL for visual grounding fallback
                vlm_find = self.qwen_client.locate_item(rgb_image, tgt)
                if vlm_find.get("found"):
                    result["voice_announcement"] = f"The {tgt} is visible: {vlm_find.get('location_description', 'ahead')}"
                    result["metadata"]["found"] = True
                else:
                    result["voice_announcement"] = f"I cannot see the {tgt} from here. Try scanning the room slowly to your left or right."
                    result["metadata"]["found"] = False

        elif intent == "read_text":
            # Check for visible signs or text labels
            text_items = [o for o in visible_objects if o.get("text_label")]
            if text_items:
                nearest_sign = text_items[0]
                txt = nearest_sign["text_label"]
                name = nearest_sign["name"]
                result["voice_announcement"] = f"Reading text on {name}: '{txt}'"
                result["metadata"]["ocr_text"] = txt
            else:
                # Use Qwen2.5-VL OCR
                vlm_ocr = self.qwen_client.read_text_and_signs(rgb_image)
                if vlm_ocr.get("has_text") and vlm_ocr.get("text_found"):
                    result["voice_announcement"] = f"Text detected: {vlm_ocr.get('spoken_reading', vlm_ocr.get('text_found'))}"
                    result["metadata"]["ocr_text"] = vlm_ocr.get("text_found")
                else:
                    result["voice_announcement"] = "No readable signs or text labels detected in your current field of view."

        elif intent == "navigate_to_room":
            room_tgt = parsed.get("room_target", "kitchen")
            result["metadata"]["target_room"] = room_tgt
            result["voice_announcement"] = f"Navigating to {room_tgt.replace('_', ' ').title()}. Follow directional guidance."

        elif intent == "describe_scene":
            # Generate VLM description or structured room description
            vlm_desc = self.qwen_client.describe_scene(rgb_image)
            if vlm_desc and "[VLM Error" not in vlm_desc:
                result["voice_announcement"] = vlm_desc
            else:
                obj_names = [o["name"] for o in visible_objects[:4]]
                objs_str = ", ".join(obj_names) if obj_names else "an open pathway"
                result["voice_announcement"] = f"You are in the {current_room.replace('_', ' ')}. Visible objects include {objs_str}."

        return result

