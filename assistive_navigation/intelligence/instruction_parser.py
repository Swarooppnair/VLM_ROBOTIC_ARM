"""
Natural Language Instruction Parser for Project SIGHT.
Interprets spoken or typed user requests into structured assistive intents.
Intents:
  - 'navigate_to_room': e.g. "Guide me to the kitchen"
  - 'find_object': e.g. "Find my medicine bottle", "Where is the red cup?"
  - 'find_seating': e.g. "Find an empty chair", "Where can I sit down?"
  - 'check_path': e.g. "Is there an obstacle in front of me?", "Is the path clear?"
  - 'describe_scene': e.g. "Describe what you see", "What is in front of me?"
  - 'read_text': e.g. "Read the sign", "What does the prescription label say?"
  - 'locomotion_step': e.g. "Move forward 1 meter", "Turn left"
"""

from typing import Dict, Any, Optional
import re


class InstructionParser:
    """Classifies user intent from natural language instructions."""

    ROOM_KEYWORDS = {
        "kitchen": "kitchen",
        "living room": "living_room",
        "living": "living_room",
        "lounge": "living_room",
        "bedroom": "bedroom",
        "bed room": "bedroom",
        "corridor": "corridor",
        "hallway": "corridor",
        "hall": "corridor",
        "office": "office",
        "study": "office",
        "exit": "exit",
        "front door": "exit"
    }

    OBJECT_KEYWORDS = [
        "medicine bottle", "medicine", "pill", "prescription",
        "water bottle", "bottle",
        "house keys", "keys", "key",
        "smartphone", "phone", "mobile",
        "tv remote", "remote",
        "walking cane", "cane",
        "reading glasses", "glasses", "spectacles",
        "coffee mug", "coffee cup", "cup", "mug",
        "laptop", "computer", "book"
    ]

    @classmethod
    def parse_instruction(cls, text: str) -> Dict[str, Any]:
        """Parses natural instruction string into structured intent and parameters."""
        raw = text.strip()
        low = raw.lower()

        # 1. Read Text / OCR Intent
        if any(w in low for w in ["read", "what does it say", "ocr", "transcribe", "what does the label say", "read the sign"]):
            return {
                "intent": "read_text",
                "raw_text": raw,
                "target": "sign" if "sign" in low else "label"
            }

        # 2. Check Path / Obstacle Inquiry
        if any(w in low for w in ["is there an obstacle", "is my path clear", "is it safe", "can i walk", "clear ahead", "what is blocking"]):
            return {
                "intent": "check_path",
                "raw_text": raw
            }

        # 3. Scene Description
        if any(w in low for w in ["describe", "what do you see", "what is around me", "tell me what's here", "look around"]):
            return {
                "intent": "describe_scene",
                "raw_text": raw
            }

        # 4. Find Seating ("Find an empty chair", "Where can I sit down?")
        if any(w in low for w in ["chair", "sit down", "seating", "armchair", "seat"]):
            return {
                "intent": "find_seating",
                "raw_text": raw,
                "target": "chair"
            }

        # 5. Navigate to Room ("Guide me to the kitchen", "Take me to the exit")
        if any(w in low for w in ["guide me to", "take me to", "lead me to", "navigate to", "go to the", "walk to"]):
            for kw, room_id in cls.ROOM_KEYWORDS.items():
                if kw in low:
                    return {
                        "intent": "navigate_to_room",
                        "raw_text": raw,
                        "room_target": room_id
                    }

        # 6. Find My Object ("Where is my medicine bottle?", "Find the keys")
        if any(w in low for w in ["find", "where is", "look for", "locate", "search for"]):
            for obj_kw in cls.OBJECT_KEYWORDS:
                if obj_kw in low:
                    return {
                        "intent": "find_object",
                        "raw_text": raw,
                        "object_target": obj_kw
                    }
            # Fallback target extraction
            match = re.search(r"(?:find|where is|locate|search for)\s+(?:my\s+|the\s+)?([a-z\s]+)", low)
            tgt = match.group(1).strip() if match else "object"
            return {
                "intent": "find_object",
                "raw_text": raw,
                "object_target": tgt
            }

        # 7. Locomotion Commands ("Move forward", "Turn left", "Step right")
        if "forward" in low or "ahead" in low:
            return {"intent": "locomotion_step", "action": "MoveAhead", "distance": 0.5}
        if "back" in low or "reverse" in low:
            return {"intent": "locomotion_step", "action": "MoveBack", "distance": 0.5}
        if "turn left" in low or "rotate left" in low:
            return {"intent": "locomotion_step", "action": "RotateLeft", "degrees": 30.0}
        if "turn right" in low or "rotate right" in low:
            return {"intent": "locomotion_step", "action": "RotateRight", "degrees": 30.0}

        # Default fallback: Treat as general scene query
        return {
            "intent": "describe_scene",
            "raw_text": raw
        }

