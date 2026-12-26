"""
Object Detector and Semantic Filter for Project SIGHT.
Identifies target items, everyday objects, and generates natural spatial descriptions.
"""

from typing import Dict, List, Any, Optional
import numpy as np


class ObjectDetector:
    """Manages object detection, identification, and spatial relationship queries."""

    @staticmethod
    def find_objects_by_query(
        visible_objects: List[Dict[str, Any]],
        target_name: str
    ) -> List[Dict[str, Any]]:
        """
        Finds objects matching target query keyword (e.g. 'bottle', 'keys', 'chair', 'medicine').
        Performs semantic synonym expansion.
        """
        target_clean = target_name.strip().lower()
        synonyms = {
            "medicine": ["medicine", "pill", "prescription", "amoxicillin", "tablet"],
            "bottle": ["bottle", "water bottle", "medicine bottle", "container"],
            "keys": ["keys", "house keys", "key ring", "key"],
            "phone": ["phone", "smartphone", "cell", "mobile"],
            "remote": ["remote", "tv remote", "controller"],
            "chair": ["chair", "armchair", "seat", "dining chair", "office chair"],
            "cup": ["cup", "mug", "coffee mug", "glass"],
            "cane": ["cane", "walking cane", "white cane", "mobility cane"],
            "glasses": ["glasses", "spectacles", "reading glasses"],
            "laptop": ["laptop", "computer", "pc", "macbook"],
            "exit": ["exit", "exit sign", "door"]
        }

        # Expand search terms
        search_terms = [target_clean]
        for key, terms in synonyms.items():
            if key in target_clean or target_clean in key:
                search_terms.extend(terms)

        matches = []
        for obj in visible_objects:
            obj_name = obj["name"].lower()
            obj_cat = obj.get("category", "").lower()
            obj_id = obj["id"].lower()
            txt = (obj.get("text_label") or "").lower()

            for term in search_terms:
                if term in obj_name or term in obj_cat or term in obj_id or term in txt:
                    matches.append(obj)
                    break

        # Sort closest first
        matches.sort(key=lambda o: o["distance_m"])
        return matches

    @staticmethod
    def generate_spatial_guidance(obj: Dict[str, Any]) -> str:
        """
        Produces natural voice guidance for visually impaired user:
        e.g., 'The medicine bottle is on the table directly in front of you, 1.4 meters away at hand height.'
        """
        name = obj["name"]
        dist = obj["distance_m"]
        sector = obj.get("sector", "center")
        elevation = obj.get("elevation", "hand_level")

        dir_desc = "directly in front of you"
        if sector == "left":
            dir_desc = "to your left"
        elif sector == "right":
            dir_desc = "to your right"

        elev_desc = "at hand height"
        if elevation == "ground_level":
            elev_desc = "on the floor"
        elif elevation == "head_level":
            elev_desc = "at head height"

        return f"The {name} is {dist} meters {dir_desc}, {elev_desc}."

