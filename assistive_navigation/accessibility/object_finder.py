"""
Find My Object Pipeline for Project SIGHT.
Enables visually impaired wearers to locate everyday lost items:
keys, phone, glasses, medicine bottle, water bottle, cane, TV remote, books.
Computes metric distance, direction sector, and hand/ground/head elevation guidance.
"""

from typing import Dict, List, Any, Optional
import numpy as np
from assistive_navigation.perception.object_detector import ObjectDetector


class ObjectFinder:
    """Manages searching, tracking, and spatial guidance for lost everyday objects."""

    CATALOG = [
        "medicine bottle", "water bottle", "house keys", "smartphone",
        "reading glasses", "walking cane", "tv remote", "coffee mug", "laptop"
    ]

    def __init__(self, object_detector: Optional[ObjectDetector] = None):
        self.detector = object_detector or ObjectDetector()

    def search_object(
        self,
        query: str,
        visible_objects: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Locates target item in current field of view.
        Returns:
            found: bool
            object_name: str
            distance_m: float
            sector: str ('left', 'center', 'right')
            elevation: str ('ground_level', 'hand_level', 'head_level')
            spoken_guidance: str
            bbox_2d: [ymin, xmin, ymax, xmax]
        """
        matches = self.detector.find_objects_by_query(visible_objects, query)

        if not matches:
            return {
                "found": False,
                "target_query": query,
                "spoken_guidance": f"I cannot see the {query} in your immediate view. Slowly scan the room to your left or right."
            }

        target = matches[0]
        name = target["name"]
        dist = target["distance_m"]
        sector = target.get("sector", "center")
        elevation = target.get("elevation", "hand_level")

        # Construct concise, crystal-clear spatial instructions
        if dist > 2.0:
            action_step = f"Walk forward {round(dist - 0.6, 1)} meters toward the {name}."
        elif sector == "left":
            action_step = f"Turn slightly to your left. The {name} is within reach at {dist}m."
        elif sector == "right":
            action_step = f"Turn slightly to your right. The {name} is within reach at {dist}m."
        else:
            action_step = f"Reach straight forward. The {name} is directly in front of you."

        if elevation == "hand_level":
            loc_hint = "on the tabletop at waist height."
        elif elevation == "ground_level":
            loc_hint = "on the floor."
        else:
            loc_hint = "at eye level."

        full_guidance = f"{action_step} It is {loc_hint}"

        return {
            "found": True,
            "target_query": query,
            "object_id": target["id"],
            "object_name": name,
            "distance_m": dist,
            "sector": sector,
            "elevation": elevation,
            "bbox_2d": target.get("bbox_2d"),
            "world_position": target.get("world_position"),
            "spoken_guidance": full_guidance
        }

