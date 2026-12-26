"""
Hazard Detection and Priority Classification System.
Classifies Ground-Level, Head-Level, and General hazards with
CRITICAL, WARNING, and INFORMATION priority queues.
"""

from typing import Dict, List, Any, Optional
import numpy as np

from assistive_navigation.simulation.scenes import (
    HAZARD_CRITICAL, HAZARD_WARNING, HAZARD_INFO, HAZARD_NONE,
    TYPE_GROUND, TYPE_HEAD, TYPE_GENERAL
)


class HazardItem:
    """Represents a classified hazard in the wearer's environment."""
    def __init__(
        self,
        hazard_id: str,
        name: str,
        hazard_type: str,          # TYPE_GROUND, TYPE_HEAD, TYPE_GENERAL
        priority: str,             # HAZARD_CRITICAL, HAZARD_WARNING, HAZARD_INFO
        distance_m: float,
        sector: str,               # 'left', 'center', 'right'
        elevation: str,            # 'ground_level', 'hand_level', 'head_level'
        warning_message: str,
        recommendation: str,
        bbox_2d: Optional[List[int]] = None
    ):
        self.hazard_id = hazard_id
        self.name = name
        self.hazard_type = hazard_type
        self.priority = priority
        self.distance_m = distance_m
        self.sector = sector
        self.elevation = elevation
        self.warning_message = warning_message
        self.recommendation = recommendation
        self.bbox_2d = bbox_2d

    def to_dict(self) -> Dict[str, Any]:
        return {
            "hazard_id": self.hazard_id,
            "name": self.name,
            "hazard_type": self.hazard_type,
            "priority": self.priority,
            "distance_m": self.distance_m,
            "sector": self.sector,
            "elevation": self.elevation,
            "warning_message": self.warning_message,
            "recommendation": self.recommendation,
            "bbox_2d": self.bbox_2d
        }


class HazardDetector:
    """Evaluates sensor feeds and scene geometry to detect and prioritize hazards."""

    def __init__(self, critical_dist: float = 1.2, warning_dist: float = 2.5):
        self.critical_dist = critical_dist
        self.warning_dist = warning_dist

    def assess_hazards(
        self,
        visible_objects: List[Dict[str, Any]],
        spatial_analysis: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Assesses all visible objects and depth telemetry to classify hazards into
        CRITICAL, WARNING, and INFORMATION alerts.
        """
        critical_alerts: List[HazardItem] = []
        warning_alerts: List[HazardItem] = []
        info_alerts: List[HazardItem] = []

        for obj in visible_objects:
            h_type = obj.get("hazard_type", "none")
            h_lvl = obj.get("hazard_level", "NONE")
            dist = obj.get("distance_m", 99.0)
            sector = obj.get("sector", "center")
            elevation = obj.get("elevation", "ground_level")
            name = obj.get("name", "Object")
            bbox = obj.get("bbox_2d", None)

            # Skip harmless non-hazards unless useful information
            if h_lvl == HAZARD_NONE and h_type == "none":
                continue

            # Ground-Level Hazards (Stairs, floor boxes, obstacles)
            if h_type == TYPE_GROUND:
                is_stairs = "step" in name.lower() or "stair" in name.lower()

                if is_stairs and dist < 2.8:
                    # Stairs ahead require urgent prompt stop/caution
                    priority = HAZARD_CRITICAL
                    msg = f"CRITICAL HAZARD: {name} ahead ({dist}m) on floor! Stop or prepare for step down."
                    rec = "Stop walking. Feel for the handrail or edge with your cane."
                elif dist < self.critical_dist and sector == "center":
                    priority = HAZARD_CRITICAL
                    msg = f"CRITICAL: {name} directly in your path at {dist}m!"
                    rec = f"Stop. Path blocked ahead. Step sideways to clear."
                elif dist < self.warning_dist:
                    priority = HAZARD_WARNING
                    msg = f"WARNING: {name} detected {dist}m to your {sector}."
                    rec = f"Steer slightly away from the {sector} side."
                else:
                    priority = HAZARD_INFO
                    msg = f"Notice: {name} detected {dist}m away."
                    rec = "Continue forward safely."

                item = HazardItem(
                    hazard_id=obj["id"],
                    name=name,
                    hazard_type=TYPE_GROUND,
                    priority=priority,
                    distance_m=dist,
                    sector=sector,
                    elevation=elevation,
                    warning_message=msg,
                    recommendation=rec,
                    bbox_2d=bbox
                )

            # Head-Level Hazards (Open cabinet doors, low fixtures, projecting shelves)
            elif h_type == TYPE_HEAD:
                if dist < 2.0 and sector == "center":
                    priority = HAZARD_CRITICAL
                    msg = f"CRITICAL: Head-level hazard! {name} at head height ({dist}m)!"
                    rec = "Duck or stop immediately! Hazard is at forehead height."
                elif dist < 3.0:
                    priority = HAZARD_WARNING
                    msg = f"WARNING: Overhead obstruction ({name}) {dist}m to your {sector}."
                    rec = "Keep head clear when passing."
                else:
                    priority = HAZARD_INFO
                    msg = f"Notice: High fixture {dist}m ahead."
                    rec = "Proceed with normal posture."

                item = HazardItem(
                    hazard_id=obj["id"],
                    name=name,
                    hazard_type=TYPE_HEAD,
                    priority=priority,
                    distance_m=dist,
                    sector=sector,
                    elevation=elevation,
                    warning_message=msg,
                    recommendation=rec,
                    bbox_2d=bbox
                )

            # General Hazards (furniture in room, doors, tight bottlenecks)
            else:
                if dist < 0.9 and sector == "center":
                    priority = HAZARD_CRITICAL
                    msg = f"CRITICAL: Immediate collision with {name} at {dist}m!"
                    rec = "Stop walking immediately."
                elif dist < self.warning_dist and sector == "center":
                    priority = HAZARD_WARNING
                    msg = f"WARNING: {name} in walking path ({dist}m)."
                    rec = "Adjust path to walk around."
                else:
                    priority = HAZARD_INFO
                    msg = f"Info: {name} located {dist}m on your {sector}."
                    rec = "Path is clear."

                item = HazardItem(
                    hazard_id=obj["id"],
                    name=name,
                    hazard_type=TYPE_GENERAL,
                    priority=priority,
                    distance_m=dist,
                    sector=sector,
                    elevation=elevation,
                    warning_message=msg,
                    recommendation=rec,
                    bbox_2d=bbox
                )

            if item.priority == HAZARD_CRITICAL:
                critical_alerts.append(item)
            elif item.priority == HAZARD_WARNING:
                warning_alerts.append(item)
            else:
                info_alerts.append(item)

        # Depth Sensor Fallback Check:
        # If depth sensor reports corridor clearance < critical_dist but no classified object caught it,
        # create depth-based critical hazard alert!
        if spatial_analysis and not critical_alerts:
            min_corridor = spatial_analysis.get("corridor_clearance_m", 99.0)
            if min_corridor < 0.75:
                depth_hazard = HazardItem(
                    hazard_id="depth_sensor_obstacle",
                    name="Unclassified Obstacle",
                    hazard_type=TYPE_GROUND,
                    priority=HAZARD_CRITICAL,
                    distance_m=min_corridor,
                    sector=spatial_analysis.get("closest_direction", "center"),
                    elevation="ground_level",
                    warning_message=f"CRITICAL: Obstacle detected directly ahead at {min_corridor}m!",
                    recommendation="Stop immediately. Path is obstructed."
                )
                critical_alerts.append(depth_hazard)

        # Sort each queue by proximity
        critical_alerts.sort(key=lambda h: h.distance_m)
        warning_alerts.sort(key=lambda h: h.distance_m)
        info_alerts.sort(key=lambda h: h.distance_m)

        # Determine primary hazard for immediate announcement
        primary_hazard = None
        if critical_alerts:
            primary_hazard = critical_alerts[0]
        elif warning_alerts:
            primary_hazard = warning_alerts[0]
        elif info_alerts:
            primary_hazard = info_alerts[0]

        return {
            "has_critical": len(critical_alerts) > 0,
            "has_warning": len(warning_alerts) > 0,
            "primary_hazard": primary_hazard.to_dict() if primary_hazard else None,
            "critical_count": len(critical_alerts),
            "warning_count": len(warning_alerts),
            "critical_hazards": [h.to_dict() for h in critical_alerts],
            "warning_hazards": [h.to_dict() for h in warning_alerts],
            "info_hazards": [h.to_dict() for h in info_alerts]
        }

