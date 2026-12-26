"""
Guidance Generator for Project SIGHT.
Translates waypoint navigation paths into intuitive natural spoken directions:
"Turn 45 degrees left", "Walk forward 2 meters", "Pass through doorway".
"""

from typing import Dict, List, Tuple, Any, Optional
import math


class GuidanceGenerator:
    """Calculates relative turn angles, forward step distances, and spoken navigation prompts."""

    @staticmethod
    def get_step_instruction(
        current_pos: List[float],
        current_yaw: float,
        target_pos: List[float]
    ) -> Dict[str, Any]:
        """
        Computes bearing offset and distance to target waypoint.
        Returns:
            turn_degrees: float (positive = turn left / CCW, negative = turn right / CW)
            distance_m: float
            spoken_instruction: str
            action_type: 'turn' or 'walk' or 'arrived'
        """
        dx = target_pos[0] - current_pos[0]
        dy = target_pos[1] - current_pos[1]
        dist = math.hypot(dx, dy)

        if dist < 0.45:
            return {
                "action_type": "arrived",
                "turn_degrees": 0.0,
                "distance_m": round(dist, 2),
                "spoken_instruction": "You have arrived at your destination."
            }

        # Calculate absolute target heading in degrees (0 to 360)
        target_yaw = math.degrees(math.atan2(dy, dx)) % 360.0

        # Calculate relative turn angle (-180 to +180)
        angle_diff = (target_yaw - current_yaw + 180.0) % 360.0 - 180.0

        # If heading error exceeds 20 degrees, instruct turning first
        if abs(angle_diff) > 20.0:
            direction = "left" if angle_diff > 0 else "right"
            deg_int = int(round(abs(angle_diff) / 10.0) * 10)
            if deg_int == 0:
                deg_int = 15
            return {
                "action_type": "turn",
                "turn_degrees": angle_diff,
                "distance_m": round(dist, 2),
                "spoken_instruction": f"Turn {deg_int} degrees to your {direction}."
            }

        # Heading is aligned; instruct forward walking
        walk_dist = round(min(dist, 2.0), 1)
        return {
            "action_type": "walk",
            "turn_degrees": 0.0,
            "distance_m": round(dist, 2),
            "spoken_instruction": f"Walk forward {walk_dist} meters."
        }

