"""
First-person avatar controller for simulated smart glasses wearer.
Handles 6-DOF/3-DOF human locomotion, kinematics, collision avoidance,
ground-level step checks, and head-level hazard clearance.
"""

from typing import Dict, List, Tuple, Any, Optional
import math
import numpy as np
from assistive_navigation.simulation.scenes import (
    SceneObject, HAZARD_CRITICAL, HAZARD_WARNING, TYPE_GROUND, TYPE_HEAD
)


class AvatarController:
    """Simulates a human wearing AI smart glasses walking through indoor spaces."""

    def __init__(
        self,
        start_position: Optional[List[float]] = None,
        start_yaw: float = 0.0,
        start_pitch: float = 0.0,
        eye_height: float = 1.60,
        body_radius: float = 0.30,
        step_height_limit: float = 0.15,
        head_height: float = 1.85
    ):
        self.eye_height = eye_height
        self.body_radius = body_radius
        self.step_height_limit = step_height_limit
        self.head_height = head_height

        init_pos = start_position if start_position is not None else [2.5, 2.5, self.eye_height]
        self.position = np.array(init_pos, dtype=np.float32)
        self.yaw = float(start_yaw) % 360.0    # 0 = +X, 90 = +Y, 180 = -X, 270 = -Y
        self.pitch = float(start_pitch)        # -45 to +45 degrees

        self.trajectory_history: List[Tuple[float, float, float, float]] = [
            (float(self.position[0]), float(self.position[1]), float(self.position[2]), self.yaw)
        ]
        self.collision_count: int = 0
        self.total_distance_walked: float = 0.0
        self.last_collision_info: Optional[Dict[str, Any]] = None

    @property
    def forward_vector(self) -> np.ndarray:
        """Normalized 3D forward gaze vector based on yaw and pitch."""
        yaw_rad = math.radians(self.yaw)
        pitch_rad = math.radians(self.pitch)
        fx = math.cos(yaw_rad) * math.cos(pitch_rad)
        fy = math.sin(yaw_rad) * math.cos(pitch_rad)
        fz = math.sin(pitch_rad)
        return np.array([fx, fy, fz], dtype=np.float32)

    @property
    def right_vector(self) -> np.ndarray:
        """Horizontal right vector perpendicular to forward gaze."""
        yaw_rad = math.radians(self.yaw)
        return np.array([math.sin(yaw_rad), -math.cos(yaw_rad), 0.0], dtype=np.float32)

    def rotate_left(self, degrees: float = 30.0) -> None:
        """Rotate heading counter-clockwise (increasing angle)."""
        self.yaw = (self.yaw + degrees) % 360.0
        self._record_pose()

    def rotate_right(self, degrees: float = 30.0) -> None:
        """Rotate heading clockwise (decreasing angle)."""
        self.yaw = (self.yaw - degrees) % 360.0
        self._record_pose()

    def look_up(self, degrees: float = 15.0) -> None:
        """Tilt camera gaze upward."""
        self.pitch = np.clip(self.pitch + degrees, -45.0, 45.0)
        self._record_pose()

    def look_down(self, degrees: float = 15.0) -> None:
        """Tilt camera gaze downward."""
        self.pitch = np.clip(self.pitch - degrees, -45.0, 45.0)
        self._record_pose()

    def move_ahead(
        self,
        distance: float = 0.25,
        scene_objects: Optional[List[SceneObject]] = None,
        world_bounds: Optional[List[float]] = None,
        doors: Optional[List[Dict[str, Any]]] = None
    ) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """Move forward in the direction of the current yaw."""
        yaw_rad = math.radians(self.yaw)
        dx = distance * math.cos(yaw_rad)
        dy = distance * math.sin(yaw_rad)
        target_pos = self.position.copy()
        target_pos[0] += dx
        target_pos[1] += dy
        return self._attempt_move(target_pos, distance, scene_objects, world_bounds, doors)

    def move_back(
        self,
        distance: float = 0.25,
        scene_objects: Optional[List[SceneObject]] = None,
        world_bounds: Optional[List[float]] = None,
        doors: Optional[List[Dict[str, Any]]] = None
    ) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """Move backward opposite to current yaw."""
        yaw_rad = math.radians(self.yaw)
        dx = -distance * math.cos(yaw_rad)
        dy = -distance * math.sin(yaw_rad)
        target_pos = self.position.copy()
        target_pos[0] += dx
        target_pos[1] += dy
        return self._attempt_move(target_pos, distance, scene_objects, world_bounds, doors)

    def move_left(
        self,
        distance: float = 0.25,
        scene_objects: Optional[List[SceneObject]] = None,
        world_bounds: Optional[List[float]] = None,
        doors: Optional[List[Dict[str, Any]]] = None
    ) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """Strafe sideways left."""
        r = self.right_vector
        target_pos = self.position.copy()
        target_pos[0] -= distance * r[0]
        target_pos[1] -= distance * r[1]
        return self._attempt_move(target_pos, distance, scene_objects, world_bounds, doors)

    def move_right(
        self,
        distance: float = 0.25,
        scene_objects: Optional[List[SceneObject]] = None,
        world_bounds: Optional[List[float]] = None,
        doors: Optional[List[Dict[str, Any]]] = None
    ) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """Strafe sideways right."""
        r = self.right_vector
        target_pos = self.position.copy()
        target_pos[0] += distance * r[0]
        target_pos[1] += distance * r[1]
        return self._attempt_move(target_pos, distance, scene_objects, world_bounds, doors)

    def teleport(self, position: List[float], yaw: Optional[float] = None, pitch: Optional[float] = None) -> None:
        """Directly place avatar at coordinates."""
        self.position = np.array(position, dtype=np.float32)
        if len(self.position) == 2:
            self.position = np.array([position[0], position[1], self.eye_height], dtype=np.float32)
        if yaw is not None:
            self.yaw = float(yaw) % 360.0
        if pitch is not None:
            self.pitch = float(pitch)
        self._record_pose()

    def _attempt_move(
        self,
        target_pos: np.ndarray,
        distance: float,
        scene_objects: Optional[List[SceneObject]],
        world_bounds: Optional[List[float]],
        doors: Optional[List[Dict[str, Any]]]
    ) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """Checks collisions with boundary walls, interior room dividers, and scene objects."""
        # Check boundary bounds
        if world_bounds:
            xmin, ymin, xmax, ymax = world_bounds[0], world_bounds[1], world_bounds[2], world_bounds[3]
            r = self.body_radius
            if (target_pos[0] - r < xmin or target_pos[0] + r > xmax or
                target_pos[1] - r < ymin or target_pos[1] + r > ymax):
                col_info = {
                    "type": "wall_boundary",
                    "hazard_level": HAZARD_CRITICAL,
                    "message": "Collided with outer apartment wall"
                }
                self.collision_count += 1
                self.last_collision_info = col_info
                return False, col_info

        # Check internal wall dividers at x=5.0, x=8.0, y=5.0 (unless inside doorway)
        if doors:
            is_blocked, wall_msg = self._check_internal_walls(self.position, target_pos, doors)
            if is_blocked:
                col_info = {
                    "type": "wall_divider",
                    "hazard_level": HAZARD_WARNING,
                    "message": wall_msg
                }
                self.collision_count += 1
                self.last_collision_info = col_info
                return False, col_info

        # Check obstacle / hazard collision
        if scene_objects:
            for obj in scene_objects:
                if not obj.is_obstacle:
                    continue
                # Calculate 2D distance to object
                dx = target_pos[0] - obj.position[0]
                dy = target_pos[1] - obj.position[1]
                half_x = obj.size[0] / 2.0
                half_y = obj.size[1] / 2.0
                r = self.body_radius

                # Check bounding box overlap in XY
                if abs(dx) < (half_x + r) and abs(dy) < (half_y + r):
                    # Check Z height overlap
                    obj_min_z = obj.position[2] - obj.size[2] / 2.0
                    obj_max_z = obj.position[2] + obj.size[2] / 2.0

                    # Ground level collision
                    if obj.hazard_type == TYPE_GROUND or obj_min_z < 1.0:
                        col_info = {
                            "type": "object_collision",
                            "object": obj.name,
                            "hazard_level": obj.hazard_level,
                            "hazard_type": obj.hazard_type,
                            "message": f"Collision with {obj.name} ({obj.hazard_level})"
                        }
                        self.collision_count += 1
                        self.last_collision_info = col_info
                        return False, col_info

                    # Head level collision (height 1.5m to 1.9m)
                    if obj.hazard_type == TYPE_HEAD or (obj_max_z > 1.5 and obj_min_z < self.head_height):
                        col_info = {
                            "type": "head_level_collision",
                            "object": obj.name,
                            "hazard_level": HAZARD_CRITICAL,
                            "hazard_type": TYPE_HEAD,
                            "message": f"CRITICAL: Head-level impact with {obj.name}!"
                        }
                        self.collision_count += 1
                        self.last_collision_info = col_info
                        return False, col_info

        # Move accepted
        self.position = target_pos
        self.total_distance_walked += distance
        self.last_collision_info = None
        self._record_pose()
        return True, None

    def _check_internal_walls(
        self,
        curr_pos: np.ndarray,
        target_pos: np.ndarray,
        doors: List[Dict[str, Any]]
    ) -> Tuple[bool, str]:
        """Validates that movement across room dividing walls passes through open doorways."""
        x1, y1 = curr_pos[0], curr_pos[1]
        x2, y2 = target_pos[0], target_pos[1]

        # Check vertical partition at x=5.0 (separating living/kitchen from corridor)
        if (x1 < 5.0 and x2 >= 5.0) or (x1 >= 5.0 and x2 < 5.0):
            # Must pass through living door (y ~ 2.5) or kitchen door (y ~ 7.5)
            y_cross = y1 + (5.0 - x1) * ((y2 - y1) / (x2 - x1 + 1e-6))
            in_living_door = abs(y_cross - 2.5) < 0.65
            in_kitchen_door = abs(y_cross - 7.5) < 0.65
            if not (in_living_door or in_kitchen_door):
                return True, "Blocked by wall dividing room and corridor"

        # Check vertical partition at x=8.0 (separating corridor from bedroom/office)
        if (x1 < 8.0 and x2 >= 8.0) or (x1 >= 8.0 and x2 < 8.0):
            y_cross = y1 + (8.0 - x1) * ((y2 - y1) / (x2 - x1 + 1e-6))
            in_office_door = abs(y_cross - 2.5) < 0.65
            in_bedroom_door = abs(y_cross - 7.5) < 0.65
            if not (in_office_door or in_bedroom_door):
                return True, "Blocked by wall dividing corridor and bedroom/office"

        # Check horizontal partition at y=5.0 between living and kitchen (x < 5.0)
        if ((y1 < 5.0 and y2 >= 5.0) or (y1 >= 5.0 and y2 < 5.0)) and (max(x1, x2) < 5.0):
            x_cross = x1 + (5.0 - y1) * ((x2 - x1) / (y2 - y1 + 1e-6))
            in_archway = abs(x_cross - 2.5) < 0.75
            if not in_archway:
                return True, "Blocked by wall between Living Room and Kitchen"

        # Check horizontal partition at y=5.0 between office and bedroom (x > 8.0)
        if ((y1 < 5.0 and y2 >= 5.0) or (y1 >= 5.0 and y2 < 5.0)) and (min(x1, x2) >= 8.0):
            # Solid partition between bedroom and office; must use corridor
            return True, "Solid wall between Bedroom and Office (use corridor)"

        return False, ""

    def _record_pose(self) -> None:
        self.trajectory_history.append(
            (float(self.position[0]), float(self.position[1]), float(self.position[2]), self.yaw)
        )

