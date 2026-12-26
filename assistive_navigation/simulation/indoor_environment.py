"""
Indoor Simulation Environment for Project SIGHT.
Manages apartment layout, avatar locomotion, wearable smart glasses camera rendering,
and architectural top-down navigation views.
"""

from typing import Dict, List, Tuple, Any, Optional
import math
import numpy as np
import cv2

from assistive_navigation.simulation.scenes import (
    get_default_apartment_scene, SceneObject,
    HAZARD_CRITICAL, HAZARD_WARNING, HAZARD_INFO
)
from assistive_navigation.simulation.avatar_controller import AvatarController
from assistive_navigation.camera.glasses_camera import GlassesCamera
from assistive_navigation.camera.depth_processor import DepthProcessor
from assistive_navigation.perception.hazard_detector import HazardDetector


class IndoorSimulationEnvironment:
    """Core simulation engine for assistive indoor navigation."""

    def __init__(self, scene_name: str = "default_apartment"):
        self.scene_data = get_default_apartment_scene()
        self.rooms = self.scene_data["rooms"]
        self.doors = self.scene_data["doors"]
        self.objects: List[SceneObject] = self.scene_data["objects"]
        self.world_bounds = self.scene_data["world_bounds"]

        start_cfg = self.scene_data["default_avatar_start"]
        self.avatar = AvatarController(
            start_position=start_cfg["position"],
            start_yaw=start_cfg["yaw"],
            start_pitch=start_cfg["pitch"]
        )

        self.camera = GlassesCamera(width=640, height=480, horizontal_fov=85.0)
        self.depth_processor = DepthProcessor()
        self.hazard_detector = HazardDetector()

        # Navigation target waypoint [x, y] if guiding avatar
        self.active_nav_target: Optional[List[float]] = None
        self.active_nav_path: List[List[float]] = []

        # Cached last state
        self.last_rgb: Optional[np.ndarray] = None
        self.last_depth: Optional[np.ndarray] = None
        self.last_visible_objects: List[Dict[str, Any]] = []
        self.last_step_event: Optional[Dict[str, Any]] = None

        # Capture initial observation
        self._update_observation()

    def get_current_room_id(self) -> str:
        """Determines which room the avatar currently occupies."""
        ax, ay = self.avatar.position[0], self.avatar.position[1]
        for room_id, rdata in self.rooms.items():
            b = rdata["bounds"]
            if b[0] <= ax <= b[2] and b[1] <= ay <= b[3]:
                return room_id
        return "corridor"

    def teleport_to_room(self, room_id: str) -> bool:
        """Teleports avatar to designated room waypoint."""
        if room_id in self.rooms:
            wpt = self.rooms[room_id]["nav_waypoint"]
            self.avatar.teleport(wpt, yaw=0.0, pitch=0.0)
            self._update_observation()
            return True
        return False

    def step(self, action: str, **kwargs) -> Dict[str, Any]:
        """
        Executes avatar action and returns full simulation state event.
        Supported actions:
          - "MoveAhead", "MoveBack", "MoveLeft", "MoveRight" (magnitude in meters)
          - "RotateLeft", "RotateRight" (degrees)
          - "LookUp", "LookDown" (degrees)
          - "Teleport" (position, yaw, pitch)
        """
        act_lower = action.lower().replace("_", "")
        success = True
        col_info = None

        if act_lower in ("moveahead", "forward"):
            dist = kwargs.get("moveMagnitude", kwargs.get("distance", 0.25))
            success, col_info = self.avatar.move_ahead(dist, self.objects, self.world_bounds, self.doors)
        elif act_lower in ("moveback", "backward"):
            dist = kwargs.get("moveMagnitude", kwargs.get("distance", 0.25))
            success, col_info = self.avatar.move_back(dist, self.objects, self.world_bounds, self.doors)
        elif act_lower in ("moveleft", "strafeleft"):
            dist = kwargs.get("moveMagnitude", kwargs.get("distance", 0.25))
            success, col_info = self.avatar.move_left(dist, self.objects, self.world_bounds, self.doors)
        elif act_lower in ("moveright", "straferight"):
            dist = kwargs.get("moveMagnitude", kwargs.get("distance", 0.25))
            success, col_info = self.avatar.move_right(dist, self.objects, self.world_bounds, self.doors)
        elif act_lower in ("rotateleft", "turnleft"):
            degs = kwargs.get("degrees", 30.0)
            self.avatar.rotate_left(degs)
        elif act_lower in ("rotateright", "turnright"):
            degs = kwargs.get("degrees", 30.0)
            self.avatar.rotate_right(degs)
        elif act_lower in ("lookup", "tiltup"):
            degs = kwargs.get("degrees", 15.0)
            self.avatar.look_up(degs)
        elif act_lower in ("lookdown", "tiltdown"):
            degs = kwargs.get("degrees", 15.0)
            self.avatar.look_down(degs)
        elif act_lower == "teleport":
            pos = kwargs.get("position", [2.5, 2.5, 1.6])
            yaw = kwargs.get("yaw", None)
            pitch = kwargs.get("pitch", None)
            self.avatar.teleport(pos, yaw, pitch)

        self._update_observation()

        event = {
            "success": success,
            "collision": col_info is not None,
            "collision_info": col_info,
            "position": self.avatar.position.tolist(),
            "yaw": self.avatar.yaw,
            "pitch": self.avatar.pitch,
            "room": self.get_current_room_id(),
            "visible_objects": self.last_visible_objects,
            "spatial_analysis": self.depth_processor.analyze_spatial_sectors(self.last_depth),
            "rgb": self.last_rgb,
            "depth": self.last_depth
        }
        self.last_step_event = event
        return event

    def _update_observation(self) -> None:
        """Renders first-person camera and depth buffers."""
        current_room_id = self.get_current_room_id()
        current_room_data = self.rooms.get(current_room_id, None)

        rgb, depth, visible = self.camera.render_first_person_view(
            self.avatar.position,
            self.avatar.yaw,
            self.avatar.pitch,
            self.objects,
            current_room_data
        )
        self.last_rgb = rgb
        self.last_depth = depth
        self.last_visible_objects = visible

    def render_topdown_map(self, img_width: int = 560, img_height: int = 460) -> np.ndarray:
        """
        Renders crisp architectural top-down floor plan view showing rooms,
        doors, furniture, hazards, avatar position, gaze FOV cone, and path history.
        """
        map_img = np.full((img_height, img_width, 3), 245, dtype=np.uint8)

        # Coordinate transform: world [0, 13] x [0, 10] -> pixels with padding
        pad = 30
        draw_w = img_width - 2 * pad
        draw_h = img_height - 2 * pad

        def to_pixel(wx: float, wy: float) -> Tuple[int, int]:
            px = int(pad + (wx / 13.0) * draw_w)
            # Invert Y so north is up
            py = int(img_height - (pad + (wy / 10.0) * draw_h))
            return (px, py)

        # Draw Rooms
        for room_id, rdata in self.rooms.items():
            b = rdata["bounds"]
            p1 = to_pixel(b[0], b[1])
            p2 = to_pixel(b[2], b[3])
            # p1 is bottom-left, p2 is top-right in pixel space
            xmin, ymax = p1[0], p1[1]
            xmax, ymin = p2[0], p2[1]

            # Room floor fill
            floor_bgr = (int(rdata["floor_color"][2] * 0.9), int(rdata["floor_color"][1] * 0.9), int(rdata["floor_color"][0] * 0.9))
            cv2.rectangle(map_img, (xmin, ymin), (xmax, ymax), floor_bgr, -1)
            # Room wall border
            cv2.rectangle(map_img, (xmin, ymin), (xmax, ymax), (80, 80, 80), 2)

            # Room Name Label
            lbl = rdata["name"].upper()
            cx, cy = to_pixel(rdata["center"][0], rdata["center"][1])
            cv2.putText(map_img, lbl, (cx - 45, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 60), 1, cv2.LINE_AA)

        # Draw Doors
        for door in self.doors:
            dpos = door["pos"]
            dpx = to_pixel(dpos[0], dpos[1])
            cv2.circle(map_img, dpx, 7, (220, 240, 220), -1)
            cv2.circle(map_img, dpx, 7, (30, 120, 30), 2)

        # Draw Scene Objects / Furniture / Hazards
        for obj in self.objects:
            half = obj.size / 2.0
            p1 = to_pixel(obj.position[0] - half[0], obj.position[1] - half[1])
            p2 = to_pixel(obj.position[0] + half[0], obj.position[1] + half[1])
            ox_min, oy_max = min(p1[0], p2[0]), max(p1[1], p2[1])
            ox_max, oy_min = max(p1[0], p2[0]), min(p1[1], p2[1])

            # Color by hazard level
            if obj.hazard_level == HAZARD_CRITICAL:
                color = (40, 40, 230)      # Bright Red
            elif obj.hazard_level == HAZARD_WARNING:
                color = (30, 140, 230)     # Amber/Orange
            else:
                color = (130, 130, 130)    # Neutral Slate

            cv2.rectangle(map_img, (ox_min, oy_min), (ox_max, oy_max), color, -1)
            cv2.rectangle(map_img, (ox_min, oy_min), (ox_max, oy_max), (30, 30, 30), 1)

        # Draw Active Planned Navigation Path
        if len(self.active_nav_path) >= 2:
            path_pts = [to_pixel(p[0], p[1]) for p in self.active_nav_path]
            for i in range(len(path_pts) - 1):
                cv2.line(map_img, path_pts[i], path_pts[i + 1], (230, 120, 20), 3, cv2.LINE_AA)

        # Draw Avatar Trajectory History
        if len(self.avatar.trajectory_history) >= 2:
            hist_pts = [to_pixel(p[0], p[1]) for p in self.avatar.trajectory_history[-30:]]
            for i in range(len(hist_pts) - 1):
                cv2.line(map_img, hist_pts[i], hist_pts[i + 1], (100, 180, 255), 1, cv2.LINE_AA)

        # Draw Avatar Position & FOV Cone
        ax, ay = self.avatar.position[0], self.avatar.position[1]
        av_px = to_pixel(ax, ay)

        # FOV Cone
        yaw_rad = math.radians(self.avatar.yaw)
        fov_half_rad = math.radians(self.camera.horizontal_fov / 2.0)
        cone_len = 1.8 # meters in map scale
        c_left = to_pixel(
            ax + cone_len * math.cos(yaw_rad - fov_half_rad),
            ay + cone_len * math.sin(yaw_rad - fov_half_rad)
        )
        c_right = to_pixel(
            ax + cone_len * math.cos(yaw_rad + fov_half_rad),
            ay + cone_len * math.sin(yaw_rad + fov_half_rad)
        )

        cone_poly = np.array([av_px, c_left, c_right], dtype=np.int32)
        # Semi-transparent FOV cone
        overlay = map_img.copy()
        cv2.fillPoly(overlay, [cone_poly], (255, 220, 120))
        cv2.addWeighted(overlay, 0.45, map_img, 0.55, 0, map_img)
        cv2.line(map_img, av_px, c_left, (220, 160, 40), 1, cv2.LINE_AA)
        cv2.line(map_img, av_px, c_right, (220, 160, 40), 1, cv2.LINE_AA)

        # Avatar Body Pin
        cv2.circle(map_img, av_px, 7, (20, 120, 240), -1)
        cv2.circle(map_img, av_px, 8, (255, 255, 255), 2)
        # Heading Pointer
        head_end = (
            int(av_px[0] + 14 * math.cos(yaw_rad)),
            int(av_px[1] - 14 * math.sin(yaw_rad)) # invert Y for pixel space
        )
        cv2.line(map_img, av_px, head_end, (0, 0, 180), 2, cv2.LINE_AA)

        # Compass Indicator (Top Right)
        comp_cx, comp_cy = img_width - 35, 35
        cv2.circle(map_img, (comp_cx, comp_cy), 18, (255, 255, 255), -1)
        cv2.circle(map_img, (comp_cx, comp_cy), 18, (120, 120, 120), 1)
        cv2.putText(map_img, "N", (comp_cx - 4, comp_cy - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 200), 1)
        cv2.arrowedLine(map_img, (comp_cx, comp_cy + 10), (comp_cx, comp_cy - 8), (0, 0, 200), 1, tipLength=0.3)

        return map_img
