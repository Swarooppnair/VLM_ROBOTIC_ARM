"""
Smart Glasses Camera Simulation.
Models a wearable first-person RGB-D sensor with wide FOV, metric depth buffer,
camera intrinsic/extrinsic geometry, and 3D-to-2D perspective projection.
"""

from typing import Dict, List, Tuple, Any, Optional
import math
import numpy as np
import cv2
from assistive_navigation.simulation.scenes import SceneObject


class GlassesCamera:
    """Simulates wearable smart glasses with wide-angle RGB and metric depth sensors."""

    def __init__(
        self,
        width: int = 640,
        height: int = 480,
        horizontal_fov: float = 85.0,
        min_depth: float = 0.2,
        max_depth: float = 10.0
    ):
        self.width = width
        self.height = height
        self.horizontal_fov = horizontal_fov
        self.min_depth = min_depth
        self.max_depth = max_depth

        # Calculate intrinsic parameters
        fov_rad = math.radians(horizontal_fov)
        self.fx = (width / 2.0) / math.tan(fov_rad / 2.0)
        self.vertical_fov = math.degrees(2.0 * math.atan((height / 2.0) / self.fx))
        self.fy = self.fx
        self.cx = width / 2.0
        self.cy = height / 2.0

        self.intrinsic_matrix = np.array([
            [self.fx, 0.0, self.cx],
            [0.0, self.fy, self.cy],
            [0.0, 0.0, 1.0]
        ], dtype=np.float32)

    def world_to_camera(
        self,
        point_world: np.ndarray,
        cam_pos: np.ndarray,
        cam_yaw: float,
        cam_pitch: float
    ) -> np.ndarray:
        """
        Transforms 3D world coordinate to camera coordinate frame.
        Camera frame convention:
          +Z: forward along optical axis
          +X: to camera right
          +Y: downward in image plane
        """
        # Translation
        translated = point_world - cam_pos

        # Rotation Yaw (around Z world axis)
        yaw_rad = math.radians(cam_yaw)
        cos_y = math.cos(yaw_rad)
        sin_y = math.sin(yaw_rad)

        # In world coordinates: forward is cos(yaw), sin(yaw); right is sin(yaw), -cos(yaw)
        # We want: forward -> +Z_cam, right -> +X_cam, up (+Z_world) -> -Y_cam
        p_fwd = translated[0] * cos_y + translated[1] * sin_y
        p_right = translated[0] * sin_y - translated[1] * cos_y
        p_up = translated[2]

        # Pitch tilt (rotation around camera X axis)
        pitch_rad = math.radians(cam_pitch)
        cos_p = math.cos(pitch_rad)
        sin_p = math.sin(pitch_rad)

        z_cam = p_fwd * cos_p + p_up * sin_p
        y_cam = -(p_up * cos_p - p_fwd * sin_p)
        x_cam = p_right

        return np.array([x_cam, y_cam, z_cam], dtype=np.float32)

    def project_point(self, point_camera: np.ndarray) -> Optional[Tuple[int, int]]:
        """Projects a 3D camera-frame point onto 2D image coordinates (u, v)."""
        x_c, y_c, z_c = point_camera[0], point_camera[1], point_camera[2]
        if z_c <= self.min_depth:
            return None

        u = int(self.fx * (x_c / z_c) + self.cx)
        v = int(self.fy * (y_c / z_c) + self.cy)

        if 0 <= u < self.width and 0 <= v < self.height:
            return (u, v)
        return None

    def render_first_person_view(
        self,
        cam_pos: np.ndarray,
        cam_yaw: float,
        cam_pitch: float,
        scene_objects: List[SceneObject],
        current_room: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        """
        Renders first-person RGB frame, metric depth map, and visible objects list.
        Returns:
            rgb_image (np.ndarray): HxWx3 uint8 BGR/RGB image
            depth_map (np.ndarray): HxW float32 metric depth in meters
            visible_objects (list): metadata of objects in camera frustum
        """
        # Base background: ceiling, wall gradient, and floor
        rgb = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        depth = np.full((self.height, self.width), self.max_depth, dtype=np.float32)

        # Compute horizon line based on pitch tilt
        pitch_offset = int(self.fy * math.tan(math.radians(cam_pitch)))
        horizon_y = int(self.cy + pitch_offset)

        # Render ceiling (soft off-white)
        rgb[:max(0, min(self.height, horizon_y)), :] = (235, 235, 238)

        # Render floor (warm floor color)
        floor_color = (180, 190, 200)
        if current_room and "floor_color" in current_room:
            floor_color = current_room["floor_color"]
        rgb[max(0, min(self.height, horizon_y)):, :] = floor_color

        # Populate floor depth gradient (closer floor pixels are nearer)
        for y in range(max(horizon_y + 1, 0), self.height):
            dy = y - horizon_y
            # d_floor = eye_height / sin(theta)
            # tan(alpha) = dy / fy
            tan_a = max(0.01, dy / self.fy)
            d_val = float(cam_pos[2] / tan_a)
            d_val = np.clip(d_val, self.min_depth, self.max_depth)
            depth[y, :] = np.minimum(depth[y, :], d_val)

        # Add decorative wall baseboard line
        if 0 <= horizon_y < self.height:
            cv2.line(rgb, (0, horizon_y), (self.width, horizon_y), (140, 140, 140), 2)

        # Track objects visible in camera frustum
        visible_objects = []

        # Sort objects by distance from camera (painter's algorithm)
        sorted_objects = sorted(
            scene_objects,
            key=lambda o: np.linalg.norm(o.position - cam_pos),
            reverse=True
        )

        for obj in sorted_objects:
            cam_pt = self.world_to_camera(obj.position, cam_pos, cam_yaw, cam_pitch)
            dist = float(np.linalg.norm(cam_pt))

            # Must be in front of camera
            if cam_pt[2] <= self.min_depth or cam_pt[2] > self.max_depth:
                continue

            # Project 3D bounding box corners
            half = obj.size / 2.0
            corners_world = [
                obj.position + np.array([sx * half[0], sy * half[1], sz * half[2]])
                for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)
            ]

            projected_pts = []
            for corner in corners_world:
                c_cam = self.world_to_camera(corner, cam_pos, cam_yaw, cam_pitch)
                if c_cam[2] > self.min_depth:
                    u = self.fx * (c_cam[0] / c_cam[2]) + self.cx
                    v = self.fy * (c_cam[1] / c_cam[2]) + self.cy
                    projected_pts.append((u, v, c_cam[2]))

            if not projected_pts:
                continue

            us = [p[0] for p in projected_pts]
            vs = [p[1] for p in projected_pts]
            u_min, u_max = int(min(us)), int(max(us))
            v_min, v_max = int(min(vs)), int(max(vs))

            # Clip to image viewport
            u_clip_min = max(0, min(self.width - 1, u_min))
            u_clip_max = max(0, min(self.width - 1, u_max))
            v_clip_min = max(0, min(self.height - 1, v_min))
            v_clip_max = max(0, min(self.height - 1, v_max))

            if u_clip_max - u_clip_min > 4 and v_clip_max - v_clip_min > 4:
                # Object is visibly rendered
                obj_depth = float(cam_pt[2])

                # Draw 3D-projected shaded box
                color_bgr = (int(obj.color[2]), int(obj.color[1]), int(obj.color[0]))
                darker_bgr = (int(color_bgr[0] * 0.75), int(color_bgr[1] * 0.75), int(color_bgr[2] * 0.75))

                # Render object body
                cv2.rectangle(rgb, (u_clip_min, v_clip_min), (u_clip_max, v_clip_max), color_bgr, -1)
                cv2.rectangle(rgb, (u_clip_min, v_clip_min), (u_clip_max, v_clip_max), darker_bgr, 2)

                # Update depth buffer
                depth[v_clip_min:v_clip_max, u_clip_min:u_clip_max] = np.minimum(
                    depth[v_clip_min:v_clip_max, u_clip_min:u_clip_max], obj_depth
                )

                # If object has text label (sign or prescription), render legible text onto face
                if obj.text_label and (u_clip_max - u_clip_min > 30):
                    text_scale = max(0.35, min(0.65, (u_clip_max - u_clip_min) / 250.0))
                    text_y = int((v_clip_min + v_clip_max) / 2) + 5
                    text_x = u_clip_min + 6
                    # Contrast outline
                    cv2.putText(rgb, obj.text_label, (text_x, text_y),
                                cv2.FONT_HERSHEY_SIMPLEX, text_scale, (0, 0, 0), 2, cv2.LINE_AA)
                    cv2.putText(rgb, obj.text_label, (text_x, text_y),
                                cv2.FONT_HERSHEY_SIMPLEX, text_scale, (255, 255, 255), 1, cv2.LINE_AA)

                # Determine relative horizontal sector (left / center / right)
                center_u = (u_clip_min + u_clip_max) / 2.0
                if center_u < self.width * 0.35:
                    sector = "left"
                elif center_u > self.width * 0.65:
                    sector = "right"
                else:
                    sector = "center"

                # Relative vertical elevation (ground / eye / head level)
                if obj.position[2] < 0.6:
                    elevation = "ground_level"
                elif obj.position[2] > 1.5:
                    elevation = "head_level"
                else:
                    elevation = "hand_level"

                visible_objects.append({
                    "id": obj.id,
                    "name": obj.name,
                    "category": obj.category,
                    "distance_m": round(dist, 2),
                    "bbox_2d": [v_clip_min, u_clip_min, v_clip_max, u_clip_max],
                    "sector": sector,
                    "elevation": elevation,
                    "hazard_level": obj.hazard_level,
                    "hazard_type": obj.hazard_type,
                    "text_label": obj.text_label,
                    "world_position": obj.position.tolist()
                })

        return rgb, depth, visible_objects

